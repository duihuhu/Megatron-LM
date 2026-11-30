"""Explicit AWS EFA overrides for the shared benchmark; Aliyun defaults stay local."""
import ctypes
import json
from pathlib import Path
import re
import subprocess


def log_root(platform):
    return 'logs/aws-a100' if platform == 'aws-p4d' else 'logs/aliyun-l20'


def checkpoint_root(platform):
    return '/dev/shm/tfm-aws-a100' if platform == 'aws-p4d' else '/dev/shm/tfm-aliyun-l20'


def efa_domains(text):
    domains = sorted(set(re.findall(r'^\s*domain:\s*(\S+)', text, re.MULTILINE)),
                     key=lambda name: [int(part) if part.isdigit() else part
                                       for part in re.split(r'(\d+)', name)])
    if len(domains) != 4:
        raise RuntimeError(f'p4d requires four EFA RDM domains, got {domains}')
    return domains


def order_efa_domains(domains):
    # P4d's virtual PCI buses 16/32 and 144/160 belong to different CPU sockets.
    # Lexicographic order would put socket 1 before socket 0.
    nodes = {}
    for domain in domains:
        device = domain.removesuffix('-rdm')
        path = Path('/sys/class/infiniband') / device / 'device/numa_node'
        nodes[domain] = int(path.read_text())
    if sorted(nodes.values()) != [0, 0, 1, 1]:
        raise RuntimeError(f'Expected two EFA devices per p4d NUMA node, got {nodes}')
    return sorted(domains, key=lambda domain: nodes[domain])


def ofi_plugin():
    candidates = sorted(Path('/opt/amazon/ofi-nccl').glob('lib*/libnccl-net.so'))
    if not candidates:
        raise RuntimeError('AWS OFI NCCL plugin was not found under /opt/amazon/ofi-nccl')
    library = candidates[0].resolve()
    handle = ctypes.CDLL(str(library))
    # ncclNet_t starts with const char *name across the supported plugin ABIs.
    for version in range(10, 4, -1):
        try:
            name = ctypes.c_char_p.in_dll(handle, f'ncclNetPlugin_v{version}').value
        except ValueError:
            continue
        if name:
            return str(library), name.decode('utf-8')
    raise RuntimeError('AWS OFI NCCL plugin has no supported exported network name')


def aws_environment(base, interface, domains, plugin, network_name):
    env = dict(base)
    # Remove eRDMA-specific tuning and inherited transport selectors first.
    for key in list(env):
        if (key in ('NCCL_IB_HCA', 'NCCL_IB_GID_INDEX', 'NCCL_PROTO', 'NCCL_NET_GDR_LEVEL',
                    'CKPT_FABRIC_DOMAIN', 'CKPT_RECOVERY_PREFER_HUGEPAGES')
                or key.startswith(('CONCORD_LOCAL_RANK_NIC_', 'GEMINI_REPLICAS_LOCAL_RANK_NIC_',
                                   'BASIC_EC_LOCAL_RANK_NIC_', 'ECCHECK_LOCAL_RANK_NIC_'))):
            env.pop(key, None)
    env.update(CKPT_RDMA_BACKEND='libfabric', FI_PROVIDER='efa', FI_EFA_FORK_SAFE='1',
               CKPT_FABRIC_DOMAINS=','.join(domains), CKPT_FABRIC_RANKS_PER_DOMAIN='2',
               NCCL_NET=network_name, NCCL_NET_PLUGIN=plugin, NCCL_DEBUG='INFO',
               NCCL_DEBUG_SUBSYS='INIT,NET', NCCL_SOCKET_IFNAME=interface, GLOO_SOCKET_IFNAME=interface)
    for prefix in ('CONCORD', 'GEMINI_REPLICAS', 'BASIC_EC', 'ECCHECK'):
        env[prefix + '_INTERFACE'] = interface
    return env


def configure_aws(base, master):
    route = json.loads(subprocess.check_output(['ip', '-j', 'route', 'get', master], text=True))
    interface = route[0]['dev']
    if interface == 'lo':
        # node 0's route to its own address reports lo; its address still
        # belongs to the primary ENA, which carries the control connections.
        addresses = json.loads(subprocess.check_output(['ip', '-j', '-4', 'addr'], text=True))
        interface = next(item['ifname'] for item in addresses
                         if any(a.get('local') == master for a in item.get('addr_info', [])))
    info = subprocess.check_output(['/opt/amazon/efa/bin/fi_info', '-p', 'efa', '-t', 'FI_EP_RDM'], text=True)
    plugin, network = ofi_plugin()
    return aws_environment(base, interface, order_efa_domains(efa_domains(info)), plugin, network)
