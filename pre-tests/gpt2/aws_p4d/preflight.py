"""Read and validate one p4d host before the 14B benchmark."""
import importlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
manifest = json.loads((ROOT / 'benchmark-source-manifest.json').read_text())
for name in ('megatron/training/concord_legacy.py',
             'megatron/core/dist_checkpointing/strategies/concord_manager.py',
             'megatron/core/dist_checkpointing/strategies/concord_native.cpp',
             'pre-tests/gpt2/aliyun_l20/entry.py', 'pre-tests/gpt2/aliyun_l20/parity_overlap.py'):
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == manifest[name], name
sys.path[:0] = [str(ROOT), str(ROOT / 'pre-tests/gpt2/aliyun_l20')]
from benchmark_config import cpu_bindings
from runtime_platform import configure_aws

jobs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
assert not jobs, 'GPU processes are already running'
assert os.cpu_count() == 96, 'Expected p4d 96 logical CPUs'
topology = subprocess.check_output(['lscpu', '--parse=CPU,CORE,SOCKET,NODE'], text=True)
bindings = cpu_bindings(topology, os.sched_getaffinity(0), 8, 12)
env = configure_aws(os.environ, sys.argv[1])
import torch
import transformer_engine
import fused_weight_gradient_mlp_cuda
import pretrain_gpt
from megatron.core.optimizer import Adam
assert not Adam.__module__.startswith('torch.optim'), 'Fused optimizer is required for a comparable run'
assert torch.cuda.device_count() == 8
assert all('A100' in torch.cuda.get_device_name(i) for i in range(8))
sys.path.append(str(ROOT / 'megatron/core/dist_checkpointing/strategies'))
native = importlib.import_module('concord_native')
assert hasattr(native.ConcordNative, 'get_aggregate_p2_timing'), 'Rebuild native P2 timing support'
linked = subprocess.check_output(['ldd', native.__file__], text=True)
assert any('libfabric' in line and '/opt/amazon/efa/' in line for line in linked.splitlines()), linked
print(json.dumps(dict(torch=torch.__version__, te=transformer_engine.__version__,
    gpu=torch.cuda.get_device_name(), gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
    nccl=torch.cuda.nccl.version(), cpu_bindings=bindings, native=native.__file__, native_ldd=linked,
    native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
    nvlink_topology=subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True),
    efa=subprocess.check_output(['/opt/amazon/efa/bin/fi_info', '--version'], text=True),
    environment={k:v for k,v in env.items() if k.startswith(('FI_', 'NCCL_', 'CKPT_FABRIC'))})), flush=True)
