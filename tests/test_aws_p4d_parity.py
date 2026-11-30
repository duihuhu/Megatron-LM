"""Validate the actual AWS launch/benchmark request without creating instances."""
import ast
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / 'pre-tests/gpt2/aliyun_l20'
AWS = ROOT / 'pre-tests/gpt2/aws_p4d'
sys.path.insert(0, str(COMMON))
import benchmark_config
import node
import runtime_platform
from parity_overlap import summarize_overlap


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


experiment = load('aws_experiment_test', AWS / 'experiment.py')
launch = load('aws_launch_test', AWS / 'launch.py')


class TestAwsP4d(unittest.TestCase):
    def test_actual_plan_is_14b_fp16_gbs16_p2_async_and_not_whole_save_async(self):
        args = experiment.arguments('aws-test')
        config = json.loads((AWS / 'cluster.template.json').read_text())
        config['nodes'] = [dict(rank=i, private_ip=f'10.0.0.{i+1}', public_ip=f'1.2.3.{i+1}') for i in range(4)]
        plan = experiment.cluster.build_plan(config, args)
        self.assertEqual(plan['cpu_budget_logical_per_node'], 96)
        self.assertEqual(len(plan['cases']), 1)
        for argv in plan['cases'][0]['nodes']:
            idx = next(i for i, x in enumerate(argv) if x.endswith('/node.py'))
            parsed = node.make_parser().parse_args(argv[idx+1:])
            command = benchmark_config.training_command(parsed, '/repo', '/dev/shm/checkpoint', 'python3')
            self.assertEqual(parsed.platform, 'aws-p4d')
            self.assertEqual(parsed.cpus_per_rank, 12)
            self.assertIn('--fp16', command)
            self.assertIn('--concord-async-parity', command)
            self.assertIn('--concord-layer-exchange-encode', command)
            self.assertNotIn('--async-save', command)
            self.assertNotIn('--concord-gdr', command)
            for name, value in [('--global-batch-size', '16'), ('--micro-batch-size', '4'),
                                ('--seq-length', '1024'), ('--train-iters', '5'), ('--num-workers', '2')]:
                self.assertEqual(command[command.index(name)+1], value)

    def test_aws_cpu_placement_covers_96_cpus_without_overlap(self):
        topology = '\n'.join(f'{cpu},{cpu % 48},{(cpu % 48)//24},{(cpu % 48)//24}' for cpu in range(96))
        bindings = benchmark_config.cpu_bindings(topology, set(range(96)), 8, 12)
        self.assertEqual([len(b) for b in bindings], [12]*8)
        self.assertEqual(len(set(c for b in bindings for c in b)), 96)

    def test_efa_profile_removes_erdma_controls_and_forces_ofi(self):
        env = runtime_platform.aws_environment(dict(NCCL_IB_HCA='erdma_0,erdma_1', NCCL_NET_GDR_LEVEL='0',
            NCCL_PROTO='Simple', CONCORD_LOCAL_RANK_NIC_0='eth0', CKPT_FABRIC_DOMAIN='stale'),
            'ens5', ['efa0-rdm', 'efa1-rdm', 'efa2-rdm', 'efa3-rdm'], '/opt/amazon/ofi-nccl/lib/libnccl-net.so', 'AWS Libfabric')
        self.assertEqual(env['FI_PROVIDER'], 'efa')
        self.assertEqual(env['CKPT_RDMA_BACKEND'], 'libfabric')
        self.assertEqual(env['NCCL_NET'], 'AWS Libfabric')
        self.assertEqual(env['CKPT_FABRIC_RANKS_PER_DOMAIN'], '2')
        for key in ('NCCL_IB_HCA', 'NCCL_NET_GDR_LEVEL', 'NCCL_PROTO', 'CONCORD_LOCAL_RANK_NIC_0', 'CKPT_FABRIC_DOMAIN'):
            self.assertNotIn(key, env)
        self.assertEqual(runtime_platform.log_root('aws-p4d'), 'logs/aws-a100')
        self.assertEqual(runtime_platform.log_root('aliyun-l20'), 'logs/aliyun-l20')

    def test_missing_efa_device_is_not_silently_accepted(self):
        self.assertEqual(runtime_platform.efa_domains('\n'.join(' domain: efa%d-rdm'%i for i in range(4))),
                         ['efa0-rdm', 'efa1-rdm', 'efa2-rdm', 'efa3-rdm'])
        with self.assertRaisesRegex(RuntimeError, 'four EFA'):
            runtime_platform.efa_domains('domain: tcp')

    def test_efa_order_does_not_swap_the_two_numa_nodes(self):
        domains = runtime_platform.efa_domains('\n'.join('domain: '+d for d in
            ['rdmap144s27-rdm', 'rdmap16s27-rdm', 'rdmap160s27-rdm', 'rdmap32s27-rdm']))
        self.assertEqual(domains, ['rdmap16s27-rdm', 'rdmap32s27-rdm', 'rdmap144s27-rdm', 'rdmap160s27-rdm'])
        def numa(path, *args, **kwargs):
            return '0' if path.parts[-3] in ('rdmap16s27', 'rdmap32s27') else '1'
        with patch.object(Path, 'read_text', numa):
            self.assertEqual(runtime_platform.order_efa_domains(domains), domains)

    def test_launch_is_targeted_capacity_block_with_four_efa_and_no_public_ip_on_efa(self):
        plan = json.loads((AWS / 'launch.json').read_text())
        request = launch.request(plan, dict(subnet_id='subnet-test', security_group_id='sg-test', key_name='test'))
        self.assertEqual(request['InstanceMarketOptions'], dict(MarketType='capacity-block'))
        self.assertEqual(request['MinCount'], 4)
        self.assertEqual(request['MaxCount'], 4)
        self.assertEqual(request['CapacityReservationSpecification']['CapacityReservationTarget']['CapacityReservationId'], plan['capacity_reservation_id'])
        interfaces = request['NetworkInterfaces']
        self.assertEqual(len(interfaces), 5)
        self.assertEqual([n['NetworkCardIndex'] for n in interfaces[1:]], [0,1,2,3])
        self.assertEqual([n['InterfaceType'] for n in interfaces], ['interface']+['efa-only']*4)
        self.assertTrue(all('AssociatePublicIpAddress' not in n for n in interfaces))

    def test_scheduled_capacity_block_never_launches_instances(self):
        ec2 = Mock()
        ec2.describe_capacity_reservations.return_value = dict(CapacityReservations=[dict(State='scheduled', StartDate='19:30')])
        plan = json.loads((AWS / 'launch.json').read_text())
        with self.assertRaisesRegex(RuntimeError, 'scheduled'):
            launch.launch(ec2, plan, {})
        ec2.run_instances.assert_not_called()

    def test_report_uses_aws_arguments_instead_of_l20_labels(self):
        args = experiment.arguments('aws-test')
        model = benchmark_config.model_config(args, '14b')
        records = []
        for iteration in range(1,5):
            start = iteration * 3.
            records += [dict(event='parity_complete', iteration=iteration, generation=iteration,
                             started_monotonic_ns=int(start*1e9), completed_monotonic_ns=int((start+1)*1e9),
                             write_to_disk=iteration==4),
                        dict(event='step_start', iteration=iteration+1, start=start+.5),
                        dict(event='train_step', iteration=iteration+1, start=start+.5, duration=2.)]
        overlap = summarize_overlap({0: records}, 1, 5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label = '14b/repeat-01/concord/sync'
            config = dict(arguments=vars(args), plan=dict(cases=[dict(model='14b', variant='sync', relative_path=label)]))
            (root/'configuration.json').write_text(json.dumps(config, default=str))
            phase = root/label
            metrics = phase/'node-0/metrics'
            metrics.mkdir(parents=True)
            anchor = dict(rank=0, time=1., wall_time_ns=1795000000000000000)
            (metrics/'rank-000.jsonl').write_text(json.dumps(anchor)+'\n')
            (phase/'summary.json').write_text(json.dumps(dict(variants=dict(sync=dict(parity_overlap=overlap)))))
            (root/'INDEX.md').write_text('# test\n')
            experiment.publish(root)
            report = (root/'PARITY_OVERLAP.md').read_text()
            self.assertIn('32 A100 GPUs', report)
            self.assertIn('FP16', report)
            self.assertIn('GBS 16', report)
            self.assertIn('96 logical CPUs', report)
            self.assertNotIn('32 L20 GPUs', report)


class TestConcordFabricManager(unittest.TestCase):
    def methods(self):
        source = ROOT / 'megatron/core/dist_checkpointing/strategies/concord_manager.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ConcordManager')
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                   and n.name in ('init_concord_if_enabled', '_allocate_layer_stripe_bufs')]
        space = dict(os=os, logger=logging.getLogger('fabric-manager-test'),
                     __name__='megatron.core.dist_checkpointing.strategies.concord_manager',
                     __package__='megatron.core.dist_checkpointing.strategies',
                     _concord_debug_enabled=lambda: False, _save_prefer_torch_pinned=lambda: False)
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future,*methods], type_ignores=[])), str(source), 'exec'), space)
        return space

    def test_manager_accepts_host_fabric_but_rejects_explicit_gdr(self):
        space = self.methods()
        api = types.ModuleType('megatron.training')
        options = types.SimpleNamespace(use_concord=True, concord_gdr=False)
        api.get_args = lambda: options
        fabric = load('aws_fabric_validation', ROOT / 'megatron/core/dist_checkpointing/strategies/fabric_config.py')
        name = 'megatron.core.dist_checkpointing.strategies.fabric_config'
        self_ = types.SimpleNamespace(_concord_native=object(), stripe_plans=[1], _concord_recovery_native_cleaned=False)
        with patch.dict(sys.modules, {'megatron.training': api, name: fabric}), \
                patch.dict(os.environ, {'CKPT_RDMA_BACKEND': 'libfabric'}):
            space['init_concord_if_enabled'](self_)
            native = types.SimpleNamespace(gdr_available=Mock(side_effect=AssertionError('Host path queried GDR')),
                set_require_registered_mr=Mock(), num_stripes=lambda: 12)
            self_._concord_native = None
            self_._resolve_concord_n = lambda args: 4
            self_._resolve_concord_coding = lambda args, n: None
            self_._resolve_concord_table_path = lambda args, n: 'poa_n4.txt'
            self_._validate_and_build_grouping = lambda n: None
            self_._init_concord_native = lambda path: setattr(self_, '_concord_native', native)
            self_._init_rdma = Mock()
            self_._compile_stripe_plans = Mock()
            space['torch'] = types.SimpleNamespace(distributed=types.SimpleNamespace(is_initialized=lambda: False))
            space['init_concord_if_enabled'](self_)
            self_._init_rdma.assert_called_once()
            native.gdr_available.assert_not_called()
            options.concord_gdr = True
            with self.assertRaisesRegex(ValueError, 'FI_HMEM'):
                space['init_concord_if_enabled'](self_)

    def test_host_source_reuses_existing_cpu_mirror_without_cuda_allocation(self):
        space = self.methods()
        mirror = types.SimpleNamespace(is_pinned=lambda: True, zero_=lambda: None, data_ptr=lambda: 1234, numel=lambda: 24)
        cpu_allocations = []
        space.update(torch=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False),
                         zeros=Mock(side_effect=AssertionError('CUDA buffer allocated'))),
                     allocate_hugepage_tensor=lambda *a, **k: cpu_allocations.append(a[0]) or mirror,
                     is_hugepage_cuda_registered=lambda t: False,
                     LayerStripeBufs=lambda **fields: types.SimpleNamespace(**fields),
                     StripeRole=types.SimpleNamespace(ENCODER=1, PARITY_TARGET=2))
        native = types.SimpleNamespace(set_require_registered_mr=Mock(), register_buffer=Mock())
        self_ = types.SimpleNamespace(_layer_stripe_alloc_sizes={}, layer_stripe_bufs={},
            concord_n=4, concord_k=2, concord_m=2, num_stripes=0, stripe_plans=[], _rdma_registered_addrs=set(), recv_bufs=[])
        with patch.dict(os.environ, {'CKPT_RDMA_BACKEND': 'libfabric'}):
            space['_allocate_layer_stripe_bufs'](self_, native, 0, 4)
        actual = self_.layer_stripe_bufs[0]
        self.assertTrue(actual.source_on_cpu)
        self.assertIs(actual.layer_buf_gpu, actual.layer_mirror_cpu)
        self.assertEqual(cpu_allocations, [24])
        native.register_buffer.assert_called_once_with(1234, 24)


if __name__ == '__main__':
    unittest.main()
