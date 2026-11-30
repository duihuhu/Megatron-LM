"""Validate the actual controller -> node -> Megatron command pipeline on CPU."""
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'pre-tests/gpt2/aliyun_l20'
sys.path.insert(0, str(HERE))
import benchmark_config as config


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cluster = load('aliyun_cluster_test', 'cluster.py')
node = load('aliyun_node_test', 'node.py')


class TestAliyunLaunch(unittest.TestCase):
    def args(self, *extra):
        args = cluster.make_parser().parse_args(['run', '--repeats', '1', *extra])
        args.gpus = args.gpus or 8
        return args

    def test_gemini2_process_cpu_plan_is_sync_and_reaches_every_node(self):
        args = self.args('--models', '20b', '--schemes', 'gemini', '--variants', 'sync',
                         '--train-iters', '5', '--warmup', '1', '--profile-process-cpu')
        cloud = json.loads((HERE / 'cluster.json').read_text())
        plan = cluster.build_plan(cloud, args)
        self.assertEqual(len(plan['cases']), 1)
        for argv in plan['cases'][0]['nodes']:
            parsed = node.make_parser().parse_args(argv[2:])
            self.assertTrue(parsed.profile_process_cpu)
            self.assertTrue(parsed.cpu_bind)
            command = config.training_command(parsed, '/workspace/test', '/dev/shm/test', 'python3')
            self.assertEqual(command[command.index('--gemini-replicas-num') + 1], '2')
            self.assertNotIn('--async-save', command)
            self.assertNotIn('--ft-inprocess-recovery-benchmark', command)

    def test_presets_match_all_three_para_a800_schemes(self):
        for model in ('10b', '14b', '20b'):
            for scheme in config.EC_SCHEMES:
                source = (ROOT / f'pre-tests/gpt2/para_a800/{model.upper()}-4nodes/test_{scheme}.sh').read_text(encoding='utf-8')
                for name, field in [('NUM_LAYERS', 'layers'), ('HIDDEN_SIZE', 'hidden'),
                                    ('NUM_ATTENTION_HEADS', 'heads')]:
                    match = re.search(r'^' + name + r'=(?:\$\{' + name + r':-)?(\d+)', source, re.M)
                    self.assertIsNotNone(match)
                    self.assertEqual(config.MODELS[model][field], int(match.group(1)))

    def test_all_nine_commands_have_the_requested_input_and_parallel_layout(self):
        args = self.args('--variants', 'sync')
        cloud = json.loads((HERE / 'cluster.json').read_text())
        plan = cluster.build_plan(cloud, args)
        self.assertEqual(len(plan['cases']), 9)
        for case in plan['cases']:
            self.assertEqual(len(case['nodes']), 4)
            for rank, argv in enumerate(case['nodes']):
                parsed = node.make_parser().parse_args(argv[2:])
                command = config.training_command(parsed, '/workspace/test', '/dev/shm/test', 'python3')
                option = lambda name: command[command.index(name) + 1]
                self.assertEqual(option('--seq-length'), '1024')
                self.assertEqual(option('--max-position-embeddings'), '1024')
                self.assertEqual(option('--micro-batch-size'), '4')
                self.assertEqual(option('--global-batch-size'), '32')
                self.assertEqual(option('--vocab-size'), '50257')
                self.assertEqual(option('--tensor-model-parallel-size'), '8')
                self.assertEqual(option('--pipeline-model-parallel-size'), '4')
                self.assertEqual(parsed.node_rank, rank)
                self.assertIn('--sequence-parallel', command)
                self.assertIn('--ec-checkpoint-write-only-penultimate-iter', command)
                self.assertIn('--save-embeddings-separately', command)
                self.assertNotIn('--async-save', command)
                self.assertNotIn('--concord-async-parity', command)
                self.assertEqual(config.model_config(parsed, parsed.model)['padded_vocab_size'], 51200)

    def test_matrix_baseline_is_shared_and_paths_do_not_collide(self):
        args = self.args('--repeats', '3', '--variants', 'baseline', 'sync', 'async')
        cases = list(config.experiment_cases(args))
        self.assertEqual(len(cases), 63)
        self.assertEqual(sum(c.scheme == 'baseline' for c in cases), 9)
        self.assertEqual(len({c.relative_path for c in cases}), len(cases))

    def test_save_hw_reuses_one_checkpoint_and_triggers_after_the_only_write(self):
        args = self.args('--variants', 'sync', '--save-hw', '--train-iters', '12', '--warmup', '2')
        cloud = json.loads((HERE / 'cluster.json').read_text())
        for case in cluster.build_plan(cloud, args)['cases']:
            parsed = node.make_parser().parse_args(case['nodes'][0][2:])
            command = config.training_command(parsed, '/workspace/test', '/dev/shm/unique-case', 'python3')
            option = lambda name: command[command.index(name) + 1]
            self.assertEqual(option('--load'), option('--save'))
            self.assertEqual(option('--ft-inprocess-recovery-after-train-iter'), '12')
            self.assertEqual(option('--ft-inprocess-recovery-repeat'), '5')
            self.assertEqual(option('--ft-inprocess-recovery-failed-ranks'), '0,1,2,3,4,5,6,7')
            self.assertNotIn('--exit-on-missing-checkpoint', command)

    def test_async_flag_and_gate_only_reach_supported_schemes(self):
        args = self.args('--variants', 'async', '--communication-priority')
        cloud = json.loads((HERE / 'cluster.json').read_text())
        for case in cluster.build_plan(cloud, args)['cases']:
            parsed = node.make_parser().parse_args(case['nodes'][0][2:])
            command = config.training_command(parsed, '/workspace/test', '/dev/shm/test', 'python3')
            self.assertIn('--async-save', command)
            self.assertEqual('--async-save-communication-priority' in command, case['scheme'] == 'concord')

    def test_invalid_layout_and_wrong_vocabulary_fail_before_launch(self):
        cloud = json.loads((HERE / 'cluster.json').read_text())
        for arguments in [('--gpus', '4'), ('--heads', '41'), ('--layers', '41'),
                          ('--global-batch', '31'), ('--vocab-size', '50256')]:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                cluster.build_plan(cloud, self.args(*arguments))

    def test_cpu_placement_has_disjoint_smt_pairs_on_both_numa_nodes(self):
        rows = [f'{cpu},{cpu % 64},{(cpu % 64) // 32},{(cpu % 64) // 32}' for cpu in range(128)]
        placements = config.cpu_bindings('\n'.join(rows), set(range(128)), 8)
        self.assertEqual(len(placements), 8)
        self.assertTrue(all(len(p) == 16 for p in placements))
        self.assertEqual(len({cpu for p in placements for cpu in p}), 128)
        for gpu, cpus in enumerate(placements):
            self.assertTrue(all((cpu % 64) // 32 == gpu // 4 for cpu in cpus))
        with self.assertRaises(ValueError):
            config.cpu_bindings('\n'.join(rows), set(range(64)), 8)

    def test_dry_run_performs_no_subprocess_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'plan.json'
            argv = ['cluster.py', 'run', '--dry-run', '--repeats', '1', '--plan-file', str(target)]
            with patch.object(sys, 'argv', argv), patch.object(cluster.subprocess, 'run',
                    side_effect=AssertionError('Dry run executed a subprocess')), \
                    patch.object(cluster.subprocess, 'Popen', side_effect=AssertionError('Dry run launched a process')):
                cluster.main()
            self.assertEqual(len(json.loads(target.read_text())['cases']), 12)

    def test_metrics_wrap_the_selected_ec_save_function(self):
        # Exercise entry.main's real monkeypatches without importing CUDA/Megatron.
        for scheme, suffix, function in [
            ('basic_ec', 'basic_ec_legacy', 'save_basic_ec_legacy_checkpoint'),
            ('eccheck', 'eccheck_legacy', 'save_eccheck_legacy_checkpoint'),
            ('concord', 'concord_legacy', 'save_concord_legacy_checkpoint'),
        ]:
            with self.subTest(scheme=scheme), tempfile.TemporaryDirectory() as directory:
                entry = load('aliyun_entry_test', 'entry.py')
                args = types.SimpleNamespace(curr_iteration=0, async_save=False)
                package = types.ModuleType('megatron')
                package.__path__ = []
                api = types.ModuleType('megatron.training')
                api.__path__ = []
                api.get_args = lambda: args
                training = types.ModuleType('megatron.training.training')
                training.maybe_finalize_async_save = lambda *a, **k: None
                training.train_step = lambda: 'trained'
                training.save_checkpoint_and_time = lambda *a, **k: None
                selected = types.ModuleType('megatron.training.' + suffix)
                calls = []
                setattr(selected, function, lambda state, path, write_to_disk=True:
                        calls.append((state['iteration'], write_to_disk)))
                package.training = api
                api.training = training
                modules = {'megatron': package, 'megatron.training': api,
                           'megatron.training.training': training, selected.__name__: selected}

                def drive(*unused, **kwargs):
                    for iteration in (1, 2):
                        args.curr_iteration = iteration - 1
                        self.assertEqual(training.train_step(), 'trained')
                        getattr(selected, function)({'iteration': iteration}, 'ignored', write_to_disk=iteration == 2)
                        training.save_checkpoint_and_time(iteration)

                first = {'rs_cpu_s': 1., 'xor_cpu_s': .25}
                third = {'rs_cpu_s': 3., 'xor_cpu_s': .75}

                with patch.dict(sys.modules, modules), patch.dict(entry.os.environ, {
                    'RANK': '0', 'LOCAL_RANK': '0', 'EC_BENCH_SCHEME': scheme,
                    'EC_BENCH_METRICS': directory, 'EC_BENCH_CPU_BINDINGS': '',
                    'EC_BENCH_CPU_PROFILE': '1',
                }), patch.object(entry.os, 'sched_getaffinity', return_value={0}, create=True), \
                        patch.object(entry.runpy, 'run_path', side_effect=drive), \
                        patch.object(entry, 'native_cpu_snapshot', side_effect=[{}, first, first, third]):
                    entry.main()
                records = [json.loads(line) for line in (Path(directory) / 'rank-000.jsonl').read_text().splitlines()]
                self.assertEqual(calls, [(1, False), (2, True)])
                self.assertEqual([r['write_to_disk'] for r in records if r['event'] == 'save_service'], [False, True])
                self.assertEqual(sum(r['event'] == 'train_step' for r in records), 2)
                self.assertEqual([r['rs_cpu_s'] for r in records if r['event'] == 'encode_cpu'], [1., 2.])
                self.assertEqual(records[-1]['event'], 'completed')


if __name__ == '__main__':
    unittest.main()
