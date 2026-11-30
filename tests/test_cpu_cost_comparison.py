"""CPU-only validation of the Gemini2/Concord CPU budget and recovery experiment."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'pre-tests/gpt2/aliyun_l20'
sys.path.insert(0, str(HERE))
import benchmark_config as config
import cluster
import compare_cpu_cost as comparison
from process_cpu import summarize_recovery_cpu, verify_thread_affinities


class TestCpuCostComparison(unittest.TestCase):
    def test_smaller_budgets_keep_disjoint_numa_placements_and_fixed_workers(self):
        topology = '\n'.join(f'{cpu},{cpu % 64},0,{(cpu % 64) // 32}' for cpu in range(128))
        for per_rank in (4, 8, 16):
            placements = config.cpu_bindings(topology, set(range(128)), 8, per_rank)
            flat = [cpu for cpus in placements for cpu in cpus]
            self.assertEqual(len(flat), 8 * per_rank)
            self.assertEqual(len(set(flat)), len(flat))
            for gpu, cpus in enumerate(placements):
                self.assertEqual(len(cpus), per_rank)
                self.assertEqual({(cpu % 64) // 32 for cpu in cpus}, {gpu // 4})
                workers = config.coding_worker_cpus(cpus)
                self.assertEqual(len(workers), 16)
                self.assertEqual(set(workers), set(cpus))

    def test_every_budget_runs_same_20b_and_complete_hw1_for_both_schemes(self):
        options = comparison.make_parser().parse_args(['plan', '--run-id', 'test-cpu'])
        cloud = json.loads((HERE / 'cluster.json').read_text())
        for budget in (128, 64):
            args = comparison.experiment_args(options, budget)
            plan = cluster.build_plan(cloud, args)
            self.assertEqual(plan['cpu_budget_logical_per_node'], budget)
            self.assertTrue(plan['isolated_recovery_cpu'])
            self.assertEqual({case['scheme'] for case in plan['cases']}, {'gemini', 'concord'})
            for case in plan['cases']:
                for argv in case['nodes']:
                    import node
                    node_args = node.make_parser().parse_args(argv[2:])
                    self.assertEqual(node_args.cpus_per_rank, budget // 8)
                    self.assertTrue(node_args.isolated_recovery_cpu)
                    command = config.training_command(node_args, '/workspace/repo', '/dev/shm/run', 'python3')
                    self.assertIn('--ft-inprocess-recovery-benchmark', command)
                    self.assertEqual(command[command.index('--ft-inprocess-recovery-failed-ranks') + 1], '0,1,2,3,4,5,6,7')
                    self.assertNotIn('--async-save', command)
                    self.assertNotIn('--concord-async-recovery-forward', command)
                    self.assertNotIn('--concord-recovery-async-parity', command)
                    if case['scheme'] == 'concord':
                        self.assertIn('--concord-hw-early-optimizer', command)

    def locations(self):
        result = {}
        for rank in range(4):
            events = [{'event': 'configuration', 'process_cpu_profile': True,
                       'isolated_recovery_cpu': True, 'save_hw': True, 'recovery_repeat': 3,
                       'cpu_affinity': [2 * (rank % 2), 2 * (rank % 2) + 1]}]
            for cycle in (1, 2, 3):
                events += [{'event': 'recovery_service_cpu', 'recovery_run': cycle, 'isolated': True,
                            'start': cycle * 100., 'duration': 5., 'process_cpu_start_s': cycle * 1000.,
                            'process_cpu_end_s': cycle * 1000. + (100 if cycle == 1 else rank + 1)},
                           {'event': 'train_step', 'start': cycle * 100. + 6, 'duration': 2.,
                            'process_cpu_start_s': cycle * 1000. + 110,
                            'process_cpu_end_s': cycle * 1000. + 111}]
            result[rank] = {'node': f'node-{rank // 2}', 'rank': rank, 'records': events}
        return result

    def test_recovery_cpu_sums_all_ranks_excludes_setup_and_keeps_raw_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            result = summarize_recovery_cpu(Path(directory), self.locations())
            self.assertEqual(result['measured_cycles'], [2, 3])
            self.assertEqual(result['cluster_cpu_core_s_mean'], 10)
            self.assertEqual(result['cluster_wall_s_mean'], 5)
            self.assertEqual(result['cluster_utilization_pct'], 25)
            self.assertEqual(result['nodes']['node-0']['cpu_core_s_mean'], 3)
            self.assertEqual(result['nodes']['node-1']['cpu_core_s_mean'], 7)
            self.assertTrue((Path(directory) / 'recovery-process-cpu.csv').exists())

    def test_missing_cycles_and_training_overlap_are_rejected(self):
        for issue in ('missing', 'overlap', 'not_isolated'):
            with self.subTest(issue=issue), tempfile.TemporaryDirectory() as directory:
                locations = self.locations()
                records = locations[3]['records']
                if issue == 'missing':
                    records.pop(5)
                elif issue == 'overlap':
                    records[4]['start'] = 202.
                else:
                    records[3]['isolated'] = False
                with self.assertRaises(RuntimeError):
                    summarize_recovery_cpu(Path(directory), locations)

    def test_budget_audit_catches_native_threads_escaping_their_cpu_set(self):
        tasks = [types.SimpleNamespace(name=str(tid)) for tid in (1, 2)]
        with patch('process_cpu.Path.iterdir', return_value=tasks), \
                patch('process_cpu.os.sched_getaffinity', side_effect=[{0, 1}, {0, 1}], create=True):
            self.assertEqual(verify_thread_affinities({0, 1}), 2)
        with patch('process_cpu.Path.iterdir', return_value=tasks), \
                patch('process_cpu.os.sched_getaffinity', side_effect=[{0, 1}, {0, 2}], create=True):
            with self.assertRaisesRegex(RuntimeError, 'escaped'):
                verify_thread_affinities({0, 1})

    def test_isolated_wrapper_finishes_repairs_before_training(self):
        for scheme in ('gemini', 'concord'):
            with self.subTest(scheme=scheme), tempfile.TemporaryDirectory() as directory:
                spec = importlib.util.spec_from_file_location('cpu_recovery_entry_test', HERE / 'entry.py')
                entry = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(entry)
                options = types.SimpleNamespace(curr_iteration=0, async_save=False,
                    ft_inprocess_recovery_repeat=3, _ft_inprocess_recovery_runs_done=0)
                order, optimizer = [], object()
                package = types.ModuleType('megatron'); package.__path__ = []
                api = types.ModuleType('megatron.training'); api.__path__ = []
                api.get_args = lambda: options
                training = types.ModuleType('megatron.training.training')
                training.maybe_finalize_async_save = lambda *a, **k: None
                training.train_step = lambda: order.append('train')
                training.save_checkpoint_and_time = lambda *a, **k: None
                def recover(*unused, **kwargs):
                    order.append('recover')
                    options._ft_inprocess_recovery_runs_done += 1
                    return True
                training.run_inprocess_ft_recovery_benchmark = recover
                package.training = api; api.training = training
                suffix = 'concord_legacy' if scheme == 'concord' else 'gemini_replicas_legacy'
                selected = types.ModuleType('megatron.training.' + suffix)
                function = 'save_concord_legacy_checkpoint' if scheme == 'concord' else 'save_gemini_replicas_legacy_checkpoint'
                setattr(selected, function, lambda *a, **k: None)
                selected.concord_wait_for_async_recovery = lambda: order.append('wait_data')
                selected.concord_drain_recovery_parity = lambda *a, **k: order.append('repair')
                def restore_optimizer(value):
                    self.assertIs(value, optimizer)
                    order.append('optimizer')
                selected.concord_wait_for_optimizer_state = restore_optimizer
                torch = types.ModuleType('torch')
                torch.cuda = types.SimpleNamespace(is_available=lambda: False)
                torch.distributed = types.SimpleNamespace(barrier=lambda: order.append('barrier'))
                modules = {'megatron': package, 'megatron.training': api,
                           'megatron.training.training': training, selected.__name__: selected, 'torch': torch}
                def drive(*unused, **kwargs):
                    for cycle in (1, 2, 3):
                        training.run_inprocess_ft_recovery_benchmark([], optimizer, None)
                        options.curr_iteration = cycle - 1
                        training.train_step()
                with patch.dict(sys.modules, modules), patch.dict(entry.os.environ, {
                    'RANK': '0', 'LOCAL_RANK': '0', 'EC_BENCH_SCHEME': scheme,
                    'EC_BENCH_METRICS': directory, 'EC_BENCH_CPU_BINDINGS': '',
                    'EC_BENCH_CPU_PROFILE': '0', 'EC_BENCH_PROCESS_CPU_PROFILE': '1',
                    'EC_BENCH_SAVE_HW': '1', 'EC_BENCH_HW_REPEAT': '3',
                    'EC_BENCH_ISOLATED_RECOVERY_CPU': '1',
                }), patch.object(entry.os, 'sched_getaffinity', return_value={0, 1}, create=True), \
                        patch.object(entry.runpy, 'run_path', side_effect=drive):
                    entry.main()
                expected = ['barrier', 'recover']
                if scheme == 'concord':
                    expected += ['wait_data', 'repair', 'optimizer']
                expected += ['barrier', 'train']
                self.assertEqual(order, expected * 3)
                records = [json.loads(line) for line in (Path(directory) / 'rank-000.jsonl').read_text().splitlines()]
                summary = summarize_recovery_cpu(Path(directory), {0: {'rank': 0, 'node': 'node-0', 'records': records}})
                self.assertEqual(summary['measured_cycles'], [2, 3])

    def test_comparison_ratios_use_matching_budgets_and_cluster_cpu_seconds(self):
        cache = ROOT / 'local/cpu-cost-comparison-tests'
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            root = Path(directory)
            options = comparison.make_parser().parse_args(['report', '--run-id', 'cost'])
            for budget in (128, 64):
                for scheme, multiplier in [('gemini', 1), ('concord', 2)]:
                    path = root / f'logs/aliyun-l20/cost-cpu{budget}/20b/repeat-01/{scheme}/sync'
                    path.mkdir(parents=True)
                    wall_multiplier = 128 / budget
                    value = {'cluster_cpu_core_s_mean': 10 * multiplier,
                             'cluster_wall_s_mean': 2 * wall_multiplier, 'cluster_utilization_pct': 25}
                    summary = {'variants': {'sync': {'process_cpu': {'phases': {'checkpoint': value}},
                        'recovery_process_cpu': {**value, 'cluster_cpu_core_s_mean': 20 * multiplier},
                        'train_step_s': {'mean': 10 * wall_multiplier}, 'cycle_s': {'mean': 12 * wall_multiplier}}}}
                    (path / 'summary.json').write_text(json.dumps(summary))
            output = root / 'comparison'; output.mkdir()
            with patch.object(comparison, 'ROOT', root):
                result = comparison.write_comparison(output, options)
            row = next(row for row in result['rows'] if row['scheme'] == 'concord' and row['logical_cpus_per_node'] == 64)
            self.assertEqual(row['checkpoint_cpu_vs_replication'], 2)
            self.assertEqual(row['recovery_cpu_vs_replication'], 2)
            self.assertEqual(row['checkpoint_wall_vs_128cpu'], 2)
            self.assertEqual(row['cycle_wall_vs_128cpu'], 2)
            self.assertEqual(row['status'], 'completed')


if __name__ == '__main__':
    unittest.main(verbosity=2)
