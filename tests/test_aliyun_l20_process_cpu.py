"""Audit whole-process CPU windows through the real experiment report/index."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

HERE = Path(__file__).resolve().parents[1] / 'pre-tests/gpt2/aliyun_l20'
sys.path.insert(0, str(HERE))
from process_cpu import ProcessCpuClock
from report import summarize
from run_index import write_index


class TestProcessCpu(unittest.TestCase):
    def make_records(self, root, variant='sync'):
        for rank in range(4):
            path = root / variant / f'node-{rank // 2}/metrics'
            path.mkdir(parents=True, exist_ok=True)
            records = [{'event': 'configuration', 'rank': rank, 'process_cpu_profile': True,
                        'cpu_affinity': [2 * (rank % 2), 2 * (rank % 2) + 1]}]
            for iteration in range(1, 6):
                start, cpu = iteration * 10., iteration * 8.
                records += [
                    {'event': 'step_start', 'rank': rank, 'iteration': iteration,
                     'start': start, 'process_cpu_s': cpu},
                    {'event': 'train_step', 'rank': rank, 'iteration': iteration,
                     'start': start, 'duration': 2., 'optimizer_gate_wait': 0.,
                     'process_cpu_start_s': cpu, 'process_cpu_end_s': cpu + 1},
                ]
                if variant != 'baseline':
                    records += [
                        {'event': 'save_frontend', 'rank': rank, 'iteration': iteration,
                         'start': start + 2.1, 'duration': 4.,
                         'process_cpu_start_s': cpu + 1.2, 'process_cpu_end_s': cpu + 7.2},
                        {'event': 'save_service', 'rank': rank, 'iteration': iteration,
                         'start': start + 2.5, 'duration': 2., 'write_to_disk': iteration == 4,
                         'process_cpu_start_s': cpu + 1.5, 'process_cpu_end_s': cpu + 4.5},
                    ]
            records.append({'event': 'completed', 'rank': rank})
            (path / f'rank-{rank:03d}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))

    def edit(self, root, rank, function, variant='sync'):
        path = root / variant / f'node-{rank // 2}/metrics/rank-{rank:03d}.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines()]
        function(records)
        path.write_text(''.join(json.dumps(r) + '\n' for r in records))

    def report(self, root):
        return summarize(root, 1, 5, 32, 1024, 4)

    def test_full_cycle_includes_idle_and_nested_service_is_not_added_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            cpu = self.report(root)['variants']['sync']['process_cpu']
            self.assertEqual(cpu['measured_iterations'], [2, 3])
            phases = cpu['phases']
            for name, expected in [('train', 25), ('checkpoint', 75), ('cycle', 40), ('other', 12.5)]:
                self.assertAlmostEqual(phases[name]['cluster_utilization_pct'], expected)
                self.assertAlmostEqual(phases[name]['nodes']['node-0']['utilization_pct'], expected)
            self.assertEqual(phases['cycle']['cluster_cpu_core_s_mean'], 32)
            self.assertEqual(phases['cycle']['nodes']['node-0']['logical_cpus'], 4)
            self.assertEqual(phases['cycle']['nodes']['node-0']['cpu_core_s_mean'], 16)
            with (root / 'sync/process-cpu.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({int(r['iteration']) for r in rows}, {2, 3})
            self.assertEqual(len(rows), 4 * 2 * 5)

    def test_write_tail_is_excluded_even_if_cpu_cost_is_extreme(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            def poison(records):
                for record in records:
                    if record.get('iteration', 0) >= 4 and 'process_cpu_end_s' in record:
                        record['process_cpu_end_s'] = 1e9
            for rank in range(4):
                self.edit(root, rank, poison)
            self.assertEqual(self.report(root)['variants']['sync']['process_cpu']['phases']
                             ['cycle']['cluster_utilization_pct'], 40)

    def test_missing_counter_does_not_silently_become_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            self.edit(root, 3, lambda records: [r.pop('process_cpu_s') for r in records
                if r['event'] == 'step_start' and r['iteration'] == 3])
            with self.assertRaisesRegex(RuntimeError, 'missing process CPU events'):
                self.report(root)

    def test_cpu_affinities_must_not_double_count_shared_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            self.edit(root, 1, lambda records: records[0].update(cpu_affinity=[0, 1]))
            with self.assertRaisesRegex(RuntimeError, 'disjoint rank affinities'):
                self.report(root)

    def test_clock_regression_and_sync_overlap_are_rejected(self):
        for fields, message in [({'process_cpu_end_s': -1}, 'went backwards'),
                                ({'start': 20.5}, 'overlap')]:
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.make_records(root)
                self.edit(root, 0, lambda records: [r.update(fields) for r in records
                    if r['event'] == 'save_frontend' and r['iteration'] == 2])
                with self.assertRaisesRegex(RuntimeError, message):
                    self.report(root)

    def test_capacity_weighting_handles_rank_window_skew(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            self.edit(root, 1, lambda records: [r.update(duration=4.) for r in records
                if r['event'] == 'train_step' and r['iteration'] in (2, 3)])
            self.edit(root, 1, lambda records: [r.update(start=r['start'] + 2) for r in records
                if r['event'] in ('save_frontend', 'save_service') and r['iteration'] in (2, 3)])
            train = self.report(root)['variants']['sync']['process_cpu']['phases']['train']
            self.assertAlmostEqual(train['nodes']['node-0']['utilization_pct'], 100 * 2 / 12)
            self.assertEqual(train['nodes']['node-0']['effective_wall_s_mean'], 3)

    def test_baseline_and_async_do_not_require_an_additive_save_partition(self):
        for variant in ('baseline', 'async'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.make_records(root, variant)
                cpu = self.report(root)['variants'][variant]['process_cpu']
                self.assertEqual(cpu['phases']['cycle']['cluster_utilization_pct'], 40)
                self.assertEqual('checkpoint' in cpu['phases'], variant == 'async')
                self.assertEqual('other' in cpu['phases'], variant == 'baseline')

    def test_index_distinguishes_process_cpu_from_coding_cpu(self):
        # Exercise Windows atomic rename inside the declared writable workspace.
        cache = HERE.parents[2] / 'local/process-cpu-tests'
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            root = Path(directory)
            case = root / '20b/repeat-01/gemini'
            self.make_records(case)
            summary = self.report(case)
            (case / 'sync/summary.json').write_text(json.dumps(summary))
            label = '20b/repeat-01/gemini/sync'
            plan = {'cases': [{'model': '20b', 'scheme': 'gemini', 'repeat': 1,
                              'variant': 'sync', 'relative_path': label}]}
            write_index(root, plan, {'status': 'completed', 'phases': {label: {'status': 'completed'}}})
            row = json.loads((root / 'index.json').read_text())['cases'][0]
            self.assertEqual(row['cycle_process_cpu_pct'], 40)
            self.assertNotIn('save_rs_util_pct', row)
            self.assertIn('process-cpu.csv', (root / 'INDEX.md').read_text(encoding='utf-8'))

    def test_process_clock_includes_cpu_work_on_another_thread(self):
        clock = ProcessCpuClock(True)
        start = clock.snapshot()
        consumed = []
        def worker():
            before = time.thread_time()
            value = 1
            while time.thread_time() - before < .02:
                value = value * 7 % 1000003
            consumed.append(time.thread_time() - before)
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        fields = clock.fields(start, clock.snapshot())
        self.assertGreaterEqual(fields['process_cpu_end_s'] - fields['process_cpu_start_s'], .5 * consumed[0])
        disabled = ProcessCpuClock(False)
        self.assertNotIn('process_cpu_start_s', disabled.fields(disabled.snapshot(), disabled.snapshot()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
