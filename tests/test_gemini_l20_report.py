"""Check that benchmark accounting excludes write I/O and uses all ranks."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'pre-tests/gpt2/aliyun_l20/report.py'
spec = importlib.util.spec_from_file_location('gemini_l20_report', SOURCE)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class TestGeminiReport(unittest.TestCase):
    def make_records(self, root, variant='async'):
        for rank in range(2):
            path = root / variant / f'node-{rank}/metrics'
            path.mkdir(parents=True)
            records = []
            for iteration in range(1, 7):
                start = iteration * 10 if iteration < 6 else 10000
                records += [
                    {'event': 'step_start', 'rank': rank, 'iteration': iteration, 'start': start},
                    {'event': 'train_step', 'rank': rank, 'iteration': iteration,
                     'duration': 2 + rank if iteration < 5 else 9000,
                     'optimizer_gate_wait': rank * .1},
                ]
                if variant != 'baseline':
                    records += [
                        {'event': 'save_service', 'rank': rank, 'iteration': iteration,
                         'duration': .5 + rank if iteration < 5 else 8000, 'write_to_disk': iteration == 5},
                        {'event': 'save_frontend', 'rank': rank, 'iteration': iteration, 'duration': .01},
                    ]
            records.append({'event': 'completed', 'rank': rank})
            (path / f'rank-{rank:03d}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))

    def test_write_and_following_wait_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            result = report.summarize(root, 2, 6, 64, 1024, 2)
            self.assertEqual(result['measured_iterations'], [3, 4])
            metrics = result['variants']['async']
            self.assertEqual(metrics['cycle_s']['mean'], 10)
            self.assertEqual(metrics['train_step_s']['mean'], 3)
            self.assertEqual(metrics['train_without_gate_s']['mean'], 2.9)
            self.assertEqual(metrics['save_service_s']['mean'], 1.5)

    def test_baseline_does_not_require_save_events(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root, 'baseline')
            result = report.summarize(root, 2, 6, 64, 1024, 2)
            self.assertIsNone(result['variants']['baseline']['save_service_s'])

    def test_finished_save_stage_can_be_reported_without_claiming_hw_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            for path in root.glob('async/node-*/metrics/*.jsonl'):
                records = [json.loads(line) for line in path.read_text().splitlines()]
                records = [r for r in records if r['event'] != 'completed']
                path.write_text(''.join(json.dumps(r) + '\n' for r in records))
            with self.assertRaisesRegex(RuntimeError, 'did not complete'):
                report.summarize(root, 2, 6, 64, 1024, 2)
            result = report.summarize(root, 2, 6, 64, 1024, 2, save_stage_only=True)
            self.assertIn('HW completion are not implied', result['scope'])
            self.assertIsNone(result['variants']['async']['hardware_recovery'])
            self.assertEqual(result['variants']['async']['save_service_s']['mean'], 1.5)
            path = root / 'async/node-1/metrics/rank-001.jsonl'
            records = [json.loads(line) for line in path.read_text().splitlines()]
            records = [r for r in records if not (r['event'] == 'train_step' and r['iteration'] == 6)]
            path.write_text(''.join(json.dumps(r) + '\n' for r in records))
            with self.assertRaisesRegex(RuntimeError, 'did not finish the save stage'):
                report.summarize(root, 2, 6, 64, 1024, 2, save_stage_only=True)

    def test_clean_launcher_exit_supports_native_hard_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            for path in root.glob('async/node-*/metrics/*.jsonl'):
                records = [json.loads(line) for line in path.read_text().splitlines()]
                path.write_text(''.join(json.dumps(r) + '\n' for r in records if r['event'] != 'completed'))
                (path.parents[1] / 'status.json').write_text(json.dumps({'status': 'completed', 'exit_code': 0}))
            self.assertEqual(report.summarize(root, 2, 6, 64, 1024, 2)['variants']['async']['ranks'], 2)
            (root / 'async/node-1/status.json').write_text(json.dumps({'status': 'failed', 'exit_code': 1}))
            with self.assertRaisesRegex(RuntimeError, 'did not complete'):
                report.summarize(root, 2, 6, 64, 1024, 2)

    def test_missing_rank_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            with self.assertRaisesRegex(RuntimeError, 'expected 3 ranks'):
                report.summarize(root, 2, 6, 64, 1024, 3)

    def test_write_in_measurement_window_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            path = root / 'async/node-0/metrics/rank-000.jsonl'
            records = [json.loads(line) for line in path.read_text().splitlines()]
            for record in records:
                if record['event'] == 'save_service' and record['iteration'] == 3:
                    record['write_to_disk'] = True
            path.write_text(''.join(json.dumps(r) + '\n' for r in records))
            with self.assertRaisesRegex(RuntimeError, 'unexpected write iterations'):
                report.summarize(root, 2, 6, 64, 1024, 2)

    def test_encoding_cpu_is_summed_across_ranks_and_excludes_write_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_records(root)
            for rank in range(2):
                path = root / f'async/node-{rank}/metrics/rank-{rank:03d}.jsonl'
                records = [json.loads(line) for line in path.read_text().splitlines()]
                records.append({'event': 'configuration', 'rank': rank, 'cpu_profile': True})
                for iteration in range(1, 7):
                    records.append({'event': 'encode_cpu', 'rank': rank, 'iteration': iteration,
                                    'write_to_disk': iteration == 5,
                                    'rs_cpu_s': rank + 1 if iteration < 5 else 9999,
                                    'rs_dispatch_wall_s': 1, 'xor_cpu_s': 0, 'xor_dispatch_wall_s': 0})
                path.write_text(''.join(json.dumps(r)+'\n' for r in records))
            cpu = report.summarize(root, 2, 6, 64, 1024, 2)['variants']['async']['encoding_cpu']
            self.assertEqual(cpu['cluster_core_seconds_per_save_mean'], 3)
            self.assertEqual(cpu['worst_node_core_seconds_per_save_mean'], 2)
            self.assertEqual(cpu['rs_average_cores_per_active_pool'], 1.5)
            self.assertEqual(cpu['rs_pool_utilization_pct'], 9.375)


if __name__ == '__main__':
    unittest.main(verbosity=2)
