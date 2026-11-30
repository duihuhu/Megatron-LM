"""Exercise native-clock observation and signed, generation-matched overlap ratios."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pre-tests/gpt2/aliyun_l20'))
from parity_overlap import ParityTiming, summarize_overlap
import cluster
import node
from benchmark_config import training_command


class TestParityOverlap(unittest.TestCase):
    def records(self):
        rows = []
        for iteration, completed in [(1, 9.), (2, 12.5), (3, 18.), (4, 21.)]:
            rows.append(dict(event='parity_complete', iteration=iteration, generation=iteration + 10,
                             started_monotonic_ns=int((completed - .5) * 1e9),
                             completed_monotonic_ns=int(completed * 1e9), write_to_disk=iteration == 4))
            current = iteration + 1
            start = 10. + (iteration - 1) * 3.
            rows += [dict(event='step_start', iteration=current, start=start),
                     dict(event='train_step', iteration=current, start=start, duration=2.)]
        return rows

    def test_signed_unclipped_ratios_and_write_exclusion(self):
        summary = summarize_overlap({0: self.records()}, 1, 5)
        self.assertEqual([r['ratio_pct'] for r in summary['per_rank']], [-50., -25., 100., 100.])
        self.assertEqual(summary['steady_iterations'], [3, 4])
        self.assertEqual(summary['per_rank'][1]['generation'], 12)
        self.assertEqual(summary['per_rank'][0]['overlap_s'], 0.)

    def test_exposed_tail_and_no_cross_rank_clock_subtraction(self):
        first = self.records()
        first[6]['completed_monotonic_ns'] = int(19e9)
        second = [dict(r) for r in first]
        for row in second:
            if 'start' in row:
                row['start'] += 10000
            if 'started_monotonic_ns' in row:
                row['started_monotonic_ns'] += int(10000e9)
                row['completed_monotonic_ns'] += int(10000e9)
        result = summarize_overlap({0: first, 1: second}, 1, 5)
        for row in result['per_rank']:
            if row['iteration'] == 4:
                self.assertEqual(row['ratio_pct'], 150.)
                self.assertEqual(row['tail_after_train_s'], 1.)

    def test_missing_or_duplicate_completion_rejected(self):
        rows = self.records()
        with self.assertRaisesRegex(RuntimeError, 'expected one P2'):
            summarize_overlap({0: rows[1:]}, 1, 5)
        with self.assertRaisesRegex(RuntimeError, 'expected one P2'):
            summarize_overlap({0: rows + [rows[0]]}, 1, 5)

    def test_observer_reports_native_timestamp_once_and_no_success_on_error(self):
        events = []
        native = types.SimpleNamespace(get_aggregate_p2_timing=lambda: dict(
            generation=7, total_tasks=2, completed_tasks=2,
            started_monotonic_ns=100, completed_monotonic_ns=200))
        def wait(context):
            if context.get('fail'):
                raise RuntimeError('network failure')
            context['native_completed'] = True
            return .01
        module = types.SimpleNamespace(
            _build_aggregate_parity_descriptor=lambda: (dict(generation=7, write_to_disk=False, native=native), {}),
            _prepare_and_submit_aggregate_parity=lambda d: (dict(d, native=native), {}),
            _wait_aggregate_parity_context=wait)
        with patch('parity_overlap.time.get_clock_info', return_value=types.SimpleNamespace(implementation='clock_gettime(CLOCK_MONOTONIC)')):
            observer = ParityTiming(module, lambda e, **kw: events.append(dict(event=e, **kw)))
        observer.current.iteration = 3
        descriptor, _ = module._build_aggregate_parity_descriptor()
        context, _ = module._prepare_and_submit_aggregate_parity(descriptor)
        module._wait_aggregate_parity_context(context)
        module._wait_aggregate_parity_context(context)
        complete = [e for e in events if e['event'] == 'parity_complete']
        self.assertEqual(len(complete), 1)
        self.assertEqual(complete[0]['iteration'], 3)
        self.assertEqual(complete[0]['completed_monotonic_ns'], 200)
        with self.assertRaisesRegex(RuntimeError, 'network failure'):
            module._wait_aggregate_parity_context(dict(context, native_completed=False, fail=True))
        self.assertEqual(len([e for e in events if e['event'] == 'parity_complete']), 1)

    def test_controller_flag_enables_only_independent_p2(self):
        args = cluster.make_parser().parse_args(['run', '--schemes', 'concord', '--variants', 'sync',
                                                '--save-async-parity', '--train-iters', '5', '--warmup', '1'])
        args.gpus = 8
        import json
        config = json.loads((cluster.HERE / 'cluster.json').read_text())
        plan = cluster.build_plan(config, args)
        for case in plan['cases']:
            for command in case['nodes']:
                parsed = node.make_parser().parse_args(command[2:])
                command = training_command(parsed, '/repo', '/dev/shm/test', 'python3')
                self.assertIn('--concord-async-parity', command)
                self.assertNotIn('--async-save', command)
        args.variants = ['async']
        with self.assertRaisesRegex(ValueError, 'variant sync'):
            cluster.build_plan(config, args)


if __name__ == '__main__':
    unittest.main()
