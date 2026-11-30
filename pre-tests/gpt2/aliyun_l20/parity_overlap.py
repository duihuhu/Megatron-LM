"""Native P2 timestamps and same-rank next-iteration overlap accounting."""
import functools
import statistics
import threading
import time


class ParityTiming:
    """Benchmark-only observers; never add a wait, collective, or CUDA sync."""

    def __init__(self, module, emit):
        if 'CLOCK_MONOTONIC' not in time.get_clock_info('perf_counter').implementation:
            raise RuntimeError('Native P2 and perf_counter must both use CLOCK_MONOTONIC')
        self.current = threading.local()
        build = module._build_aggregate_parity_descriptor
        submit = module._prepare_and_submit_aggregate_parity
        wait = module._wait_aggregate_parity_context

        @functools.wraps(build)
        def build_timed(*args, **kwargs):
            descriptor, summary = build(*args, **kwargs)
            descriptor['checkpoint_iteration'] = self.current.iteration
            emit('parity_prepared', iteration=descriptor['checkpoint_iteration'],
                 generation=descriptor['generation'], write_to_disk=descriptor['write_to_disk'])
            return descriptor, summary

        @functools.wraps(submit)
        def submit_timed(descriptor):
            if not hasattr(descriptor['native'], 'get_aggregate_p2_timing'):
                raise RuntimeError('Rebuild Concord native module for precise P2 timing')
            context, summary = submit(descriptor)
            context['checkpoint_iteration'] = descriptor['checkpoint_iteration']
            return context, summary

        @functools.wraps(wait)
        def wait_timed(context):
            already_done = context.get('native_completed', False)
            result = wait(context)  # On failure, do not publish a successful completion.
            if not already_done:
                timing = context['native'].get_aggregate_p2_timing()
                if (timing['generation'] != context['generation'] or
                        timing['completed_tasks'] != timing['total_tasks'] or
                        timing['completed_monotonic_ns'] < timing['started_monotonic_ns'] or
                        timing['started_monotonic_ns'] <= 0):
                    raise RuntimeError('Invalid native P2 generation/completion timestamps')
                emit('parity_complete', iteration=context['checkpoint_iteration'],
                     write_to_disk=context['write_to_disk'],
                     **timing)
            return result

        module._build_aggregate_parity_descriptor = build_timed
        module._prepare_and_submit_aggregate_parity = submit_timed
        module._wait_aggregate_parity_context = wait_timed


def summarize_overlap(by_rank, warmup, train_iters):
    """All arithmetic uses timestamps from one rank; never subtract host clocks."""
    rows = []
    for rank, records in sorted(by_rank.items()):
        starts = {r['iteration']: r for r in records if r['event'] == 'step_start'}
        steps = {r['iteration']: r for r in records if r['event'] == 'train_step'}
        saves = {}
        for r in records:
            if r['event'] == 'parity_complete':
                saves.setdefault(r['iteration'], []).append(r)
        for iteration in range(2, train_iters + 1):
            previous = saves.get(iteration - 1, [])
            if len(previous) != 1:
                raise RuntimeError(f'Rank {rank}: expected one P2 completion for checkpoint {iteration - 1}')
            parity = previous[0]
            start = starts[iteration]['start']
            duration = steps[iteration]['duration']
            if abs(steps[iteration]['start'] - start) > 1e-6 or duration <= 0:
                raise RuntimeError('Invalid iteration timing window')
            completed = parity['completed_monotonic_ns'] / 1e9
            submitted = parity['started_monotonic_ns'] / 1e9
            if completed < submitted or submitted <= 0:
                raise RuntimeError('Invalid native parity timing')
            remaining = completed - start
            rows.append(dict(rank=rank, iteration=iteration,
                             previous_checkpoint=iteration - 1, generation=parity['generation'],
                             train_start_s=start, train_end_s=start + duration,
                             parity_start_s=submitted, parity_complete_s=completed,
                             train_s=duration, parity_after_train_start_s=remaining,
                             ratio_pct=100 * remaining / duration,
                             overlap_s=max(0., min(remaining, duration)),
                             tail_after_train_s=max(0., remaining - duration),
                             previous_write_to_disk=parity['write_to_disk'],
                             steady=iteration - 1 > warmup and not parity['write_to_disk']))
    per_iteration = []
    for iteration in range(2, train_iters + 1):
        group = [r for r in rows if r['iteration'] == iteration]
        critical = max(group, key=lambda r: r['parity_after_train_start_s'])
        per_iteration.append(dict(iteration=iteration, ranks=len(group),
                                  train_max_s=max(r['train_s'] for r in group),
                                  parity_remaining_max_s=critical['parity_after_train_start_s'],
                                  critical_rank=critical['rank'],
                                  critical_rank_train_s=critical['train_s'],
                                  critical_rank_ratio_pct=critical['ratio_pct'],
                                  ratio_max_pct=max(r['ratio_pct'] for r in group),
                                  tail_max_s=max(r['tail_after_train_s'] for r in group),
                                  steady=all(r['steady'] for r in group)))
    eligible = [r for r in per_iteration if r['steady']]
    if not eligible:
        raise RuntimeError('No non-writing steady-state previous-save overlap samples')
    return {'clock': 'CLOCK_MONOTONIC, same-rank native completion versus host train_step',
            'ratio_definition': '100 * (previous P2 completion - train start) / train_step duration; signed and unclipped',
            'steady_definition': 'previous checkpoint iteration > warmup; previous checkpoint did not write files',
            'per_rank': rows, 'per_iteration': per_iteration,
            'steady_iterations': [r['iteration'] for r in eligible],
            'steady_train_max_mean_s': statistics.mean(r['train_max_s'] for r in eligible),
            'steady_parity_remaining_max_mean_s': statistics.mean(r['parity_remaining_max_s'] for r in eligible),
            'steady_critical_rank_ratio_mean_pct': statistics.mean(r['critical_rank_ratio_pct'] for r in eligible)}
