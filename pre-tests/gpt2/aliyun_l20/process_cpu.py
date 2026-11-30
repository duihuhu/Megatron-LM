"""Whole-process CPU accounting at benchmark phase boundaries, not coding-only CPU."""
import csv
import math
import os
from pathlib import Path
import statistics
import time


class ProcessCpuClock:
    """The process clock includes user/system CPU of every native/Python thread."""

    def __init__(self, enabled):
        self.enabled = enabled

    def snapshot(self):
        return {'wall_s': time.perf_counter(),
                'cpu_s': time.process_time() if self.enabled else None}

    def fields(self, start, end):
        result = {'start': start['wall_s'], 'duration': end['wall_s'] - start['wall_s']}
        if self.enabled:
            result.update(process_cpu_start_s=start['cpu_s'], process_cpu_end_s=end['cpu_s'])
        return result


def _window(start, end, cpu_start, cpu_end):
    values = (start, end, cpu_start, cpu_end)
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        raise RuntimeError('Missing or invalid process CPU phase counters')
    if end <= start or cpu_end < cpu_start:
        raise RuntimeError('Process CPU phase counters or wall clock went backwards')
    return {'start': start, 'end': end, 'wall_s': end - start,
            'cpu_core_s': cpu_end - cpu_start}


def _event_window(event):
    try:
        return _window(event['start'], event['start'] + event['duration'],
                       event['process_cpu_start_s'], event['process_cpu_end_s'])
    except KeyError as error:
        raise RuntimeError('Missing process CPU phase counters') from error


def verify_thread_affinities(expected):
    """Reject CPU-budget runs if a library pins a rank's threads outside its set."""
    count = 0
    for task in Path('/proc/self/task').iterdir():
        try:
            affinity = os.sched_getaffinity(int(task.name))
        except ProcessLookupError:
            continue
        if not affinity.issubset(expected):
            raise RuntimeError(f'Thread {task.name} escaped the rank CPU budget: {sorted(affinity - expected)}')
        count += 1
    return count


def _configuration(locations):
    configurations = {rank: next((r for r in row['records']
        if r['event'] == 'configuration'), {}) for rank, row in locations.items()}
    if not any(c.get('process_cpu_profile') for c in configurations.values()):
        return None
    assigned, cpu_sets = {}, {}
    for rank, row in locations.items():
        config = configurations[rank]
        affinity = config.get('cpu_affinity', [])
        if not config.get('process_cpu_profile') or not affinity or len(set(affinity)) != len(affinity):
            raise RuntimeError(f'Rank {rank}: incomplete process CPU configuration')
        used = cpu_sets.setdefault(row['node'], set())
        if used.intersection(affinity):
            raise RuntimeError('Process CPU normalization requires disjoint rank affinities; use --cpu-bind')
        used.update(affinity)
        assigned[rank] = len(affinity)
    return assigned, cpu_sets, configurations


def _aggregate(rows, cpu_sets, sample_key):
    grouped = {}
    for row in rows:
        grouped.setdefault((row['node'], row[sample_key]), []).append(row)
    nodes = {}
    for (node, identifier), values in grouped.items():
        capacity = sum(row['capacity_cpu_s'] for row in values)
        sample = {sample_key: identifier, 'cpu_core_s': sum(row['cpu_core_s'] for row in values),
                  'capacity_cpu_s': capacity, 'effective_wall_s': capacity / len(cpu_sets[node]),
                  'rank_wall_min_s': min(row['wall_s'] for row in values),
                  'rank_wall_max_s': max(row['wall_s'] for row in values)}
        nodes.setdefault(node, []).append(sample)
    result = {}
    for node, samples in nodes.items():
        used = sum(s['cpu_core_s'] for s in samples)
        capacity = sum(s['capacity_cpu_s'] for s in samples)
        utilization = 100 * used / capacity if capacity else None
        result[node] = {'logical_cpus': len(cpu_sets[node]), 'samples': samples,
                       'cpu_core_s_mean': statistics.mean(s['cpu_core_s'] for s in samples),
                       'effective_wall_s_mean': statistics.mean(s['effective_wall_s'] for s in samples),
                       'utilization_pct': utilization,
                       'average_busy_logical_cpus': utilization * len(cpu_sets[node]) / 100
                           if utilization is not None else None}
    used = sum(row['cpu_core_s'] for row in rows)
    capacity = sum(row['capacity_cpu_s'] for row in rows)
    identifiers = sorted({row[sample_key] for row in rows})
    return {'nodes': result, 'cluster_cpu_core_s_mean': used / len(identifiers),
            'cluster_utilization_pct': 100 * used / capacity if capacity else None,
            'cluster_wall_s_mean': statistics.mean(max(row['wall_s'] for row in rows
                if row[sample_key] == identifier) for identifier in identifiers)}


def summarize_process_cpu(phase, locations, iterations, variant):
    """Normalize by assigned logical-CPU time; require disjoint rank CPU sets.

    Each rank supplies its own exact phase boundaries. Across ranks, use
    sum(cpu seconds) / sum(affinity size * rank phase duration). This is a
    capacity/time-weighted average, without introducing training barriers.
    """
    configuration = _configuration(locations)
    if configuration is None:
        return None
    assigned, cpu_sets, _ = configuration

    rows = []
    for rank, location in locations.items():
        indexed = {(r['event'], r.get('iteration')): r for r in location['records']}
        for iteration in iterations:
            try:
                first = indexed['step_start', iteration]
                following = indexed['step_start', iteration + 1]
                windows = {
                    'cycle': _window(first['start'], following['start'],
                                     first['process_cpu_s'], following['process_cpu_s']),
                    'train': _event_window(indexed['train_step', iteration]),
                }
                if variant != 'baseline':
                    if indexed['save_service', iteration]['write_to_disk']:
                        raise RuntimeError('Checkpoint disk write leaked into process CPU measurement')
                    windows['checkpoint'] = _event_window(indexed['save_frontend', iteration])
                    windows['checkpoint_service'] = _event_window(indexed['save_service', iteration])
            except KeyError as error:
                raise RuntimeError(f'Rank {rank} iteration {iteration}: missing process CPU events') from error
            if variant != 'async':
                cycle = windows['cycle']
                stages = [windows[name] for name in ('train', 'checkpoint') if name in windows]
                for stage in stages:
                    if stage['start'] < cycle['start'] - 1e-6 or stage['end'] > cycle['end'] + 1e-6:
                        raise RuntimeError('A synchronous CPU phase extends outside its iteration cycle')
                if len(stages) == 2 and stages[1]['start'] < stages[0]['end'] - 1e-6:
                    raise RuntimeError('Synchronous train/checkpoint CPU phases overlap')
                residual = {key: cycle[key] - sum(s[key] for s in stages)
                            for key in ('wall_s', 'cpu_core_s')}
                if min(residual.values()) < -1e-6:
                    raise RuntimeError('Synchronous CPU phases exceed the complete cycle')
                windows['other'] = {'start': None, 'end': None,
                                    **{key: max(0., value) for key, value in residual.items()}}
            for name, window in windows.items():
                row = {'rank': rank, 'node': location['node'], 'iteration': iteration,
                       'phase': name, 'logical_cpus': assigned[rank], **window}
                row['capacity_cpu_s'] = row['logical_cpus'] * row['wall_s']
                rows.append(row)

    result = {'scope': 'All threads in training rank processes; excludes torchrun, external memory sampler, '
                      'other host processes and child processes. num-workers=0 for these experiments.',
              'normalization': '100 * sum(rank process CPU seconds) / '
                               'sum(rank assigned logical CPUs * rank-local phase wall seconds); '
                               'disjoint CPU affinities required. Includes idle gaps inside each phase.',
              'checkpoint': 'save_checkpoint_and_time frontend, including complete synchronous save; '
                            'checkpoint_service is the nested scheme save function and must not be added again.',
              'other': 'cycle minus train minus checkpoint; synchronous/baseline only',
              'measured_iterations': list(iterations), 'phases': {}}
    for name in sorted({row['phase'] for row in rows}):
        result['phases'][name] = _aggregate([row for row in rows if row['phase'] == name], cpu_sets, 'iteration')
    fields = ['iteration', 'phase', 'node', 'rank', 'logical_cpus', 'start', 'end',
              'wall_s', 'cpu_core_s', 'capacity_cpu_s']
    output = Path(phase) / 'process-cpu.csv'
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return result


def summarize_recovery_cpu(phase, locations):
    """Count a complete no-training recovery, including replica/parity repair."""
    configuration = _configuration(locations)
    if configuration is None:
        return None
    assigned, cpu_sets, configurations = configuration
    if not any(c.get('isolated_recovery_cpu') for c in configurations.values()):
        return None
    rows, expected_ids = [], None
    for rank, location in locations.items():
        config = configurations[rank]
        if not config.get('isolated_recovery_cpu') or not config.get('save_hw'):
            raise RuntimeError(f'Rank {rank}: incomplete isolated recovery CPU configuration')
        expected = int(config.get('recovery_repeat', 0))
        if expected < 2:
            raise RuntimeError('Need at least two isolated recovery CPU cycles')
        identifiers = set(range(1, expected + 1))
        if expected_ids is not None and identifiers != expected_ids:
            raise RuntimeError('Rank recovery CPU cycle counts differ')
        expected_ids = identifiers
        events = [r for r in location['records'] if r['event'] == 'recovery_service_cpu']
        if len(events) != expected or {r['recovery_run'] for r in events} != identifiers:
            raise RuntimeError(f'Rank {rank}: incomplete isolated recovery CPU events')
        train_windows = [_event_window(r) for r in location['records'] if r['event'] == 'train_step']
        for event in events:
            if not event.get('isolated'):
                raise RuntimeError('Recovery CPU measurement is not isolated from training')
            window = _event_window(event)
            if any(min(window['end'], train['end']) - max(window['start'], train['start']) > 1e-6
                   for train in train_windows):
                raise RuntimeError('Training overlaps an isolated recovery CPU window')
            if event['recovery_run'] == 1:
                continue
            rows.append({'recovery_run': event['recovery_run'], 'node': location['node'], 'rank': rank,
                         'logical_cpus': assigned[rank], **window,
                         'capacity_cpu_s': assigned[rank] * window['wall_s']})
    result = _aggregate(rows, cpu_sets, 'recovery_run')
    result.update(measured_cycles=sorted(expected_ids - {1}), excluded_warmup_cycle=1,
                  scope='Complete synchronous in-process HW1 recovery and redundancy repair, '
                        'including model/optimizer restore and final completion fence; no training overlap. '
                        'First cycle (setup/preload) excluded; this is not overlapped recovery-to-train latency.')
    with (Path(phase) / 'recovery-process-cpu.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result
