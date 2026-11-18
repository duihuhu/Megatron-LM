"""Sample rank-process host memory from the separate per-node launcher process."""
import json
from pathlib import Path
import re
import threading
import time

HEADER = re.compile(r'^[0-9a-f]+-[0-9a-f]+\s')


def parse_memory(text, excluded_prefix=None):
    totals = {'Pss': 0, 'Private_Hugetlb': 0, 'Shared_Hugetlb': 0}
    excluded = False
    for line in text.splitlines():
        if HEADER.match(line):
            fields = line.split(maxsplit=5)
            path = fields[5].removesuffix(' (deleted)') if len(fields) == 6 else ''
            excluded = bool(excluded_prefix and
                            (path == excluded_prefix or path.startswith(excluded_prefix.rstrip('/') + '/')))
        elif not excluded and ':' in line:
            key, value = line.split(':', 1)
            if key in totals:
                totals[key] += int(value.split()[0]) * 1024
    return totals


def process_identity(stat):
    # comm can contain spaces and ')'; fields after the last ')' begin at state.
    fields = stat[stat.rfind(')') + 2:].split()
    return int(fields[19])


def process_memory(process, checkpoint):
    maps = (process / 'maps').read_text()
    mapped_checkpoint = any(
        len(parts := line.split(maxsplit=5)) == 6 and
        (parts[5].removesuffix(' (deleted)') == checkpoint or
         parts[5].startswith(checkpoint.rstrip('/') + '/'))
        for line in maps.splitlines())
    if mapped_checkpoint:
        return parse_memory((process / 'smaps').read_text(), checkpoint)
    # Ordinary torch.save writes to tmpfs are page cache, not rank mappings.
    return parse_memory((process / 'smaps_rollup').read_text())


class MemorySampler:
    def __init__(self, directory, checkpoint, ranks, interval=.2, proc=Path('/proc')):
        self.directory = Path(directory)
        self.checkpoint = str(checkpoint)
        self.ranks = ranks
        self.interval = interval
        self.proc = proc
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name='host-memory-sampler', daemon=True)
        self.error = None
        self.samples = 0

    def sample(self):
        start = time.perf_counter()
        totals = {'Pss': 0, 'Private_Hugetlb': 0, 'Shared_Hugetlb': 0}
        ranks = []
        for file in sorted((self.directory / 'metrics').glob('rank-*.process.json')):
            identity = json.loads(file.read_text())
            process = self.proc / str(identity['pid'])
            try:
                if process_identity((process / 'stat').read_text()) != identity['start_ticks']:
                    continue  # The PID has been reused.
                memory = process_memory(process, self.checkpoint)
                if process_identity((process / 'stat').read_text()) != identity['start_ticks']:
                    continue
            except (FileNotFoundError, ProcessLookupError):
                continue
            ranks.append(identity['rank'])
            for key in totals:
                totals[key] += memory[key]
        return {'event': 'node_memory', 'time': start, 'rank_count': len(ranks),
                'ranks': ranks, 'complete': len(ranks) == self.ranks, **totals,
                'resident_bytes': totals['Pss'] + totals['Private_Hugetlb'],
                'shared_hugetlb_unsupported': bool(totals['Shared_Hugetlb']),
                'sample_duration_s': time.perf_counter() - start}

    def run(self):
        try:
            with (self.directory / 'resources.jsonl').open('w', encoding='utf-8', buffering=1) as stream:
                while not self.stop_event.is_set():
                    record = self.sample()
                    stream.write(json.dumps(record) + '\n')
                    self.samples += 1
                    self.stop_event.wait(max(0, self.interval - record['sample_duration_s']))
        except Exception as error:
            self.error = repr(error)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            self.error = 'Memory sampler did not stop within 10 seconds'
        return {'samples': self.samples, 'error': self.error, 'interval_s': self.interval}


def summarize_memory(phase, records_by_rank):
    nodes = {}
    for path in sorted(phase.glob('node-*/resources.jsonl')):
        node = path.parent.name
        ranks = {row['rank'] for row in records_by_rank.values() if row['node'] == node}
        events = [event for row in records_by_rank.values() if row['node'] == node for event in row['records']]
        cutoff = min((r['start'] for r in events if r['event'] == 'save_service' and r['write_to_disk']), default=float('inf'))
        samples = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        valid = [r for r in samples if r['complete'] and set(r['ranks']) == ranks]
        if any(r['shared_hugetlb_unsupported'] for r in valid):
            raise RuntimeError('Shared HugeTLB mappings require explicit deduplication; memory peak is not valid')
        # A node sample reads ranks sequentially; a scan starting before the
        # write can still include allocations observed after the write starts.
        before_write = [r for r in valid if r['time'] + r['sample_duration_s'] < cutoff]
        if not before_write:
            raise RuntimeError(f'{node}: no complete memory samples before checkpoint file writes')
        nodes[node] = {'peak_before_write_bytes': max(r['resident_bytes'] for r in before_write),
                       'peak_whole_run_bytes': max(r['resident_bytes'] for r in valid),
                       'complete_samples_before_write': len(before_write),
                       'max_sample_duration_s': max(r['sample_duration_s'] for r in samples)}
    if nodes and set(nodes) != {row['node'] for row in records_by_rank.values()}:
        raise RuntimeError('Missing node memory samples')
    return {'nodes': nodes, 'worst_node_peak_before_write_bytes': max(
        (r['peak_before_write_bytes'] for r in nodes.values()), default=None),
        'metric': 'sampled sum of rank PSS + Private_Hugetlb at each node timestamp; checkpoint mappings excluded',
        'sampling_note': 'Shorter spikes can fall between samples; this is not an exact kernel high-water mark'}


def summarize_hardware(phase, records_by_rank):
    expected = max((event.get('recovery_repeat', 0) for row in records_by_rank.values()
                    for event in row['records'] if event.get('save_hw')), default=0)
    if not expected:
        return None
    if expected < 2:
        raise RuntimeError('Need a warmup recovery cycle and at least one measured cycle')
    policy_path = phase / 'analysis-policy.json'
    selected = int(json.loads(policy_path.read_text())['hw_cycles_to_use']) if policy_path.exists() else expected
    if not 2 <= selected <= expected:
        raise RuntimeError('Selected HW cycles must be between 2 and the completed trial count')
    cycles = {}
    starts = {}
    for rank, row in records_by_rank.items():
        events = [r for r in row['records'] if r['event'] == 'hw_cycle']
        if len(events) != expected or {r['recovery_run'] for r in events} != set(range(1, expected + 1)):
            raise RuntimeError(f'Rank {rank}: incomplete inprocess HW cycles')
        starts.setdefault(row['node'], []).extend(r['start'] for r in events if r['recovery_run'] <= selected)
        for event in events:
            cycles.setdefault(event['recovery_run'], []).append((row['node'], event))
    import statistics
    duration, cpu = [], []
    for cycle in range(2, selected + 1):
        duration.append(max(r['duration'] for _, r in cycles[cycle]))
        cpu.append(sum(r.get('rs_cpu_s', 0) + r.get('xor_cpu_s', 0) for _, r in cycles[cycle]))
    measured = [event for cycle in range(2, selected + 1) for _, event in cycles[cycle]]
    encoding_cpu = None
    if any('rs_cpu_s' in event for event in measured):
        encoding_cpu = {}
        for role in ('rs', 'xor'):
            used = sum(event.get(role + '_cpu_s', 0) for event in measured)
            wall = sum(event.get(role + '_dispatch_wall_s', 0) for event in measured)
            encoding_cpu[role + '_average_cores_per_active_pool'] = used / wall if wall else None
            encoding_cpu[role + '_pool_utilization_pct'] = 100 * used / (16 * wall) if wall else None
    node_peaks = {}
    for node, times in starts.items():
        path = phase / node / 'resources.jsonl'
        if not path.exists():
            continue
        samples = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        end = max(r['start'] + r['duration'] for rows in cycles.values() for n, r in rows
                  if n == node and r['recovery_run'] <= selected)
        samples = [r for r in samples if r['complete'] and min(times) <= r['time']
                   and r['time'] + r['sample_duration_s'] <= end]
        if not samples or any(r['shared_hugetlb_unsupported'] for r in samples):
            raise RuntimeError(f'{node}: no valid HW memory samples')
        node_peaks[node] = max(r['resident_bytes'] for r in samples)
    return {'completed_cycles': selected, 'actual_completed_cycles': expected, 'excluded_warmup_cycle': 1,
            'measured_cycles': list(range(2, selected + 1)),
            'recovery_to_train_end_s_mean': statistics.mean(duration),
            'cluster_cpu_core_seconds_mean': statistics.mean(cpu) if any(
                'rs_cpu_s' in event for rows in cycles.values() for _, event in rows) else None,
            'encoding_cpu': encoding_cpu,
            'node_peak_bytes': node_peaks, 'worst_node_peak_bytes': max(node_peaks.values(), default=0),
            'method': 'same-process single-node state loss; recovery call through next train_step return, including optimizer'}
