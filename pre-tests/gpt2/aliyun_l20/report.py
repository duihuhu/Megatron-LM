"""Summarize steady-state host wall times; exclude the single write generation."""
import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resources import summarize_memory, summarize_hardware
from process_cpu import summarize_process_cpu, summarize_recovery_cpu
from parity_overlap import summarize_overlap


def summarize(directory, warmup, train_iters, global_batch, seq_length, world_size, *, save_stage_only=False):
    eligible = list(range(warmup + 1, train_iters - 1))
    if not eligible:
        raise ValueError('No measurement iterations after warmup and write exclusions')
    result = {'measured_iterations': eligible, 'excluded_write_iteration': train_iters - 1,
              'excluded_after_write_iteration': train_iters, 'variants': {},
              'timing': 'host perf_counter wall time; max across ranks per iteration, then mean',
              'cycle': 'time between adjacent train_step starts; includes foreground save and logging',
              'save_service': 'complete selected save function in its executing thread; excludes write iterations',
              'train_step': 'forward/backward/optimizer including the async optimizer gate wait'}
    if save_stage_only:
        result['scope'] = 'completed save stage only; process and HW completion are not implied'
    for variant in ('baseline', 'sync', 'async'):
        phase = directory / variant
        if not phase.is_dir():
            continue
        by_rank = {}
        rank_locations = {}
        for path in phase.glob('node-*/metrics/rank-*.jsonl'):
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            rank = records[0]['rank']
            if rank in by_rank:
                raise RuntimeError(f'Duplicate metrics for rank {rank}')
            if not save_stage_only and not any(record['event'] == 'completed' for record in records):
                # Concord's benchmark can intentionally os._exit(0), bypassing
                # entry.py's final event. The launcher still verifies torchrun's
                # exit code and checkpoint generation before publishing status.
                status_path = path.parents[1] / 'status.json'
                status = json.loads(status_path.read_text()) if status_path.exists() else {}
                if status.get('status') != 'completed' or status.get('exit_code') != 0:
                    raise RuntimeError(f'Rank {rank} did not complete')
            if save_stage_only and not any(
                    record['event'] == 'train_step' and record.get('iteration') == train_iters
                    for record in records):
                raise RuntimeError(f'Rank {rank} did not finish the save stage')
            by_rank[rank] = records
            rank_locations[rank] = {'rank': rank, 'node': path.parents[1].name, 'records': records}
        if set(by_rank) != set(range(world_size)):
            raise RuntimeError(f'{variant}: expected {world_size} ranks, got {sorted(by_rank)}')
        metrics = {name: {} for name in ['cycle_s', 'train_step_s', 'train_without_gate_s', 'gate_wait_s', 'save_service_s', 'save_frontend_s']}
        for rank, records in by_rank.items():
            indexed = {}
            for record in records:
                if 'iteration' in record:
                    key = record['event'], record['iteration']
                    if key in indexed:
                        # The framework can request a final save for the final
                        # iteration twice. Measurement iterations must be unique.
                        if record['iteration'] in eligible:
                            raise RuntimeError(f'Duplicate measured event: rank={rank}, key={key}')
                    indexed[key] = record
            writes = {r['iteration'] for r in records if r['event'] == 'save_service' and r['write_to_disk']}
            expected = set() if variant == 'baseline' else {train_iters - 1}
            if writes != expected:
                raise RuntimeError(f'{variant} rank {rank}: unexpected write iterations {writes}')
            for iteration in eligible:
                step = indexed['train_step', iteration]
                start = indexed['step_start', iteration]['start']
                following = indexed['step_start', iteration + 1]['start']
                values = {'cycle_s': following - start, 'train_step_s': step['duration'],
                          'train_without_gate_s': step['duration'] - step['optimizer_gate_wait'],
                          'gate_wait_s': step['optimizer_gate_wait']}
                if variant != 'baseline':
                    save = indexed['save_service', iteration]
                    if save['write_to_disk']:
                        raise RuntimeError('Disk write leaked into measurement window')
                    values.update(save_service_s=save['duration'],
                                  save_frontend_s=indexed['save_frontend', iteration]['duration'])
                for name, value in values.items():
                    metrics[name].setdefault(iteration, []).append(value)
        summary = {}
        for name, iterations in metrics.items():
            samples = [max(iterations[iteration]) for iteration in eligible] if iterations else []
            summary[name] = {'mean': statistics.mean(samples), 'median': statistics.median(samples),
                             'min': min(samples), 'max': max(samples)} if samples else None
        summary['samples_per_second'] = global_batch / summary['cycle_s']['mean']
        summary['tokens_per_second'] = summary['samples_per_second'] * seq_length
        summary['ranks'] = world_size
        if any(r.get('save_async_parity', False) for records in by_rank.values()
               for r in records if r['event'] == 'configuration'):
            summary['parity_overlap'] = summarize_overlap(by_rank, warmup, train_iters)
            summary['save_service_scope'] = 'foreground save only; background P2 excluded; see parity_overlap'
            result['save_service'] = 'foreground save; separate background P2 completion timestamps in parity_overlap'
        cpu_required = any(r.get('cpu_profile', False) for records in by_rank.values() for r in records
                           if r['event'] == 'configuration')
        cpu_by_iteration = {}
        for rank, records in by_rank.items():
            events = {r['iteration']: r for r in records if r['event'] == 'encode_cpu'}
            if cpu_required and not set(eligible).issubset(events):
                raise RuntimeError(f'{variant} rank {rank}: missing measured encoding CPU counters')
            for iteration in eligible:
                if iteration in events:
                    record = events[iteration]
                    if record['write_to_disk']:
                        raise RuntimeError('Write iteration leaked into encoding CPU measurement')
                    cpu_by_iteration.setdefault(iteration, []).append((rank_locations[rank]['node'], record))
        cpu_summary = None
        if cpu_by_iteration:
            costs, worst_nodes = [], []
            for iteration in eligible:
                node_costs = {}
                for node, record in cpu_by_iteration[iteration]:
                    node_costs[node] = node_costs.get(node, 0) + record['rs_cpu_s'] + record['xor_cpu_s']
                costs.append(sum(node_costs.values()))
                worst_nodes.append(max(node_costs.values()))
            cpu_summary = {'cluster_core_seconds_per_save_mean': statistics.mean(costs),
                           'worst_node_core_seconds_per_save_mean': statistics.mean(worst_nodes)}
            for role in ('rs', 'xor'):
                cpu = sum(record[role + '_cpu_s'] for rows in cpu_by_iteration.values() for _, record in rows)
                wall = sum(record[role + '_dispatch_wall_s'] for rows in cpu_by_iteration.values() for _, record in rows)
                cpu_summary[role + '_average_cores_per_active_pool'] = cpu / wall if wall else None
                cpu_summary[role + '_pool_utilization_pct'] = 100 * cpu / (16 * wall) if wall else None
        summary['encoding_cpu'] = cpu_summary
        summary['process_cpu'] = summarize_process_cpu(phase, rank_locations, eligible, variant)
        memory_required = any(r.get('memory_profile', False) for records in by_rank.values() for r in records
                              if r['event'] == 'configuration')
        summary['host_memory'] = summarize_memory(phase, rank_locations)
        summary['hardware_recovery'] = None if save_stage_only else summarize_hardware(phase, rank_locations)
        summary['recovery_process_cpu'] = None if save_stage_only else summarize_recovery_cpu(phase, rank_locations)
        if memory_required and not summary['host_memory']['nodes']:
            raise RuntimeError('Missing memory samples for a resource-profiled run')
        result['variants'][variant] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--train-iters', type=int, default=42)
    parser.add_argument('--global-batch', type=int, default=32)
    parser.add_argument('--seq-length', type=int, default=1024)
    parser.add_argument('--world-size', type=int, default=32)
    args = parser.parse_args()
    result = summarize(args.directory, args.warmup, args.train_iters,
                       args.global_batch, args.seq_length, args.world_size)
    output = args.directory / 'summary.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
