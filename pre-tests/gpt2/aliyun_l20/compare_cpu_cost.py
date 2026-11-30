"""Prepare/run the 20B replication vs Concord CPU-cost and CPU-budget comparison."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import re

import cluster
from run_index import atomic

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def experiment_args(args, budget):
    return cluster.make_parser().parse_args([
        'run', '--config', str(args.config), '--run-id', f'{args.run_id}-cpu{budget}',
        '--models', '20b', '--schemes', 'gemini', 'concord', '--variants', 'sync',
        '--repeats', '1', '--train-iters', '5', '--warmup', '1', '--gpus', '8',
        '--save-hw', '--recovery-repeat', '5', '--isolated-recovery-cpu',
        '--profile-process-cpu', '--cpu-bind', '--cpus-per-rank', str(budget // 8),
        '--master-port', str(args.master_port), '--timeout', str(args.timeout)])


def write_comparison(directory, args):
    rows = []
    for budget in args.budgets:
        for scheme in ('gemini', 'concord'):
            subrun = f'{args.run_id}-cpu{budget}'
            path = ROOT / 'logs/aliyun-l20' / subrun / f'20b/repeat-01/{scheme}/sync/summary.json'
            row = {'logical_cpus_per_node': budget, 'scheme': scheme, 'status': 'pending',
                   'summary': f'../{subrun}/20b/repeat-01/{scheme}/sync/summary.json'}
            state_path = ROOT / 'logs/aliyun-l20' / subrun / 'status.json'
            if state_path.exists():
                state = json.loads(state_path.read_text(encoding='utf-8'))
                row['status'] = state.get('phases', {}).get(f'20b/repeat-01/{scheme}/sync', {}).get('status', 'pending')
            if path.exists():
                data = json.loads(path.read_text(encoding='utf-8'))['variants']['sync']
                saved = (data.get('process_cpu') or {}).get('phases', {}).get('checkpoint')
                restored = data.get('recovery_process_cpu')
                if not saved or not restored:
                    raise RuntimeError(f'Missing complete checkpoint/recovery CPU measurements: {path}')
                for stage, values in [('checkpoint', saved), ('recovery', restored)]:
                    row[stage + '_cluster_cpu_core_s'] = values['cluster_cpu_core_s_mean']
                    row[stage + '_wall_s'] = values['cluster_wall_s_mean']
                    row[stage + '_utilization_pct'] = values['cluster_utilization_pct']
                row.update(status='completed', train_s=data['train_step_s']['mean'],
                           cycle_s=data['cycle_s']['mean'])
            rows.append(row)
    by_key = {(row['logical_cpus_per_node'], row['scheme']): row for row in rows}
    def ratio(a, b):
        return a / b if a is not None and b else None
    for row in rows:
        if row['status'] != 'completed':
            continue
        replication = by_key[row['logical_cpus_per_node'], 'gemini']
        reference = by_key.get((128, row['scheme']), {})
        for stage in ('checkpoint', 'recovery'):
            row[stage + '_cpu_vs_replication'] = ratio(
                row[stage + '_cluster_cpu_core_s'], replication.get(stage + '_cluster_cpu_core_s'))
            row[stage + '_wall_vs_128cpu'] = ratio(row[stage + '_wall_s'], reference.get(stage + '_wall_s'))
        row['cycle_wall_vs_128cpu'] = ratio(row['cycle_s'], reference.get('cycle_s'))
    result = {'run_id': args.run_id,
              'scope': '20B; four nodes; complete synchronous checkpoint and isolated full HW1 recovery. '
                       'CPU time is all rank threads summed across four nodes, not CPU allocation times wall time. '
                       'Save cycles 2-3 exclude writing; recovery cycles 2-5 exclude initial setup. '
                       'Recovery does not overlap training; prior overlapped latency results remain separate.',
              'budgets': args.budgets, 'rows': rows}
    atomic(directory / 'comparison.json', json.dumps(result, indent=2) + '\n')
    fields = ['logical_cpus_per_node', 'scheme', 'status', 'checkpoint_cluster_cpu_core_s',
              'recovery_cluster_cpu_core_s', 'checkpoint_wall_s', 'recovery_wall_s',
              'checkpoint_utilization_pct', 'recovery_utilization_pct', 'train_s', 'cycle_s',
              'checkpoint_cpu_vs_replication', 'recovery_cpu_vs_replication',
              'checkpoint_wall_vs_128cpu', 'recovery_wall_vs_128cpu', 'cycle_wall_vs_128cpu', 'summary']
    with (directory / 'comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# 20B CPU cost: Gemini2 vs Concord', '', result['scope'], '',
             'CPU budgets are logical CPUs **per node**; CPU seconds are summed across **all four nodes**.', '',
             '| CPU/node | Scheme | Status | Checkpoint CPU·s | Recovery CPU·s | Checkpoint s | Recovery s | Train+checkpoint s | Details |',
             '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for row in rows:
        number = lambda key: f'{row[key]:.3f}' if row.get(key) is not None else '—'
        lines.append(f"| {row['logical_cpus_per_node']} | {row['scheme']} | {row['status']} | "
                     f"{number('checkpoint_cluster_cpu_core_s')} | {number('recovery_cluster_cpu_core_s')} | "
                     f"{number('checkpoint_wall_s')} | {number('recovery_wall_s')} | {number('cycle_s')} | "
                     f"[summary]({row['summary']}) |")
    lines += ['', 'Whole-process utilization includes idle intervals inside each phase, normalized '
              'to the actual assigned logical-CPU budget:', '',
              '| CPU/node | Scheme | Checkpoint CPU % | Recovery CPU % |',
              '| ---: | --- | ---: | ---: |']
    for row in rows:
        number = lambda key: f'{row[key]:.2f}' if row.get(key) is not None else '—'
        lines.append(f"| {row['logical_cpus_per_node']} | {row['scheme']} | "
                     f"{number('checkpoint_utilization_pct')} | {number('recovery_utilization_pct')} |")
    lines += ['', 'Ratios against replication and the 128-CPU budget are in [CSV](comparison.csv) '
              'and [JSON](comparison.json). Missing rows are pending, not measurements.']
    atomic(directory / 'INDEX.md', '\n'.join(lines) + '\n')
    return result


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'prepare', 'run', 'report'], nargs='?', default='plan')
    parser.add_argument('--config', type=Path, default=HERE / 'cluster.json')
    parser.add_argument('--run-id', default='gemini-concord-20b-cpu-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--budgets', type=int, nargs='+', choices=[32, 64, 128], default=[128, 64])
    parser.add_argument('--master-port', type=int, default=19800)
    parser.add_argument('--timeout', type=int, default=1800)
    return parser


def main():
    args = make_parser().parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id) or len(set(args.budgets)) != len(args.budgets):
        raise ValueError('Invalid run ID or duplicate CPU budgets')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if len(config['nodes']) != 4 or [node['rank'] for node in config['nodes']] != list(range(4)):
        raise ValueError('Expected four ordered hosts')
    if config.get('available_gpus_per_node', config['gpus_per_node']) < 8:
        raise ValueError('CPU comparison requires eight GPUs per host')
    plans = [cluster.build_plan(config, experiment_args(args, budget)) for budget in args.budgets]
    directory = ROOT / 'logs/aliyun-l20' / args.run_id
    directory.mkdir(parents=True, exist_ok=True)
    atomic(directory / 'plan.json', json.dumps({'plans': plans}, indent=2) + '\n')
    cache = ROOT / config['local_cache']
    cache.mkdir(parents=True, exist_ok=True)
    if args.action == 'prepare':
        cluster.prepare(config, cache, ('gemini', 'concord'))
    elif args.action == 'run':
        try:
            for budget, plan in zip(args.budgets, plans):
                cluster.run(config, experiment_args(args, budget), cache, plan)
                write_comparison(directory, args)
        finally:
            write_comparison(directory, args)
    else:
        write_comparison(directory, args)
    print(f'CPU comparison {args.action}: {directory / "INDEX.md"}')


if __name__ == '__main__':
    main()
