"""Local, atomically updated navigation and result index for save/HW runs."""
import csv
import datetime
import io
import json
from pathlib import Path
import re


def atomic(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def write_index(directory, plan, status, publish_root=False):
    save_hw = any('--save-hw' in argv for case in plan['cases'] for argv in case.get('nodes', []))
    rows = []
    for case in plan['cases']:
        label = case['relative_path']
        state = status['phases'].get(label, {}).get('status', 'pending')
        phase = directory / label
        log = phase / 'node-0-ssh.log'
        progress = 0
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size - 256000))
                tail = stream.read().decode('utf-8', errors='replace')
            values = re.findall(r'FT in-process recovery benchmark: run=(\d+)/(\d+)', tail)
            if values:
                progress = int(values[-1][0])
        row = {key: case[key] for key in ('model', 'scheme', 'repeat', 'variant')}
        row.update(status=state, stage='hw' if progress else 'save', hw_runs_started=progress,
                   path=label, log=f'{label}/node-0-ssh.log', summary=f'{label}/summary.json')
        summary_path = phase / 'summary.json'
        if summary_path.exists():
            result = json.loads(summary_path.read_text())['variants'][case['variant']]
            row.update(save_cycle_s=result['cycle_s']['mean'])
            if result['save_service_s']:
                row['save_service_s'] = result['save_service_s']['mean']
            if result.get('encoding_cpu'):
                row['save_rs_util_pct'] = result['encoding_cpu']['rs_pool_utilization_pct']
                row['save_xor_util_pct'] = result['encoding_cpu']['xor_pool_utilization_pct']
            if result.get('process_cpu'):
                for name in ('train', 'checkpoint', 'cycle'):
                    value = result['process_cpu']['phases'].get(name)
                    if value:
                        row[name + '_process_cpu_pct'] = value['cluster_utilization_pct']
                        if name == 'checkpoint':
                            row['checkpoint_cluster_cpu_core_s'] = value['cluster_cpu_core_s_mean']
            if result.get('recovery_process_cpu'):
                value = result['recovery_process_cpu']
                row['recovery_cluster_cpu_core_s'] = value['cluster_cpu_core_s_mean']
                row['recovery_cpu_wall_s'] = value['cluster_wall_s_mean']
            if result['host_memory']['worst_node_peak_before_write_bytes'] is not None:
                row['save_peak_gib'] = result['host_memory']['worst_node_peak_before_write_bytes'] / 2**30
            hw = result.get('hardware_recovery')
            if hw:
                row.update(hw_cycle_s=hw['recovery_to_train_end_s_mean'], hw_peak_gib=hw['worst_node_peak_bytes'] / 2**30,
                           hw_runs_completed=hw['completed_cycles'], hw_cpu_core_s=hw['cluster_cpu_core_seconds_mean'])
                if hw.get('encoding_cpu'):
                    row['hw_rs_util_pct'] = hw['encoding_cpu']['rs_pool_utilization_pct']
                    row['hw_xor_util_pct'] = hw['encoding_cpu']['xor_pool_utilization_pct']
        rows.append(row)
    stamp = datetime.datetime.now().astimezone().isoformat()
    atomic(directory / 'index.json', json.dumps({'updated_at': stamp, 'status': status['status'],
           'mode': 'same-process save -> node-0 HW inprocess state-loss simulation' if save_hw else 'save only', 'cases': rows}, indent=2)+'\n')
    fields = ['model', 'scheme', 'repeat', 'variant', 'status', 'stage', 'hw_runs_started',
              'save_cycle_s', 'save_service_s', 'save_peak_gib', 'hw_cycle_s', 'hw_peak_gib',
              'hw_cpu_core_s', 'hw_runs_completed', 'path', 'log', 'summary']
    fields += ['save_rs_util_pct', 'save_xor_util_pct', 'hw_rs_util_pct', 'hw_xor_util_pct']
    fields += ['train_process_cpu_pct', 'checkpoint_process_cpu_pct', 'cycle_process_cpu_pct']
    fields += ['checkpoint_cluster_cpu_core_s', 'recovery_cluster_cpu_core_s', 'recovery_cpu_wall_s']
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic(directory / 'index.csv', output.getvalue())
    aws = plan.get('cluster', {}).get('platform') == 'aws-p4d'
    hardware = 'AWS p4d / A100' if aws else 'Aliyun L20'
    model = next(iter(plan.get('model_configurations', {}).values()), {})
    description = (f"Sequence {model.get('seq_length', 1024)} · vocabulary {model.get('vocab_size', 50257)} · "
                   f"micro-batch {model.get('micro_batch', 4)} · global batch {model.get('global_batch', 32)} · "
                   f"{model.get('precision', 'bf16')} · TP{model.get('tensor_parallel', 8)} / "
                   f"PP{model.get('pipeline_parallel', 4)} / DP{model.get('data_parallel', 1)} · "
                   f"{model.get('world_size', 32)} GPUs ({hardware}).")
    text = [f'# {hardware} EC save / HW experiment index', '', f'Updated: {stamp}', '',
            description,
            ('Each case writes once, then simulates node-0 state loss and repeats in-process recovery.'
             if save_hw else 'Save-only cases; checkpoint files are written once per case.'),
            'HW results exclude the first recovery cycle. Memory peaks are sampled, with checkpoint mappings excluded.', '',
            '| Model | Scheme | Status | Stage / HW started | Save cycle s | HW cycle s | Save / HW peak GiB | RS CPU save / HW % | Files |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in rows:
        number = lambda key: f'{row[key]:.3f}' if row.get(key) is not None else '—'
        text.append(f"| {row['model']} | {row['scheme']} | {row['status']} | {row['stage']} / {row['hw_runs_started']} | "
                    f"{number('save_cycle_s')} | {number('hw_cycle_s')} | {number('save_peak_gib')} / {number('hw_peak_gib')} | "
                    f"{number('save_rs_util_pct')} / {number('hw_rs_util_pct')} | "
                    f"[live log]({row['log']}) · [summary]({row['summary']}) |")
    cpu_rows = [row for row in rows if 'cycle_process_cpu_pct' in row]
    if cpu_rows:
        text += ['', '## Whole-process CPU utilization', '',
                 'All training-rank threads, normalized to assigned logical CPUs and full phase duration. '
                 'These percentages include idle time and differ from active coding-pool utilization.', '',
                 '| Model | Scheme / variant | Train % | Checkpoint % | Cycle % | Raw phase CPU times |',
                 '| --- | --- | ---: | ---: | ---: | --- |']
        for row in cpu_rows:
            cpu_number = lambda key: f'{row[key]:.2f}' if row.get(key) is not None else '—'
            text.append(f"| {row['model']} | {row['scheme']} / {row['variant']} | "
                        f"{cpu_number('train_process_cpu_pct')} | {cpu_number('checkpoint_process_cpu_pct')} | "
                        f"{cpu_number('cycle_process_cpu_pct')} | [CSV]({row['path']}/process-cpu.csv) |")
    atomic(directory / 'INDEX.md', '\n'.join(text)+'\n')
    if publish_root:
        entries = sorted(p for p in directory.parent.iterdir() if p.is_dir() and (p / 'INDEX.md').exists())
        lines = [f'# {hardware} EC experiment index', '', f'Current run: [{directory.name}]({directory.name}/INDEX.md)', '',
                 f'Updated: {stamp}', '', '| Run | Status | Index |', '| --- | --- | --- |']
        if (directory.parent / 'RESULTS.md').exists():
            lines[2:2] = ['[Combined results and allocation policies](RESULTS.md)', '']
        for entry in entries:
            state_path = entry / 'status.json'
            value = json.loads(state_path.read_text()).get('status', 'unknown') if state_path.exists() else 'unknown'
            lines.append(f'| {entry.name} | {value} | [results and live logs]({entry.name}/INDEX.md) |')
        atomic(directory.parent / 'EXPERIMENT_INDEX.md', '\n'.join(lines)+'\n')
