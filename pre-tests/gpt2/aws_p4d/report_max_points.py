"""Independent maxima of same-rank-relative P2 and training completion points."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import statistics


def summarize_points(overlap, expected_samples=6, expected_steady=5):
    grouped = {}
    for row in overlap['per_rank']:
        if not row['previous_write_to_disk']:
            grouped.setdefault(row['iteration'], []).append(row)
    rows = []
    rank_set = None
    for iteration, group in sorted(grouped.items()):
        ranks = {r['rank'] for r in group}
        if len(ranks) != len(group) or (rank_set is not None and ranks != rank_set):
            raise ValueError('Missing or duplicate rank in completion window')
        rank_set = ranks
        parity = max(group, key=lambda r: r['parity_after_train_start_s'])
        train = max(group, key=lambda r: r['train_s'])
        p, t = parity['parity_after_train_start_s'], train['train_s']
        if not math.isfinite(p) or not math.isfinite(t) or t <= 0:
            raise ValueError('Invalid completion point')
        steady = {r['steady'] for r in group}
        if len(steady) != 1:
            raise ValueError('Inconsistent warmup/write classification')
        rows.append(dict(sample=len(rows)+1, train_iteration=iteration,
            previous_checkpoint=iteration-1, steady=steady.pop(), ranks=len(ranks),
            parity_complete_max_s=p, train_complete_max_s=t, ratio_of_maxima_pct=100*p/t,
            parity_max_rank=parity['rank'], train_max_rank=train['rank'],
            max_per_rank_ratio_pct=max(r['ratio_pct'] for r in group),
            max_tail_s=max(r['tail_after_train_s'] for r in group)))
    eligible = [r for r in rows if r['steady']]
    if len(rows) != expected_samples or len(eligible) != expected_steady:
        raise ValueError(f'Expected {expected_samples} windows/{expected_steady} steady; got {len(rows)}/{len(eligible)}')
    p = statistics.mean(r['parity_complete_max_s'] for r in eligible)
    t = statistics.mean(r['train_complete_max_s'] for r in eligible)
    return dict(definition='P=max_r(P2_complete_previous_r - train_start_r); T=max_r(train_end_r - train_start_r); ratio=100*P/T',
        clock='Each subtraction uses one rank CLOCK_MONOTONIC; each rank train start is zero.',
        samples=rows, mean=dict(samples=len(eligible), parity_complete_max_s=p,
            train_complete_max_s=t, ratio_of_mean_points_pct=100*p/t,
            mean_iteration_ratio_pct=statistics.mean(r['ratio_of_maxima_pct'] for r in eligible)))


def publish(directory):
    configuration = json.loads((directory/'configuration.json').read_text(encoding='utf-8'))
    if json.loads((directory/'status.json').read_text(encoding='utf-8'))['status'] != 'completed':
        raise ValueError('Run has not completed validation')
    overlap = json.loads((directory/'parity-overlap.json').read_text(encoding='utf-8'))['14b']
    result = summarize_points(overlap)
    if any(r['ranks'] != 32 for r in result['samples']):
        raise ValueError('Expected all 32 ranks')
    result['train_steps'] = configuration['arguments']['train_iters']
    result['write_iteration'] = result['train_steps'] - 1
    result['notes'] = ['Six overlap windows: checkpoint1/train2 through checkpoint6/train7.',
        'The first window is warmup; five remaining windows form the mean.',
        'Checkpoint7 writes only after train7 ends. Train8 follows that write and is excluded.',
        'The maxima may come from different ranks. Ratio of maxima is not maximum per-rank ratio.']
    (directory/'max-completion-points.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    output = io.StringIO()
    writer = csv.DictWriter(output,fieldnames=list(result['samples'][0]))
    writer.writeheader();writer.writerows(result['samples'])
    (directory/'max-completion-points.csv').write_text(output.getvalue(),encoding='utf-8')
    lines=['', '[Maximum completion point table](max-completion-points.json) | [CSV](max-completion-points.csv)', '',
        'Each rank starts at zero. Maxima are taken independently over all 32 ranks.', '',
        '| Sample | Train iter | P2 maximum s | Training maximum s | P/T | Used in mean |',
        '| ---: | ---: | ---: | ---: | ---: | --- |']
    for row in result['samples']:
        lines.append(f"| {row['sample']} | {row['train_iteration']} | {row['parity_complete_max_s']:.6f} | {row['train_complete_max_s']:.6f} | {row['ratio_of_maxima_pct']:.2f}% | {'yes' if row['steady'] else 'warmup'} |")
    mean = result['mean']
    lines.append(f"| Mean (5 steady) | | {mean['parity_complete_max_s']:.6f} | {mean['train_complete_max_s']:.6f} | {mean['ratio_of_mean_points_pct']:.2f}% | |")
    lines += ['', f"Arithmetic mean of individual iteration ratios: {mean['mean_iteration_ratio_pct']:.6f}%.",
        'Eight train steps retain six uncontaminated overlap windows plus the existing single-write cleanup.']
    index=directory/'INDEX.md'
    text=index.read_text(encoding='utf-8')
    if '[Maximum completion point table]' not in text:
        index.write_text(text+'\n'.join(lines)+'\n',encoding='utf-8')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    result=publish(parser.parse_args().directory)
    print(json.dumps(result,indent=2))
