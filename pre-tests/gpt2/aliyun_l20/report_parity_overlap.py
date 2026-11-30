"""Publish same-rank native P2 / next-training timelines from a completed run."""
import argparse
import csv
import datetime
import io
import json
from pathlib import Path


def publish(directory):
    configuration = json.loads((directory / 'configuration.json').read_text(encoding='utf-8'))
    args = configuration['arguments']
    aws = args.get('platform') == 'aws-p4d'
    host = 'Four AWS p4d hosts, 32 A100 GPUs' if aws else 'Four Hangzhou B hosts, 32 L20 GPUs'
    memory = 'ordinary pinned checkpoint buffers; EFA/libfabric' if aws else '384 GiB of 2 MiB hugepages per node'
    iters, warmup = args['train_iters'], args['warmup']
    steady = list(range(warmup + 2, iters))
    lines = ['# Concord saving: previous P2 versus next training iteration', '',
             host + '; independent `--concord-async-parity`, '
             'foreground encoding, no whole-checkpoint `--async-save`.', '',
             f"{args['precision'].upper()}, sequence length {args['seq_length']}, vocabulary {args['vocab_size']}, "
             f"MBS {args['micro_batch']}, GBS {args['global_batch']}, TP8/PP4/DP1; "
             f"{args['cpus_per_rank'] * args['gpus']} logical CPUs per node; {memory}.", '',
             f'Each case trains {iters} iterations and writes files only at checkpoint {iters - 1}. '
             f'Steady overlap samples are training iterations {steady}. '
             f'Training iteration {iters} follows the file-writing save and is excluded.', '',
             'Every subtraction uses one rank\'s CLOCK_MONOTONIC timestamps. Completion is the maximum '
             'native send/receive completion time for that P2 generation, rather than Python wake-up time. '
             'Ratios are signed and unclipped. Negative means P2 completed before training started; '
             '>100% means P2 extended past that rank\'s training end. Host train_step includes '
             'forward, backward, optimizer and host overhead, and excludes checkpoint calls.', '',
             'The table selects the rank with the largest P2 completion minus training start in each '
             'iteration. Its training duration and ratio come from that same rank. '
             'Host wall-clock labels below are approximate conversions using a same-rank clock anchor, '
             'for navigation only; arithmetic uses monotonic time.', '',
             '| Model | Train iter | Previous save | Rank | Train s | P2 done minus train start s | Ratio | Tail after train s | Steady |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    all_rows = []
    summaries = {}
    for case in configuration['plan']['cases']:
        phase = directory / case['relative_path']
        data = json.loads((phase / 'summary.json').read_text(encoding='utf-8'))
        overlap = data['variants'][case['variant']]['parity_overlap']
        summaries[case['model']] = overlap
        anchors = {}
        for path in phase.glob('node-*/metrics/rank-*.jsonl'):
            records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
            anchors[records[0]['rank']] = records[0]
        for row in overlap['per_rank']:
            anchor = anchors[row['rank']]
            offset = anchor['wall_time_ns'] / 1e9 - anchor['time']
            fields = dict(model=case['model'], **row)
            for name in ('train_start', 'train_end', 'parity_start', 'parity_complete'):
                stamp = offset + row[name + '_s']
                fields[name + '_beijing_approx'] = datetime.datetime.fromtimestamp(
                    stamp, datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='milliseconds')
            all_rows.append(fields)
        for sample in overlap['per_iteration']:
            lines.append(f"| {case['model']} | {sample['iteration']} | {sample['iteration'] - 1} | "
                         f"{sample['critical_rank']} | {sample['critical_rank_train_s']:.6f} | "
                         f"{sample['parity_remaining_max_s']:.6f} | {sample['critical_rank_ratio_pct']:.2f}% | "
                         f"{sample['tail_max_s']:.6f} | {'yes' if sample['steady'] else 'no'} |")
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(all_rows[0]))
    writer.writeheader()
    writer.writerows(all_rows)
    (directory / 'parity-overlap.csv').write_text(output.getvalue(), encoding='utf-8')
    (directory / 'parity-overlap.json').write_text(json.dumps(summaries, indent=2) + '\n', encoding='utf-8')
    lines += ['', '[All per-rank timestamps and ratios](parity-overlap.csv) · '
              '[Raw computed summaries](parity-overlap.json) · [Live-log index](INDEX.md)', '',
              'The `sync` directory denotes the foreground checkpoint entry point. '
              'These cases explicitly enable background P2; the foreground save_service time is not '
              'the end-to-end P2 service time. Hardware, transport and software versions must also '
              'be matched when comparing these timings with historical logs.']
    (directory / 'PARITY_OVERLAP.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    index = directory / 'INDEX.md'
    text = index.read_text(encoding='utf-8')
    link = '[Native P2 overlap timelines and ratios](PARITY_OVERLAP.md)'
    if link not in text:
        index.write_text(text + '\n' + link + '\n', encoding='utf-8')
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    results = publish(parser.parse_args().directory)
    for model, result in results.items():
        print(model, json.dumps({key: value for key, value in result.items() if key.startswith('steady_')}))
