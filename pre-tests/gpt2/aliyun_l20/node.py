"""One host's controlled torchrun process, with live logs and scoped cancellation."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import threading
import time

from benchmark_config import (MODELS, SCHEMES, Case, CHECKPOINT_ROOT, LOG_ROOT,
                              add_training_arguments, cpu_bindings, model_config,
                              training_command, validate_vocabulary)
from resources import MemorySampler
from runtime_platform import log_root, checkpoint_root, configure_aws

ROOT = Path(__file__).resolve().parents[3]


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--model', choices=MODELS, default='10b')
    parser.add_argument('--scheme', choices=(*SCHEMES, 'baseline'), default='concord')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--variant', choices=['baseline', 'sync', 'async'], required=True)
    parser.add_argument('--node-rank', type=int, required=True)
    parser.add_argument('--master', required=True)
    parser.add_argument('--master-port', type=int, default=16800)
    parser.add_argument('--gpus', type=int, default=8)
    parser.add_argument('--train-iters', type=int, default=42)
    add_training_arguments(parser)
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id) or not 0 <= args.node_rank < 4:
        parser.error('Invalid run identifier or node rank')
    if args.train_iters < 4 or args.gpus not in [1, 2, 4, 8]:
        parser.error('Need at least four iterations and 1, 2, 4 or 8 GPUs per host')
    if args.repeat < 1 or ((args.variant == 'baseline') != (args.scheme == 'baseline')):
        parser.error('Invalid repeat or baseline scheme/variant pairing')
    if args.profile_process_cpu and not args.cpu_bind:
        parser.error('--profile-process-cpu requires --cpu-bind for disjoint CPU normalization')
    if args.isolated_recovery_cpu and (not args.save_hw or not args.profile_process_cpu or args.variant != 'sync'):
        parser.error('--isolated-recovery-cpu requires synchronous --save-hw --profile-process-cpu')
    if not math.isfinite(args.memory_sample_interval) or args.memory_sample_interval < .05:
        parser.error('Memory sample interval must be at least 0.05 seconds')
    try:
        model = model_config(args, args.model)
    except ValueError as error:
        parser.error(str(error))
    case = Case(args.model, args.repeat, args.scheme, args.variant)
    directory = ROOT / log_root(args.platform) / args.run_id / case.relative_path / f'node-{args.node_rank}'
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(checkpoint_root(args.platform)) / args.run_id / case.relative_path
    if checkpoint.exists():
        raise RuntimeError(f'Refusing to reuse checkpoint directory {checkpoint}')
    state = {'status': 'starting', **case.record(), 'model_configuration': model, 'node_rank': args.node_rank,
             'checkpoint': str(checkpoint), 'pid': os.getpid(), 'write_iteration': args.train_iters - 1}
    status_file = directory / 'status.json'
    atomic_json(status_file, state)
    env = os.environ.copy()
    env.update({'PYTHONPATH': str(ROOT) + ':' + env.get('PYTHONPATH', ''),
                'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                'CUDA_VISIBLE_DEVICES': ','.join(map(str, range(args.gpus))),
                'CUDA_DEVICE_MAX_CONNECTIONS': '1', 'CKPT_RDMA_BACKEND': 'verbs',
                'GEMINI_BENCH_METRICS': str(directory / 'metrics'),
                'EC_BENCH_METRICS': str(directory / 'metrics'), 'EC_BENCH_SCHEME': args.scheme,
                'EC_BENCH_CPU_PROFILE': '1' if args.profile_resources and args.scheme in ('basic_ec', 'eccheck', 'concord') else '0',
                'EC_BENCH_MEMORY_PROFILE': '1' if args.profile_resources else '0',
                'EC_BENCH_PROCESS_CPU_PROFILE': '1' if args.profile_process_cpu else '0',
                'EC_BENCH_ISOLATED_RECOVERY_CPU': '1' if args.isolated_recovery_cpu else '0',
                'EC_BENCH_CPUS_PER_RANK': str(args.cpus_per_rank),
                'EC_BENCH_SAVE_HW': '1' if args.save_hw else '0',
                'EC_BENCH_SAVE_ASYNC_PARITY': '1' if args.save_async_parity else '0',
                'EC_BENCH_HW_REPEAT': str(args.recovery_repeat),
                'MEGATRON_HUGEPAGE_LOG': '1',
                'NCCL_SOCKET_IFNAME': 'eth0', 'GLOO_SOCKET_IFNAME': 'eth0',
                'NCCL_IB_DISABLE': '0', 'NCCL_IB_HCA': 'erdma_0,erdma_1',
                # Retain the Simple protocol workaround validated on the
                # previous cluster with the same eRDMA/NCCL software stack.
                'NCCL_PROTO': 'Simple', 'NCCL_IB_GID_INDEX': '1',
                'NCCL_NET_GDR_LEVEL': '0', 'NCCL_DEBUG': 'WARN',
                'GEMINI_REPLICAS_INTERFACE': 'eth0',
                'GEMINI_REPLICAS_BASE_PORT': str(args.master_port + 1000),
                'GEMINI_REPLICAS_RECOVERY_BASE_PORT': str(args.master_port + 4000),
                'GEMINI_SAVE_PREFER_TORCH_PINNED': '1', 'GEMINI_PIPELINE_SEGMENTS': '4'})
    if args.isolated_recovery_cpu:
        env['CKPT_RECOVERY_PREFER_HUGEPAGES'] = '1'
    for prefix in ('BASIC_EC', 'ECCHECK', 'CONCORD'):
        env[prefix + '_INTERFACE'] = 'eth0'
        env[prefix + '_BASE_PORT'] = str(args.master_port + 1000)
    env.update({'ECCHECK_USE_ASIO': 'false', 'ECCHECK_DATA_BUFFERS_COUNT': '12',
                'CONCORD_RANKS_PER_NODE': str(args.gpus),
                'CONCORD_LAYER_EXCHANGE_SEG': '12', 'CONCORD_LAYER_EXCHANGE_CHUNK_MB': '32',
                'CONCORD_LAYER_FRONTIER_ORDER': 'chunk_layer_sid', 'CONCORD_LAYER_ENCODE_BATCH': '24',
                'CONCORD_SEND_LANES_PER_PEER': '12', 'CONCORD_RECV_LANES_PER_PEER': '12',
                'CONCORD_RDMA_LANES_PER_PEER': '24', 'CONCORD_ALLOW_UNSAFE_LANE_SHARING': '1'})
    for gpu in range(args.gpus):
        nic = 'eth0' if gpu < (4 if args.gpus == 8 else max(1, args.gpus // 2)) else 'eth1'
        for prefix in ('GEMINI_REPLICAS', 'BASIC_EC', 'ECCHECK', 'CONCORD'):
            env[f'{prefix}_LOCAL_RANK_NIC_{gpu}'] = nic
    if args.platform == 'aws-p4d':
        env = configure_aws(env, args.master)
    if args.cpu_bind:
        topology = subprocess.check_output(['lscpu', '--parse=CPU,CORE,SOCKET,NODE'], text=True)
        env['EC_BENCH_CPU_BINDINGS'] = json.dumps(cpu_bindings(
            topology, os.sched_getaffinity(0), args.gpus, args.cpus_per_rank))
    # GPT2BPETokenizer uses the vocabulary file, rather than --vocab-size, as its
    # source of truth. Check both so a command cannot silently use another size.
    validate_vocabulary(ROOT / 'pre-tests/gpt2/data/gpt2-vocab.json', args.vocab_size)
    command = training_command(args, ROOT, checkpoint, sys.executable)
    atomic_json(directory / 'command.json', {'argv': command, 'environment': {
        key: value for key, value in env.items() if key.startswith(
            ('GEMINI_', 'NCCL_', 'CKPT_', 'FI_', 'EC_BENCH_', 'BASIC_EC_', 'ECCHECK_', 'CONCORD_', 'MEGATRON_HUGEPAGE_'))}})
    child = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    sampler = MemorySampler(directory, checkpoint, args.gpus, args.memory_sample_interval) if args.profile_resources else None
    if sampler:
        sampler.start()
    def mirror_log():
        with (directory / 'train.log').open('w') as output:
            for line in child.stdout:
                output.write(line)
                output.flush()
                print(line, end='', flush=True)
    reader = threading.Thread(target=mirror_log)
    reader.start()
    state.update(status='running', child_pid=child.pid)
    atomic_json(status_file, state)

    def stop(_signum=None, _frame=None):
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)

    for sig in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(sig, stop)
    try:
        while child.poll() is None:
            if (directory / 'STOP').exists():
                stop()
                try:
                    child.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
            time.sleep(0.5)
        result = child.wait()
        reader.join()
        if sampler:
            state['memory_sampler'] = sampler.stop()
            if state['memory_sampler']['error']:
                raise RuntimeError(state['memory_sampler']['error'])
        state.update(status='completed' if result == 0 else 'failed', exit_code=result)
        generations = sorted(p.name for p in checkpoint.glob('iter_*'))
        state['written_generations'] = generations
        if result == 0 and args.variant != 'baseline':
            expected = [f'iter_{args.train_iters - 1:07d}']
            if generations != expected:
                raise RuntimeError(f'Expected exactly one written generation: {generations} != {expected}')
            files = [p for p in checkpoint.rglob('*') if p.is_file()]
            state['checkpoint_file_count'] = len(files)
            state['checkpoint_bytes'] = sum(p.stat().st_size for p in files)
            if not args.keep_checkpoints:
                allowed = (Path(checkpoint_root(args.platform)) / args.run_id).resolve()
                resolved = checkpoint.resolve()
                if (allowed != Path(checkpoint_root(args.platform)) / args.run_id or checkpoint.is_symlink()
                        or resolved == allowed or not resolved.is_relative_to(allowed)):
                    raise RuntimeError(f'Unsafe benchmark checkpoint cleanup target: {resolved}')
                shutil.rmtree(checkpoint)
                state['checkpoint_removed_after_verification'] = not checkpoint.exists()
        atomic_json(status_file, state)
        return result
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        atomic_json(status_file, state)
        raise
    finally:
        stop()
        if child.poll() is None:
            try:
                child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        reader.join(timeout=5)
        if sampler:
            sampler.stop()


if __name__ == '__main__':
    sys.exit(main())
