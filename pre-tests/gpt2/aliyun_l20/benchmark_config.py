"""Shared, CPU-only configuration for the four-node Aliyun experiments."""
import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import PurePosixPath as Path

MODELS = {
    # Nominal names and dimensions follow para_a800/*B-4nodes/test_*.sh.
    '10b': {'layers': 40, 'hidden': 4800, 'heads': 40, 'tensor_parallel': 8},
    '14b': {'layers': 40, 'hidden': 5120, 'heads': 40, 'tensor_parallel': 8},
    '20b': {'layers': 64, 'hidden': 5120, 'heads': 40, 'tensor_parallel': 8},
    '335m': {'layers': 24, 'hidden': 1024, 'heads': 16, 'tensor_parallel': 1},
}
EC_SCHEMES = ('basic_ec', 'eccheck', 'concord')
SCHEMES = (*EC_SCHEMES, 'gemini')
LOG_ROOT = 'logs/aliyun-l20'
CHECKPOINT_ROOT = '/dev/shm/tfm-aliyun-l20'


def add_training_arguments(parser):
    parser.add_argument('--platform', choices=['aliyun-l20', 'aws-p4d'], default='aliyun-l20')
    for option in ('layers', 'hidden', 'heads', 'tensor-parallel'):
        parser.add_argument('--' + option, type=int, help='Override the model preset')
    parser.add_argument('--pipeline-parallel', type=int, default=4)
    parser.add_argument('--seq-length', type=int, default=1024)
    parser.add_argument('--vocab-size', type=int, default=50257)
    parser.add_argument('--micro-batch', type=int, default=4)
    parser.add_argument('--global-batch', type=int, default=32)
    parser.add_argument('--precision', choices=['bf16', 'fp16'], default='bf16')
    parser.add_argument('--channels', type=int, default=2, help='Gemini channels per peer')
    parser.add_argument('--cpu-bind', action=argparse.BooleanOptionalAction, default=True,
                        help='Use para_a800 CPU placement: 8 physical cores and their SMT siblings per GPU')
    parser.add_argument('--cpus-per-rank', type=int, choices=[4, 8, 12, 16], default=16,
                        help='Logical CPUs per rank; 8 ranks gives 32/64/96/128 logical CPUs per node')
    parser.add_argument('--profile-resources', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--profile-process-cpu', action='store_true',
                        help='Measure all-thread rank CPU time for train, checkpoint and cycle; requires CPU binding')
    parser.add_argument('--memory-sample-interval', type=float, default=.2)
    parser.add_argument('--keep-checkpoints', action='store_true',
                        help='Keep the single written generation after verification (default: remove this case only)')
    parser.add_argument('--save-hw', action='store_true', help='Follow saves with in-process HW cycles in the same job')
    parser.add_argument('--recovery-repeat', type=int, default=5)
    parser.add_argument('--isolated-recovery-cpu', action='store_true',
                        help='Finish full recovery and redundancy repair before training; requires save-HW and process CPU profiling')
    parser.add_argument('--communication-priority', action='store_true',
                        help='Opt in to whole-save PP send gating (Gemini/Concord async only)')
    parser.add_argument('--save-async-parity', action='store_true',
                        help='Concord saving: foreground encoding with background P2, plus overlap timestamps')


def model_config(args, model):
    config = dict(MODELS[model])
    for name in ('layers', 'hidden', 'heads', 'tensor_parallel'):
        value = getattr(args, name, None)
        if value is not None:
            config[name] = value
    for name in ('pipeline_parallel', 'seq_length', 'vocab_size', 'micro_batch', 'global_batch', 'precision'):
        config[name] = getattr(args, name)
    world = args.gpus * 4
    tp, pp = config['tensor_parallel'], config['pipeline_parallel']
    if any(config[n] <= 0 for n in ('layers', 'hidden', 'heads', 'tensor_parallel',
                                     'pipeline_parallel', 'seq_length', 'vocab_size',
                                     'micro_batch', 'global_batch')):
        raise ValueError('Model and batch dimensions must be positive')
    if world % (tp * pp) or config['layers'] % pp:
        raise ValueError(f'{model}: world size {world} must divide into TP={tp}, PP={pp}, and layers must divide by PP')
    if config['hidden'] % config['heads'] or config['hidden'] % tp or config['heads'] % tp:
        raise ValueError(f'{model}: hidden size and attention heads must be compatible with TP={tp}')
    dp = world // (tp * pp)
    if config['global_batch'] % (config['micro_batch'] * dp):
        raise ValueError('Global batch must be divisible by micro-batch times DP')
    config.update(world_size=world, data_parallel=dp,
                  padded_vocab_size=((config['vocab_size'] + 128 * tp - 1) // (128 * tp)) * (128 * tp))
    return config


def validate_vocabulary(path, size):
    # GPT2BPETokenizer reads the file; --vocab-size alone cannot change it.
    vocab = json.loads(path.read_text(encoding='utf-8'))
    if len(vocab) != size or set(vocab.values()) != set(range(size)):
        raise ValueError('GPT-2 vocabulary IDs do not match the requested vocabulary size')


@dataclass(frozen=True)
class Case:
    model: str
    repeat: int
    scheme: str
    variant: str

    @property
    def relative_path(self):
        return f'{self.model}/repeat-{self.repeat:02d}/{self.scheme}/{self.variant}'

    def record(self):
        return {**asdict(self), 'relative_path': self.relative_path}


def experiment_cases(args):
    """A training-only baseline is run once per model/repeat, not per scheme."""
    for model in args.models:
        for repeat in range(1, args.repeats + 1):
            if 'baseline' in args.variants:
                yield Case(model, repeat, 'baseline', 'baseline')
            for scheme in args.schemes:
                if f'{model}:{scheme}' in getattr(args, 'skip_combinations', []):
                    continue
                for variant in args.variants:
                    if variant != 'baseline':
                        yield Case(model, repeat, scheme, variant)


def node_arguments(args, case, node, master, port, repo):
    model = model_config(args, case.model)
    if getattr(args, 'save_async_parity', False) and (case.scheme != 'concord' or case.variant != 'sync' or args.save_hw):
        raise ValueError('--save-async-parity requires Concord, variant sync (foreground save), and no HW recovery')
    result = ['python3', repo + '/pre-tests/gpt2/aliyun_l20/node.py',
              '--run-id', args.run_id, '--model', case.model, '--repeat', str(case.repeat),
              '--scheme', case.scheme, '--variant', case.variant, '--node-rank', str(node['rank']),
              '--master', master, '--master-port', str(port), '--gpus', str(args.gpus),
              '--train-iters', str(args.train_iters), '--channels', str(args.channels),
              '--cpus-per-rank', str(args.cpus_per_rank), '--platform', args.platform]
    for name in ('layers', 'hidden', 'heads', 'tensor_parallel', 'pipeline_parallel',
                 'seq_length', 'vocab_size', 'micro_batch', 'global_batch', 'precision'):
        result += ['--' + name.replace('_', '-'), str(model[name])]
    if args.communication_priority and case.scheme in ('gemini', 'concord') and case.variant == 'async':
        result.append('--communication-priority')
    if not args.cpu_bind:
        result.append('--no-cpu-bind')
    if not args.profile_resources:
        result.append('--no-profile-resources')
    if args.profile_process_cpu:
        result.append('--profile-process-cpu')
    if getattr(args, 'save_async_parity', False):
        result.append('--save-async-parity')
    result += ['--memory-sample-interval', str(args.memory_sample_interval)]
    if args.keep_checkpoints:
        result.append('--keep-checkpoints')
    if args.save_hw and case.variant != 'baseline':
        result += ['--save-hw', '--recovery-repeat', str(args.recovery_repeat)]
        if args.isolated_recovery_cpu:
            result.append('--isolated-recovery-cpu')
    return result


def training_command(args, repo, checkpoint, python):
    model = model_config(args, args.model)
    command = [python, '-m', 'torch.distributed.run', '--nnodes', '4',
               '--nproc_per_node', str(args.gpus), '--node_rank', str(args.node_rank),
               '--master_addr', args.master, '--master_port', str(args.master_port),
               str(Path(repo) / 'pre-tests/gpt2/aliyun_l20/entry.py'),
               '--num-layers', str(model['layers']), '--hidden-size', str(model['hidden']),
               '--num-attention-heads', str(model['heads']), '--seq-length', str(model['seq_length']),
               '--max-position-embeddings', str(model['seq_length']),
               '--vocab-size', str(model['vocab_size']), '--make-vocab-size-divisible-by', '128',
               '--micro-batch-size', str(model['micro_batch']), '--global-batch-size', str(model['global_batch']),
               '--train-iters', str(args.train_iters), '--lr', '0.00005', '--min-lr', '1e-5',
               '--lr-decay-iters', '320000', '--lr-decay-style', 'cosine', '--lr-warmup-fraction', '.05',
               '--weight-decay', '.01', '--clip-grad', '1', '--optimizer', 'adam',
               '--' + model['precision'], '--seed', '1234',
               '--tensor-model-parallel-size', str(model['tensor_parallel']),
               '--pipeline-model-parallel-size', str(model['pipeline_parallel']),
               '--use-mcore-models', '--transformer-impl', 'transformer_engine',
               '--no-async-tensor-model-parallel-allreduce', '--no-scatter-gather-tensors-in-pipeline',
               '--tokenizer-type', 'GPT2BPETokenizer', '--mock-data',
               '--vocab-file', str(Path(repo) / 'pre-tests/gpt2/data/gpt2-vocab.json'),
               '--merge-file', str(Path(repo) / 'pre-tests/gpt2/data/gpt2-merges.txt'),
               '--num-workers', '2' if args.platform == 'aws-p4d' else '0',
               '--eval-iters', '0', '--log-interval', '1',
               '--distributed-backend', 'nccl', '--distributed-timeout-minutes', '5', '--logging-level', '20']
    if model['tensor_parallel'] > 1:
        command.append('--sequence-parallel')
    if model['precision'] == 'fp16':
        command += ['--loss-scale-window', '100', '--initial-loss-scale', '4096',
                    '--min-loss-scale', '1.0', '--hysteresis', '2']
    if args.variant == 'baseline':
        return command
    schemes = {
        'basic_ec': ['--use-basic-ec', '--basic-ec-rs-k', '2'],
        'eccheck': ['--use-eccheck', '--eccheck-rig-remap-offset', '2'],
        # P2 is part of each measured save; do not enable separate async parity.
        'concord': ['--use-concord', '--concord-n', '4', '--concord-table-dir',
                    str(Path(repo) / 'megatron/core/dist_checkpointing/strategies')],
        'gemini': ['--use-gemini-replicas', '--use-gemini-replicas-optimized',
                   '--gemini-replicas-num', '2', '--gemini-replicas-group-size', '2',
                   '--gemini-replicas-channels-per-peer', str(args.channels)],
    }
    command += schemes[args.scheme] + ['--use-rdma', '--ckpt-format', 'torch',
               '--save', str(checkpoint), '--save-interval', '1', '--ec-checkpoint-write-only-penultimate-iter']
    if args.scheme == 'concord' and args.platform == 'aws-p4d':
        # Match Desktop concord_matrix_sl1024_gbs16_20260825 saving.
        command.append('--concord-layer-exchange-encode')
    if args.scheme != 'gemini':
        command.append('--save-embeddings-separately')
    if getattr(args, 'save_async_parity', False):
        if args.scheme != 'concord' or args.variant != 'sync' or args.save_hw:
            raise ValueError('Independent async parity requires foreground Concord saving without recovery')
        command.append('--concord-async-parity')
    if args.variant == 'async':
        command.append('--async-save')
        if args.communication_priority:
            if args.scheme not in ('gemini', 'concord'):
                raise ValueError('Communication priority applies only to Gemini/Concord async saves')
            command.append('--async-save-communication-priority')
    if args.save_hw:
        if args.scheme not in SCHEMES or args.recovery_repeat < 2:
            raise ValueError('Combined save/HW requires a supported scheme and at least two recovery cycles')
        command += ['--load', str(checkpoint), '--ft-inprocess-recovery-benchmark',
                    '--rerun-mode', 'disabled', '--ft-inprocess-recovery-repeat', str(args.recovery_repeat),
                    '--ft-inprocess-recovery-failed-ranks', ','.join(map(str, range(args.gpus))),
                    '--ft-inprocess-recovery-after-train-iter', str(args.train_iters),
                    '--ft-inprocess-recovery-exit-after-forward']
        if args.scheme == 'concord':
            if args.isolated_recovery_cpu:
                command += ['--concord-hw-early-optimizer', '--concord-recovery-safe-point', 'load',
                            '--concord-recovery-only-teardown']
            else:
                command += ['--concord-async-recovery-forward', '--concord-recovery-async-parity',
                            '--concord-recovery-safe-point', 'optimizer_step', '--concord-recovery-only-teardown']
        elif args.scheme == 'eccheck':
            command += ['--eccheck-recovery-cluster', '0']
    return command


def cpu_bindings(topology, allowed, gpus, logical_cpus_per_rank=16):
    """Match the validated 2-NUMA, 8-GPU hosts without hardcoding CPU numbers."""
    groups = {}
    for line in topology.splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        cpu, core, socket, node = map(int, line.split(','))
        if cpu in allowed:
            groups.setdefault((node, socket, core), []).append(cpu)
    nodes = sorted({key[0] for key in groups})
    if len(nodes) != 2:
        raise ValueError('CPU binding expects two NUMA nodes; inspect topology or use --no-cpu-bind')
    if logical_cpus_per_rank not in (4, 8, 12, 16):
        raise ValueError('Logical CPU budget per rank must be 4, 8, 12 or 16')
    cores_per_rank = logical_cpus_per_rank // 2
    result = []
    for gpu in range(gpus):
        keys = sorted(key for key in groups if key[0] == nodes[gpu // 4])
        selected = keys[(gpu % 4) * cores_per_rank:(gpu % 4 + 1) * cores_per_rank]
        cpus = sorted(cpu for key in selected for cpu in groups[key])
        if len(selected) != cores_per_rank or len(cpus) != logical_cpus_per_rank:
            raise ValueError('Each GPU needs its requested physical cores with two SMT threads each; inspect allowed CPUs')
        result.append(cpus)
    return result


def coding_worker_cpus(cpus, workers=16):
    """Keep fixed native worker counts inside a smaller, repeated CPU placement."""
    if not cpus:
        raise ValueError('Cannot bind coding workers to an empty CPU set')
    return [cpus[index % len(cpus)] for index in range(workers)]
