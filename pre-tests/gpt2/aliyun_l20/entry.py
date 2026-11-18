"""Benchmark-only timing wrappers. No extra CUDA synchronization or collectives."""
import functools
import importlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def native_cpu_snapshot(scheme):
    managers = {
        'basic_ec': ('basic_ec_manager', 'BasicECManager', '_basic_ec_native'),
        'eccheck': ('eccheck_manager', 'ECCHECKManager', '_eccheck_native'),
        'concord': ('concord_manager', 'ConcordManager', '_concord_native'),
    }
    module, cls, attribute = managers[scheme]
    manager = getattr(importlib.import_module('megatron.core.dist_checkpointing.strategies.' + module), cls)()
    native = getattr(manager, attribute)
    if native is None:
        name = {'basic_ec': 'basic_ec_native', 'eccheck': 'eccheck_native', 'concord': 'concord_native'}[scheme]
        path = next((ROOT / 'megatron/core/dist_checkpointing/strategies').glob(name + '*.so'))
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = module.get_bench_cpu_stats()
        return result
    if not hasattr(native, 'get_bench_cpu_stats'):
        raise RuntimeError('Rebuild the EC native module before collecting encoding CPU metrics')
    result = native.get_bench_cpu_stats()
    if not result['enabled'] or result['clock_errors']:
        raise RuntimeError('Encoding CPU profiler is disabled or its thread clock failed')
    return result


def main():
    bindings = os.environ.get('EC_BENCH_CPU_BINDINGS')
    if bindings:
        cpus = json.loads(bindings)[int(os.environ['LOCAL_RANK'])]
        os.sched_setaffinity(0, set(cpus))
        value = ','.join(map(str, cpus))
        for name in ('CONCORD_RS_CPU_LIST', 'BASIC_EC_RS_CPU_LIST',
                     'ECCHECK_ENCODE_CPU_LIST', 'ECCHECK_XOR_CPU_LIST'):
            os.environ[name] = value
    # Publish identity before importing PyTorch so the external sampler includes
    # initialization allocations. start_ticks prevents accidental PID reuse.
    process_directory = Path(os.environ.get('EC_BENCH_METRICS') or os.environ['GEMINI_BENCH_METRICS'])
    process_directory.mkdir(parents=True, exist_ok=True)
    if Path('/proc/self/stat').exists():
        stat = Path('/proc/self/stat').read_text()
        identity = {'rank': int(os.environ['RANK']), 'pid': os.getpid(),
                    'start_ticks': int(stat[stat.rfind(')') + 2:].split()[19])}
        path = process_directory / f"rank-{identity['rank']:03d}.process.json"
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(identity))
        temporary.replace(path)
    import megatron.training.training as training
    from megatron.training import get_args

    rank = int(os.environ['RANK'])
    scheme = os.environ.get('EC_BENCH_SCHEME', 'gemini')
    directory = Path(os.environ.get('EC_BENCH_METRICS') or os.environ['GEMINI_BENCH_METRICS'])
    directory.mkdir(parents=True, exist_ok=True)
    output = (directory / f'rank-{rank:03d}.jsonl').open('a', buffering=1)
    lock = threading.Lock()
    blocking_wait = 0.0
    recovery = None

    def emit(event, **fields):
        record = {'event': event, 'rank': rank, 'time': time.perf_counter(), **fields}
        with lock:
            output.write(json.dumps(record, allow_nan=False) + '\n')

    original_finalize = training.maybe_finalize_async_save

    @functools.wraps(original_finalize)
    def finalize(*args, **kwargs):
        nonlocal blocking_wait
        blocking = kwargs.get('blocking', args[0] if args else False)
        start = time.perf_counter()
        result = original_finalize(*args, **kwargs)
        if blocking:
            blocking_wait += time.perf_counter() - start
        return result

    training.maybe_finalize_async_save = finalize
    if os.environ.get('EC_BENCH_SAVE_HW') == '1':
        original_recovery = training.run_inprocess_ft_recovery_benchmark

        @functools.wraps(original_recovery)
        def recover(*args, **kwargs):
            nonlocal recovery
            options = get_args()
            if int(getattr(options, '_ft_inprocess_recovery_runs_done', 0)) >= options.ft_inprocess_recovery_repeat:
                return original_recovery(*args, **kwargs)
            # The written checkpoint is retained until all HW cycles finish.
            # Stop subsequent save callbacks and the framework's final save.
            options.save = None
            count = int(getattr(options, '_ft_inprocess_recovery_runs_done', 0)) + 1
            before = native_cpu_snapshot(scheme) if os.environ.get('EC_BENCH_CPU_PROFILE') == '1' else {}
            recovery = {'run': count, 'start': time.perf_counter(), 'cpu_before': before}
            emit('hw_start', recovery_run=count)
            result = original_recovery(*args, **kwargs)
            emit('hw_recover_return', recovery_run=count, duration=time.perf_counter() - recovery['start'])
            return result

        training.run_inprocess_ft_recovery_benchmark = recover
    original_train = training.train_step

    @functools.wraps(original_train)
    def train_step(*args, **kwargs):
        nonlocal recovery
        iteration = int(get_args().curr_iteration) + 1
        start, before = time.perf_counter(), blocking_wait
        emit('step_start', iteration=iteration, start=start)
        result = original_train(*args, **kwargs)
        emit('train_step', iteration=iteration, start=start,
             duration=time.perf_counter() - start,
             optimizer_gate_wait=blocking_wait - before)
        if recovery is not None:
            after = native_cpu_snapshot(scheme) if os.environ.get('EC_BENCH_CPU_PROFILE') == '1' else {}
            fields = {key: value - recovery['cpu_before'].get(key, 0)
                      for key, value in after.items() if key not in ('enabled', 'clock_errors')}
            if any(value < 0 for value in fields.values()):
                raise RuntimeError('Recovery CPU counters must survive native reinitialization')
            emit('hw_cycle', recovery_run=recovery['run'], start=recovery['start'],
                 train_start=start, duration=time.perf_counter() - recovery['start'], **fields)
            recovery = None
        return result

    training.train_step = train_step
    save_functions = {
        'gemini': ('gemini_replicas_legacy', 'save_gemini_replicas_legacy_checkpoint'),
        'basic_ec': ('basic_ec_legacy', 'save_basic_ec_legacy_checkpoint'),
        'eccheck': ('eccheck_legacy', 'save_eccheck_legacy_checkpoint'),
        'concord': ('concord_legacy', 'save_concord_legacy_checkpoint'),
    }
    if scheme != 'baseline':
        module_name, function_name = save_functions[scheme]
        save_module = importlib.import_module('megatron.training.' + module_name)
        original_save = getattr(save_module, function_name)

    def save(state, checkpoint_name, *args, **kwargs):
        # Parameter position follows the real function: third argument is write_to_disk.
        write = kwargs.get('write_to_disk', args[0] if args else True)
        profiling = os.environ.get('EC_BENCH_CPU_PROFILE') == '1' and scheme in ('basic_ec', 'eccheck', 'concord')
        before = native_cpu_snapshot(scheme) if profiling else {}
        start = time.perf_counter()
        result = original_save(state, checkpoint_name, *args, **kwargs)
        emit('save_service', iteration=int(state['iteration']), start=start,
             duration=time.perf_counter() - start, write_to_disk=bool(write))
        if profiling:
            after = native_cpu_snapshot(scheme)
            if not after:
                raise RuntimeError('EC save completed without an initialized native CPU profiler')
            delta = {key: value - before.get(key, 0) for key, value in after.items()
                     if key not in ('enabled', 'clock_errors')}
            if any(value < 0 for value in delta.values()):
                raise RuntimeError('EC CPU counters decreased during a save')
            emit('encode_cpu', iteration=int(state['iteration']), write_to_disk=bool(write), **delta)
        return result

    if scheme != 'baseline':
        setattr(save_module, function_name, functools.wraps(original_save)(save))
    original_frontend = training.save_checkpoint_and_time

    @functools.wraps(original_frontend)
    def frontend(iteration, *args, **kwargs):
        start = time.perf_counter()
        result = original_frontend(iteration, *args, **kwargs)
        emit('save_frontend', iteration=int(iteration), start=start,
             duration=time.perf_counter() - start,
             asynchronous=bool(get_args().async_save))
        return result

    training.save_checkpoint_and_time = frontend
    try:
        emit('configuration', scheme=scheme, pid=os.getpid(),
             save_hw=os.environ.get('EC_BENCH_SAVE_HW') == '1',
             recovery_repeat=int(os.environ.get('EC_BENCH_HW_REPEAT', '0')),
             cpu_profile=os.environ.get('EC_BENCH_CPU_PROFILE') == '1',
             memory_profile=os.environ.get('EC_BENCH_MEMORY_PROFILE') == '1',
             cpu_affinity=sorted(os.sched_getaffinity(0)))
        runpy.run_path(str(ROOT / 'pretrain_gpt.py'), run_name='__main__')
        if get_args().async_save and get_args().use_gemini_replicas:
            from megatron.core.dist_checkpointing.strategies.gemini_replicas_manager import GeminiReplicasManager
            emit('send_gate', **GeminiReplicasManager().get_native_module().get_send_pause_stats())
        emit('completed')
    finally:
        output.close()


if __name__ == '__main__':
    main()
