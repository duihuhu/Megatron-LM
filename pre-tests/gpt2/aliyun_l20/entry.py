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

from process_cpu import ProcessCpuClock, verify_thread_affinities
from benchmark_config import coding_worker_cpus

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
        value = ','.join(map(str, coding_worker_cpus(cpus)))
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
    process_clock = ProcessCpuClock(os.environ.get('EC_BENCH_PROCESS_CPU_PROFILE') == '1')
    isolated_recovery = os.environ.get('EC_BENCH_ISOLATED_RECOVERY_CPU') == '1'

    def emit(event, **fields):
        record = {'event': event, 'rank': rank, 'time': time.perf_counter(),
                  'wall_time_ns': time.time_ns(), **fields}
        with lock:
            output.write(json.dumps(record, allow_nan=False) + '\n')

    def audit_cpu_budget():
        if process_clock.enabled and bindings:
            verify_thread_affinities(set(cpus))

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
            audit_cpu_budget()
            if isolated_recovery:
                # Fence preceding training before starting the CPU attribution window.
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                torch.distributed.barrier()
            stamp = process_clock.snapshot()
            recovery = {'run': count, 'start': stamp['wall_s'], 'cpu_before': before}
            emit('hw_start', recovery_run=count)
            result = original_recovery(*args, **kwargs)
            if isolated_recovery:
                if not result:
                    raise RuntimeError('Isolated HW recovery callback did not execute a recovery')
                if scheme == 'concord':
                    module = importlib.import_module('megatron.training.concord_legacy')
                    module.concord_wait_for_async_recovery()
                    module.concord_drain_recovery_parity('benchmark_cpu_boundary', allow_start_pending=True)
                    optimizer = kwargs.get('optimizer', args[1] if len(args) > 1 else None)
                    if optimizer is None:
                        raise RuntimeError('Cannot finish isolated Concord recovery without its optimizer')
                    module.concord_wait_for_optimizer_state(optimizer)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                # No rank can begin training while another rank is still repairing.
                torch.distributed.barrier()
                end = process_clock.snapshot()
                audit_cpu_budget()
                emit('recovery_service_cpu', recovery_run=count, isolated=True,
                     **process_clock.fields(stamp, end))
            emit('hw_recover_return', recovery_run=count, duration=time.perf_counter() - recovery['start'])
            return result

        training.run_inprocess_ft_recovery_benchmark = recover
    original_train = training.train_step

    @functools.wraps(original_train)
    def train_step(*args, **kwargs):
        nonlocal recovery
        iteration = int(get_args().curr_iteration) + 1
        audit_cpu_budget()
        stamp, before = process_clock.snapshot(), blocking_wait
        start = stamp['wall_s']
        emit('step_start', iteration=iteration, start=start,
             **({'process_cpu_s': stamp['cpu_s']} if process_clock.enabled else {}))
        result = original_train(*args, **kwargs)
        end = process_clock.snapshot()
        audit_cpu_budget()
        emit('train_step', iteration=iteration, **process_clock.fields(stamp, end),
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

    parity_timing = None
    if os.environ.get('EC_BENCH_SAVE_ASYNC_PARITY') == '1':
        if scheme != 'concord':
            raise RuntimeError('Save parity timing requires Concord')
        from parity_overlap import ParityTiming
        parity_timing = ParityTiming(save_module, emit)

    def save(state, checkpoint_name, *args, **kwargs):
        # Parameter position follows the real function: third argument is write_to_disk.
        write = kwargs.get('write_to_disk', args[0] if args else True)
        profiling = os.environ.get('EC_BENCH_CPU_PROFILE') == '1' and scheme in ('basic_ec', 'eccheck', 'concord')
        before = native_cpu_snapshot(scheme) if profiling else {}
        stamp = process_clock.snapshot()
        if parity_timing is not None:
            parity_timing.current.iteration = int(state['iteration'])
        result = original_save(state, checkpoint_name, *args, **kwargs)
        end = process_clock.snapshot()
        emit('save_service', iteration=int(state['iteration']),
             **process_clock.fields(stamp, end), write_to_disk=bool(write))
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
        audit_cpu_budget()
        stamp = process_clock.snapshot()
        result = original_frontend(iteration, *args, **kwargs)
        end = process_clock.snapshot()
        audit_cpu_budget()
        emit('save_frontend', iteration=int(iteration), **process_clock.fields(stamp, end),
             asynchronous=bool(get_args().async_save))
        return result

    training.save_checkpoint_and_time = frontend
    try:
        emit('configuration', scheme=scheme, pid=os.getpid(),
             save_hw=os.environ.get('EC_BENCH_SAVE_HW') == '1',
             recovery_repeat=int(os.environ.get('EC_BENCH_HW_REPEAT', '0')),
             cpu_profile=os.environ.get('EC_BENCH_CPU_PROFILE') == '1',
             memory_profile=os.environ.get('EC_BENCH_MEMORY_PROFILE') == '1',
             process_cpu_profile=process_clock.enabled,
             save_async_parity=parity_timing is not None,
             isolated_recovery_cpu=isolated_recovery,
             cpu_budget_per_rank=int(os.environ.get('EC_BENCH_CPUS_PER_RANK', '16')),
             coding_workers=16,
             cpu_affinity=sorted(os.sched_getaffinity(0)))
        runpy.run_path(str(ROOT / 'pretrain_gpt.py'), run_name='__main__')
        if parity_timing is not None:
            save_module.wait_for_concord_parity_flush()
        if get_args().async_save and get_args().use_gemini_replicas:
            from megatron.core.dist_checkpointing.strategies.gemini_replicas_manager import GeminiReplicasManager
            emit('send_gate', **GeminiReplicasManager().get_native_module().get_send_pause_stats())
        emit('completed')
    finally:
        output.close()


if __name__ == '__main__':
    main()
