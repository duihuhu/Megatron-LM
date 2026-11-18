# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Single-flight, in-process legacy saves drained before optimizer updates.

Parameter/Adam tensors remain shared until the next update. Only mutable small
state and registered model buffers are copied. No CUDA/RDMA handles are forked.
"""

import copy
import logging
import threading
import time
from concurrent.futures import Future
from datetime import timedelta
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)


def get_legacy_async_save_scheme(args):
    for flag, scheme in (
        ("use_gemini_replicas", "Gemini"),
        ("use_concord", "Concord"),
        ("use_basic_ec", "BasicEC"),
        ("use_eccheck", "ECCheck"),
    ):
        if getattr(args, flag, False):
            return scheme
    return None


def uses_legacy_async_save(args):
    return bool(getattr(args, "async_save", False) and get_legacy_async_save_scheme(args))


def validate_legacy_async_save(args) -> None:
    if getattr(args, 'async_save_communication_priority', False) and not (
        getattr(args, 'async_save', False) and (
            getattr(args, 'use_gemini_replicas', False) or getattr(args, 'use_concord', False)
        )
    ):
        raise ValueError('--async-save-communication-priority requires Gemini/Concord --async-save')
    if not getattr(args, "async_save", False):
        return
    if getattr(args, "use_gemini_replicas", False):
        scheme = "Gemini"
        if not getattr(args, "use_gemini_replicas_optimized", False):
            raise ValueError("Gemini --async-save requires --use-gemini-replicas-optimized")
    elif getattr(args, "use_concord", False):
        scheme = "Concord"
        if getattr(args, "concord_async_parity", False):
            raise ValueError(
                "Concord --async-save includes P2 in the complete save job; "
                "remove --concord-async-parity"
            )
    elif getattr(args, "use_basic_ec", False):
        scheme = "BasicEC"
    elif getattr(args, "use_eccheck", False):
        scheme = "ECCheck"
    else:
        return
    if getattr(args, "ckpt_format", "torch") != "torch":
        raise ValueError(f"{scheme} --async-save requires --ckpt-format torch")
    if getattr(args, "fp8", None) or getattr(args, "fp8_param_gather", False):
        raise ValueError(
            f"{scheme} --async-save with shared parameters does not support FP8; "
            "FP8 state can change during forward/backward"
        )


def capture_legacy_save_state(state_dict, model=()):
    """Copy metadata/buffers, retaining parameter and optimizer tensor storage."""
    buffer_storages = set()
    for module in model:
        for buffer in module.buffers():
            if buffer.numel():
                buffer_storages.add((buffer.device, buffer.untyped_storage().data_ptr()))

    def capture(value):
        if isinstance(value, torch.Tensor):
            storage = (value.device, value.untyped_storage().data_ptr())
            return value.detach().clone() if storage in buffer_storages else value
        if isinstance(value, dict):
            return {key: capture(item) for key, item in value.items()}
        if isinstance(value, list):
            return [capture(item) for item in value]
        if isinstance(value, tuple):
            if hasattr(value, "_fields"):
                return type(value)(*(capture(item) for item in value))
            return tuple(capture(item) for item in value)
        return copy.deepcopy(value)

    captured = capture(state_dict)
    # RNG/rerun state can contain tensors nested in objects and is independent
    # of the optimizer gate. Capture it at the save trigger, not in the worker.
    for key in ("rng_state", "rerun_state_machine"):
        if key in state_dict:
            captured[key] = copy.deepcopy(state_dict[key])
    return captured


def prepare_legacy_async_save(
    state_dict, checkpoint_name, *, scheme, initialize, get_native,
    save_fn, build_command, write_to_disk=True, model=(),
):
    """Prepare a complete BasicEC/ECCheck save with foreground-only initialization."""
    from megatron.training import get_args

    args = get_args()
    validate_legacy_async_save(args)
    manager = get_legacy_async_save_manager(scheme)
    if not manager.is_empty():
        raise RuntimeError(f"Drain the previous {scheme} save before capturing another generation")
    initialize()
    native = get_native()
    if native is None or not getattr(native, "async_save_gil_safe", lambda: False)():
        raise RuntimeError(f"{scheme} --async-save requires updated native GIL bindings. {build_command}")
    process_group = manager.initialize_communication(
        timeout_seconds=getattr(args, "distributed_timeout_minutes", 10) * 60,
    )
    captured = capture_legacy_save_state(state_dict, model)
    device = torch.cuda.current_device()
    source_ready = torch.cuda.Event()
    source_ready.record(torch.cuda.current_stream())
    save_stream = torch.cuda.Stream(device=device)

    def run_save():
        with torch.cuda.device(device), torch.cuda.stream(save_stream):
            save_stream.wait_event(source_ready)
            save_fn(captured, checkpoint_name, write_to_disk=write_to_disk, process_group=process_group)
            save_stream.synchronize()

    return LegacyAsyncSaveRequest(run_save, iteration=state_dict.get("iteration"), scheme=scheme)


class LegacyAsyncSaveRequest:
    def __init__(self, save_fn: Callable, iteration=None, scheme="Gemini"):
        self.scheme = scheme
        self.save_fn = save_fn
        self.iteration = iteration
        self.finalize_fns = []

    def add_finalize_fn(self, fn: Callable):
        self.finalize_fns.append(fn)
        return self


class LegacyAsyncSaveManager:
    """Main-thread scheduling/commit; a worker owns the complete local save."""

    def __init__(self, scheme="Gemini"):
        self.scheme = scheme
        self.save_group = None
        self.control_group = None
        self._request = None
        self._future: Optional[Future] = None
        self._thread = None
        self._started_at = 0.0
        self._finished_at = 0.0
        self._timeout_seconds = 600.0
        self._failure = None

    def initialize_communication(self, timeout_seconds=600.0):
        """Called by every rank in the foreground before any save worker starts."""
        self._timeout_seconds = float(timeout_seconds)
        if torch.distributed.is_initialized() and self.save_group is None:
            timeout = timedelta(seconds=self._timeout_seconds)
            # Workers and foreground completion polling must not issue
            # collectives on either the training group or each other's group.
            self.save_group = torch.distributed.new_group(backend="gloo", timeout=timeout)
            self.control_group = torch.distributed.new_group(backend="gloo", timeout=timeout)
        return self.save_group

    def is_empty(self):
        return self._future is None

    def schedule(self, request: LegacyAsyncSaveRequest):
        if not self.is_empty():
            raise RuntimeError(f"Previous {self.scheme} async save must be finalized before another save")
        if self.control_group is not None:
            iterations = [None] * torch.distributed.get_world_size(self.control_group)
            torch.distributed.all_gather_object(
                iterations, request.iteration, group=self.control_group,
            )
            if any(iteration != request.iteration for iteration in iterations):
                raise RuntimeError(f"Mismatched {self.scheme} async checkpoint iterations: {iterations}")
        self._request = request
        self._future = Future()
        self._started_at = time.monotonic()
        self._finished_at = 0.0
        future = self._future

        def run():
            future.set_running_or_notify_cancel()
            try:
                request.save_fn()
            except BaseException as exc:
                self._finished_at = time.monotonic()
                future.set_exception(exc)
            else:
                self._finished_at = time.monotonic()
                future.set_result(None)

        self._thread = threading.Thread(target=run, name=f"{self.scheme.lower()}-checkpoint", daemon=True)
        self._thread.start()
        logger.info("%s async save submitted iteration=%s", self.scheme.upper(), request.iteration)

    def _synchronize_status(self, done, error):
        if self.control_group is None:
            return done, error
        flags = torch.tensor([int(done), int(error is not None)], dtype=torch.int32)
        torch.distributed.all_reduce(flags, group=self.control_group)
        world_size = torch.distributed.get_world_size(self.control_group)
        if flags[1].item():
            errors = [None] * world_size
            torch.distributed.all_gather_object(errors, error, group=self.control_group)
            error = next(message for message in errors if message is not None)
        return flags[0].item() == world_size, error

    def maybe_finalize(self, blocking=False):
        if self._failure is not None:
            raise self._failure
        if self.is_empty():
            return
        wait_start = time.monotonic()
        while True:
            done = self._future.done()
            local_exc = self._future.exception() if done else None
            error = repr(local_exc) if local_exc is not None else None
            if not done and time.monotonic() - self._started_at > self._timeout_seconds:
                error = error or f"{self.scheme} async save timed out"
            all_done, error = self._synchronize_status(done, error)
            if error is not None:
                # Retain owners and reject subsequent saves after a failure.
                self._failure = RuntimeError(
                    f"{self.scheme} async save failed at iteration {self._request.iteration}: {error}"
                )
                raise self._failure from local_exc
            if all_done:
                break
            if not blocking:
                return
            time.sleep(0.01)

        self._thread.join()
        self._future.result()
        # All payloads, replicas and metadata on all ranks are now complete.
        # Tracker updates and success callbacks execute on the training thread.
        finalize_error = None
        try:
            for fn in self._request.finalize_fns:
                fn()
        except BaseException as exc:
            finalize_error = exc
        _, error = self._synchronize_status(
            True, repr(finalize_error) if finalize_error is not None else None
        )
        if error is not None:
            self._failure = RuntimeError(f"{self.scheme} async save finalization failed: {error}")
            raise self._failure from finalize_error
        logger.info(
            "%s async save completed iteration=%s background_s=%.6f wait_s=%.6f",
            self.scheme.upper(), self._request.iteration, self._finished_at - self._started_at,
            time.monotonic() - wait_start,
        )
        self._request = self._future = self._thread = None

    def close(self):
        self.maybe_finalize(blocking=True)


_managers = {}


def get_legacy_async_save_manager(scheme):
    if scheme not in _managers:
        _managers[scheme] = LegacyAsyncSaveManager(scheme)
    return _managers[scheme]


def legacy_async_saves_empty():
    return all(manager.is_empty() for manager in _managers.values())
