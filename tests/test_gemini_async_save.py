"""CPU tests: python tests/test_gemini_async_save.py (no training stack imports).

The two-process test executes the real Gemini save/file-format code, replacing
CUDA streams with CPU no-ops and native transport with Gloo point-to-point I/O.
GPU/RDMA integration still needs a run on the training cluster.
"""

import contextlib
import ctypes
import importlib.util
import json
import multiprocessing
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import timedelta
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_source(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = load_source("legacy_async_save_test_core", "megatron/training/legacy_async_save.py")


class TestGeminiAsyncSave(unittest.TestCase):
    def test_communication_priority_requires_a_supported_async_scheme(self):
        for scheme in ('use_gemini_replicas', 'use_concord'):
            args = types.SimpleNamespace(async_save=True, async_save_communication_priority=True,
                                         use_gemini_replicas_optimized=True, **{scheme: True})
            core.validate_legacy_async_save(args)
            args.async_save = False
            with self.assertRaisesRegex(ValueError, 'requires Gemini/Concord'):
                core.validate_legacy_async_save(args)
        with self.assertRaisesRegex(ValueError, 'requires Gemini/Concord'):
            core.validate_legacy_async_save(types.SimpleNamespace(
                async_save=True, async_save_communication_priority=True, use_basic_ec=True))

    def test_capture_keeps_large_tensors_shared_and_freezes_mutable_state(self):
        model = torch.nn.Linear(3, 2)
        model.register_buffer("running", torch.tensor([4.0]))
        moment = torch.ones_like(model.weight)
        rng = torch.tensor([1, 2], dtype=torch.uint8)
        state = {
            "model": model.state_dict(), "optimizer": {"moment": moment},
            "rng_state": [{"state": rng}], "iteration": 1,
            "args": types.SimpleNamespace(consumed_train_samples=8),
            "opt_param_scheduler": {"num_steps": 1},
        }
        saved = core.capture_legacy_save_state(state, [model])
        self.assertEqual(saved["model"]["weight"].data_ptr(), model.weight.data_ptr())
        self.assertIs(saved["optimizer"]["moment"], moment)
        model.running.add_(10)
        rng.add_(1)
        state["args"].consumed_train_samples = 16
        state["opt_param_scheduler"]["num_steps"] = 2
        self.assertEqual(saved["model"]["running"].item(), 4)
        self.assertEqual(saved["rng_state"][0]["state"].tolist(), [1, 2])
        self.assertEqual(saved["args"].consumed_train_samples, 8)
        self.assertEqual(saved["opt_param_scheduler"]["num_steps"], 1)

    def test_training_can_continue_but_update_waits_and_commit_runs_on_main(self):
        manager = core.LegacyAsyncSaveManager()
        started, release = threading.Event(), threading.Event()
        weight = torch.tensor([1.0])
        saved, committed = [], []
        main_thread = threading.get_ident()

        def save():
            started.set()
            self.assertTrue(release.wait(5))
            saved.append(weight.clone())

        request = core.LegacyAsyncSaveRequest(save, iteration=1)
        request.add_finalize_fn(lambda: committed.append(threading.get_ident()))
        manager.schedule(request)
        try:
            self.assertTrue(started.wait(5))
            # Stand-in for forward/backward: progress is possible while saving.
            grad = weight * 3
            self.assertEqual(grad.item(), 3)
            manager.maybe_finalize(blocking=False)
            self.assertEqual(committed, [])
            with self.assertRaisesRegex(RuntimeError, "Previous Gemini"):
                manager.schedule(core.LegacyAsyncSaveRequest(lambda: None))
        finally:
            release.set()
            manager.close()
        weight.add_(1)  # optimizer update is allowed only after the gate
        self.assertEqual(saved[0].item(), 1)
        self.assertEqual(committed, [main_thread])
        self.assertTrue(manager.is_empty())

    def test_worker_failure_is_raised_without_committing(self):
        manager = core.LegacyAsyncSaveManager()
        commits = []

        def fail():
            raise OSError("disk full")

        request = core.LegacyAsyncSaveRequest(fail, iteration=7)
        request.add_finalize_fn(lambda: commits.append(7))
        manager.schedule(request)
        with self.assertRaisesRegex(RuntimeError, "iteration 7.*disk full"):
            manager.maybe_finalize(blocking=True)
        self.assertEqual(commits, [])
        self.assertFalse(manager.is_empty())
        manager._thread.join()

    def test_timeout_keeps_buffers_owned_and_prevents_commit(self):
        manager = core.LegacyAsyncSaveManager()
        manager.initialize_communication(timeout_seconds=0.02)
        release = threading.Event()
        request = core.LegacyAsyncSaveRequest(lambda: release.wait(5), iteration=1)
        manager.schedule(request)
        try:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                manager.maybe_finalize(blocking=True)
            self.assertFalse(manager.is_empty())
        finally:
            release.set()
            manager._thread.join()
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            manager.maybe_finalize(blocking=True)

    def test_finalization_failure_is_not_retried(self):
        manager = core.LegacyAsyncSaveManager()
        callbacks = []

        def fail_finalize():
            callbacks.append("called")
            raise OSError("tracker update failed")

        request = core.LegacyAsyncSaveRequest(lambda: None, iteration=1)
        request.add_finalize_fn(fail_finalize)
        manager.schedule(request)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "tracker update failed"):
                manager.maybe_finalize(blocking=True)
        self.assertEqual(callbacks, ["called"])

    def test_final_save_after_close_is_supported(self):
        manager = core.LegacyAsyncSaveManager()
        for iteration in (1, 2):
            manager.schedule(core.LegacyAsyncSaveRequest(lambda: None, iteration))
            manager.close()
            self.assertTrue(manager.is_empty())

    def test_validate_rejects_unsafe_or_unsupported_modes(self):
        args = types.SimpleNamespace(
            async_save=True, use_gemini_replicas=True,
            use_gemini_replicas_optimized=True, ckpt_format="torch", fp8=None,
        )
        core.validate_legacy_async_save(args)
        args.fp8 = "hybrid"
        with self.assertRaisesRegex(ValueError, "FP8"):
            core.validate_legacy_async_save(args)
        args.fp8 = None
        args.use_gemini_replicas_optimized = False
        with self.assertRaisesRegex(ValueError, "optimized"):
            core.validate_legacy_async_save(args)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo is required")
    def test_two_rank_real_save_with_concurrent_training_and_remote_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            ctx = multiprocessing.get_context("spawn")
            workers = [ctx.Process(target=distributed_worker, args=(rank, port, directory))
                       for rank in range(2)]
            try:
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(60)
                    self.assertFalse(worker.is_alive(), "Distributed async save deadlocked")
                    self.assertEqual(worker.exitcode, 0)
                reports = [json.loads((Path(directory) / f"rank{rank}.json").read_text())
                           for rank in range(2)]
                self.assertTrue(all(report["generations"] == 3 for report in reports))
                self.assertTrue(all(report["remote_failure_propagated"] for report in reports))
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(5)


class CPUStream:
    def wait_event(self, event):
        pass

    def wait_stream(self, stream):
        pass

    def synchronize(self):
        pass


class CPUEvent:
    def record(self, stream=None):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, event):
        return 0.0


class TorchCPUProxy:
    """Only replaces CUDA scheduling/allocation, not tensors or collectives."""
    def __init__(self):
        self.cuda = types.SimpleNamespace(
            Stream=lambda **kwargs: CPUStream(), Event=lambda **kwargs: CPUEvent(),
            current_device=lambda: 0, current_stream=lambda: CPUStream(),
            stream=lambda stream: contextlib.nullcontext(),
            device=lambda device: contextlib.nullcontext(), is_available=lambda: False,
        )

    def __getattr__(self, name):
        return getattr(torch, name)

    def zeros(self, *args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return torch.zeros(*args, **kwargs)


def distributed_worker(rank, port, directory):
    # Stub only package initialization: the real save, decomposition and file
    # readers/writers below run without importing CUDA-only training modules.
    for name, relative in (
        ("megatron", "megatron"), ("megatron.training", "megatron/training"),
        ("megatron.core", "megatron/core"),
        ("megatron.core.dist_checkpointing", "megatron/core/dist_checkpointing"),
        ("megatron.core.dist_checkpointing.strategies", "megatron/core/dist_checkpointing/strategies"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / relative)]
        sys.modules[name] = package

    args = types.SimpleNamespace(
        async_save=True, use_gemini_replicas=True, async_save_communication_priority=True,
        use_gemini_replicas_optimized=True, ckpt_format="torch", fp8=None,
        gemini_replicas_debug=False, distributed_timeout_minutes=1,
        consumed_train_samples=0,
    )
    sys.modules["megatron.training"].get_args = lambda: args
    load_source("megatron.training.legacy_async_save", "megatron/training/legacy_async_save.py")
    async_core = load_source("megatron.training.gemini_async_save", "megatron/training/gemini_async_save.py")
    load_source("megatron.core.dist_checkpointing.strategies.state_dict_decomposer",
                "megatron/core/dist_checkpointing/strategies/state_dict_decomposer.py")
    io = load_source("megatron.training.legacy_io_utils", "megatron/training/legacy_io_utils.py")
    release = threading.Event()
    manager = async_core.get_gemini_async_save_manager()

    class NativeTransport:
        def set_async_save_sends(self, enabled):
            self.async_sends = enabled

        @staticmethod
        def async_save_gil_safe():
            return True

        def reset_exchange_state(self):
            self.works, self.owners = [], []

        def view(self, address, size):
            array = (ctypes.c_uint8 * size).from_address(address)
            tensor = torch.frombuffer(array, dtype=torch.uint8)
            self.owners.extend([array, tensor])
            return tensor

        def submit_send_buffer(self, address, size):
            self.works.append(torch.distributed.isend(
                self.view(address, size), dst=1-rank, group=manager.save_group,
            ))

        def submit_recv_buffer(self, source, address, size):
            self.works.append(torch.distributed.irecv(
                self.view(address, size), src=source, group=manager.save_group,
            ))

        def wait_for_exchange_completion(self):
            if not release.wait(20):
                raise TimeoutError("Test did not release the transport")
            for work in self.works:
                work.wait(timedelta(seconds=20))

        def get_exchange_stats(self):
            return {}

        def set_mirror_bases(self, gpu_base, cpu_base):
            pass

    class NativeManager:
        use_rdma = use_gdr = gdr_requested = False
        num_replicas = group_size = 2

        def __init__(self):
            self._gemini_replicas_native = NativeTransport()
            self.receivers = {}

        def init_gemini_replicas_if_enabled(self):
            pass

        def get_native_module(self):
            return self._gemini_replicas_native

        def allocate_preallocated_buffer(self, size, **kwargs):
            self.preallocated_cpu_buffer = torch.empty(size, dtype=torch.uint8)

        def allocate_recv_buffer(self, source, size):
            self.receivers[source] = torch.empty(size, dtype=torch.uint8)
            return self.receivers[source]

        def register_buffer(self, buffer):
            pass

        def _calculate_target_ranks(self, source, world_size):
            return [source, 1-source]

    native_manager = NativeManager()
    native_module = types.ModuleType("megatron.core.dist_checkpointing.strategies.gemini_replicas_manager")
    native_module.GeminiReplicasManager = lambda: native_manager
    sys.modules[native_module.__name__] = native_module
    hugepage = types.ModuleType("megatron.core.dist_checkpointing.strategies.hugepage_alloc")
    hugepage.allocate_hugepage_tensor = lambda size, **kwargs: torch.empty(size, dtype=torch.uint8)
    hugepage.is_hugepage_cuda_registered = lambda tensor: False
    sys.modules[hugepage.__name__] = hugepage
    gemini = load_source("megatron.training.gemini_replicas_legacy", "megatron/training/gemini_replicas_legacy.py")
    gemini.torch = TorchCPUProxy()
    torch.distributed.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}",
        timeout=timedelta(seconds=30),
    )
    try:
        manager.initialize_communication(timeout_seconds=30)
        try:
            manager.schedule(async_core.GeminiAsyncSaveRequest(lambda: None, iteration=rank))
            raise AssertionError("Mismatched checkpoint generations were not rejected")
        except RuntimeError as exc:
            assert "Mismatched" in str(exc)
        assert manager.is_empty()
        model = torch.nn.Linear(3, 1, bias=False)
        model.register_buffer("running", torch.tensor([0.0]))
        moment = torch.zeros(3)
        tracker = Path(directory) / f"latest_rank{rank}"
        for iteration in range(1, 4):
            with torch.no_grad():
                model.weight.fill_(rank * 10 + iteration)
                model.running.fill_(iteration)
                moment.fill_(iteration * 2)
            args.consumed_train_samples = iteration * 8
            rng = torch.tensor([iteration], dtype=torch.uint8)
            state = {
                "model": model.state_dict(), "optimizer": {"moment": moment},
                "rng_state": [{"state": rng}], "args": args,
                "iteration": iteration, "opt_param_scheduler": {"num_steps": iteration},
            }
            path = Path(directory) / f"iter{iteration}" / f"rank{rank}" / "model_optim_rng.pt"
            request = gemini.prepare_gemini_replicas_async_save(state, str(path), model=[model])
            request.add_finalize_fn(lambda iteration=iteration: tracker.write_text(str(iteration)))
            manager.schedule(request)
            # Simulated next forward/backward changes buffers, RNG and counters;
            # parameters/moments stay shared and immutable until the gate.
            model.running.add_(100)
            rng.add_(100)
            args.consumed_train_samples += 1
            progress = torch.tensor([rank + 1])
            torch.distributed.all_reduce(progress)  # training group, concurrent with save
            assert progress.item() == 3
            manager.maybe_finalize(blocking=False)
            assert not tracker.exists() or int(tracker.read_text()) == iteration - 1
            release.set()
            manager.maybe_finalize(blocking=True)  # before the next optimizer update
            release.clear()
            assert int(tracker.read_text()) == iteration
            payload = io.read_raw_checkpoint(str(path.parent / f"gemini_replicas_main_rank{rank}.pt"), io.MAGIC_GEMINI)
            restored = gemini.state_dict_from_gemini_replicas_main_metadata_only(payload)
            assert restored["iteration"] == iteration
            assert restored["args"].consumed_train_samples == iteration * 8
            assert restored["opt_param_scheduler"]["num_steps"] == iteration
            assert restored["model"]["running"].item() == iteration
            assert restored["rng_state"][0]["state"].item() == iteration
            assert torch.all(restored["model"]["weight"] == rank * 10 + iteration)
            assert torch.all(restored["optimizer"]["moment"] == iteration * 2)
            replica = gemini._load_replica_full(path.parent / f"gemini_replicas_replica_rank{rank}_from{1-rank}.pt")
            peer = gemini._reconstruct_from_payload(
                replica["source_tensor_infos"], replica["source_non_tensor_data"],
                replica["tensor_buffer"], set(replica["source_flat_key_roots"]),
            )
            assert peer["iteration"] == iteration
            assert peer["args"].consumed_train_samples == iteration * 8
            assert torch.all(peer["model"]["weight"] == (1-rank) * 10 + iteration)

        failure_commits = []

        def fail_or_wait():
            if rank == 0:
                raise OSError("remote disk full")
            release.wait(10)

        request = async_core.GeminiAsyncSaveRequest(fail_or_wait, iteration=4)
        request.add_finalize_fn(lambda: failure_commits.append(4))
        manager.schedule(request)
        try:
            manager.maybe_finalize(blocking=True)
            raise AssertionError("Background failure was not propagated to every rank")
        except RuntimeError as exc:
            assert "remote disk full" in str(exc)
        finally:
            release.set()
            manager._thread.join(10)
        assert not failure_commits
        assert int(tracker.read_text()) == 3
        (Path(directory) / f"rank{rank}.json").write_text(json.dumps({
            "generations": 3, "remote_failure_propagated": True,
        }))
    finally:
        release.set()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    unittest.main(verbosity=2)
