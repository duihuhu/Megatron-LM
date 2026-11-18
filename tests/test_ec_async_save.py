"""BasicEC/ECCheck async regression tests with real native TCP transport.

Build both extensions first, then run: python tests/test_ec_async_save.py
CUDA scheduling and pinned allocations are emulated; encoders, TCP workers,
buffer recycling, checkpoint writers/readers and Gloo collectives are real.
"""

import importlib.util
import json
import multiprocessing
import os
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
from datetime import timedelta
from pathlib import Path

import torch

from test_gemini_async_save import ROOT, TorchCPUProxy, load_source

STRATEGIES = ROOT / "megatron/core/dist_checkpointing/strategies"
core = load_source("ec_async_test_core", "megatron/training/legacy_async_save.py")


def native_path(scheme):
    return next(STRATEGIES.glob(f"{scheme}_native*.so"), None)


class TestECAsyncSave(unittest.TestCase):
    def test_fabric_buffers_use_ordinary_pages(self):
        allocator = load_source("fabric_allocator_test", "megatron/core/dist_checkpointing/strategies/hugepage_alloc.py")
        with patch.dict(os.environ, {"CKPT_RDMA_BACKEND": "libfabric"}), patch.object(
                allocator, "_try_allocate_hugetlb", side_effect=AssertionError("Explicit huge pages used")):
            buffer = allocator.allocate_hugepage_tensor(257, fallback_pin_memory=False)
            self.assertEqual(buffer.numel(), 257)
            self.assertEqual(buffer.device.type, "cpu")
        with patch.dict(os.environ, {"CKPT_RDMA_BACKEND": "verbs"}), patch.object(
                allocator, "_try_allocate_hugetlb", return_value=buffer) as allocate:
            self.assertIs(allocator.allocate_hugepage_tensor(257), buffer)
            allocate.assert_called_once()

    def test_validation_and_shared_routing(self):
        for flag, scheme in (("use_basic_ec", "BasicEC"), ("use_eccheck", "ECCheck")):
            args = types.SimpleNamespace(async_save=True, ckpt_format="torch", **{flag: True})
            self.assertEqual(core.get_legacy_async_save_scheme(args), scheme)
            self.assertTrue(core.uses_legacy_async_save(args))
            core.validate_legacy_async_save(args)
            args.fp8 = "hybrid"
            with self.assertRaisesRegex(ValueError, "FP8"):
                core.validate_legacy_async_save(args)
            args.fp8 = None
            args.ckpt_format = "torch_dist"
            with self.assertRaisesRegex(ValueError, "ckpt-format torch"):
                core.validate_legacy_async_save(args)
            args.async_save = False
            self.assertFalse(core.uses_legacy_async_save(args))

    def test_old_native_rejected_before_cuda_or_background_work(self):
        training = types.ModuleType("megatron.training")
        training.get_args = lambda: types.SimpleNamespace(
            async_save=True, use_basic_ec=True, ckpt_format="torch",
        )
        initialized = []
        with patch.dict(sys.modules, {"megatron.training": training}):
            with self.assertRaisesRegex(RuntimeError, "Rebuild"):
                core.prepare_legacy_async_save(
                    {"iteration": 1}, "unused", scheme="BasicEC",
                    initialize=lambda: initialized.append(threading.current_thread()),
                    get_native=lambda: object(), save_fn=lambda *args, **kwargs: None,
                    build_command="Rebuild native module",
                )
        self.assertEqual(initialized, [threading.current_thread()])
        self.assertTrue(core.get_legacy_async_save_manager("BasicEC").is_empty())

    @unittest.skipUnless(native_path("basic_ec"), "Rebuild basic_ec_native on Linux")
    def test_basic_ec_three_generations_and_remote_write_failure(self):
        self.run_native_case("basic_ec")

    @unittest.skipUnless(native_path("eccheck"), "Rebuild eccheck_native on Linux")
    def test_eccheck_three_generations_and_remote_write_failure(self):
        self.run_native_case("eccheck")

    @unittest.skipUnless(native_path("eccheck"), "Rebuild eccheck_native on Linux")
    def test_eccheck_sw_transfer_preserves_save_buffer_registrations(self):
        self.run_native_case("eccheck", exercise_sw=True)

    def run_native_case(self, scheme, exercise_sw=False):
        with tempfile.TemporaryDirectory() as directory:
            # Reserve all transport ports until every worker is ready to start.
            listeners = []
            try:
                for _ in range(40):
                    listener = socket.socket()
                    listener.bind(("127.0.0.1", 0))
                    listeners.append(listener)
                ports = [listener.getsockname()[1] for listener in listeners]
            finally:
                for listener in listeners:
                    listener.close()
            ctx = multiprocessing.get_context("spawn")
            workers = [ctx.Process(target=ec_worker, args=(scheme, rank, ports, directory, exercise_sw))
                       for rank in range(4)]
            try:
                for worker in workers:
                    worker.start()
                deadline = time.monotonic() + 100
                for worker in workers:
                    worker.join(max(0, deadline - time.monotonic()))
                    self.assertFalse(worker.is_alive(), "Native async checkpoint deadlocked")
                    self.assertEqual(worker.exitcode, 0)
                for rank in range(4):
                    report = json.loads((Path(directory) / f"rank{rank}.json").read_text())
                    self.assertEqual(report["generations"], 3)
                    self.assertTrue(report["matches_sync"])
                    self.assertTrue(report["remote_failure_propagated"])
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(5)


def ec_worker(scheme, rank, ports, directory, exercise_sw=False):
    torch.set_num_threads(1)
    os.environ["LOCAL_WORLD_SIZE"] = "1"
    for name, relative in (
        ("megatron", "megatron"), ("megatron.training", "megatron/training"),
        ("megatron.core", "megatron/core"),
        ("megatron.core.dist_checkpointing", "megatron/core/dist_checkpointing"),
        ("megatron.core.dist_checkpointing.strategies", "megatron/core/dist_checkpointing/strategies"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / relative)]
        sys.modules[name] = package
    display = "BasicEC" if scheme == "basic_ec" else "ECCheck"
    args = types.SimpleNamespace(
        async_save=True, ckpt_format="torch", fp8=None,
        distributed_timeout_minutes=0.25, consumed_train_samples=0,
        **{"use_" + scheme: True},
    )
    sys.modules["megatron.training"].get_args = lambda: args
    shared = load_source("megatron.training.legacy_async_save", "megatron/training/legacy_async_save.py")
    shared.torch = TorchCPUProxy()
    hugepage = types.ModuleType("megatron.core.dist_checkpointing.strategies.hugepage_alloc")
    hugepage.allocate_hugepage_tensor = lambda size, **kwargs: torch.zeros(size, dtype=torch.uint8)
    hugepage.allocate_hugepage_slices = lambda size, count, **kwargs: [
        torch.zeros(size, dtype=torch.uint8) for _ in range(count)
    ]
    hugepage.is_hugepage_cuda_registered = lambda tensor: False
    hugepage.release_hugepage_host_registration = lambda tensor: None
    sys.modules[hugepage.__name__] = hugepage
    load_source("megatron.core.dist_checkpointing.strategies.state_dict_decomposer",
                "megatron/core/dist_checkpointing/strategies/state_dict_decomposer.py")
    load_source("megatron.training.legacy_io_utils", "megatron/training/legacy_io_utils.py")
    module = load_source(f"megatron.core.dist_checkpointing.strategies.{scheme}_manager",
                         f"megatron/core/dist_checkpointing/strategies/{scheme}_manager.py")
    manager_type = module.BasicECManager if scheme == "basic_ec" else module.ECCHECKManager
    manager = manager_type()
    setattr(manager, f"{scheme}_buffer_size", 256)
    setattr(manager, f"{scheme}_data_buffers_count", 4)
    setattr(manager, f"{scheme}_pin_memory", False)
    # CKPT_TEST_RDMA=1 runs the same full save/load assertions over libfabric.
    use_rdma = os.environ.get("CKPT_TEST_RDMA") == "1"
    manager.use_rdma = use_rdma
    # Use the real manager's buffer pools, with foreground transport setup below.
    setattr(manager_type, f"init_{scheme}_if_enabled", lambda self: None)
    native_name = f"{scheme}_native"
    spec = importlib.util.spec_from_file_location(native_name, native_path(scheme))
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    torch.distributed.init_process_group(
        "gloo", rank=rank, world_size=4, init_method=f"tcp://127.0.0.1:{ports[0]}",
        timeout=timedelta(seconds=60),
    )
    async_manager = shared.get_legacy_async_save_manager(display)
    started, release = threading.Event(), threading.Event()
    native = None
    try:
        if scheme == "basic_ec":
            manager.basic_ec_parity_buffers_count = 4
            partners = manager._get_round_robin_ranks(rank, 4)
            native = extension.BasicECNative(
                ["127.0.0.1"] * 3,
                [ports[1 + peer * 3 + channel] for channel, peer in enumerate(partners["send_partners"])],
                ["127.0.0.1"] * 3, ports[1 + rank * 3:1 + (rank + 1) * 3],
                [ports[13 + peer * 3 + channel] for channel, peer in enumerate(partners["send_partners"])],
                ports[13 + rank * 3:13 + (rank + 1) * 3], 2, use_rdma, rank,
            )
        else:
            manager.eccheck_encoding_buffers_count = 8
            peer, partner = manager._get_xor_paired_rank(rank, 4), manager.get_p2p_partner_rank(rank, 4)
            # Only rank 2 receives and rank 3 sends on the recovery-only step6 channel.
            native = extension.ECCHECKNative(
                rank, 4, peer, "127.0.0.1", ports[1 + peer * 3],
                "127.0.0.1", ports[1 + rank * 3],
                "127.0.0.1", ports[2 + partner * 3],
                "127.0.0.1", ports[2 + rank * 3],
                "127.0.0.1" if rank == 3 else "", ports[3 + 2 * 3] if rank == 3 else 0,
                "127.0.0.1" if rank == 2 else "", ports[3 + rank * 3] if rank == 2 else 0,
                use_rdma, rank, partner,
            )
        assert native.async_save_gil_safe()
        setattr(manager, f"_{scheme}_native", native)
        getattr(manager, f"_init_{scheme}_buffers")()
        if exercise_sw:
            exercise_eccheck_sw_transfers(native, manager, rank)
        # Poll on demand instead of a second Python poller thread in this test.
        legacy = load_source(f"megatron.training.{scheme}_legacy", f"megatron/training/{scheme}_legacy.py")
        legacy.torch = TorchCPUProxy()
        save_files = getattr(legacy, f"_save_{scheme}_pt_files")

        def delayed_write(*positional, **kwargs):
            started.set()
            if not release.wait(20):
                raise TimeoutError("Test did not release file writes")
            if rank == 1 and "iter4" in str(kwargs.get("checkpoint_name", "")):
                raise OSError("Injected rank 1 checkpoint write failure")
            return save_files(*positional, **kwargs)

        setattr(legacy, f"_save_{scheme}_pt_files", delayed_write)
        prepare = getattr(legacy, f"prepare_{scheme}_async_save")
        save = getattr(legacy, f"save_{scheme}_legacy_checkpoint")

        def check_pool_ownership():
            manager._poll_and_release_buffers()
            for role in ("data", "encoding", "parity"):
                buffers = getattr(manager, f"{scheme}_{role}_buffers", None)
                if buffers is None:
                    continue
                free_queue = getattr(manager, f"_free_{role}_buffer_queue")
                addresses = list(free_queue.queue)
                assert len(addresses) == len(buffers), (role, len(addresses), len(buffers))
                assert set(addresses) == {buffer.data_ptr() for buffer in buffers}, role

        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(torch.zeros(513 + rank * 17))
        model.register_buffer("running", torch.tensor([0.0]))
        moment, second_moment = torch.zeros_like(model.weight), torch.zeros_like(model.weight)
        tracker = Path(directory) / f"latest_rank{rank}"
        for iteration in range(1, 5):
            with torch.no_grad():
                model.weight.fill_(rank * 10 + iteration)
                model.running.fill_(iteration)
                moment.fill_(iteration * 2)
                second_moment.fill_(iteration * 3)
            args.consumed_train_samples = iteration * 8
            rng = torch.tensor([iteration], dtype=torch.uint8)
            state = {
                "model": model.state_dict(), "iteration": iteration, "args": args,
                "optimizer": {"exp_avg": moment, "exp_avg_sq": second_moment},
                "rng_state": [{"state": rng}], "opt_param_scheduler": {"num_steps": iteration},
            }
            path = Path(directory) / f"iter{iteration}" / f"rank{rank}" / "model_optim_rng.pt"
            request = prepare(state, str(path), model=[model])
            request.add_finalize_fn(lambda iteration=iteration: tracker.write_text(str(iteration)))
            async_manager.schedule(request)
            model.running.add_(100)
            rng.add_(100)
            args.consumed_train_samples += 1
            # Independent training collectives must progress while native save workers run.
            progress = torch.tensor([rank + 1])
            torch.distributed.all_reduce(progress)
            assert progress.item() == 10
            assert started.wait(10), "Save never reached file I/O"
            async_manager.maybe_finalize(blocking=False)
            assert not async_manager.is_empty()
            assert not tracker.exists() or int(tracker.read_text()) == iteration - 1
            with unittest.TestCase().assertRaisesRegex(RuntimeError, "before another save"):
                async_manager.schedule(request)
            release.set()
            if iteration == 4:
                with unittest.TestCase().assertRaisesRegex(RuntimeError, "rank 1 checkpoint write failure"):
                    async_manager.maybe_finalize(blocking=True)
                async_manager._thread.join(20)
                assert not async_manager._thread.is_alive()
                assert int(tracker.read_text()) == 3
                break
            async_manager.maybe_finalize(blocking=True)
            assert int(tracker.read_text()) == iteration
            check_pool_ownership()
            payload = getattr(legacy, f"_load_{scheme}_main_payload_local")(path.parent, rank)
            if scheme == "eccheck":
                payload, error = payload
                assert error is None, error
                restored = legacy._reconstruct_state_dict_from_main_tensor_buffer(payload)
            else:
                restored = legacy._reconstruct_full_state_dict_from_main_tensor_buffer(
                    payload, flat_key_roots=legacy._infer_flat_key_roots(payload),
                )
            assert restored["iteration"] == iteration
            assert restored["args"].consumed_train_samples == iteration * 8
            assert restored["model"]["running"].item() == iteration
            assert restored["rng_state"][0]["state"].item() == iteration
            assert restored["opt_param_scheduler"]["num_steps"] == iteration
            assert torch.all(restored["model"]["weight"] == rank * 10 + iteration)
            assert torch.all(restored["optimizer"]["exp_avg"] == iteration * 2)
            assert torch.all(restored["optimizer"]["exp_avg_sq"] == iteration * 3)
            # Compare payloads against a synchronous save. Pickled RNG tensors
            # may have different storage IDs despite equal state, so compare
            # main tensor bytes and restored metadata instead of pickle bytes.
            model.running.fill_(iteration)
            rng.fill_(iteration)
            args.consumed_train_samples = iteration * 8
            baseline = Path(directory) / f"sync{iteration}" / f"rank{rank}" / "model_optim_rng.pt"
            save(state, str(baseline))
            check_pool_ownership()
            for output in path.parent.glob("*.pt"):
                expected_path = baseline.parent / output.name
                if "_main_" in output.name:
                    expected = getattr(legacy, f"_load_{scheme}_main_payload_local")(baseline.parent, rank)
                    if scheme == "eccheck":
                        expected, error = expected
                        assert error is None, error
                    assert torch.equal(payload["tensor_buffer"], expected["tensor_buffer"])
                    assert repr(payload["tensor_infos"]) == repr(expected["tensor_infos"])
                else:
                    actual_bytes, expected_bytes = output.read_bytes(), expected_path.read_bytes()
                    if actual_bytes != expected_bytes:
                        differences = [(i, a, b) for i, (a, b) in enumerate(zip(actual_bytes, expected_bytes)) if a != b]
                        print("BLOCK MISMATCH", output, "sizes", len(actual_bytes), len(expected_bytes),
                              "differences", differences[:12], flush=True)
                    assert actual_bytes == expected_bytes, output
            release.clear()
            started.clear()
        (Path(directory) / f"rank{rank}.json").write_text(json.dumps({
            "generations": 3, "matches_sync": True, "remote_failure_propagated": True,
        }))
    finally:
        release.set()
        if native is not None:
            manager.cleanup()
            assert manager.preallocated_cpu_buffer is None
            # Explicit cleanup above runs before Python tears down import hooks.
            manager_type.__del__ = lambda self: None
        torch.distributed.destroy_process_group()


def exercise_eccheck_sw_transfers(native, manager, rank):
    """Use the SW P2P API, then let the normal saves reuse these registered pools."""
    registered = manager.eccheck_data_buffers[0]
    temporary = torch.zeros(4096, dtype=torch.uint8)
    cases = (
        (registered, 64, 128),  # A view inside a larger registered pool buffer.
        (registered, 0, 128),   # Exact registered base with a smaller transfer.
        (registered, 0, 256),   # Reuse the complete original registration.
        (temporary, 0, 4096),   # Not pre-registered: registration is temporary.
        (temporary, 0, 4096),   # Reuse after temporary registration cleanup.
        (registered, 0, 0),
    )
    for index, (buffer, offset, size) in enumerate(cases):
        buffer.zero_()
        value = 37 + index
        if rank == 0:
            buffer[offset:offset + size].fill_(value)
        torch.distributed.barrier()
        if rank == 0:
            native.simple_p2p_send(buffer.data_ptr() + offset, size)
        elif rank == 1:
            native.simple_p2p_recv(buffer.data_ptr() + offset, size)
            assert torch.all(buffer[offset:offset + size] == value).item()
            assert torch.all(buffer[:offset] == 0).item()
            assert torch.all(buffer[offset + size:] == 0).item()
        torch.distributed.barrier()


if __name__ == "__main__":
    unittest.main(verbosity=2)
