"""CPU Concord async tests; native RDMA/CUDA is emulated, file code is real.

Run: python tests/test_concord_async_save.py
The four-process test runs the real stripe save path, waits on aggregate P2,
reloads SOURCE files, and checks two-data-erasure recovery from P1/P2 files.
"""

import ctypes
import json
import multiprocessing
import os
import socket
import struct
import sys
import tempfile
import threading
import types
import unittest
from datetime import timedelta
from pathlib import Path

import torch

from test_gemini_async_save import ROOT, TorchCPUProxy, load_source

core = load_source("concord_async_test_core", "megatron/training/legacy_async_save.py")
POA_PATH = ROOT / "megatron/core/dist_checkpointing/strategies/poa_n4.txt"


def poa_rows():
    return [list(map(int, line.split())) for line in POA_PATH.read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def gf_multiply(data, factor):
    value = data.to(torch.int16)
    product = torch.zeros_like(value)
    for _ in range(8):
        if factor & 1:
            product ^= value
        value = ((value << 1) ^ ((value >> 7) * 0x11D)) & 0xFF
        factor >>= 1
    return product.to(torch.uint8)


def read_shard(path):
    payload = path.read_bytes()
    magic, sid, role, parity_index, size, block_size = struct.unpack("<4sIIIQQ", payload[:32])
    assert magic == b"CNBK" and len(payload) == 32 + size
    return torch.frombuffer(bytearray(payload[32:]), dtype=torch.uint8), block_size, role


class TestConcordAsyncSave(unittest.TestCase):
    def test_configuration_requires_complete_p2_and_stable_parameters(self):
        args = types.SimpleNamespace(
            async_save=True, use_concord=True, ckpt_format="torch", fp8=None,
            concord_async_parity=False,
        )
        core.validate_legacy_async_save(args)
        args.concord_async_parity = True
        with self.assertRaisesRegex(ValueError, "includes P2"):
            core.validate_legacy_async_save(args)
        args.concord_async_parity = False
        args.fp8 = "hybrid"
        with self.assertRaisesRegex(ValueError, "FP8"):
            core.validate_legacy_async_save(args)

    def test_schemes_have_independent_request_owners(self):
        concord = core.get_legacy_async_save_manager("Concord")
        gemini = core.get_legacy_async_save_manager("Gemini")
        self.assertIsNot(concord, gemini)
        release = threading.Event()
        concord.schedule(core.LegacyAsyncSaveRequest(lambda: release.wait(5), 1, "Concord"))
        try:
            self.assertTrue(gemini.is_empty())
            self.assertFalse(core.legacy_async_saves_empty())
        finally:
            release.set()
            concord.close()
        self.assertTrue(core.legacy_async_saves_empty())

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo is required")
    def test_four_rank_complete_save_recovery_and_p2_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            ctx = multiprocessing.get_context("spawn")
            workers = [ctx.Process(target=concord_worker, args=(rank, port, directory))
                       for rank in range(4)]
            try:
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(75)
                    self.assertFalse(worker.is_alive(), "Concord async save deadlocked")
                    self.assertEqual(worker.exitcode, 0)
                for rank in range(4):
                    report = json.loads((Path(directory) / f"rank{rank}.json").read_text())
                    self.assertEqual(report["generations"], 3)
                    self.assertTrue(report["p2_failure_propagated"])

                # Recover both data erasures using only the two parity holders.
                # inverse(3) in GF(2^8), computed independently by exponentiation.
                inverse3 = torch.tensor([1], dtype=torch.uint8)
                for _ in range(254):
                    inverse3 = gf_multiply(inverse3, 3)
                for iteration in range(1, 4):
                    base = Path(directory) / f"iter{iteration}"
                    for layer in ("layer_common", "layer_0", "layer_1"):
                        for sid, row in enumerate(poa_rows()):
                            p1, size, role1 = read_shard(
                                base / f"rank{row[2]-1}" / layer / f"stripe_{sid}"
                                / f"concord_shard_rank{row[2]-1}_p0.pt"
                            )
                            p2, size2, role2 = read_shard(
                                base / f"rank{row[3]-1}" / layer / f"stripe_{sid}"
                                / f"concord_shard_rank{row[3]-1}_p1.pt"
                            )
                            self.assertEqual((size2, role1, role2), (size, 1, 2))
                            expected = []
                            for node in row[:2]:
                                source = (base / f"rank{node-1}" / layer / f"stripe_{sid}"
                                          / f"concord_shard_rank{node-1}.pt")
                                expected.append(read_shard(source)[0] if source.exists()
                                                else torch.zeros(size, dtype=torch.uint8))
                            second = gf_multiply(p1 ^ p2, inverse3.item())
                            first = p1 ^ second
                            self.assertTrue(torch.equal(first, expected[0]))
                            self.assertTrue(torch.equal(second, expected[1]))
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(5)


def concord_worker(rank, port, directory):
    torch.set_num_threads(1)
    os.environ["LOCAL_WORLD_SIZE"] = "1"
    os.environ["CONCORD_LAYER_STREAM_ENCODE"] = "0"
    os.environ["CONCORD_LAYER_EXCHANGE_CHUNK_MB"] = "32"
    os.environ["CONCORD_LAYER_EXCHANGE_LANES"] = "4"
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
        async_save=True, use_concord=True, ckpt_format="torch", fp8=None,
        async_save_communication_priority=True,
        concord_async_parity=False, concord_gdr=False, concord_debug=False,
        concord_layer_exchange_encode=False, distributed_timeout_minutes=1,
        consumed_train_samples=0,
    )
    sys.modules["megatron.training"].get_args = lambda: args
    shared = load_source("megatron.training.legacy_async_save", "megatron/training/legacy_async_save.py")
    load_source("megatron.core.dist_checkpointing.strategies.state_dict_decomposer",
                "megatron/core/dist_checkpointing/strategies/state_dict_decomposer.py")
    io = load_source("megatron.training.legacy_io_utils", "megatron/training/legacy_io_utils.py")
    hugepage = types.ModuleType("megatron.core.dist_checkpointing.strategies.hugepage_alloc")
    hugepage.allocate_hugepage_tensor = lambda size, **kwargs: torch.zeros(size, dtype=torch.uint8)
    hugepage.allocate_hugepage_slices = lambda *args, **kwargs: None
    hugepage.is_hugepage_cuda_registered = lambda tensor: False
    sys.modules[hugepage.__name__] = hugepage
    network = types.ModuleType("megatron.core.dist_checkpointing.strategies.network_utils")
    network.resolve_ip = lambda *args, **kwargs: "127.0.0.1"
    sys.modules[network.__name__] = network
    manager_module = load_source(
        "megatron.core.dist_checkpointing.strategies.concord_manager",
        "megatron/core/dist_checkpointing/strategies/concord_manager.py",
    )
    async_manager = shared.get_legacy_async_save_manager("Concord")
    release_p2, p2_started = threading.Event(), threading.Event()
    rows = poa_rows()
    role_type = manager_module.StripeRole

    class Native:
        fail_p2 = False

        def set_async_save_sends(self, enabled):
            self.async_sends = enabled

        def __init__(self):
            self.owners = []

        @staticmethod
        def async_save_gil_safe():
            return True

        def n(self):
            return 4

        group_size = n

        def k(self):
            return 2

        def m(self):
            return 2

        def num_stripes(self):
            return len(rows)

        def path(self):
            return str(POA_PATH)

        def set_debug(self, debug):
            pass

        def start_mirror_worker(self):
            pass

        def wait_mirror_completion(self):
            pass

        def register_buffer(self, *args):
            pass

        def view(self, address, size):
            array = (ctypes.c_uint8 * size).from_address(address)
            tensor = torch.frombuffer(array, dtype=torch.uint8)
            self.owners.extend([array, tensor])
            return tensor

        def reset_layer(self):
            self.works, self.owners, self.encodes = [], [], []

        def submit_source(self, sid, address, mirror, size):
            tensor = self.view(address, size)
            self.view(mirror, size).copy_(tensor)
            self.works.append(torch.distributed.isend(
                tensor, dst=rows[sid][2]-1, tag=sid, group=async_manager.save_group,
            ))

        def submit_enc_recv(self, sid, recv, p1, p2, size, mask):
            self.view(recv, 2*size).zero_()
            for index, node in enumerate(rows[sid][:2]):
                if mask[index]:
                    self.works.append(torch.distributed.irecv(
                        self.view(recv + index*size, size), src=node-1, tag=sid,
                        group=async_manager.save_group,
                    ))
            self.encodes.append((recv, p1, p2, size))

        def wait_encode_only(self):
            for work in self.works:
                work.wait(timedelta(seconds=30))
            for recv, p1, p2, size in self.encodes:
                first, second = self.view(recv, size), self.view(recv+size, size)
                self.view(p1, size).copy_(first ^ second)
                self.view(p2, size).copy_(first ^ gf_multiply(second, 2))

        def send_layer_to_peer(self, peer, address, size, task_id, lane):
            work = torch.distributed.isend(
                self.view(address, size), dst=peer, tag=task_id, group=async_manager.save_group,
            )
            work.wait(timedelta(seconds=30))

        def recv_layer_from_peer(self, peer, address, size, task_id, lane):
            work = torch.distributed.irecv(
                self.view(address, size), src=peer, tag=task_id, group=async_manager.save_group,
            )
            work.wait(timedelta(seconds=30))
            return size

        def encode_layer_stripes(self, stripes, data, p1, p2, size):
            self.encode_layer_stripes_batch(stripes, data, p1, p2, [size]*len(stripes))

        def encode_layer_stripes_batch(self, stripes, data, p1, p2, sizes):
            for index, size in enumerate(sizes):
                first = self.view(data[index*2], size)
                second = self.view(data[index*2+1], size)
                self.view(p1[index], size).copy_(first ^ second)
                self.view(p2[index], size).copy_(first ^ gf_multiply(second, 2))

        def encode_layer_stripes_generic_batch(self, stripes, data, parity, sizes):
            self.encode_layer_stripes_batch(stripes, data, parity[::2], parity[1::2], sizes)

        def get_parity_route(self, sid, parity_index):
            assert parity_index == 1
            return self.get_p2_route(sid)

        def get_p2_route(self, sid):
            row = rows[sid]
            if rank == row[2]-1:
                return (int(role_type.ENCODER), row[3]-1, sid)
            if rank == row[3]-1:
                return (int(role_type.PARITY_TARGET), row[2]-1, sid)
            return (int(role_type.SOURCE), -1, sid)

        def submit_aggregate_p2(self, sends, receives, generation):
            self.p2_works = []
            for peer, lane, segments in sends:
                for address, size in segments:
                    self.p2_works.append(torch.distributed.isend(
                        self.view(address, size), dst=peer, tag=1000+lane,
                        group=async_manager.save_group,
                    ))
            for peer, lane, segments in receives:
                for address, size in segments:
                    self.p2_works.append(torch.distributed.irecv(
                        self.view(address, size), src=peer, tag=1000+lane,
                        group=async_manager.save_group,
                    ))
            p2_started.set()
            return len(sends), len(receives)

        def wait_aggregate_p2(self, timeout):
            if not release_p2.wait(20):
                raise TimeoutError("Test did not release P2")
            for work in self.p2_works:
                work.wait(timedelta(seconds=30))
            if self.fail_p2:
                raise OSError("P2 transfer failed")

    native = Native()
    base_manager = manager_module.ConcordManager

    class CPUManager(base_manager):
        _instance = None

        def __init__(self):
            if getattr(self, "test_initialized", False):
                return
            super().__init__()
            self.test_initialized = True
            self._concord_native = native
            self.concord_n = 4
            self.concord_k = self.concord_m = 2
            self.concord_table_path = str(POA_PATH)
            self.group_id, self.rank_in_group = 0, rank
            self.group_layout = {"mode": 1, "ranks_per_node": 1, "clusters": 1, "num_groups": 1}
            self.group_member_ranks = list(range(4))
            self.node_slot_to_global_rank = {node+1: node for node in range(4)}
            self.num_stripes = len(rows)
            self.stripe_plans = []
            for sid, row in enumerate(rows):
                role = (role_type.ENCODER if rank+1 == row[2] else
                        role_type.PARITY_TARGET if rank+1 == row[3] else role_type.SOURCE)
                self.stripe_plans.append(manager_module.StripePlan(
                    sid, row, role, row[:2], row[2], row[3],
                    parity_owner_node_ids=row[2:4],
                    parity_index=0 if role == role_type.ENCODER else (
                        1 if role == role_type.PARITY_TARGET else -1
                    ),
                ))

        def init_concord_if_enabled(self):
            pass

        def _allocate_layer_stripe_bufs(self, native, layer, size):
            receives, p1s, p2s = [], [], []
            for plan in self.stripe_plans:
                encoder = plan.role == role_type.ENCODER
                parity = plan.role == role_type.PARITY_TARGET
                receives.append(torch.zeros(2*size, dtype=torch.uint8) if encoder else None)
                p1s.append(torch.zeros(size, dtype=torch.uint8) if encoder else None)
                p2s.append(torch.zeros(size, dtype=torch.uint8) if encoder or parity else None)
            self.layer_stripe_bufs[layer] = manager_module.LayerStripeBufs(
                torch.zeros(6*size, dtype=torch.uint8), torch.zeros(6*size, dtype=torch.uint8),
                receives, [p1s, p2s],
                remote_layer_bufs={node: torch.zeros(6*size, dtype=torch.uint8)
                                   for node in range(1, 5) if node != rank+1},
                zero_block=torch.zeros(size, dtype=torch.uint8),
            )

    manager_module.ConcordManager = CPUManager
    concord = load_source("megatron.training.concord_legacy", "megatron/training/concord_legacy.py")
    concord.torch = TorchCPUProxy()

    def compile_load_plans(poa_path, rank_in_group, k, m):
        assert Path(poa_path) == POA_PATH and rank_in_group == rank and (k, m) == (2, 2)
        return CPUManager().stripe_plans

    concord._compile_stripe_plans_for_load = compile_load_plans

    def no_detached_p2(*args, **kwargs):
        raise AssertionError("Whole async save must not launch a detached P2 writer")

    concord._start_async_aggregate_parity_writer = no_detached_p2
    torch.distributed.init_process_group(
        "gloo", rank=rank, world_size=4, init_method=f"tcp://127.0.0.1:{port}",
        timeout=timedelta(seconds=35),
    )
    try:
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Linear(3, 1, bias=False) for _ in range(2)])
        model.register_buffer("running", torch.tensor([0.0]))
        moment, second_moment = torch.zeros(6), torch.zeros(6)
        tracker = Path(directory) / f"latest_rank{rank}"
        for iteration in range(1, 5):
            # Exercise the baseline stripe path and the launchers' layer-exchange
            # path, including its collective configuration checks and workers.
            args.concord_layer_exchange_encode = iteration >= 2
            os.environ["CONCORD_LAYER_STREAM_ENCODE"] = "1" if iteration >= 3 else "0"
            with torch.no_grad():
                for layer in model.layers:
                    layer.weight.fill_(rank*10 + iteration)
                model.running.fill_(iteration)
                moment.fill_(iteration*2)
                second_moment.fill_(iteration*3)
            args.consumed_train_samples = iteration*8
            rng = torch.tensor([iteration], dtype=torch.uint8)
            state = {
                "model": model.state_dict(),
                "optimizer": {"exp_avg": moment, "exp_avg_sq": second_moment},
                "iteration": iteration, "args": args, "rng_state": [{"state": rng}],
                "opt_param_scheduler": {"num_steps": iteration},
            }
            path = Path(directory) / f"iter{iteration}" / f"rank{rank}" / "model_optim_rng.pt"
            native.fail_p2 = iteration == 4
            request = concord.prepare_concord_async_save(state, str(path), model=[model])
            request.add_finalize_fn(lambda iteration=iteration: tracker.write_text(str(iteration)))
            async_manager.schedule(request)
            model.running.add_(100)
            rng.add_(100)
            args.consumed_train_samples += 1
            progress = torch.tensor([rank+1])
            torch.distributed.all_reduce(progress)
            assert progress.item() == 10
            reached_p2 = p2_started.wait(10)
            async_manager.maybe_finalize(blocking=False)
            assert reached_p2, "Save never reached P2"
            assert not tracker.exists() or int(tracker.read_text()) == iteration-1
            assert not async_manager.is_empty()
            release_p2.set()
            if iteration == 4:
                try:
                    async_manager.maybe_finalize(blocking=True)
                    raise AssertionError("P2 failure was not propagated")
                except RuntimeError as exc:
                    assert "P2 transfer failed" in str(exc)
                async_manager._thread.join(10)
                assert int(tracker.read_text()) == 3
                break
            async_manager.maybe_finalize(blocking=True)
            release_p2.clear()
            p2_started.clear()
            assert int(tracker.read_text()) == iteration
            main = io.read_raw_checkpoint_metadata(
                str(path.parent / f"concord_main_rank{rank}.pt"), io.MAGIC_CONCORD,
            )
            restored = concord._assemble_state_dict_from_local_blocks(
                str(path), main_payload=main, teardown_native=False,
            )
            assert restored["iteration"] == iteration
            assert restored["args"].consumed_train_samples == iteration*8
            assert restored["opt_param_scheduler"]["num_steps"] == iteration
            assert restored["model"]["running"].item() == iteration
            assert restored["rng_state"][0]["state"].item() == iteration
            assert torch.all(restored["optimizer"]["exp_avg"] == iteration*2)
            assert torch.all(restored["optimizer"]["exp_avg_sq"] == iteration*3)
            for key in ("layers.0.weight", "layers.1.weight"):
                assert torch.all(restored["model"][key] == rank*10 + iteration)
            assert concord._async_aggregate_parity_writer_thread is None
        (Path(directory) / f"rank{rank}.json").write_text(json.dumps({
            "generations": 3, "p2_failure_propagated": True,
        }))
    finally:
        release_p2.set()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    unittest.main(verbosity=2)
