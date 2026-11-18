"""Real four-process libfabric tests for Gemini and Concord host channels.

Build the native modules, then run on Linux (no GPU allocation required):
  CKPT_RDMA_BACKEND=libfabric FI_PROVIDER='tcp;ofi_rxm' \
    python tests/test_checkpoint_fabric_native.py
Concord's training manager still requires GDR; this tests its native CPU path.
"""
import importlib.util
import multiprocessing
import os
from pathlib import Path
import random
import socket
import threading
import time
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ROOT / "megatron/core/dist_checkpointing/strategies"


def load_native(name):
    path = next(STRATEGIES.glob(name + "*.so"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exchange(send, receive):
    errors = []

    def run(function):
        try:
            function()
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run, args=(receive,))
    thread.start()
    run(send)
    thread.join(45)
    assert not thread.is_alive(), "Native bidirectional exchange hung"
    if errors:
        raise errors[0]


def paused_transfer(native, transfer, barrier, wait_expected=True):
    """Ordinary SOURCE sends must honor nested pauses too, with receives live."""
    native.set_async_save_sends(True)
    native.inc_pause_async_p2p()
    native.inc_pause_async_p2p()
    errors = []
    def run():
        try:
            transfer()
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=run)
    thread.start()
    if wait_expected:
        deadline = time.monotonic() + 10
        while native.get_send_pause_stats()['waiters'] == 0:
            assert thread.is_alive() and time.monotonic() < deadline, errors
            time.sleep(.001)
    barrier.wait(15)
    assert thread.is_alive(), 'Checkpoint payload ignored the pause'
    native.dec_pause_async_p2p()
    barrier.wait(15)
    assert thread.is_alive(), 'Nested training communication resumed sends early'
    native.dec_pause_async_p2p()
    thread.join(45)
    assert not thread.is_alive(), 'Checkpoint payload did not resume'
    if errors:
        raise errors[0]
    stats = native.get_send_pause_stats()
    assert stats['pause_count'] == 0 and stats['chunks'] > 0, stats
    if wait_expected:
        assert stats['wait_s'] > 0, stats


def worker(scheme, rank, base, barrier):
    torch.set_num_threads(1)
    os.environ["CKPT_RDMA_BACKEND"] = "libfabric"
    os.environ.setdefault("FI_PROVIDER", "tcp;ofi_rxm")
    os.environ["CKPT_FABRIC_TIMEOUT_SECONDS"] = "20"
    peer = rank ^ 1
    if scheme == "gemini":
        module = load_native("gemini_replicas_native")
        native = module.GeminiReplicasNative(
            rank, 4, [peer], ["127.0.0.1"], [base + peer * 2],
            "127.0.0.1", base + rank * 2, 1, True, 2,
        )
        barrier.wait(30)
        native.finalize_connections()
        native.start_workers([peer])
        size = 128 * 1024 * 1024 + 173
        source = torch.empty(size, dtype=torch.uint8)
        target = torch.empty_like(source)
        for tensor in (source, target):
            native.register_buffer(tensor.data_ptr(), tensor.numel())
        for generation in range(3):
            source.fill_(rank * 10 + generation)
            target.zero_()
            def transfer():
                native.reset_exchange_state()
                native.submit_recv_buffer(peer, target.data_ptr(), size)
                native.submit_send_buffer(source.data_ptr(), size)
                native.wait_for_exchange_completion()
            if generation == 0:
                paused_transfer(native, transfer, barrier)
            else:
                transfer()
            assert torch.all(target == peer * 10 + generation).item()
            barrier.wait(30)  # Storage is reusable only after every peer finishes.
        for tensor in (source, target):
            native.unregister_buffer(tensor.data_ptr())
        native.stop()
    else:
        if scheme == "concord":
            os.environ["CONCORD_RDMA_LANES_PER_PEER"] = "1"
            # Exercise the existing experimental tagged/prepared protocol too.
            os.environ["CONCORD_ALLOW_UNSAFE_LANE_SHARING"] = "1"
        else:
            os.environ.pop("CONCORD_RDMA_LANES_PER_PEER", None)
        os.environ.pop("CONCORD_SEND_LANES_PER_PEER", None)
        os.environ.pop("CONCORD_RECV_LANES_PER_PEER", None)
        module = load_native("concord_native")
        native = module.ConcordNative(4, 2, 2)
        native.init_rdma(4, rank, base, "127.0.0.1", ["127.0.0.1"] * 4, True)
        block = 24 * 1024 * 1024 + 7
        source = torch.empty(block * 4, dtype=torch.uint8)
        target = torch.empty(block * 3, dtype=torch.uint8)
        for index in range(4):
            source[index * block:(index + 1) * block].fill_(rank * 10 + index)
        for tensor in (source, target):
            native.register_buffer(tensor.data_ptr(), tensor.numel())
        for generation in range(3):
            target.zero_()
            # Sender layout [block2, block0, block3] crosses a 64 MiB message;
            # the receiver uses one contiguous allocation.
            if generation == 1 and scheme == "concord":
                native.prepare_layer_recv_from_peer(peer, target.data_ptr(), target.numel(), generation)
                barrier.wait(30)
                receive = lambda: native.wait_prepared_layer_recv_from_peer(peer, generation)
            else:
                receive = lambda: native.recv_layer_from_peer(
                    peer, target.data_ptr(), target.numel(), generation)
            send = lambda: native.send_layer_blocks_to_peer(
                peer, source.data_ptr(), [2, 0, 3], block, generation)
            def transfer():
                if scheme == "concord_dedicated":
                    # Untagged dedicated lanes have one direction at a time.
                    if rank % 2 == 0:
                        send()
                        receive()
                    else:
                        receive()
                        send()
                else:
                    exchange(send, receive)
            if generation == 0:
                paused_transfer(native, transfer, barrier,
                                wait_expected=scheme != 'concord_dedicated' or rank % 2 == 0)
            else:
                transfer()
            for index, expected in enumerate((2, 0, 3)):
                assert torch.all(target[index * block:(index + 1) * block] == peer * 10 + expected).item()
            barrier.wait(30)
        for tensor in (source, target):
            native.unregister_buffer(tensor.data_ptr())
        native.stop()


def available_base():
    for _ in range(100):
        base = random.SystemRandom().randrange(30000, 55000)
        sockets = []
        try:
            for offset in range(12):
                sock = socket.socket()
                sockets.append(sock)
                sock.bind(("127.0.0.1", base + offset))
            return base
        except OSError:
            pass
        finally:
            for sock in sockets:
                sock.close()
    raise RuntimeError("Cannot reserve native test ports")


def missing_domain():
    os.environ["CKPT_RDMA_BACKEND"] = "libfabric"
    os.environ["FI_PROVIDER"] = "tcp;ofi_rxm"
    os.environ["CKPT_FABRIC_DOMAIN"] = "no-such-checkpoint-domain"
    module = load_native("basic_ec_native")
    try:
        module.BasicECNative(["127.0.0.1"] * 3, [1] * 3,
                             ["127.0.0.1"] * 3, [1] * 3,
                             [1] * 3, [1] * 3, 2, True, 0)
    except RuntimeError as error:
        assert "fabric domain" in str(error), str(error)
        return
    raise AssertionError("Explicit fabric failure silently fell back to ASIO")


class TestNativeFabric(unittest.TestCase):
    def test_explicit_fabric_failure_never_uses_asio(self):
        process = multiprocessing.get_context("spawn").Process(target=missing_domain)
        try:
            process.start()
            process.join(15)
            self.assertFalse(process.is_alive(), "Native init fell back to TCP connection setup")
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.is_alive():
                process.terminate()
                process.join(5)

    def run_case(self, scheme):
        ctx = multiprocessing.get_context("spawn")
        base, barrier = available_base(), ctx.Barrier(4)
        processes = [ctx.Process(target=worker, args=(scheme, rank, base, barrier)) for rank in range(4)]
        try:
            for process in processes:
                process.start()
            deadline = time.monotonic() + 100
            for process in processes:
                process.join(max(0, deadline - time.monotonic()))
                self.assertFalse(process.is_alive(), "Native fabric test hung")
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(5)

    def test_gemini_multichannel_reuse(self):
        self.run_case("gemini")

    def test_concord_scatter_and_prepared_receive(self):
        self.run_case("concord")

    def test_concord_dedicated_channels(self):
        self.run_case("concord_dedicated")


if __name__ == "__main__":
    unittest.main(verbosity=2)
