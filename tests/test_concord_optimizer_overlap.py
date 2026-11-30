"""Exercise the real optimizer worker with deterministic CUDA stream/event doubles."""
import ast
import contextlib
import logging
from pathlib import Path
import sys
import threading
import time
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class Cuda:
    def __init__(self):
        self.local = threading.local()
        self.local.device = 3
        self.local.stream = None
        self.complete = threading.Event()
        self.drain_entered = threading.Event()
        self.wait_entered = threading.Event()
        self.order = []

    def is_available(self):
        return True

    def current_device(self):
        return getattr(self.local, 'device', 0)

    @contextlib.contextmanager
    def device(self, device):
        previous = self.current_device()
        self.local.device = device
        try:
            yield
        finally:
            self.local.device = previous

    def current_stream(self, device=None):
        active = getattr(self.local, 'stream', None)
        return active or types.SimpleNamespace(
            device=self.current_device() if device is None else device,
            wait_event=lambda event: self.order.append('consumer_wait_event'))

    def Event(self, enable_timing=False):
        cuda = self

        class Event:
            def record(self, stream=None):
                self.device = (stream or cuda.current_stream()).device
                cuda.order.append('timed_event' if enable_timing else 'prior_writes_event')

            def synchronize(self):
                cuda.wait_entered.set()
                if not cuda.complete.wait(5):
                    raise RuntimeError('test GPU completion timeout')
                cuda.order.append('gpu_done')

            def elapsed_time(self, end):
                return 25.

        return Event()

    def Stream(self, device):
        cuda = self

        class Stream:
            def __init__(self):
                self.device = device
                assert cuda.current_device() == device

            def wait_event(self, event):
                assert event.device == device
                cuda.order.append('producer_wait_event')

            def synchronize(self):
                cuda.drain_entered.set()
                if not cuda.complete.wait(5):
                    raise RuntimeError('test drain timeout')
                cuda.order.append('drained')

        return Stream()

    @contextlib.contextmanager
    def stream(self, stream):
        previous = getattr(self.local, 'stream', None)
        self.local.stream = stream
        try:
            yield
        finally:
            self.local.stream = previous


class Destination:
    def __init__(self, cuda, fail=False, device=3):
        self.cuda = cuda
        self.device = types.SimpleNamespace(index=device)
        self.fail = fail
        self.calls = []
        self.copied = threading.Event()

    def copy_(self, src, non_blocking=False):
        self.calls.append((threading.get_ident(), self.cuda.current_device(), non_blocking))
        self.cuda.order.append('copy')
        self.copied.set()
        if self.fail:
            raise ValueError('copy submission failure')


def load_worker(cuda):
    """Compile the production functions, leaving the unrelated training stack unloaded."""
    path = ROOT / 'megatron/training/concord_legacy.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = {'concord_prepare_optimizer_h2d', '_submit_concord_optimizer_h2d',
             'concord_start_optimizer_h2d', 'concord_wait_optimizer_h2d',
             'concord_wait_for_optimizer_state', '_ConcordRecoveryService'}
    nodes = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id.startswith('_optimizer_'):
                nodes.append(node)
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id.startswith('_optimizer_') for t in node.targets):
                nodes.append(node)
    namespace = dict(torch=types.SimpleNamespace(cuda=cuda), threading=threading, time=time,
                     logger=logging.getLogger('optimizer-overlap-test'))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), namespace)
    return namespace


class TestOptimizerOverlap(unittest.TestCase):
    def setUp(self):
        self.cuda = Cuda()
        self.api = load_worker(self.cuda)
        self.ready = threading.Event()
        self.preparing = threading.Event()
        self.finished = []
        self.runtime = types.SimpleNamespace(optimizer_h2d_load_s=0., optimizer_sync_s=0.)
        self.service = types.SimpleNamespace(runtime=self.runtime)
        self.destination = Destination(self.cuda)
        self.source = object()
        self.copies = [(self.destination, self.source)]
        self.api.update(_pending_optimizer_state={'saved': True},
                        _concord_hw_optimizer_overlap_enabled=lambda: True,
                        _get_active_concord_recovery_service=lambda: self.service,
                        _reset_concord_parity_completion_timing=lambda: None,
                        _concord_recovery_profile=lambda *a, **k: None,
                        _prepare_deferred_optimizer_state=self.prepare,
                        _finish_deferred_optimizer_state=self.finish,
                        _log_concord_async_runtime_timing_once=lambda *a: None)
        module = types.ModuleType('megatron.core.optimizer.optimizer')
        module.prepare_optimizer_state_h2d_into_existing = lambda *a: self.copies
        self.modules = patch.dict(sys.modules, {module.__name__: module})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.addCleanup(self.drain)

    def prepare(self, *args):
        self.preparing.set()
        if not self.ready.wait(5):
            raise RuntimeError('test prepare timeout')
        return {'saved': True}, .01, False, len(self.copies)

    def finish(self, *args):
        self.assertTrue(self.cuda.complete.is_set())
        self.assertIs(self.api['_optimizer_h2d_copy_pairs'], self.copies)
        self.finished.append(True)
        self.api['_pending_optimizer_state'] = None

    def drain(self):
        self.ready.set()
        self.cuda.complete.set()
        worker = self.api['_optimizer_prepare_thread']
        if worker is not None:
            worker.join(6)
            self.assertFalse(worker.is_alive())

    def start(self):
        result = self.api['concord_prepare_optimizer_h2d'](object())
        self.assertTrue(result)
        self.assertTrue(self.preparing.wait(2))

    def submitted(self):
        self.assertTrue(self.api['_optimizer_prepare_done'].wait(3))
        error = self.api['_optimizer_prepare_error']
        if error is not None:
            raise error

    def test_preparation_finishing_after_last_forward_submits_without_a_probe(self):
        main = threading.get_ident()
        self.start()
        self.assertFalse(self.api['concord_start_optimizer_h2d']())
        self.ready.set()  # No more forward/status calls after this point.
        self.submitted()
        self.assertEqual(self.destination.calls, [(self.api['_optimizer_prepare_thread'].ident, 3, True)])
        self.assertNotEqual(self.destination.calls[0][0], main)
        self.assertLess(self.cuda.order.index('producer_wait_event'), self.cuda.order.index('copy'))
        self.assertTrue(self.api['concord_start_optimizer_h2d']())
        self.assertIs(self.api['_optimizer_h2d_copy_pairs'], self.copies)
        self.assertFalse(self.finished)

    def test_step_waits_for_gpu_completion_and_retains_sources(self):
        self.start()
        self.ready.set()
        self.submitted()
        result, errors = [], []
        def step_gate():
            try:
                with self.cuda.device(3):
                    result.append(self.api['concord_wait_for_optimizer_state'](object()))
            except BaseException as error:
                errors.append(error)
        waiter = threading.Thread(target=step_gate)
        waiter.start()
        self.assertTrue(self.cuda.wait_entered.wait(2))
        self.assertIs(self.api['_optimizer_h2d_copy_pairs'], self.copies)
        self.assertFalse(self.finished)
        self.cuda.complete.set()
        waiter.join(3)
        self.assertFalse(waiter.is_alive())
        self.assertFalse(errors)
        self.assertEqual(result, [True])
        self.assertEqual(self.finished, [True])
        self.assertIsNone(self.api['_optimizer_h2d_copy_pairs'])
        self.assertFalse(self.api['_optimizer_h2d_started'])
        self.assertAlmostEqual(self.runtime.optimizer_h2d_load_s, .025)
        self.assertFalse(self.api['concord_wait_for_optimizer_state'](object()))

    def test_repeated_prepare_and_probes_never_duplicate_submission(self):
        self.start()
        for _ in range(5):
            self.assertTrue(self.api['concord_prepare_optimizer_h2d'](object()))
            self.assertFalse(self.api['concord_start_optimizer_h2d']())
        self.ready.set()
        self.submitted()
        for _ in range(5):
            self.assertTrue(self.api['concord_prepare_optimizer_h2d'](object()))
            self.assertTrue(self.api['concord_start_optimizer_h2d']())
        self.assertEqual(len(self.destination.calls), 1)

    def test_partial_submission_failure_drains_before_publishing_error(self):
        broken = Destination(self.cuda, fail=True)
        self.copies.append((broken, object()))
        self.start()
        self.ready.set()
        self.assertTrue(self.cuda.drain_entered.wait(2))
        self.assertFalse(self.api['_optimizer_prepare_done'].is_set())
        self.assertIs(self.api['_optimizer_h2d_copy_pairs'], self.copies)
        self.cuda.complete.set()
        self.assertTrue(self.api['_optimizer_prepare_done'].wait(2))
        with self.assertRaisesRegex(RuntimeError, 'H2D submission failed') as caught:
            self.api['concord_wait_for_optimizer_state'](object())
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        self.assertIn('drained', self.cuda.order)
        self.assertFalse(self.finished)
        self.assertFalse(self.api['_optimizer_h2d_started'])
        with self.assertRaisesRegex(RuntimeError, 'H2D submission failed'):
            self.api['concord_start_optimizer_h2d']()

    def test_cpu_preparation_error_is_propagated_without_copy(self):
        def fail(*args):
            raise ValueError('decode failure')
        self.api['_prepare_deferred_optimizer_state'] = fail
        self.assertTrue(self.api['concord_prepare_optimizer_h2d'](object()))
        self.assertTrue(self.api['_optimizer_prepare_done'].wait(2))
        with self.assertRaisesRegex(RuntimeError, 'H2D submission failed'):
            self.api['concord_wait_for_optimizer_state'](object())
        self.assertFalse(self.destination.calls)
        with self.assertRaisesRegex(RuntimeError, 'failed before reset'):
            self.api['_ConcordRecoveryService']().reset_for_load('failed')

    def test_thread_start_failure_cannot_leave_a_permanent_wait(self):
        with patch.object(threading.Thread, 'start', side_effect=RuntimeError('thread failure')):
            with self.assertRaisesRegex(RuntimeError, 'thread failure'):
                self.api['concord_prepare_optimizer_h2d'](object())
        self.assertTrue(self.api['_optimizer_prepare_done'].is_set())
        self.assertIsNone(self.api['_optimizer_prepare_thread'])
        with self.assertRaisesRegex(RuntimeError, 'H2D submission failed'):
            self.api['concord_wait_for_optimizer_state'](object())

    def test_disabled_overlap_keeps_the_synchronous_restore_path(self):
        self.api['_concord_hw_optimizer_overlap_enabled'] = lambda: False
        calls = []
        self.api['_prepare_deferred_optimizer_state'] = lambda *a: ({'saved': True}, 0., False, 1)
        self.api['_finish_deferred_optimizer_state'] = lambda *a: calls.append('finish')
        self.cuda.synchronize = lambda: calls.append('synchronize')
        optimizer = types.SimpleNamespace(load_state_dict=lambda value: calls.append(value))
        self.assertFalse(self.api['concord_prepare_optimizer_h2d'](optimizer))
        self.assertTrue(self.api['concord_wait_for_optimizer_state'](optimizer))
        self.assertEqual(calls, [{'saved': True}, 'synchronize', 'finish'])
        self.assertIsNone(self.api['_optimizer_prepare_thread'])

    def test_wrong_device_is_rejected_before_any_copy(self):
        self.destination.device.index = 0
        self.start()
        self.ready.set()
        self.assertTrue(self.api['_optimizer_prepare_done'].wait(2))
        with self.assertRaisesRegex(RuntimeError, 'H2D submission failed'):
            self.api['concord_wait_for_optimizer_state'](object())
        self.assertIn('another CUDA device', str(self.api['_optimizer_prepare_error']))
        self.assertFalse(self.destination.calls)

    def test_reset_rejects_unfinished_worker_and_inflight_gpu_then_allows_next_generation(self):
        service = self.api['_ConcordRecoveryService']()
        self.start()
        with self.assertRaisesRegex(RuntimeError, 'submission thread is still running'):
            service.reset_for_load('failed')
        self.ready.set()
        self.submitted()
        self.api['_optimizer_prepare_thread'].join(2)
        with self.assertRaisesRegex(RuntimeError, 'H2D is finalized'):
            service.reset_for_load('failed')
        self.cuda.complete.set()
        self.assertTrue(self.api['concord_wait_for_optimizer_state'](object()))
        service.reset_for_load('failed')
        self.assertFalse(self.api['_optimizer_prepare_done'].is_set())
        self.assertIsNone(self.api['_optimizer_prepare_thread'])
        self.api['_pending_optimizer_state'] = {'saved': True}
        self.start()
        self.submitted()
        self.assertTrue(self.api['concord_wait_for_optimizer_state'](object()))
        self.assertEqual(len(self.destination.calls), 2)


if __name__ == '__main__':
    unittest.main()
