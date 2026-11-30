"""Single-GPU numerical check for worker submission; no distributed/native setup."""
import ast
import copy
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import patch

import torch

from test_concord_optimizer_overlap import load_worker, ROOT


def load_copy_mapper():
    path = ROOT / 'megatron/core/optimizer/optimizer.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = {'prepare_optimizer_state_h2d_into_existing', '_validate_existing_optimizer_copy',
             'normalize_optimizer_state_param_keys'}
    nodes = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    nodes += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(torch=torch, copy=copy)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), namespace)
    return namespace['prepare_optimizer_state_h2d_into_existing']


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA GPU')
class TestOptimizerOverlapCuda(unittest.TestCase):
    def setUp(self):
        self.device = min(3, torch.cuda.device_count() - 1)
        torch.cuda.set_device(self.device)
        self.api = load_worker(torch.cuda)
        self.runtime = types.SimpleNamespace(optimizer_h2d_load_s=0., optimizer_sync_s=0.)
        self.service = types.SimpleNamespace(runtime=self.runtime)
        self.ready = threading.Event()
        self.finished = []
        self.sources = [torch.full((1024 * 1024,), value, pin_memory=True) for value in (1., 2., 3.)]
        self.master = torch.nn.Parameter(torch.zeros_like(self.sources[0], device='cuda'))
        self.moments = [torch.zeros_like(self.master) for _ in range(2)]
        self.destinations = [self.master, *self.moments]
        self.inner = types.SimpleNamespace(
            param_groups=[{'params': [self.master], 'weight_decay': 0.}],
            state={self.master: {'exp_avg': self.moments[0], 'exp_avg_sq': self.moments[1], 'step': 0}})
        self.optimizer = types.SimpleNamespace(
            optimizer=self.inner, fp32_from_float16_groups=[[self.master]],
            _filter_and_reorder_param_groups=lambda live, saved: saved)
        self.saved = dict(optimizer=dict(
            state={42: dict(exp_avg=self.sources[1], exp_avg_sq=self.sources[2], step=10)},
            param_groups=[dict(params=[42], weight_decay=.1)]),
            fp32_from_fp16_params=[[self.sources[0]]])
        self.api.update(_pending_optimizer_state=self.saved,
                        _concord_hw_optimizer_overlap_enabled=lambda: True,
                        _get_active_concord_recovery_service=lambda: self.service,
                        _prepare_deferred_optimizer_state=self.prepare,
                        _finish_deferred_optimizer_state=self.finish,
                        _log_concord_async_runtime_timing_once=lambda *a: None)
        module = types.ModuleType('megatron.core.optimizer.optimizer')
        module.prepare_optimizer_state_h2d_into_existing = load_copy_mapper()
        self.module = module
        self.patch = patch.dict(sys.modules, {module.__name__: module})
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.addCleanup(self.drain)

    def prepare(self, *args):
        if not self.ready.wait(10):
            raise RuntimeError('prepare timeout')
        return self.saved, .0, False, 3

    def finish(self, *args):
        self.finished.append(True)
        self.api['_pending_optimizer_state'] = None

    def drain(self):
        self.ready.set()
        thread = self.api['_optimizer_prepare_thread']
        if thread is not None:
            thread.join(15)
            self.assertFalse(thread.is_alive())
        torch.cuda.synchronize(self.device)

    def test_ready_worker_restores_values_without_forward_callbacks(self):
        # An already queued write must finish before the worker overwrites it.
        torch.cuda._sleep(20_000_000)
        with torch.no_grad():
            for dst in self.destinations:
                dst.fill_(-1.)
        self.assertTrue(self.api['concord_prepare_optimizer_h2d'](self.optimizer))
        self.ready.set()
        self.assertTrue(self.api['_optimizer_prepare_done'].wait(10))
        self.assertIsNone(self.api['_optimizer_prepare_error'])
        self.assertTrue(self.api['_optimizer_h2d_started'])
        self.assertEqual(self.api['_optimizer_h2d_stream'].device.index, self.device)
        self.assertFalse(self.finished)
        self.assertTrue(self.api['concord_wait_for_optimizer_state'](self.optimizer))
        for actual, expected in zip(self.destinations, self.sources):
            torch.testing.assert_close(actual.cpu(), expected)
        self.assertEqual(self.inner.state[self.master]['step'], 10)
        self.assertEqual(self.inner.param_groups[0]['weight_decay'], .1)
        self.assertEqual(self.finished, [True])
        self.assertIsNone(self.api['_optimizer_h2d_copy_pairs'])

    def test_partial_copy_error_keeps_sources_and_drains_real_stream(self):
        class Broken:
            device = self.master.device
            def copy_(self, *args, **kwargs):
                raise ValueError('injected CUDA submission failure')
        pairs = [(self.moments[0], self.sources[0]), (Broken(), self.sources[1])]
        self.module.prepare_optimizer_state_h2d_into_existing = lambda *a: pairs
        self.assertTrue(self.api['concord_prepare_optimizer_h2d'](self.optimizer))
        self.ready.set()
        self.assertTrue(self.api['_optimizer_prepare_done'].wait(10))
        with self.assertRaisesRegex(RuntimeError, 'H2D submission failed'):
            self.api['concord_wait_for_optimizer_state'](self.optimizer)
        self.assertTrue(self.api['_optimizer_h2d_stream'].query())
        self.assertIs(self.api['_optimizer_h2d_copy_pairs'], pairs)
        self.assertFalse(self.finished)
        torch.testing.assert_close(self.moments[0].cpu(), self.sources[0])


if __name__ == '__main__':
    unittest.main()
