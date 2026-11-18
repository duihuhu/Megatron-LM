"""Concord-compatible PP pause scope, without CUDA or Megatron imports."""
import ast
import importlib.util
from pathlib import Path
import sys
import time
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Native:
    def __init__(self):
        self.count = 0
    def inc_pause_async_p2p(self):
        self.count += 1
    def dec_pause_async_p2p(self):
        self.count -= 1


def load():
    spec = importlib.util.spec_from_file_location('checkpoint_communication_test',
        ROOT / 'megatron/core/checkpoint_communication.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestCheckpointCommunication(unittest.TestCase):
    def test_nested_leases_keep_the_original_native_owner(self):
        module = load()
        first, second = Native(), Native()
        module._active_native = lambda: first
        a, b = module.pause_checkpoint_sends(), module.pause_checkpoint_sends()
        self.assertEqual(first.count, 2)
        module._active_native = lambda: second
        a.release()
        self.assertEqual(first.count, 1)
        b.release()
        b.release()
        self.assertEqual((first.count, second.count), (0, 0))

    def communicate(self, *, wait=True, batch=False, fail=None):
        # Execute the actual PP function, stubbing only NCCL and topology.
        # Removing annotations/decorators avoids importing the training stack.
        tree = ast.parse((ROOT / 'megatron/core/pipeline_parallel/p2p_communication.py').read_text(encoding='utf-8'))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == '_communicate')
        function.decorator_list, function.returns = [], None
        for argument in function.args.args + function.args.kwonlyargs:
            argument.annotation = None
        module, native = load(), Native()
        called = []
        def work_wait():
            self.assertEqual(native.count, 1)
            called.append('wait')
            if fail == 'wait':
                raise OSError('failed PP wait')
        work = types.SimpleNamespace(wait=work_wait)
        def p2p(**kwargs):
            self.assertEqual(native.count, 1)
            called.append('submit')
            if fail == 'submit':
                raise OSError('failed PP submit')
            return [work] if batch else {'send_next': work}
        def sync():
            # Concord's existing optional batch sync remains after the pause.
            self.assertEqual(native.count, 0)
            called.append('existing_batch_sync')
        namespace = {
            'torch': types.SimpleNamespace(
                distributed=types.SimpleNamespace(is_initialized=lambda: False),
                cuda=types.SimpleNamespace(synchronize=sync)),
            'time': time, '_concord_async_parity_debug_enabled': lambda: False,
            '_p2p_ops': p2p, '_batched_p2p_ops': p2p,
            'get_pipeline_model_parallel_group': lambda: None,
            'get_pipeline_model_parallel_next_rank': lambda: 1,
            'get_pipeline_model_parallel_prev_rank': lambda: 1,
            'pause_checkpoint_sends': lambda: module.PauseLease(native),
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<PP pause regression>', 'exec'), namespace)
        config = types.SimpleNamespace(variable_seq_lengths=False, use_ring_exchange_p2p=False,
                                       batch_p2p_comm=batch, batch_p2p_sync=batch)
        try:
            result = namespace['_communicate'](tensor_send_next=object(), tensor_send_prev=None,
                                                recv_prev=False, recv_next=False,
                                                tensor_shape=(1,), config=config, wait_on_reqs=wait)
        finally:
            self.assertEqual(native.count, 0)
        return result, work, called

    def test_blocking_pp_pauses_through_its_existing_wait(self):
        result, _, called = self.communicate(wait=True)
        self.assertEqual(called, ['submit', 'wait'])
        self.assertIsNone(result[2])

    def test_deferred_pp_resumes_after_submission_without_waiting(self):
        result, work, called = self.communicate(wait=False)
        self.assertEqual(called, ['submit'])
        self.assertIs(result[2]['send_next'], work)

    def test_batch_pp_preserves_original_sync_order_and_work_handles(self):
        result, work, called = self.communicate(batch=True)
        self.assertEqual(called, ['submit', 'existing_batch_sync'])
        self.assertIs(result[2][0], work)

    def test_submit_and_wait_failures_release_the_pause(self):
        for failure in ['submit', 'wait']:
            with self.subTest(failure=failure), self.assertRaisesRegex(OSError, 'failed PP'):
                self.communicate(fail=failure)

    def test_no_extra_dp_shape_or_completion_monitor_hooks(self):
        dp = (ROOT / 'megatron/core/distributed/param_and_grad_buffer.py').read_text(encoding='utf-8')
        self.assertNotIn('pause_checkpoint_sends', dp)
        pp = ast.parse((ROOT / 'megatron/core/pipeline_parallel/p2p_communication.py').read_text(encoding='utf-8'))
        shapes = next(node for node in pp.body if isinstance(node, ast.FunctionDef)
                      and node.name == '_communicate_shapes')
        self.assertNotIn('pause_checkpoint_sends', ast.unparse(shapes))
        module = load()
        self.assertFalse(hasattr(module, '_monitor'))

    def test_selector_gemini_concord_and_unrelated_schemes(self):
        module, native = load(), Native()
        args = types.SimpleNamespace()
        training = types.ModuleType('megatron.training')
        training.get_args = lambda: args
        gemini = types.ModuleType('megatron.core.dist_checkpointing.strategies.gemini_replicas_manager')
        gemini.GeminiReplicasManager = lambda: types.SimpleNamespace(get_native_module=lambda: native)
        concord = types.ModuleType('megatron.core.dist_checkpointing.strategies.concord_manager')
        concord.ConcordManager = lambda: types.SimpleNamespace(get_native=lambda: native)
        with patch.dict(sys.modules, {training.__name__: training, gemini.__name__: gemini,
                                      concord.__name__: concord}):
            for flag in ['use_gemini_replicas', 'use_concord']:
                args = types.SimpleNamespace(async_save=True, async_save_communication_priority=True,
                                             **{flag: True})
                self.assertIs(module._active_native(), native)
                args.async_save_communication_priority = False
                self.assertIsNone(module._active_native())
                args.async_save_communication_priority, args.async_save = True, False
                self.assertIsNone(module._active_native())
            args = types.SimpleNamespace(use_concord=True, concord_async_parity=True)
            self.assertIs(module._active_native(), native)
            args = types.SimpleNamespace(use_basic_ec=True, async_save=True)
            self.assertIsNone(module._active_native())


if __name__ == '__main__':
    unittest.main(verbosity=2)
