"""CPU checks for opt-in hugepage-backed raw reads and Gemini recovery workspaces."""
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from test_gemini_async_save import ROOT, TorchCPUProxy, load_source


class TestGeminiRecoveryHugepages(unittest.TestCase):
    def setUp(self):
        modules = {}
        for name in ('megatron', 'megatron.training', 'megatron.core',
                     'megatron.core.dist_checkpointing', 'megatron.core.dist_checkpointing.strategies'):
            package = types.ModuleType(name)
            package.__path__ = [str(ROOT / name.replace('.', '/'))]
            modules[name] = package
        self.allocations = []
        def allocate(size, **kwargs):
            value = torch.zeros(size, dtype=torch.uint8)
            self.allocations.append((value, kwargs))
            return value
        hugepage = types.ModuleType('megatron.core.dist_checkpointing.strategies.hugepage_alloc')
        hugepage.allocate_hugepage_tensor = allocate
        hugepage.is_hugepage_cuda_registered = lambda tensor: True
        modules[hugepage.__name__] = hugepage
        network = types.ModuleType('megatron.core.dist_checkpointing.strategies.network_utils')
        network.resolve_ip = lambda *args, **kwargs: '127.0.0.1'
        modules[network.__name__] = network
        self.addCleanup(patch.stopall)
        patch.dict(sys.modules, modules).start()
        patch.dict(os.environ, CKPT_RECOVERY_PREFER_HUGEPAGES='1').start()
        self.io = load_source('megatron.training.legacy_io_utils', 'megatron/training/legacy_io_utils.py')
        self.io.torch = TorchCPUProxy()
        self.io.torch.cuda.is_available = lambda: True
        load_source('megatron.core.dist_checkpointing.strategies.state_dict_decomposer',
                    'megatron/core/dist_checkpointing/strategies/state_dict_decomposer.py')
        self.manager_module = load_source('megatron.core.dist_checkpointing.strategies.gemini_replicas_manager',
            'megatron/core/dist_checkpointing/strategies/gemini_replicas_manager.py')
        self.manager_module.torch = TorchCPUProxy()
        self.manager_module.torch.cuda.is_available = lambda: True

    def test_raw_read_uses_final_hugepage_buffer_and_preserves_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'main.pt')
            data = torch.randint(0, 256, (983,), dtype=torch.uint8)
            self.io.write_raw_checkpoint(path, self.io.MAGIC_GEMINI, {'iteration': 4}, [], data, data.numel())
            with patch.object(self.io.torch, 'empty', side_effect=AssertionError('Unexpected ordinary pinned allocation')):
                restored = self.io.read_raw_checkpoint(path, self.io.MAGIC_GEMINI, pin_tensor_buffer=True)
            self.assertTrue(torch.equal(restored['tensor_buffer'], data))
            self.assertEqual(restored['non_tensor_data']['iteration'], 4)
            self.assertEqual(len(self.allocations), 1)
            self.assertEqual(restored['tensor_buffer'].data_ptr(), self.allocations[0][0].data_ptr())
            self.assertFalse(self.allocations[0][1]['touch_pages'])

    def test_workspace_overrides_torch_preference_and_reuses_registered_storage(self):
        manager = self.manager_module.GeminiReplicasManager()
        manager.use_rdma = True
        registered, unregistered = [], []
        manager.register_buffer = lambda value: registered.append(value.data_ptr())
        manager.unregister_buffer = lambda value: unregistered.append(value.data_ptr())
        with patch.object(self.manager_module.torch, 'empty', side_effect=AssertionError('Unexpected ordinary allocation')):
            first = manager.get_recovery_buffer(('main_recv', 0), 100, prefer_torch_pinned=True)
            second = manager.get_recovery_buffer(('main_recv', 0), 80, prefer_torch_pinned=True)
            grown = manager.get_recovery_buffer(('main_recv', 0), 200, prefer_torch_pinned=True)
        self.assertEqual(first.data_ptr(), second.data_ptr())
        self.assertNotEqual(first.data_ptr(), grown.data_ptr())
        self.assertEqual(registered, [first.data_ptr(), grown.data_ptr()])
        self.assertEqual(unregistered, [first.data_ptr()])

    def test_default_read_allocation_policy_and_flag_validation(self):
        with patch.dict(os.environ, CKPT_RECOVERY_PREFER_HUGEPAGES='0'), \
                patch.object(self.io.torch, 'empty', return_value=torch.zeros(3, dtype=torch.uint8)) as ordinary:
            self.io._allocate_read_buffer(3, pin=True)
            ordinary.assert_called_once_with(3, dtype=torch.uint8, pin_memory=True)
        with patch.dict(os.environ, CKPT_RECOVERY_PREFER_HUGEPAGES='invalid'):
            with self.assertRaises(ValueError):
                self.io._allocate_read_buffer(3, pin=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
