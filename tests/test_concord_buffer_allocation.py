"""CPU checks for lazy exchange buffers and the ordinary stripe allocation path."""
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from test_gemini_async_save import ROOT, TorchCPUProxy, load_source


class TestConcordBufferAllocation(unittest.TestCase):
    def setUp(self):
        modules = {}
        for name in ('megatron', 'megatron.core', 'megatron.core.dist_checkpointing',
                     'megatron.core.dist_checkpointing.strategies'):
            package = types.ModuleType(name)
            package.__path__ = [str(ROOT / name.replace('.', '/'))]
            modules[name] = package
        hugepage = types.ModuleType('megatron.core.dist_checkpointing.strategies.hugepage_alloc')
        self.allocated = []
        def allocate(size, **kwargs):
            self.allocated.append(size)
            return torch.zeros(size, dtype=torch.uint8)
        hugepage.allocate_hugepage_tensor = allocate
        hugepage.allocate_hugepage_slices = lambda size, count, **kwargs: list(allocate(size * count).split(size))
        hugepage.is_hugepage_cuda_registered = lambda _: False
        modules[hugepage.__name__] = hugepage
        network = types.ModuleType('megatron.core.dist_checkpointing.strategies.network_utils')
        network.resolve_ip = lambda *args, **kwargs: '127.0.0.1'
        modules[network.__name__] = network
        self.addCleanup(patch.stopall)
        patch.dict(sys.modules, modules).start()
        patch.dict(os.environ, CONCORD_SAVE_PREFER_TORCH_PINNED='0').start()
        module = load_source('concord_buffer_allocation_test_manager',
                             'megatron/core/dist_checkpointing/strategies/concord_manager.py')
        module.torch = TorchCPUProxy()
        self.manager = module.ConcordManager()
        self.manager.concord_n, self.manager.concord_k, self.manager.concord_m = 4, 2, 2
        self.manager.rank_in_group = 0
        rows = [list(map(int, line.split())) for line in
                (ROOT / 'megatron/core/dist_checkpointing/strategies/poa_n4.txt').read_text().splitlines()
                if line.strip() and not line.startswith('#')]
        role = module.StripeRole
        self.manager.stripe_plans = [module.StripePlan(sid, row,
            role.ENCODER if row[2] == 1 else role.PARITY_TARGET if row[3] == 1 else role.SOURCE,
            row[:2], row[2], row[3], row[2:4],
            0 if row[2] == 1 else 1 if row[3] == 1 else -1) for sid, row in enumerate(rows)]
        self.manager.num_stripes = len(rows)
        self.registrations = []
        self.native = types.SimpleNamespace(set_require_registered_mr=lambda _: None,
            register_buffer=lambda address, size: self.registrations.append((address, size)))

    def test_stripe_path_omits_exchange_storage_and_reuses_buffers(self):
        self.manager._allocate_layer_stripe_bufs(self.native, 0, 4096)
        layer = self.manager.get_layer_stripe_bufs(0)
        self.assertEqual(layer.remote_layer_bufs, {})
        self.assertIsNone(layer.zero_block)
        self.assertEqual(sum(self.allocated), 21 * 4096)
        # The ordinary stripe path still has all three receive slots and P1/P2.
        self.assertEqual(sum(buf is not None for buf in layer.recv_bufs), 3)
        self.assertEqual([sum(buf is not None for buf in row) for row in layer.parity_bufs], [3, 6])
        allocations = len(self.allocated)
        self.manager._allocate_layer_stripe_bufs(self.native, 0, 4096)
        self.assertIs(self.manager.get_layer_stripe_bufs(0), layer)
        self.assertEqual(len(self.allocated), allocations)

    def test_exchange_allocates_once_and_resizes_with_layer(self):
        self.manager._allocate_layer_stripe_bufs(self.native, 0, 4096)
        layer = self.manager.get_layer_stripe_bufs(0)
        self.manager.ensure_layer_exchange_buffers(self.native, 0)
        self.assertEqual(sum(self.allocated), 28 * 4096)
        self.assertEqual({node: buf.numel() for node, buf in layer.remote_layer_bufs.items()},
                         {2: 8192, 3: 8192, 4: 8192})
        self.assertTrue(torch.equal(layer.zero_block, torch.zeros(4096, dtype=torch.uint8)))
        for buffer in [*layer.remote_layer_bufs.values(), layer.zero_block]:
            self.assertIn((buffer.data_ptr(), buffer.numel()), self.registrations)
        counts = len(self.allocated), len(self.registrations)
        self.manager.ensure_layer_exchange_buffers(self.native, 0)
        self.assertEqual((len(self.allocated), len(self.registrations)), counts)
        self.manager._allocate_layer_stripe_bufs(self.native, 0, 8192)
        resized = self.manager.get_layer_stripe_bufs(0)
        self.assertIsNot(resized, layer)
        self.assertIsNone(resized.zero_block)
        self.manager.ensure_layer_exchange_buffers(self.native, 0)
        self.assertEqual(resized.zero_block.numel(), 8192)
        self.assertEqual({buf.numel() for buf in resized.remote_layer_bufs.values()}, {16384})


if __name__ == '__main__':
    unittest.main()
