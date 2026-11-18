"""Exercise the real save-entry predicate without importing the CUDA training stack."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


SOURCE = Path(__file__).resolve().parents[1] / 'megatron/training/checkpointing.py'
TREE = ast.parse(SOURCE.read_text(encoding='utf-8'))
SAVE = next(node for node in TREE.body if isinstance(node, ast.FunctionDef)
            and node.name == 'save_checkpoint')
# Locate the branch that builds state_dict, not subsequent finalization guards.
GUARD = next(node.test for node in SAVE.body if isinstance(node, ast.If)
             and any(isinstance(child, ast.Call)
                     and isinstance(child.func, ast.Name)
                     and child.func.id == 'generate_state_dict'
                     for child in ast.walk(node)))
PREDICATE = compile(ast.Expression(GUARD), str(SOURCE), 'eval')


def participates(dp_rank, replica_save, asynchronous=False, checkpoint_type='legacy', initialized=True):
    return eval(PREDICATE, {
        'torch': SimpleNamespace(distributed=SimpleNamespace(is_initialized=lambda: initialized)),
        'mpu': SimpleNamespace(get_expert_data_parallel_rank=lambda: dp_rank),
        'CheckpointType': SimpleNamespace(LEGACY='legacy'),
        'ckpt_type': checkpoint_type,
        'ec_legacy_checkpointing': replica_save,
        'legacy_async_save': replica_save and asynchronous,
    })


class TestCheckpointSaveParticipation(unittest.TestCase):
    def test_replica_save_includes_all_data_parallel_ranks(self):
        # Missing DP ranks caused world metadata all-gather vs barrier mismatch
        # in the synchronous 4-node/16-GPU Gemini experiment.
        for asynchronous in [False, True]:
            for rank in range(4):
                with self.subTest(asynchronous=asynchronous, dp_rank=rank):
                    self.assertTrue(participates(rank, True, asynchronous))

    def test_ordinary_legacy_files_keep_deduplicated_writers(self):
        self.assertTrue(participates(0, False))
        for rank in range(1, 4):
            self.assertFalse(participates(rank, False))

    def test_sharded_or_single_process_saves_still_participate(self):
        self.assertTrue(participates(3, False, checkpoint_type='global'))
        self.assertTrue(participates(3, False, initialized=False))


if __name__ == '__main__':
    unittest.main(verbosity=2)
