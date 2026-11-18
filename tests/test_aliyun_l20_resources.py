"""Memory accounting must exclude checkpoint mappings, not runtime shared buffers."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1] / 'pre-tests/gpt2/aliyun_l20'
sys.path.insert(0, str(HERE))
from resources import MemorySampler, parse_memory, summarize_memory, summarize_hardware


class TestResources(unittest.TestCase):
    def test_checkpoint_path_filter_keeps_other_shmem_and_hugepages(self):
        memory = '''1000-2000 rw-p 00000000 00:00 0
Pss: 100 kB
Private_Hugetlb: 2048 kB
2000-3000 rw-s 00000000 00:01 10 /dev/shm/run/iter_0000005/model.pt
Pss: 900 kB
3000-4000 rw-s 00000000 00:01 11 /dev/shm/torch_ipc
Pss: 50 kB
4000-5000 rw-s 00000000 00:01 12 /dev/shm/run-other/model.pt
Pss: 70 kB
'''
        values = parse_memory(memory, '/dev/shm/run')
        self.assertEqual(values['Pss'], 220 * 1024)
        self.assertEqual(values['Private_Hugetlb'], 2048 * 1024)

    def test_sampler_sums_simultaneous_rank_memory_and_validates_pid_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'metrics').mkdir()
            for rank, pss in [(0, 100), (1, 300)]:
                pid = 500 + rank
                (root / 'metrics' / f'rank-{rank:03d}.process.json').write_text(json.dumps(
                    {'pid': pid, 'rank': rank, 'start_ticks': 123}))
                process = root / 'proc' / str(pid)
                process.mkdir(parents=True)
                (process / 'stat').write_text(f'{pid} (name with ) space) S ' + ' '.join(['0'] * 18 + ['123'] + ['0'] * 10))
                (process / 'maps').write_text('1000-2000 rw-p 00000000 00:00 0\n')
                (process / 'smaps_rollup').write_text(f'Pss: {pss} kB\nPrivate_Hugetlb: 2048 kB\nShared_Hugetlb: 0 kB\n')
            sampler = MemorySampler(root, '/dev/shm/output', 2, proc=root / 'proc')
            sample = sampler.sample()
            self.assertTrue(sample['complete'])
            self.assertEqual(sample['resident_bytes'], (400 + 4096) * 1024)
            stale = root / 'metrics/rank-001.process.json'
            value = json.loads(stale.read_text())
            value['start_ticks'] = 124
            stale.write_text(json.dumps(value))
            self.assertFalse(sampler.sample()['complete'])

    def test_peak_is_before_write_and_not_sum_of_individual_rank_peaks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'node-0').mkdir()
            records = {rank: {'node': 'node-0', 'rank': rank, 'records': [
                {'event': 'save_service', 'write_to_disk': True, 'start': 5.0}]} for rank in (0, 1)}
            samples = [{'complete': True, 'ranks': [0, 1], 'time': t, 'resident_bytes': size,
                        'sample_duration_s': .001, 'shared_hugetlb_unsupported': False}
                       for t, size in [(1, 400), (2, 500), (6, 9999)]]
            samples.append({'complete': True, 'ranks': [0, 1], 'time': 4.999,
                            'resident_bytes': 8000, 'sample_duration_s': .002,
                            'shared_hugetlb_unsupported': False})
            (root / 'node-0/resources.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in samples))
            result = summarize_memory(root, records)
            self.assertEqual(result['worst_node_peak_before_write_bytes'], 500)
            self.assertEqual(result['nodes']['node-0']['peak_whole_run_bytes'], 9999)

    def test_hardware_requires_all_cycles_and_excludes_first_cpu_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            records = {}
            for rank in range(2):
                events = [{'event': 'configuration', 'save_hw': True, 'recovery_repeat': 3}]
                events += [{'event': 'hw_cycle', 'recovery_run': i, 'start': i,
                            'duration': 999 if i == 1 else rank + 2,
                            'rs_cpu_s': 999 if i == 1 else rank + 1,
                            'rs_dispatch_wall_s': 999 if i == 1 else .5,
                            'xor_cpu_s': 0, 'xor_dispatch_wall_s': 0} for i in (1, 2, 3)]
                records[rank] = {'rank': rank, 'node': 'node-0', 'records': events}
            result = summarize_hardware(Path(directory), records)
            self.assertEqual(result['recovery_to_train_end_s_mean'], 3)
            self.assertEqual(result['cluster_cpu_core_seconds_mean'], 3)
            self.assertEqual(result['encoding_cpu']['rs_pool_utilization_pct'], 18.75)
            self.assertIsNone(result['encoding_cpu']['xor_pool_utilization_pct'])
            records[1]['records'].pop()
            with self.assertRaises(RuntimeError):
                summarize_hardware(Path(directory), records)


if __name__ == '__main__':
    unittest.main()
