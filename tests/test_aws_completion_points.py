import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).resolve().parents[1]/'pre-tests/gpt2/aws_p4d/report_max_points.py'
spec=importlib.util.spec_from_file_location('max_points',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestCompletionPoints(unittest.TestCase):
    def test_independent_maxima_and_warmup_mean(self):
        rows=[]
        for iteration,steady,scale in ((2,False,10),(3,True,1),(4,True,2)):
            for rank,p,t in ((0,4.,5.),(1,2.,8.)):
                rows.append(dict(iteration=iteration,rank=rank,steady=steady,
                    previous_write_to_disk=False,parity_after_train_start_s=p*scale,
                    train_s=t*scale,ratio_pct=100*p/t,tail_after_train_s=0))
        result=module.summarize_points(dict(per_rank=rows),3,2)
        self.assertEqual(result['samples'][1]['parity_max_rank'],0)
        self.assertEqual(result['samples'][1]['train_max_rank'],1)
        self.assertEqual(result['samples'][1]['ratio_of_maxima_pct'],50.)
        self.assertEqual(result['samples'][1]['max_per_rank_ratio_pct'],80.)
        self.assertEqual(result['mean']['parity_complete_max_s'],6.)
        self.assertEqual(result['mean']['train_complete_max_s'],12.)
        self.assertEqual(result['mean']['ratio_of_mean_points_pct'],50.)

    def test_incomplete_window_count_rejected(self):
        with self.assertRaisesRegex(ValueError,'Expected 6 windows/5 steady'):
            module.summarize_points(dict(per_rank=[]))


if __name__=='__main__':
    unittest.main()
