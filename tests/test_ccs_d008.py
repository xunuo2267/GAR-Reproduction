"""Synthetic and negative-control checks only. No model training or real test arrays."""
from pathlib import Path
import unittest
import tempfile
import json
import numpy as np
import torch
from experiments import ccs_final as f


class D008(unittest.TestCase):
    def test_gate_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/'once'
            f.claim(folder,'first')
            with self.assertRaises(FileExistsError):
                f.claim(folder,'second')
            self.assertEqual(f.read(folder/'OPENED.json')['freeze_sha256'],'first')

    def test_dedup_and_same_name(self):
        class Fake:
            count = 0
            def __call__(self,x):
                self.count += 1
                return x[:,0:1],None
        net = Fake()
        rows = [dict(run='a',path='b',metric=k,sha256='mock') for k in ('MAE','Spearman')]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'raw'
            f.score_once(rows,{Path('a/b'):net},np.arange(6,dtype='f').reshape(3,2),
                         np.array([[4],[2],[0]],dtype='f'),p)
            scores = json.loads(p.read_text())['scores']
            self.assertEqual(net.count,1)
            self.assertEqual([(s['metric'],s['log4']) for s in scores],[('MAE','2.6667'),('Spearman','-1.0000')])

    def test_rank_ties_and_sign(self):
        x,y = np.array([[0,0,2,3],[1,1,0,-1]],dtype='f')
        self.assertAlmostEqual(f.assigned_score('Spearman',x,y)['test_value'],-1)
        self.assertAlmostEqual(f.assigned_score('Pearson',x,y)['test_value'],np.corrcoef(x,y)[0,1])
        self.assertAlmostEqual(f.assigned_score('RMSE',x,y)['test_value'],np.sqrt(5.5))

    def test_constant_bad_and_large(self):
        x,y = np.array([[0,0,0],[1,2,3]],dtype='f')
        self.assertEqual(f.assigned_score('MAE',x,y)['test_value'],2)
        self.assertIsNone(f.assigned_score('Pearson',x,y)['test_value'])
        self.assertTrue(f.assigned_score('RMSE',x+np.float32(1e20),y)['fallback'])
        x[0]=np.nan
        with self.assertRaises(ValueError):
            f.assigned_score('MAE',x,y)

    def test_fold_aggregation(self):
        a = f.aggregate([1.00004,2,3,4,5])
        self.assertEqual(a['mean'],3)
        self.assertAlmostEqual(a['sd'],2**0.5)
        self.assertNotEqual(a['raw_mean'],a['mean'])
        with self.assertRaises(ValueError):
            f.aggregate([1,2,3,4])

    def test_gains_and_p(self):
        rows=[]
        for i,m in enumerate(f.METHODS):
            for k in f.METRICS:
                for j in range(5):
                    v=(20-i+j) if k in f.METRICS[:2] else (.50+i*.02+j*.001)
                    rows.append(dict(method=m,metric=k,fold=j,test_value=v,log4='%.4f'%v,parameter='1',task_id='x'))
        summary,gains,alpha=f.summarize(rows,f.read(f.TABLE))
        self.assertEqual((len(summary),len(gains),len(alpha)),(36,8,20))
        self.assertEqual(gains[1]['method'],'ConR')
        self.assertAlmostEqual(gains[0]['gain_percent'],100*8/22)
        self.assertAlmostEqual(gains[5]['gain_percent'],100*.02/.642)
        self.assertAlmostEqual(gains[0]['p_descriptive_only'],f.stats.ttest_ind(np.arange(5)+12,np.arange(5)+20)[1])
        rows[0]['test_value']=None
        self.assertIsNone(f.summarize(rows,f.read(f.TABLE))[0][0]['mean'])

    def test_incomplete_and_duplicate_slots(self):
        if not (f.ACCEPTED/'selection.csv').exists():
            self.skipTest("Requires a fresh CCS nine-method validation audit")
        rows=f.csv_read(f.ACCEPTED/'selection.csv')
        f.check_slots(rows)
        with self.assertRaises(ValueError):
            f.check_slots(rows[:-1]+[rows[0]])

    def test_repeated_feature_conflict(self):
        z=np.array([[1],[2],[2]])
        t=f.duplicates(z,z,z,np.array([1,2,3]))
        self.assertEqual(t['right_rows_with_identical_xy'],2)
        self.assertEqual(t['right_rows_with_any_different_y'],1)
        self.assertEqual(t['right_inconsistent_patterns'],1)


if __name__=='__main__':
    unittest.main()
