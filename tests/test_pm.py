"""D-011 checks. All network inputs in these tests are synthetic."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import run_pm as run, pm_sequence as seq
from src import pm_data, pm_batch as pm
from src import ccs_batch as b,pt_batch as pt,pt_b_batch as pb
from src.ccs_rng_failure import rng_hashes


@unittest.skipUnless((pm.base('PM-a')/'development/SHA256.json.sha256').is_file() and pm.ACCEPTED.is_file(), "Motor export and Total audit required")
class Checks(unittest.TestCase):
    def setUp(self):
        self.cfg=pm.config_frozen('PM-a')
        self.addCleanup(b.set_rng,b.get_rng())
        b.seed_call(123)
        temp=tempfile.TemporaryDirectory(dir=str(pm.base('PM-a')),prefix='synthetic_')
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)/'PM-a'/'paper5'
        self.root.mkdir(parents=True)

    def test_motor_input_and_grid(self):
        for key,(sec,gib,n) in pm.LIMITS.items():
            cfg=pm.config_frozen(key)
            x,y,info=pm_data.load_development(cfg)
            self.assertEqual(len(b.tasks(cfg)),n)
            self.assertEqual((cfg['max_training_seconds'],cfg['max_artifact_bytes']),(sec,gib*b.GIB))
            self.assertEqual(info['target'],'Motor UPDRS (column 0)')
            self.assertEqual((x.shape,y.shape),((4700,19),(4700,1)))
            with patch.object(pm,'predecessor',return_value='fixture'):
                target=self.root/key
                meta=pm.prepare(target,cfg,x,info,4*b.GIB)
                self.assertEqual(len(torch.load(str(target/'rank_call_states.pt'))),0 if key=='PM-a' else 15)
                self.assertEqual(meta['source_sha256'],pm.source_manifest())
                self.assertEqual(b.sha(target/'split_manifest.json'),
                                 b.load_json(pb.ACCEPTED)['input_sha256']['split_manifest.json'])

    def test_three_values_and_gradients(self):
        for method,params in self.cfg['parameters'].items():
            for param in params:
                p=torch.randn(12,1,requires_grad=True)
                t=torch.randn_like(p)
                criterion=(b.GAR(alpha=param,device='cpu') if method=='GAR' else
                           {'MAE':torch.nn.L1Loss,'MSE':torch.nn.MSELoss}[method]())
                expected=criterion(p,t)
                observed=pm.Objective(method,param)(p,torch.randn(12,64),t,1)
                self.assertTrue(torch.equal(expected,observed))
                self.assertTrue(torch.equal(torch.autograd.grad(expected,p)[0],torch.autograd.grad(observed,p)[0]))

    def test_supervisor(self):
        with patch.object(seq,'batch') as start, patch.object(seq.sys,'argv',['pm_sequence.py']), \
             patch.object(seq,'ROOT',self.root):
            (self.root/'results/A/PM-a/paper5').mkdir(parents=True)
            start.side_effect=RuntimeError('synthetic gate failure')
            with self.assertRaisesRegex(RuntimeError,'gate failure'):
                seq.main()
            start.assert_called_once_with('PM-a')
            start.reset_mock()
            start.side_effect=None
            seq.main()
            self.assertEqual([a[0][0] for a in start.call_args_list],['PM-a','PM-b'])

    def fixture(self,root):
        (root/'fits').mkdir(parents=True)
        for name in ('split_manifest.json','data_manifest.json'):
            b.write_json(root/name,{'synthetic':True})
        b.save_torch(root/'rank_call_states.pt',{})
        meta=dict(input_sha256={},source_sha256=pm.source_manifest(),rank_call_states_sha256=b.sha(root/'rank_call_states.pt'))
        b.write_json(root/'manifest.json',meta)
        return meta

    def test_resume_and_failure_prefix(self):
        g=np.random.RandomState(45)
        x=g.normal(size=(4700,19)).astype('f')
        y=g.normal(size=(4700,1)).astype('f')
        cfg=dict(self.cfg,epochs=4,methods=['Huber'],learning_rates=[.001],weight_decays=[.001],
                 parameters={'Huber':[1.]})
        tasks=b.tasks(cfg)[:3]
        a=self.root/'pm_a_d011_r000'
        c=self.root/'pm_a_d011_r001'
        ref=self.root/'uninterrupted'
        self.fixture(a)
        self.fixture(ref)
        b.write_json(a/'config.json',cfg)
        old_check=pm.Budget.check
        old_capture=pb.capture_validation
        counter=[0]
        def fail(*args,**kw):
            counter[0]+=1
            if counter[0]==3:
                # Single-candidate failure after two committed epochs.
                raise b.NumericalFailure('synthetic')
            return old_capture(*args,**kw)
        def interrupted(budget,disk=False):
            cursor=a/'progress.json'
            if cursor.exists():
                row=b.load_json(cursor)
                if row['processed_fits']==1 and row['epoch']==3:
                    budget.min_available=b.GIB
                    raise b.ResourceStop('Available memory below 2.0 GiB')
            old_check(budget,disk)
        def fake_failure(*args,**kwargs):
            args[6]['stage']='training_loss'
            return fail(*args,**kwargs)
        with patch.object(pm,'base',return_value=self.root), patch.object(b,'tasks',return_value=tasks), \
             patch.object(b.psutil,'virtual_memory') as mem,patch.object(pb,'capture_validation',fake_failure):
            mem.return_value.available=5*b.GIB
            run.run_grid(ref,cfg,x,y)
            counter[0]=0
            with patch.object(pm.Budget,'check',interrupted),self.assertRaises(b.ResourceStop):
                run.run_grid(a,cfg,x,y)
            with patch.object(pt,'verify_inputs'):
                reviewed=run.review(a,b.sha(a/'INCIDENT.json'),cfg)
                with self.assertRaises(ValueError):
                    run.review(a,'bad',cfg)
            prior,partial=run.import_prefix(a,c,self.fixture(c),reviewed)
            self.assertEqual(partial['epoch'],3)
            run.run_grid(c,cfg,x,y,prior,partial)
            self.assertEqual(b.load_json(c/'validation_summary.json'),b.load_json(ref/'validation_summary.json'))
            self.assertEqual(b.load_json(c/'RESTORED.json')['next_epoch'],4)
            self.assertEqual(len(pm.origins(c)),1)
            self.assertEqual(pm.check_lineage(c,tasks)[0]['resumed_epoch'],4)
            self.assertEqual(len(b.load_json(a/'fits'/tasks[0]['task_id']/'FAILED.json')['selection']),4)
            for t in tasks[1:]:
                d=c/'fits'/t['task_id']
                ref_d=ref/'fits'/t['task_id']
                for name in ['predictions.f32','selection.json']:
                    self.assertEqual(b.sha(d/name),b.sha(ref_d/name))
                r1,r2=[torch.load(str(p/'resume.pt')) for p in (d,ref_d)]
                self.assertEqual(rng_hashes(r1['rng']),rng_hashes(r2['rng']))
                self.assertEqual(b.model_hash(r1['model']),b.model_hash(r2['model']))
            folder=c/'fits'/tasks[1]['task_id']
            train=b.make_splits(4700)[1][0]
            predictions=folder/'predictions.f32'
            raw=predictions.read_bytes()
            predictions.write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError,'prediction count'):
                pb.audit_fit(folder,tasks[1],cfg,train)
            predictions.write_bytes(raw)
            slot=next(folder.glob('slot_*.pt'))
            slot.write_bytes(slot.read_bytes()+b'corrupted')
            with self.assertRaisesRegex(ValueError,'Slot file changed'):
                pb.audit_fit(folder,tasks[1],cfg,train)

    def test_interrupted_replay(self):
        cfg=dict(self.cfg,epochs=2,methods=['MAE'],parameters={'MAE':[.1]})
        tasks=b.tasks(cfg)[:1]
        a=self.root/'pm_a_d011_r000'
        c=self.root/'pm_a_d011_r001'
        self.fixture(a)
        b.write_json(a/'config.json',cfg)
        g=np.random.RandomState(45)
        x=g.normal(size=(4700,19)).astype('f')
        y=g.normal(size=(4700,1)).astype('f')
        def failure(*args,**kw):
            args[6]['stage']='training_prediction'
            raise b.NumericalFailure('Nonfinite training prediction')
        old=pm.Budget.check
        def stop(budget,disk=False):
            if (a/'progress.json').exists():
                budget.min_available=b.GIB
                raise b.ResourceStop(pm.LOW)
            old(budget,disk)
        with patch.object(pm,'base',return_value=self.root), patch.object(b,'tasks',return_value=tasks), \
             patch.object(b.psutil,'virtual_memory') as mem,patch.object(pb,'capture_validation',failure):
            mem.return_value.available=5*b.GIB
            with patch.object(pm.Budget,'check',stop),self.assertRaises(b.ResourceStop):
                run.run_grid(a,cfg,x,y)
            with patch.object(pt,'verify_inputs'):
                reviewed=run.review(a,seq.memory_incident(a),cfg)
            prior,partial=run.import_prefix(a,c,self.fixture(c),reviewed)
            self.assertTrue(partial['replay'])
            with patch.object(pb,'capture_validation',side_effect=AssertionError('no training on replay')):
                run.run_grid(c,cfg,x,y,prior,partial)
            failed=b.load_json(c/'fits'/tasks[0]['task_id']/'FAILED.json')
            self.assertEqual(failed['rng_correction']['epochs_advanced'],2)
            self.assertEqual(len(pm.check_lineage(c,tasks)),1)

    def test_zero_epoch_failure(self):
        cfg=dict(self.cfg,methods=['Huber'],parameters={'Huber':[1.]},epochs=2)
        tasks=b.tasks(cfg)[:1]
        folder=self.root/'failure'
        self.fixture(folder)
        def fail(*args,**kwargs):
            args[6]['stage']='training_prediction'
            raise b.NumericalFailure('Nonfinite training prediction')
        with patch.object(b,'tasks',return_value=tasks),patch.object(pb,'capture_validation',fail), \
             patch.object(b.psutil,'virtual_memory') as mem:
            mem.return_value.available=5*b.GIB
            run.run_grid(folder,cfg,np.ones((4700,19),'f'),np.ones((4700,1),'f'))
        d=folder/'fits'/tasks[0]['task_id']
        self.assertFalse(list(d.glob('slot_*.pt')))
        self.assertEqual(b.load_json(d/'FAILED.json')['selection'],{})
        self.assertEqual(b.load_json(d/'FAILED.json')['rng_correction']['epochs_advanced'],2)


if __name__=='__main__':
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
