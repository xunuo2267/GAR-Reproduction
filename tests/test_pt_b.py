"""D-010 checks. All network inputs in these tests are synthetic."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import run_pt_b as run
from src import ccs_batch as b,pt_batch as pt,pt_b_batch as pb
from src.ccs_rng_failure import rng_hashes


@unittest.skipUnless(pb.BASE.is_dir() and pb.ACCEPTED.is_file(), "PT-a audit and PT-b directory required")
class Checks(unittest.TestCase):
    def setUp(self):
        self.cfg=pb.config_frozen()
        self.addCleanup(b.set_rng,b.get_rng())
        b.seed_call(123)
        temp=tempfile.TemporaryDirectory(dir=str(pb.BASE),prefix='synthetic_')
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)

    def test_grid_and_accepted_export(self):
        cfg=self.cfg
        x,y,info=pt.load_development(cfg)
        self.assertEqual(x.shape,(4700,19))
        self.assertEqual(y.shape,(4700,1))
        self.assertEqual(b.sha(pb.ACCEPTED),cfg['accepted_pt_a_sha256'])
        matrix=b.tasks(cfg)
        self.assertEqual(len(set(t['task_id'] for t in matrix)),1350)
        self.assertEqual([i for i,t in enumerate(matrix) if t['call_start']],list(range(0,1350,15)))
        self.assertEqual([t['method'] for t in matrix],[m for m in b.SIX for _ in range(225)])
        self.assertEqual(cfg['parameters'],b.load_json(b.ROOT/'configs/ccs_six.json')['parameters'])
        self.assertEqual((cfg['max_training_seconds'],cfg['max_artifact_bytes']),(129600,60*b.GIB))
        # Production preflight only. No network training against this export.
        meta=pb.prepare(self.root/'preflight',cfg,info,4*b.GIB)
        self.assertEqual(len(torch.load(str(self.root/'preflight/rank_call_states.pt'))),15)
        self.assertEqual(meta['source_sha256'],pb.source_manifest())
        self.assertEqual(meta['input_sha256']['split_manifest.json'],
                         b.load_json(pb.ACCEPTED)['input_sha256']['split_manifest.json'])

    def test_rotating_slots_match_archive_and_preserve_precommit(self):
        model=torch.nn.Linear(3,1)
        task=b.tasks(self.cfg)[0]
        previous={}
        reference={}
        # Four different winners, ties, missing correlations, then 94 rotating updates.
        values=[[1,6,None,None],[3,4,.1,.1],[3,5,.2,.1],[2,4,.1,.3],[2,4,.1,.3]]
        for i in range(95):
            row=[2.,5.,.1,.1]
            row[i%4]=1./(i+2) if i%4<2 else 1.-1./(i+2)
            values.append(row)
        for e,scores in enumerate(values,1):
            with torch.no_grad():
                model.weight.fill_(e)
            metrics=dict(zip(b.METRICS,scores))
            r=dict(validation=metrics,epoch=e)
            after=pb.retain(self.root,task,r,previous,model)
            # Simulate power loss between the slot write and the next committed state.
            for old in previous.values():
                self.assertEqual(b.sha(self.root/old['checkpoint']),old['sha256'])
            for name,value in metrics.items():
                if value is None:
                    continue
                score=value if name in ('MAE','RMSE') else -value
                if name not in reference or score<reference[name][0]:
                    reference[name]=(score,e,b.model_hash(model.state_dict()))
                self.assertEqual((after[name]['epoch'],after[name]['model_sha256']),reference[name][1:])
                saved=torch.load(str(self.root/after[name]['checkpoint']))
                self.assertEqual(saved['epoch'],reference[name][1])
            previous=after
            self.assertLessEqual(len(list(self.root.glob('slot_*.pt'))),5)
        self.assertEqual(len(list(self.root.glob('slot_*.pt'))),5)

    def fixture(self,root):
        (root/'fits').mkdir(parents=True)
        for name in ('split_manifest.json','data_manifest.json'):
            b.write_json(root/name,{'synthetic':True})
        b.save_torch(root/'rank_call_states.pt',{})
        meta=dict(source_sha256=pb.source_manifest(),rank_call_states_sha256=b.sha(root/'rank_call_states.pt'))
        b.write_json(root/'manifest.json',meta)
        return meta

    def test_resume_and_failure_prefix(self):
        g=np.random.RandomState(45)
        x=g.normal(size=(4700,19)).astype('f')
        y=g.normal(size=(4700,1)).astype('f')
        cfg=dict(self.cfg,epochs=4,methods=['Huber'],learning_rates=[.001],weight_decays=[.001],
                 parameters={'Huber':[1.]})
        tasks=b.tasks(cfg)[:3]
        a=self.root/pb.RUN.name
        c=self.root/(pb.RUN.name+'_r1')
        ref=self.root/'uninterrupted'
        self.fixture(a)
        self.fixture(ref)
        b.write_json(a/'config.json',cfg)
        old_check=b.Budget.check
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
        with patch.object(pb,'BASE',self.root), patch.object(b,'tasks',return_value=tasks), \
             patch.object(b.psutil,'virtual_memory') as mem,patch.object(pb,'capture_validation',fake_failure):
            mem.return_value.available=5*b.GIB
            run.run_grid(ref,cfg,x,y)
            counter[0]=0
            with patch.object(b.Budget,'check',interrupted),self.assertRaises(b.ResourceStop):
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
            self.assertEqual(len(pb.origins(c)),1)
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
