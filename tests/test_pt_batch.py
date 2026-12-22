"""PT-a checks. The pipeline uses synthetic values only. No real fits."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_pt_a import config_frozen
from src import ccs_batch as b, pt_batch as pt
from src.ccs_rng_failure import rng_hashes
from src.pt_locations import origins,locate


@unittest.skipUnless((pt.BASE/'development/SHA256.json.sha256').is_file(), "Total development export required")
class PT(unittest.TestCase):
    def setUp(self):
        self.cfg = config_frozen()
        self.addCleanup(b.set_rng, b.get_rng())
        b.seed_call(123)

    def test_matrix(self):
        cfg = self.cfg
        matrix = b.tasks(cfg)
        self.assertEqual(len(set(t['task_id'] for t in matrix)), 675)
        self.assertEqual([i for i,t in enumerate(matrix) if t['call_start']], list(range(0,675,15)))
        self.assertEqual([(t['method'],t['weight_decay'],t['lr'],t['fold'],t['parameter']) for t in matrix],
                         [(m,w,l,f,p) for m in ['MAE','MSE','GAR'] for w in [.001,.0001,.00001]
                          for l in [.1,.01,.001,.0001,.00001] for f in range(5)
                          for p in ([.1,1,10] if m=='GAR' else [.1,.5,.9])])
        self.assertEqual((cfg['seed'], cfg['max_training_seconds'], cfg['max_artifact_bytes']),
                         (123, 28800, 30*b.GIB))
        self.assertEqual(cfg['target_index'], 1)
        self.assertEqual(cfg['steps_per_epoch'] * cfg['epochs'] * len(matrix), 945000)
        self.assertEqual(cfg['milestones'], [50,75])
        self.assertEqual(cfg['model'], [19,128,256,128,64,1])
        self.assertEqual(cfg['workers'], 0)
        self.assertEqual(cfg['methods'], ['MAE','MSE','GAR'])

    def test_export_and_all_folds(self):
        with patch.object(b, 'load_development', side_effect=AssertionError('CCS path')):
            x,y,info = pt.load_development(self.cfg)
        self.assertEqual(info['x_sha256'],'58c6effd305f78e22dde257ef761e43252cfc17a930184abd7e5c97b3e869e52')
        self.assertEqual(info['y_sha256'],'9c182847b5b533bd728fe4ee58a900fd994e79cd591927c6a64ec1d2d0268254')
        for k,(tr,va) in enumerate(b.make_splits(len(x))):
            self.assertEqual(len(tr),3760)
            self.assertEqual(va.tolist(),list(range(k*940,(k+1)*940)))
            self.assertFalse(set(tr)&set(va))
        with self.assertRaises(ValueError):
            pt.load_development(dict(self.cfg, development_sha256='bad'))
        pt.check_environment(dict(source_sha256=pt.source_manifest(), python=sys.version, torch=torch.__version__,
                                  numpy=np.__version__, scipy=b.scipy.__version__, sklearn=b.sklearn.__version__))

    def test_protect_output(self):
        for path,resume,origin in [(pt.BASE,False,None),(pt.RUN,False,'CCS')]:
            with self.assertRaises(ValueError):
                pt.preflight(path,self.cfg,resume,origin)
        with patch.object(pt.shutil, 'disk_usage') as free, patch.object(pt.RUN.__class__, 'exists', return_value=False):
            free.return_value.free = 0
            with self.assertRaises(b.ResourceStop):
                pt.preflight(pt.RUN,self.cfg,False,None)

    def test_author_forward_gradients(self):
        for obj in [torch.nn.L1Loss(),torch.nn.MSELoss()]+[b.GAR(alpha=p,device='cpu') for p in [.1,1.,10.]]:
            m = b.build_model(self.cfg)
            self.assertEqual(m.hidden_sizes,(128,256,128,64))
            pred,feat = m(torch.randn(256,19))
            self.assertEqual(feat.shape,(256,64))
            self.assertEqual(pred.shape,(256,1))
            obj(pred,torch.randn(256,1)).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_archive_resolution_and_integrity(self):
        with tempfile.TemporaryDirectory(dir=str(pt.BASE)) as temp:
            root=Path(temp)
            previous=root/'pt_20261215_d009_r1'
            current=root/'pt_20261215_d009_r2'
            (current/'fits').mkdir(parents=True)
            task=b.tasks(self.cfg)[0]
            path=previous/'fits'/task['task_id']
            path.mkdir(parents=True)
            b.write_json(current/'fit_origins.json',{task['task_id']:previous.name})
            b.write_json(current/'manifest.json',dict(origins_sha256=b.sha(current/'fit_origins.json')))
            with self.assertRaisesRegex(ValueError,'terminal'):
                origins(current)
            (path/'epochs.jsonl').touch()
            marker=path/'COMPLETE.json'
            b.write_json(marker,{'journal_sha256':b.sha(path/'epochs.jsonl'),
                                 'selection':{'MAE':dict(checkpoint='a.pt', value=5)}})
            digest=b.sha(marker)
            self.assertEqual(locate(current,origins(current),task['task_id']),path)
            b.summarize(current,self.cfg,[task])
            item=b.load_json(current/'selection_manifest.json')['MAE']['0']['MAE']
            self.assertEqual((current/item['path']).resolve(),path/'a.pt')
            self.assertEqual(digest,b.sha(marker))
            (current/'fits'/task['task_id']).mkdir()
            with self.assertRaisesRegex(ValueError,'duplicated'):
                origins(current)
            b.write_json(current/'fit_origins.json',{})
            with self.assertRaisesRegex(ValueError,'index'):
                origins(current)

    def test_synthetic_full_pipeline(self):
        # One compact synthetic fixture per loss with the real shapes; stop after
        # two committed epochs, resume and compare all output rows at epoch 3.
        random = np.random.RandomState(45)
        x = random.normal(size=(4700,19)).astype(np.float32)
        y = random.normal(size=(4700,1)).astype(np.float32)
        cfg = dict(self.cfg, epochs=3, weight_decays=[.001], learning_rates=[.001],
                   parameters={m:[1.] for m in self.cfg['methods']})
        selected = [task for task in b.tasks(cfg) if task['fold']==0]
        with tempfile.TemporaryDirectory(dir=str(pt.BASE)) as tmp, \
             patch.object(pt,'load_development',side_effect=lambda c:(x,y,{})), \
             patch.object(pt,'preflight'), patch.object(pt,'check_first'), \
             patch.object(b,'tasks',return_value=selected), patch.object(torch,'set_num_interop_threads'), \
             patch.object(b.psutil,'virtual_memory') as mem:
            mem.return_value.available=5*b.GIB
            root = Path(tmp)
            ref, run = root/'reference',root/'resume'
            b.run_batch(ref,cfg)
            # Build the same journal prefix from the reference and retain only
            # committed epochs by interrupting before the next epoch begins.
            old = b.Budget.check
            class Pause(Exception):
                pass
            def stop(budget,disk=False):
                old(budget,disk)
                cursor = run/'progress.json'
                if cursor.exists() and b.load_json(cursor)['epoch']==2:
                    raise Pause()
            with patch.object(b.Budget,'check',stop), self.assertRaises(Pause):
                b.run_batch(run,cfg)
            with self.assertRaisesRegex(ValueError,'Incident'):
                b.run_batch(run,cfg,resume=True)
            # Model a clean interruption by copying only committed fixture files.
            clean = root/'clean'
            b.shutil.copytree(run,clean,ignore=b.shutil.ignore_patterns('INCIDENT.json','STATUS.json','failure_state.pt'))
            b.run_batch(clean,cfg,resume=True)
            self.assertEqual(b.load_json(clean/'RESTORED.json')['next_epoch'],3)
            for t in selected:
                def read(base):
                    d=base/'fits'/t['task_id']
                    rows=[json.loads(s) for s in (d/'epochs.jsonl').read_text().splitlines()]
                    for r in rows:
                        r.pop('seconds')
                        self.assertEqual((r['optimizer_steps'],r['validation_batches']),(14,[256,256,256,172]))
                    cp=torch.load(str(d/'resume.pt'),map_location='cpu')
                    return rows, b.model_hash(cp['model']), rng_hashes(cp['rng']), cp['scheduler']
                self.assertEqual(read(ref),read(clean))
            self.assertEqual(b.load_json(clean/'COMPLETE.json')['complete_fit_optimizer_steps'],126)
            directory = clean/'fits'/selected[0]['task_id']
            fixture = b.load_json(directory/'COMPLETE.json')
            self.assertEqual(len(fixture['selection']),4)
            before = rng_hashes()
            self.real_first(clean,directory,fixture,cfg,x,y,np.arange(940))
            self.assertEqual(before,rng_hashes())
            journal = directory/'epochs.jsonl'
            original = journal.read_text()
            for field, value in [('validation_order_sha256','bad'), ('validation_batches',[940]), ('dropped_sha256','bad')]:
                rows = [json.loads(s) for s in original.splitlines()]
                rows[0][field]=value
                journal.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                with self.assertRaisesRegex(ValueError,'validation order'):
                    b.audit_fit(directory,selected[0],cfg,np.arange(940,4700))

    real_first = staticmethod(pt.check_first)


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
