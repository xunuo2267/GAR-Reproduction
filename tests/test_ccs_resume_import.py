"""Checkpoint import checks using the approved incident; no training or test access."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ccs_batch as batch


@unittest.skipUnless((ROOT/'results/A/A2a_CCS/paper5/ccs_20261213_0203/INCIDENT.json').exists(), "Historical D-005 checkpoint archive required")
class ApprovedCheckpointImportTests(unittest.TestCase):
    def setUp(self):
        self.origin = ROOT / 'results/A/A2a_CCS/paper5/ccs_20261213_0203'
        self.config = batch.load_json(ROOT / 'configs/ccs_paper5.json')
        self.temp = tempfile.TemporaryDirectory(prefix='resume_import_', dir=None)
        self.run = Path(self.temp.name) / 'continuation'
        x, y, info = batch.load_development(ROOT / 'original/GAR/data/CCS.npz')
        batch.prepare(self.run, self.config, x, y, info)
        self.original_hashes = {str(p.relative_to(self.origin)): batch.sha(p)
                                for p in self.origin.rglob('*') if p.is_file()}

    def tearDown(self):
        self.assertTrue(all(batch.sha(self.origin / p) == h for p, h in self.original_hashes.items()))
        self.temp.cleanup()

    def test_import_is_byte_identical_and_restores_epoch13_without_training(self):
        prior = batch.import_approved_checkpoint(self.origin, self.run, self.config)
        lineage = batch.load_json(self.run / 'RESUME_LINEAGE.json')
        incident = batch.load_json(self.origin / 'INCIDENT.json')
        self.assertEqual(prior['elapsed_seconds'], incident['elapsed_seconds'])
        self.assertGreater(prior['elapsed_seconds'], batch.load_json(self.origin / 'progress.json')['elapsed_seconds'])
        self.assertEqual(lineage['resume_from_epoch'], 13)
        self.assertEqual(lineage['next_epoch'], 14)
        task = batch.tasks(self.config)[0]
        copied = self.run / 'fits' / task['task_id']
        original = self.origin / 'fits' / task['task_id']
        for relative, digest in lineage['copied_fit_files'].items():
            self.assertEqual(batch.sha(original / relative), digest)
            self.assertEqual(batch.sha(copied / relative), digest)
        state = torch.load(str(copied / 'resume.pt'), map_location='cpu')
        model = batch.build_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=task['lr'], momentum=.9, weight_decay=task['weight_decay'])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 75], gamma=.1)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        batch.set_rng(state['rng'])
        self.assertEqual(batch.model_hash(model.state_dict()), batch.model_hash(state['model']))
        self.assertEqual(scheduler.state_dict(), state['scheduler'])
        self.assertTrue(torch.equal(batch.get_rng()['torch'], state['rng']['torch']))
        self.assertEqual(optimizer.state_dict()['param_groups'], state['optimizer']['param_groups'])
        for key, value in state['optimizer']['state'].items():
            self.assertTrue(torch.equal(optimizer.state_dict()['state'][key]['momentum_buffer'], value['momentum_buffer']))
        self.assertFalse((self.run / 'INCIDENT.json').exists())
        self.assertFalse((self.run / 'COMPLETE.json').exists())

    def test_changed_learning_rate_rejected(self):
        config = copy.deepcopy(self.config)
        config['learning_rates'][0] = .05
        with self.assertRaisesRegex(ValueError, 'frozen numerical config'):
            batch.import_approved_checkpoint(self.origin, self.run, config)

    def test_changed_split_manifest_rejected(self):
        with (self.run / 'split_manifest.json').open('a', encoding='utf-8') as f:
            f.write(' ')
        with self.assertRaisesRegex(ValueError, 'data/splits/task order changed'):
            batch.import_approved_checkpoint(self.origin, self.run, self.config)


if __name__ == '__main__':
    unittest.main(verbosity=2)
