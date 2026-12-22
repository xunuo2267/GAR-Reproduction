"""Corruption tests for CCS journals and selected checkpoints; no model fitting."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ccs_batch as batch


class FitIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='integrity_fixture_', dir=None)
        self.directory = Path(self.temporary.name)
        self.task = {'task_id': 'synthetic_fixture', 'method': 'MAE', 'fold': 0}
        self.config = {'epochs': 4}
        self.train_ids = np.arange(659)
        self.rng = batch.get_rng()
        self.rng_hash = batch.array_hash(self.rng['torch'].numpy())
        self.values = [
            {'MAE': 1.0, 'RMSE': 5.0, 'Pearson': 0.1, 'Spearman': 0.1},
            {'MAE': 2.0, 'RMSE': 3.0, 'Pearson': 0.2, 'Spearman': 0.2},
            {'MAE': 3.0, 'RMSE': 6.0, 'Pearson': 0.9, 'Spearman': 0.3},
            {'MAE': 4.0, 'RMSE': 7.0, 'Pearson': 0.4, 'Spearman': 0.8},
        ]
        self.rows = [dict(epoch=e + 1, validation=value, optimizer_steps=2,
                          batches=[list(range(256)), list(range(256, 512))],
                          train_loss=1.0, train_metrics=value, seconds=0.01,
                          rng_before=self.rng_hash, rng_after=self.rng_hash)
                     for e, value in enumerate(self.values)]
        self.write_rows()
        self.selected = {}
        for metric, epoch in zip(batch.METRICS, [1, 2, 3, 4]):
            path = self.directory / ('epoch_%03d.pt' % epoch)
            state = {'fixture_weight': torch.tensor([float(epoch)])}
            batch.save_torch(path, {'model': state, 'epoch': epoch, 'task': self.task,
                                    'validation': self.values[epoch - 1]})
            self.selected[metric] = dict(value=self.values[epoch - 1][metric], epoch=epoch,
                                         checkpoint=path.name, sha256=batch.sha(path),
                                         model_sha256=batch.model_hash(state))
        batch.write_json(self.directory / 'selection.json', self.selected)
        self.final = {'epoch': 4, 'task': self.task, 'best': self.selected,
                      'rng': self.rng,
                      'journal_sha256': batch.sha(self.directory / 'epochs.jsonl')}
        batch.save_torch(self.directory / 'resume.pt', self.final)

    def tearDown(self):
        self.temporary.cleanup()

    def write_rows(self):
        (self.directory / 'epochs.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in self.rows), encoding='utf-8')

    def audit(self):
        return batch.audit_fit(self.directory, self.task, self.config, self.train_ids)

    def test_valid_fixture_accepts_four_distinct_metric_checkpoints(self):
        result = self.audit()
        self.assertEqual(result['epochs'], 4)
        self.assertEqual(result['optimizer_steps'], 8)
        self.assertEqual([result['selection'][m]['epoch'] for m in batch.METRICS], [1, 2, 3, 4])

    def test_missing_epoch_rejected(self):
        self.rows.pop(1)
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'Epoch journal'):
            self.audit()

    def test_duplicate_epoch_rejected(self):
        self.rows[2]['epoch'] = 2
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'Epoch journal'):
            self.audit()

    def test_validation_sample_in_train_batch_rejected(self):
        self.rows[0]['batches'][0][0] = 700
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'training batch'):
            self.audit()

    def test_nonoptimal_selection_rejected(self):
        self.selected['MAE']['epoch'] = 2
        batch.write_json(self.directory / 'selection.json', self.selected)
        with self.assertRaisesRegex(ValueError, 'Selection disagrees'):
            self.audit()

    def test_checkpoint_bytes_corruption_rejected(self):
        path = self.directory / self.selected['MAE']['checkpoint']
        with path.open('ab') as stream:
            stream.write(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'Checkpoint file hash'):
            self.audit()

    def test_wrong_checkpoint_task_rejected_even_with_updated_file_hash(self):
        item = self.selected['MAE']
        path = self.directory / item['checkpoint']
        checkpoint = torch.load(str(path), map_location='cpu')
        checkpoint['task'] = {'task_id': 'wrong_fit'}
        batch.save_torch(path, checkpoint)
        item['sha256'] = batch.sha(path)
        batch.write_json(self.directory / 'selection.json', self.selected)
        with self.assertRaisesRegex(ValueError, 'Checkpoint metadata'):
            self.audit()

    def test_recovery_journal_hash_corruption_rejected(self):
        self.final['journal_sha256'] = 'wrong_hash'
        batch.save_torch(self.directory / 'resume.pt', self.final)
        with self.assertRaises(ValueError):
            self.audit()

    def test_wrong_recovery_task_rejected(self):
        self.final['task'] = {'task_id': 'wrong_fit'}
        batch.save_torch(self.directory / 'resume.pt', self.final)
        with self.assertRaises(ValueError):
            self.audit()

    def test_recovery_best_must_match_selected_manifest(self):
        self.final['best'] = copy.deepcopy(self.final['best'])
        self.final['best']['MAE']['value'] = 99.0
        batch.save_torch(self.directory / 'resume.pt', self.final)
        with self.assertRaises(ValueError):
            self.audit()

    def test_rng_journal_discontinuity_rejected(self):
        self.rows[2]['rng_before'] = 'wrong_rng'
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'RNG journal discontinuity'):
            self.audit()

    def test_nonfinite_training_metric_rejected(self):
        self.rows[0]['train_loss'] = float('inf')
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'Nonfinite journal'):
            self.audit()

    def test_missing_validation_metric_rejected(self):
        self.rows[0]['validation'].pop('MAE')
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'Missing or unknown metrics'):
            self.audit()

    def test_recovery_rng_corruption_rejected(self):
        self.final['rng'] = copy.deepcopy(self.final['rng'])
        self.final['rng']['torch'][0] ^= 1
        batch.save_torch(self.directory / 'resume.pt', self.final)
        with self.assertRaisesRegex(ValueError, 'Recovery RNG'):
            self.audit()


if __name__ == '__main__':
    unittest.main(verbosity=2)
