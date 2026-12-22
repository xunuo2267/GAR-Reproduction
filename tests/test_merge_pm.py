"""Synthetic Motor journal, resumed slot and 180-position checks. No training data."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import merge_pm as merge
from src import ccs_batch as b


class Identity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('scale', torch.tensor([1.]))

    def forward(self, x):
        return x[:, :1] * self.scale, x


class MergeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root / 'current'
        self.run.mkdir()
        self.model = Identity().eval()
        self.x = np.random.RandomState(23).normal(size=(4700, 1)).astype(np.float32)
        self.y = self.x * 2 + 1
        self.splits = b.make_splits(4700)

    def example(self, method, fold, archived):
        task = dict(method=method, fold=fold, task_id=method + str(fold))
        folder = merge.locate(self.run, archived, task['task_id'])
        folder.mkdir(parents=True)
        valid = self.splits[fold][1]
        pred = self.x[valid]
        metrics = b.metrics(pred, self.y[valid])
        path = folder / 'slot_0.pt'
        torch.save(dict(task=task, epoch=1, validation=metrics, model=self.model.state_dict()), str(path))
        evidence = dict(checkpoint=path.name, sha256=b.sha(path), model_sha256=b.model_hash(self.model.state_dict()))
        record = dict(epoch=1, validation=metrics, validation_metric_reasons={},
                      validation_metric_fallbacks={}, prediction_sha256=b.array_hash(pred))
        local = {k: dict(evidence, value=v, epoch=1) for k, v in metrics.items()}
        return folder, task, local, dict.fromkeys(metrics, record)

    def test_reload_180_positions_with_shared_slots_and_archived_owners(self):
        best, archived = {}, {}
        cfg = dict(methods=merge.audit.METHODS['PM-a'] + merge.audit.METHODS['PM-b'])
        for method in cfg['methods']:
            for fold in range(5):
                if fold % 2:
                    archived[method + str(fold)] = 'earlier'
                folder, task, local, records = self.example(method, fold, archived)
                merge.select(best, self.run, folder, task, 'failed' if fold == 1 else 'completed',
                             local, records)
        args = (self.run, archived, cfg, best, self.model, self.x, self.y, self.splits)
        with patch.object(merge.mt, 'verify_selected', wraps=merge.mt.verify_selected) as verify:
            winners = merge.reload_winners(*args)
        self.assertEqual(verify.call_count, 180)
        self.assertEqual(len(winners), 180)
        self.assertEqual(len({w[0]['path'] for w in winners.values()}), 45)
        self.assertEqual(sum(w[1] == 'failed' for w in winners.values()), 36)
        self.assertTrue(all(w[0]['value'] == w[2] for w in winners.values()))
        first = next(iter(best))
        item, _, record = best[first]
        record['prediction_sha256'] = 'bad'
        with self.assertRaisesRegex(ValueError, 'predictions changed'):
            merge.reload_winners(*args)
        item['path'] = 'unrelated/slot_0.pt'
        with self.assertRaisesRegex(ValueError, 'owner'):
            merge.reload_winners(*args)
        best.pop(first)
        with self.assertRaisesRegex(ValueError, 'Missing'):
            merge.reload_winners(*args)

    def test_strict_grid_ties_keep_eligible_prefix(self):
        folder, task, local, records = self.example('MAE', 0, {})
        best = {}
        merge.select(best, self.run, folder, task, 'failed', local, records)
        later = dict(task, task_id='later')
        merge.select(best, self.run, self.run / 'later', later, 'completed', local, records)
        self.assertTrue(all(status == 'failed' for _, status, _ in best.values()))
        updates = dict(local, MAE=dict(local['MAE'], value=0.), Pearson=dict(local['Pearson'], value=-1.))
        merge.select(best, self.run, self.run / 'later', later, 'completed', updates, records)
        self.assertEqual(best['MAE', 0, 'MAE'][1], 'completed')
        self.assertEqual(best['MAE', 0, 'Pearson'][1], 'failed')

    def test_replay_failed_prefix_and_detect_changed_slot(self):
        folder, task, local, records = self.example('GAR', 2, {})
        hashes = {'data_manifest.json': 'data', 'split_manifest.json': 'split'}
        b.write_json(folder / 'task.json', dict(task, data_sha256='data', split_sha256='split'))
        b.write_json(folder / 'selection.json', local)
        valid = self.splits[2][1]
        val_hash = b.array_hash(valid.astype(np.int64))
        prediction = self.x[valid]
        (folder / 'predictions.f32').write_bytes(prediction.tobytes())
        evidence = {k: local['MAE'][k] for k in ('checkpoint', 'sha256', 'model_sha256')}
        row = dict(records['MAE'], optimizer_steps=14, validation_batches=merge.mt.BATCHES,
                   validation_order_sha256=val_hash, train_metric_reasons={}, train_metric_fallbacks={},
                   retained=evidence)
        journal = folder / 'epochs.jsonl'
        journal.write_text(json.dumps(row) + '\n', encoding='utf-8')
        for name in ('initial', 'failure_state', 'rng_after_failure'):
            (folder / (name + '.pt')).write_bytes(b'synthetic')
        prefix = dict(task=task, epochs=1, optimizer_steps=14, selection=local, journal_sha256=b.sha(journal))
        end = dict(prefix, valid_epochs=1, type='NumericalFailure', attempted_epoch=2, eligible_audit=prefix,
                   rng_correction=dict(epochs_advanced=99), stage='training_prediction', message='synthetic',
                   failure_state_sha256=b.sha(folder / 'failure_state.pt'),
                   rng_after_failure_sha256=b.sha(folder / 'rng_after_failure.pt'))
        b.write_json(folder / 'FAILED.json', end)
        fit = dict.fromkeys(merge.COUNTS, 0)
        fit.update(task, status='failed', valid_epochs=1, committed_steps=14, rng_only_epochs=99,
                   selected_positions=4, checkpoints=1, strict_improvements=1, improved_metrics=4,
                   prediction_rechecks=1, resume_forward_rechecks=1, terminal_sha256=b.sha(folder / 'FAILED.json'),
                   journal_sha256=b.sha(journal), predictions_sha256=b.sha(folder / 'predictions.f32'),
                   initial_sha256=b.sha(folder / 'initial.pt'), max_abs_diff=0., attempted_epoch=2,
                   stage=end['stage'], reason=end['message'], failure_state_sha256=end['failure_state_sha256'])
        fit.update({m + '_valid_epochs': 1 for m in merge.mt.METRICS})
        proof = dict(evidence, task_id=task['task_id'], epoch=1, max_abs_diff=0.,
                     prediction_sha256=b.array_hash(prediction), **records['MAE']['validation'])
        merge.write_csv(self.root / 'fits.csv', [fit])
        merge.write_csv(self.root / 'checkpoints.csv', [proof])
        with (self.root / 'fits.csv').open(encoding='utf-8-sig', newline='') as stream:
            csv_row = next(csv.DictReader(stream))
        checkpoints = merge.mt.index_csv(self.root / 'checkpoints.csv', 'task_id', 'checkpoint')
        args = (folder, task, csv_row, hashes, val_hash)
        self.assertEqual(merge.read_fit(*args, dict(checkpoints)), (fit, local, records))
        (folder / 'slot_0.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'retained weight'):
            merge.read_fit(*args, dict(checkpoints))


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    unittest.main()
