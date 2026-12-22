"""D-006 finite-input overflow recovery and failed-candidate eligibility checks.

All arrays and fit records are artificial; no CCS data or sealed labels are read.
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ccs_batch as batch


class Float64FallbackTests(unittest.TestCase):
    def assert_fallback(self, meta):
        self.assertTrue(meta['used'])
        self.assertEqual(meta['reason'], 'nonfinite_float32_error_arithmetic')
        self.assertEqual(meta['input_dtype'], 'float32')
        self.assertEqual(meta['dtype'], 'float64')
        self.assertIs(meta['cast_before_subtract'], True)

    def test_square_overflow_uses_finite_float64_operands_and_records_trigger(self):
        pred = np.full((4, 1), 1e24, dtype=np.float32)
        truth = np.arange(4, dtype=np.float32)[:, None]
        reasons, fallback = {}, {}
        values = batch.metrics(pred, truth, reasons, fallback)
        error64 = pred.astype(np.float64) - truth.astype(np.float64)
        self.assertEqual(values['MAE'], float(abs(error64).mean()))
        self.assertEqual(values['RMSE'], float(np.sqrt(np.mean(error64 ** 2))))
        self.assertTrue(math.isfinite(values['RMSE']))
        self.assert_fallback(fallback)
        self.assertIsNone(values['Pearson'])
        self.assertIsNone(values['Spearman'])
        self.assertEqual(reasons['Pearson']['reason'], 'constant_prediction')
        self.assertIn('null', json.dumps(dict(values=values, fallback=fallback), allow_nan=False))

    def test_subtraction_overflow_requires_casting_both_operands_before_subtract(self):
        pred = np.array([3e38, -3e38, 2e38, -2e38], dtype=np.float32)
        truth = -pred
        with np.errstate(over='ignore'):
            overflowed_difference = pred - truth
        self.assertFalse(np.isfinite(overflowed_difference).all())
        # Casting an already overflowed subtraction would leave infinities.
        self.assertFalse(np.isfinite(overflowed_difference.astype(np.float64)).all())
        fallback = {}
        actual = batch.metrics(pred, truth, {}, fallback)
        error64 = pred.astype(np.float64) - truth.astype(np.float64)
        self.assertTrue(np.isfinite(error64).all())
        self.assertEqual(actual['MAE'], float(np.abs(error64).mean()))
        self.assertEqual(actual['RMSE'], float(np.sqrt(np.mean(error64 ** 2))))
        self.assert_fallback(fallback)
        self.assertAlmostEqual(actual['Pearson'], -1.0)
        self.assertAlmostEqual(actual['Spearman'], -1.0)

    def test_nonoverflowing_float32_results_preserve_previous_values_exactly(self):
        pred = np.array([1.25, 1.0, 3.125, -1.0, 7.5], dtype=np.float32)
        truth = np.array([0.25, 2.0, 2.5, 6.0, 8.0], dtype=np.float32)
        prior = dict(MAE=float(np.abs(pred - truth).mean()),
                     RMSE=float(((pred - truth) ** 2).mean() ** 0.5),
                     Pearson=float(np.corrcoef(truth, pred, rowvar=False)[0, 1]),
                     Spearman=float(stats.spearmanr(truth, pred)[0]))
        fallback = {}
        self.assertEqual(batch.metrics(pred, truth, {}, fallback), prior)
        self.assertEqual(fallback, {})

    def test_nonfinite_predictions_remain_candidate_numeric_failure(self):
        truth = np.arange(4, dtype=np.float32)
        for bad in (np.nan, np.inf, -np.inf):
            pred = truth.copy()
            pred[1] = bad
            fallback = {}
            with self.subTest(bad=bad), self.assertRaises(batch.NumericalFailure):
                batch.metrics(pred, truth, {}, fallback)
            self.assertEqual(fallback, {})

    def test_nonfinite_labels_are_system_data_errors_not_candidate_failures(self):
        pred = np.arange(4, dtype=np.float32)
        for bad in (np.nan, np.inf, -np.inf):
            truth = pred.copy()
            truth[1] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError) as caught:
                batch.metrics(pred, truth, {}, {})
            self.assertNotIsInstance(caught.exception, batch.NumericalFailure)

    def test_failure_even_in_float64_is_not_silently_replaced(self):
        pred = np.array([1e308, -1e308, 1e308, -1e308], dtype=np.float64)
        truth = np.arange(4, dtype=np.float64)
        with self.assertRaises(batch.NumericalFailure):
            batch.metrics(pred, truth, {}, {})


class FiniteHugeConstantModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.level = torch.nn.Parameter(torch.tensor(1e24, dtype=torch.float32))

    def forward(self, x):
        return self.level.expand(len(x), 1), x


class EpochFallbackTests(unittest.TestCase):
    def test_epoch_preserves_finite_training_checks_and_logs_both_fallbacks(self):
        model = FiniteHugeConstantModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [50, 75], gamma=0.1)
        x = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        y = torch.arange(4, dtype=torch.float32).reshape(4, 1)
        loader = DataLoader(TensorDataset(x, y, torch.arange(4)), batch_size=4)
        diagnostics = {}
        row = batch.epoch_step(model, optimizer, scheduler, torch.nn.L1Loss(), loader, loader, diagnostics)
        self.assertEqual(row['optimizer_steps'], 1)
        self.assertEqual(len(row['numerical_checks']), 1)
        check = row['numerical_checks'][0]
        self.assertTrue(math.isfinite(check['loss']))
        self.assertTrue(all(check[key] for key in ('prediction_finite', 'gradient_finite', 'parameter_finite')))
        for scope in ('train', 'validation'):
            fallback = row[scope + '_metric_fallbacks']
            self.assertTrue(fallback['used'])
            self.assertTrue(fallback['cast_before_subtract'])
        self.assertEqual(diagnostics['completed_step_checks'], row['numerical_checks'])
        self.assertTrue(math.isfinite(row['train_metrics']['RMSE']))
        self.assertTrue(math.isfinite(row['validation']['RMSE']))
        json.dumps(row, allow_nan=False)


class FailedCandidateSelectionTests(unittest.TestCase):
    def test_valid_epochs_of_failed_candidates_compete_and_counts_stay_separate(self):
        matrix = []
        with tempfile.TemporaryDirectory(prefix='d006_selection_', dir=None) as temporary:
            run = Path(temporary)
            for fold in range(5):
                for status in ('COMPLETE', 'FAILED'):
                    task = dict(task_id='%s_f%d' % (status, fold), method='MAE', fold=fold)
                    matrix.append(task)
                    directory = run / 'fits' / task['task_id']
                    directory.mkdir(parents=True)
                    (directory / 'epochs.jsonl').write_text('artificial journal fixture\n', encoding='utf-8')
                    # The failed trajectory's earlier valid epoch must remain eligible.
                    values = (2.0, 3.0, 0.5, 0.6) if status == 'COMPLETE' else (1.0, 2.0, 0.8, 0.9)
                    selection = {name: dict(value=value, epoch=3, checkpoint='valid_epoch_003.pt')
                                 for name, value in zip(batch.METRICS, values)}
                    batch.write_json(directory / (status + '.json'), dict(selection=selection,
                                     journal_sha256=batch.sha(directory / 'epochs.jsonl')))
            summary = batch.summarize(run, {'methods': ['MAE']}, matrix)
            self.assertEqual(summary['completed_fits'], 5)
            self.assertEqual(summary['failed_fits'], 5)
            self.assertEqual(summary['processed_fits'], 10)
            self.assertEqual(summary['unprocessed_fits'], 0)
            self.assertTrue(summary['grid_complete'])
            self.assertEqual(summary['method_fit_coverage']['MAE'], dict(completed=5, failed=5, expected=10))
            chosen = batch.load_json(run / 'selection_manifest.json')
            for fold in range(5):
                for metric in batch.METRICS:
                    self.assertEqual(chosen['MAE'][str(fold)][metric]['task']['task_id'], 'FAILED_f%d' % fold)
            self.assertEqual(summary['validation']['MAE']['MAE']['mean'], 1.0)
            self.assertAlmostEqual(summary['validation']['MAE']['Pearson']['mean'], 0.8)


class FailedCandidateAuditTests(unittest.TestCase):
    """Only artificial files: prove failed records cannot invent eligible epochs."""
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='d006_failed_audit_', dir=None)
        self.directory = Path(self.temporary.name)
        self.task = dict(task_id='synthetic_failed_candidate', method='MAE', fold=0)
        self.config = dict(epochs=100)
        self.train_ids = np.arange(659)
        self.rng = batch.get_rng()
        self.rng_hash = batch.array_hash(self.rng['torch'].numpy())
        (self.directory / 'epochs.jsonl').write_text('', encoding='utf-8')
        batch.save_torch(self.directory / 'failure_state.pt', {'task': self.task, 'model': {'toy': torch.tensor(float('nan'))}})
        batch.save_torch(self.directory / 'rng_after_failure.pt', self.rng)
        self.record = dict(task=self.task, valid_epochs=0, selection={}, eligible_audit=None,
                           journal_sha256=batch.sha(self.directory / 'epochs.jsonl'),
                           failure_state_sha256=batch.sha(self.directory / 'failure_state.pt'),
                           rng_after_failure_sha256=batch.sha(self.directory / 'rng_after_failure.pt'),
                           rng_correction={'final_rng': {'torch': self.rng_hash}})
        self.write_record()

    def tearDown(self):
        self.temporary.cleanup()

    def write_record(self):
        batch.write_json(self.directory / 'FAILED.json', self.record)

    def audit(self):
        return batch.audit_failed(self.directory, self.task, self.config, self.train_ids)

    def add_one_valid_epoch(self):
        values = dict(MAE=1.0, RMSE=1.5, Pearson=0.6, Spearman=0.7)
        row = dict(epoch=1, validation=values, train_metrics=values, train_loss=1.0,
                   optimizer_steps=2, batches=[list(range(256)), list(range(256, 512))],
                   rng_before=self.rng_hash, rng_after=self.rng_hash)
        (self.directory / 'epochs.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
        weights = {'toy_weight': torch.tensor([1.0])}
        checkpoint = self.directory / 'epoch_001.pt'
        batch.save_torch(checkpoint, dict(epoch=1, task=self.task, model=weights, validation=values))
        selected = {metric: dict(value=value, epoch=1, checkpoint=checkpoint.name,
                                 sha256=batch.sha(checkpoint), model_sha256=batch.model_hash(weights))
                    for metric, value in values.items()}
        batch.write_json(self.directory / 'selection.json', selected)
        batch.save_torch(self.directory / 'resume.pt', dict(epoch=1, task=self.task, best=selected, rng=self.rng,
                         journal_sha256=batch.sha(self.directory / 'epochs.jsonl')))
        checked = batch.audit_fit(self.directory, self.task, dict(epochs=1), self.train_ids)
        self.record.update(valid_epochs=1, eligible_audit=checked, selection=selected,
                           journal_sha256=batch.sha(self.directory / 'epochs.jsonl'))
        self.write_record()

    def test_zero_epoch_failure_has_no_eligible_checkpoint(self):
        checked = self.audit()
        self.assertEqual(checked['valid_epochs'], 0)
        self.assertEqual(checked['selection'], {})

    def test_zero_epoch_failure_cannot_invent_a_selection(self):
        self.record['selection'] = {'MAE': {'value': 0.1, 'epoch': 1}}
        self.write_record()
        with self.assertRaisesRegex(ValueError, 'Zero-epoch'):
            self.audit()

    def test_rng_file_corruption_is_rejected_before_loading(self):
        with (self.directory / 'rng_after_failure.pt').open('ab') as f:
            f.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'RNG correction changed'):
            self.audit()

    def test_rng_final_hash_metadata_must_match_corrected_state(self):
        self.record['rng_correction']['final_rng']['torch'] = 'wrong_hash'
        self.write_record()
        with self.assertRaisesRegex(ValueError, 'RNG hash mismatch'):
            self.audit()

    def test_earlier_valid_epoch_remains_eligible_after_failure(self):
        self.add_one_valid_epoch()
        checked = self.audit()
        self.assertEqual(checked['valid_epochs'], 1)
        self.assertEqual(set(checked['selection']), set(batch.METRICS))
        self.assertEqual(checked['selection']['MAE']['epoch'], 1)

    def test_failed_record_cannot_change_prior_audited_selection(self):
        self.add_one_valid_epoch()
        # Mutate just the advertised selection while leaving its audited evidence intact.
        self.record['selection'] = json.loads(json.dumps(self.record['selection']))
        self.record['selection']['MAE']['value'] = 0.01
        self.write_record()
        with self.assertRaisesRegex(ValueError, 'eligibility changed'):
            self.audit()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
