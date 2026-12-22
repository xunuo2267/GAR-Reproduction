"""Shared author-compatible CPU batch. No test array is materialized here."""
import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import psutil
import scipy
from scipy import stats
import sklearn
from sklearn.model_selection import KFold
import torch
from torch.utils.data import DataLoader, TensorDataset, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'original' / 'GAR'))
from models import MLP
from loss import GAR
from src.ccs_objectives import SIX, Objective
from src.ccs_rng_failure import rng_hashes, advance_failed_candidate
from src.pt_locations import origins, locate

GIB = 1024 ** 3
METRICS = ('MAE', 'RMSE', 'Pearson', 'Spearman')


class NumericalFailure(FloatingPointError):
    """Confirmed model numerical failure; isolated to one candidate under D-006."""

EXPECTED_X = 'a6de0b64eead50628868a07c940e5269e3aed9999cf83895ec850e7243a5a98e'
EXPECTED_Y = '026963e05488ac8cc8e8b3cb7e40e863cd6602df4c85f896ea74aac9926b9534'


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def model_hash(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def atomic_replace(source, destination, attempts=20):
    """Bounded retry for Windows sharing violations; never delete either file."""
    for attempt in range(attempts):
        try:
            os.replace(str(source), str(destination))
            return
        except PermissionError as error:
            transient = getattr(error, 'winerror', None) in (5, 32, 33) or error.errno == 13
            if not transient or attempt + 1 == attempts:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.2))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    atomic_replace(tmp, path)


def save_torch(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    atomic_replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def get_rng():
    return {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(), 'python': random.getstate()}


def set_rng(state):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def seed_call(seed):
    # Author set_all_seeds only covers NumPy and Torch. RankSim additionally
    # uses a separately archived, initially unseeded Python state per call.
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def consume_sealed_test_rng():
    # Sequential DataLoader iterator consumes a base seed even with no shuffle.
    # This matches that RNG effect without opening test inputs or labels.
    torch.empty((), dtype=torch.int64).random_()


def load_development(path):
    with np.load(str(path), allow_pickle=False) as archive:
        x = archive['trX'].astype(np.float32)
        y = archive['trY'].astype(np.float32)
    if x.shape != (824, 8) or y.shape != (824, 1):
        raise ValueError('CCS development shape mismatch')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise FloatingPointError('Nonfinite development data')
    manifest = {'keys_accessed': ['trX', 'trY'], 'x_shape': list(x.shape), 'y_shape': list(y.shape),
                'x_sha256': array_hash(x), 'y_sha256': array_hash(y),
                'preprocessing': 'Author cached arrays, float32 cast only; no fit or restandardization',
                'limitation': 'Cached scaler provenance and external sample IDs unresolved; author-compatible T, not leakage-free B'}
    return x, y, manifest


def make_splits(n):
    return list(KFold(n_splits=5, shuffle=False).split(np.arange(n)))


def tasks(config):
    result = []
    for method in config['methods']:
        for wi, wd in enumerate(config['weight_decays']):
            for li, lr in enumerate(config['learning_rates']):
                call_id = '{}_lr{}_wd{}'.format(method, li, wi)
                for fold in range(5):
                    for trajectory, parameter in enumerate(config['parameters'][method]):
                        result.append(dict(task_id='{}_f{}_t{}'.format(call_id, fold, trajectory),
                                           method=method, lr=lr, weight_decay=wd, fold=fold,
                                           trajectory=trajectory, parameter=parameter, call_id=call_id,
                                           call_start=(fold == 0 and trajectory == 0)))
    return result


def better(metric, value, incumbent):
    if value is None and metric in ('Pearson', 'Spearman'):
        return False
    if value is None:
        raise FloatingPointError('Missing error selection metric ' + metric)
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite selection metric ' + metric)
    if incumbent is None:
        return True
    return value < incumbent if metric in ('MAE', 'RMSE') else value > incumbent


def metrics(pred, truth, reasons=None, fallbacks=None):
    pred = np.asarray(pred).reshape(-1)
    truth = np.asarray(truth).reshape(-1)
    if not np.isfinite(truth).all():
        raise ValueError('Nonfinite truth: data anomaly')
    if not np.isfinite(pred).all():
        raise NumericalFailure('Nonfinite prediction')
    if len(pred) != len(truth) or len(pred) < 2:
        raise ValueError('Metric arrays need equal length >= 2')
    with np.errstate(over='ignore', invalid='ignore'):
        result = dict(MAE=float(np.abs(pred - truth).mean()),
                      RMSE=float(((pred - truth) ** 2).mean() ** 0.5))
    if not all(math.isfinite(v) for v in result.values()):
        # Convert BOTH operands before subtraction/square, not the overflowed result.
        error64 = pred.astype(np.float64) - truth.astype(np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            result = dict(MAE=float(np.abs(error64).mean()), RMSE=float(np.sqrt(np.mean(error64 ** 2))))
        if not all(math.isfinite(v) for v in result.values()):
            raise NumericalFailure('Nonfinite MAE/RMSE even after float64 fallback')
        if fallbacks is not None:
            fallbacks.update(used=True, reason='nonfinite_float32_error_arithmetic', input_dtype=str(pred.dtype),
                             dtype='float64', cast_before_subtract=True)
    if np.all(truth == truth[0]):
        raise FloatingPointError('Constant truth is outside the approved prediction-only exception')
    if np.all(pred == pred[0]):
        reason = dict(reason='constant_prediction', prediction_finite=True, prediction_unique=1,
                      truth_unique=int(len(np.unique(truth))), sample_count=len(pred), prediction_value=float(pred[0]))
        for metric in ('Pearson', 'Spearman'):
            result[metric] = None
            if reasons is not None:
                reasons[metric] = dict(reason)
        return result
    result.update(Pearson=float(np.corrcoef(truth, pred, rowvar=False)[0, 1]),
                  Spearman=float(stats.spearmanr(truth, pred)[0]))
    if not all(math.isfinite(v) for v in result.values()):
        error = FloatingPointError('Nonfinite evaluation metric')
        error.diagnostics = {'metric_values': {k: v if math.isfinite(v) else None for k, v in result.items()},
                             'prediction_min': float(pred.min()), 'prediction_max': float(pred.max()),
                             'prediction_unique': int(len(np.unique(pred))),
                             'truth_unique': int(len(np.unique(truth)))}
        raise error
    return result


def build_model(config=None):
    if config and config.get('dataset') == 'parkinson-total':
        return MLP(input_dim=19, hidden_sizes=(128, 256, 128, 64), num_classes=1)
    return MLP(input_dim=8, hidden_sizes=(16, 32, 16, 8), num_classes=1)


def epoch_step(model, optimizer, scheduler, criterion, train_loader, valid_loader, diagnostics=None, epoch=None,
               track_indices=False):
    row = {'rng_before': array_hash(torch.get_rng_state().numpy())}
    extended = isinstance(criterion, Objective)
    if extended:
        row.update(objective=criterion.stage(epoch), rng_start=rng_hashes())
    checks = []
    diagnostics = diagnostics if diagnostics is not None else {}
    model.train()
    losses, predictions, truths, batches = [], [], [], []
    for bx, by, ids in train_loader:
        optimizer.zero_grad()
        pred, features = model(bx)
        diagnostics.update(stage='training_prediction', last_batch_ids=ids.tolist(),
                           last_prediction=pred.detach().clone(), last_truth=by.detach().clone())
        if not bool(torch.isfinite(pred).all()):
            raise NumericalFailure('Nonfinite training prediction')
        if extended:
            diagnostics.update(stage='training_feature', last_features=features.detach().clone(),
                               objective=row['objective'])
            if not bool(torch.isfinite(features).all()):
                raise NumericalFailure('Nonfinite training features')
            loss = criterion(pred, features, by, epoch)
        else:
            loss = criterion(pred, by)
        diagnostics.update(stage='training_loss', last_loss=loss.detach().clone())
        if not bool(torch.isfinite(loss)):
            raise NumericalFailure('Nonfinite loss')
        predictions.append(pred.detach().numpy())
        truths.append(by.numpy())
        batches.append(ids.tolist())
        losses.append(float(loss.detach()))
        loss.backward()
        diagnostics['stage'] = 'training_gradient'
        missing = [name for name, p in model.named_parameters() if p.grad is None]
        expected = ['fc.weight', 'fc.bias'] if row.get('objective') == 'representation' else []
        if missing != expected:
            raise RuntimeError('Unexpected disconnected gradients: ' + str(missing))
        if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
            raise NumericalFailure('Nonfinite gradient')
        optimizer.step()
        diagnostics['stage'] = 'training_parameters'
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise NumericalFailure('Nonfinite model state')
        checks.append(dict(loss=float(loss.detach()), prediction_finite=True, gradient_finite=True, parameter_finite=True))
        if extended:
            checks[-1]['disconnected'] = missing
            if criterion.method == 'RNC':
                checks[-1]['unused_term_finite'] = bool(torch.isfinite(criterion.auxiliary))
        diagnostics['completed_step_checks'] = checks
    scheduler.step()
    model.eval()
    vp, vy, validation_ids = [], [], []
    with torch.no_grad():
        for bx, by, idx in valid_loader:
            if track_indices:
                validation_ids.append(idx.numpy())
            pred, _ = model(bx)
            diagnostics.update(stage='validation_prediction', last_prediction=pred.detach().clone(), last_truth=by.detach().clone())
            if not bool(torch.isfinite(pred).all()):
                raise NumericalFailure('Nonfinite validation prediction')
            vp.append(pred.numpy())
            vy.append(by.numpy())
    consume_sealed_test_rng()
    if track_indices:
        used = np.asarray(batches, dtype=np.int64).ravel()
        dropped = np.setdiff1d(train_loader.dataset.indices, used)
        row.update(validation_batches=[len(v) for v in validation_ids],
                   validation_order_sha256=array_hash(np.concatenate(validation_ids).astype(np.int64)),
                   dropped_sha256=array_hash(dropped.astype(np.int64)))
    if extended:
        row['rng_end'] = rng_hashes()
    train_reasons, valid_reasons = {}, {}
    train_fallbacks, valid_fallbacks = {}, {}
    diagnostics['stage'] = 'metrics'
    row.update(train_loss=float(np.mean(losses)), train_metrics=metrics(np.concatenate(predictions), np.concatenate(truths), train_reasons, train_fallbacks),
               validation=metrics(np.concatenate(vp), np.concatenate(vy), valid_reasons, valid_fallbacks), batches=batches,
               train_metric_reasons=train_reasons, validation_metric_reasons=valid_reasons,
               train_metric_fallbacks=train_fallbacks, validation_metric_fallbacks=valid_fallbacks, numerical_checks=checks,
               optimizer_steps=len(losses), lr_next=optimizer.param_groups[0]['lr'],
               rng_after=array_hash(torch.get_rng_state().numpy()))
    return row


class ResourceStop(RuntimeError):
    pass


class Budget:
    def __init__(self, run, config, elapsed=0):
        self.run, self.config, self.elapsed = run, config, elapsed
        self.start = time.monotonic()
        self.proc = psutil.Process()
        self.min_available = psutil.virtual_memory().available
        self.peak_rss = self.proc.memory_info().rss
        self.low = threading.Event()
        self.closed_sizes = {}
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    def poll(self):
        while not self.done.wait(0.05):
            a = psutil.virtual_memory().available
            self.min_available = min(a, self.min_available)
            self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
            if a < self.config['stop_available_gib'] * GIB:
                self.low.set()

    def seconds(self):
        return self.elapsed + time.monotonic() - self.start

    def size(self):
        # paper5 contains this batch's original incident, continuation and console logs.
        def total(path):
            if path in self.closed_sizes:
                return self.closed_sizes[path]
            size = 0
            closed = False
            with os.scandir(str(path)) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        size += total(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        size += entry.stat(follow_symlinks=False).st_size
                        if entry.name in ('COMPLETE.json', 'FAILED.json'):
                            closed = True
            if closed and os.path.basename(os.path.dirname(path)) == 'fits':
                self.closed_sizes[path] = size
            return size
        return total(self.run.parent)

    def check(self, disk=False):
        if self.low.is_set() or psutil.virtual_memory().available < self.config['stop_available_gib'] * GIB:
            raise ResourceStop('Available memory below 2.0 GiB')
        if self.seconds() >= self.config['max_training_seconds']:
            raise ResourceStop('Training wall clock reached {} seconds'.format(self.config['max_training_seconds']))
        if disk:
            reserve = self.config.get('reserve_mib', 16)
            if self.size() >= self.config['max_artifact_bytes'] - reserve * 1024 ** 2:
                raise ResourceStop('Artifact size reached cap minus {} MiB safety reserve'.format(reserve))
            if 'volume_floor_gib' in self.config and shutil.disk_usage(self.run).free < (
                    self.config['volume_floor_gib'] * GIB + reserve * 1024 ** 2):
                raise ResourceStop('Volume at free space safety threshold')


def audit_metric_values(values, reasons):
    if set(values) != set(METRICS):
        raise ValueError('Missing or unknown metrics')
    for metric, value in values.items():
        if value is None:
            proof = reasons.get(metric, {})
            if (metric not in ('Pearson', 'Spearman') or proof.get('reason') != 'constant_prediction'
                    or proof.get('prediction_finite') is not True or proof.get('prediction_unique') != 1
                    or proof.get('truth_unique', 0) < 2 or proof.get('sample_count', 0) < 2):
                raise ValueError('Null metric lacks finite constant-prediction evidence')
        elif not math.isfinite(value):
            raise ValueError('Nonfinite journal values')
        elif metric in reasons:
            raise ValueError('Reason attached to finite metric')


def audit_fit(directory, task, config, train_ids):
    rows = [json.loads(s) for s in (directory / 'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    if [r['epoch'] for r in rows] != list(range(1, config['epochs'] + 1)):
        raise ValueError('Epoch journal missing, duplicate, or out of order')
    best = {}
    allowed = set(train_ids.tolist())
    pt = config.get('dataset') == 'parkinson-total'
    steps = config.get('steps_per_epoch', 2)
    if pt:
        valid_ids = np.arange(task['fold'] * 940, (task['fold'] + 1) * 940, dtype=np.int64)
        if len(allowed) != 3760 or allowed != set(range(4700)) - set(valid_ids):
            raise ValueError('Incorrect Total fold')
        valid_hash = array_hash(valid_ids)
    previous_rng = None
    previous_states = None
    for row in rows:
        if task['method'] in SIX:
            phase = (('representation' if row['epoch'] <= 50 else 'mae_finetuning')
                     if task['method'] == 'RNC' else task['method'])
            expected = ['fc.weight', 'fc.bias'] if phase == 'representation' else []
            if (row['objective'] != phase or len(row['numerical_checks']) != 2
                    or any(c['disconnected'] != expected or not math.isfinite(c['loss'])
                           or not (c['gradient_finite'] and c['prediction_finite'] and c['parameter_finite'])
                           for c in row['numerical_checks'])):
                raise ValueError('Numerical/phase evidence mismatch')
            if ((previous_states is not None and row['rng_start'] != previous_states)
                    or row['rng_start']['torch'] != row['rng_before']
                    or row['rng_end']['torch'] != row['rng_after']
                    or row['rng_start']['numpy'] != row['rng_end']['numpy']
                    or (task['method'] != 'RankSim' and row['rng_start']['python'] != row['rng_end']['python'])):
                raise ValueError('Extended RNG journal discontinuity')
            previous_states = row['rng_end']
        audit_metric_values(row['validation'], row.get('validation_metric_reasons', {}))
        audit_metric_values(row['train_metrics'], row.get('train_metric_reasons', {}))
        for field in ('train_metric_fallbacks', 'validation_metric_fallbacks'):
            fallback = row.get(field, {})
            if fallback and (fallback.get('used') is not True or fallback.get('dtype') != 'float64'
                             or fallback.get('cast_before_subtract') is not True
                             or fallback.get('reason') != 'nonfinite_float32_error_arithmetic'):
                raise ValueError('Invalid float64 fallback evidence')
        if not math.isfinite(row['train_loss']):
            raise ValueError('Nonfinite journal values')
        if previous_rng is not None and row['rng_before'] != previous_rng:
            raise ValueError('RNG journal discontinuity')
        previous_rng = row['rng_after']
        ids = [i for b in row['batches'] for i in b]
        if (row['optimizer_steps'] != steps or len(row['batches']) != steps or
                any(len(group) != 256 for group in row['batches']) or
                len(set(ids)) != steps * 256 or not set(ids) <= allowed):
            raise ValueError('Invalid training batch membership/count')
        if pt:
            if (row['validation_batches'] != [256, 256, 256, 172] or row['validation_order_sha256'] != valid_hash
                    or row['dropped_sha256'] != array_hash(np.array(sorted(allowed - set(ids)), dtype=np.int64))):
                raise ValueError('Total validation order or dropped training positions differ')
            checks = row['numerical_checks']
            if (len(checks) != steps or any(not (c['prediction_finite'] and c['gradient_finite']
                                              and c['parameter_finite'] and math.isfinite(c['loss'])) for c in checks)
                    or float(np.mean([c['loss'] for c in checks])) != row['train_loss']):
                raise ValueError('Total step evidence mismatch')
            expected_lr = task['lr']
            for milestone in config['milestones']:
                if row['epoch'] >= milestone:
                    expected_lr *= config['gamma']
            if row['lr_next'] != expected_lr:
                raise ValueError('Total learning rate mismatch')
        for metric, value in row['validation'].items():
            if better(metric, value, best.get(metric, {}).get('value')):
                best[metric] = {'value': value, 'epoch': row['epoch']}
    selected = load_json(directory / 'selection.json')
    if set(selected) != set(best):
        raise ValueError('Selection metric coverage disagrees with journal')
    for metric in METRICS:
        if metric not in best:
            continue
        item = selected[metric]
        if (item['epoch'], item['value']) != (best[metric]['epoch'], best[metric]['value']):
            raise ValueError('Selection disagrees with full epoch journal')
        path = directory / item['checkpoint']
        if sha(path) != item['sha256']:
            raise ValueError('Checkpoint file hash mismatch')
        ckpt = torch.load(str(path), map_location='cpu')
        if ckpt['epoch'] != item['epoch'] or ckpt['task'] != task or model_hash(ckpt['model']) != item['model_sha256']:
            raise ValueError('Checkpoint metadata/state mismatch')
    final = torch.load(str(directory / 'resume.pt'), map_location='cpu')
    if final['epoch'] != config['epochs'] or final['journal_sha256'] != sha(directory / 'epochs.jsonl') or final['task'] != task or final['best'] != selected:
        raise ValueError('Recovery snapshot/journal mismatch')
    if array_hash(final['rng']['torch'].numpy()) != rows[-1]['rng_after']:
        raise ValueError('Recovery RNG differs from journal')
    if previous_states and rng_hashes(final['rng']) != previous_states:
        raise ValueError('Recovery global RNG differs from journal')
    return {'task': task, 'epochs': len(rows), 'optimizer_steps': sum(r['optimizer_steps'] for r in rows),
            'selection': selected, 'journal_sha256': sha(directory / 'epochs.jsonl'),
            'resume_sha256': sha(directory / 'resume.pt')}


def audit_failed(directory, task, config, train_ids):
    record = load_json(directory / 'FAILED.json')
    if record['task'] != task or sha(directory / 'failure_state.pt') != record['failure_state_sha256']:
        raise ValueError('Failed candidate identity/state mismatch')
    if sha(directory / 'rng_after_failure.pt') != record['rng_after_failure_sha256']:
        raise ValueError('Failed candidate RNG correction changed')
    if sha(directory / 'epochs.jsonl') != record['journal_sha256']:
        raise ValueError('Failed candidate journal changed')
    if record['valid_epochs']:
        checked = audit_fit(directory, task, dict(config, epochs=record['valid_epochs']), train_ids)
        if checked != record['eligible_audit'] or checked['selection'] != record['selection']:
            raise ValueError('Failed candidate eligibility changed')
    elif record['selection'] or (directory / 'epochs.jsonl').stat().st_size:
        raise ValueError('Zero-epoch failure has unverified candidates')
    state = torch.load(str(directory / 'rng_after_failure.pt'), map_location='cpu')
    if array_hash(state['torch'].numpy()) != record['rng_correction']['final_rng']['torch']:
        raise ValueError('Failed candidate RNG hash mismatch')
    if task['method'] in SIX and rng_hashes(state) != record['rng_correction']['final_rng']:
        raise ValueError('Failed candidate extended RNG hash mismatch')
    return record


def summarize(run, config, matrix, require_complete=True):
    archived = origins(run) if config.get('dataset') == 'parkinson-total' else {}
    selections = {method: {str(f): {} for f in range(5)} for method in config['methods']}
    done, failed = [], []
    for task in matrix:
        directory = locate(run, archived, task['task_id'])
        marker = directory / 'COMPLETE.json'
        if not marker.exists() and (directory / 'FAILED.json').exists():
            marker = directory / 'FAILED.json'
        if not marker.exists():
            if require_complete:
                raise ValueError('Missing completed fit ' + task['task_id'])
            continue
        result = load_json(marker)
        if sha(directory / 'epochs.jsonl') != result['journal_sha256']:
            raise ValueError('Completed journal changed')
        (failed if marker.name == 'FAILED.json' else done).append(task['task_id'])
        dest = selections[task['method']][str(task['fold'])]
        for metric, item in result['selection'].items():
            if better(metric, item['value'], dest.get(metric, {}).get('value')):
                dest[metric] = dict(item, task=task, path=os.path.relpath(directory / item['checkpoint'], run))
    summary = {}
    for method, folds in selections.items():
        summary[method] = {}
        for metric in METRICS:
            values = [folds[str(f)].get(metric, {}).get('value') for f in range(5)]
            present = [v for v in values if v is not None]
            summary[method][metric] = {'fold_values': values, 'valid_folds': len(present),
                'missing_folds': [f for f, v in enumerate(values) if v is None],
                'mean': float(np.mean(present)) if len(present) == 5 else None,
                'std_ddof1': float(np.std(present, ddof=1)) if len(present) == 5 else None}
            for fold in folds.values():
                if metric not in fold:
                    fold[metric] = {'value': None, 'missing_reason': 'no_valid_audited_candidate'}
    write_json(run / 'selection_manifest.json', selections)
    coverage = {method: {'completed': sum(t['method'] == method and t['task_id'] in done for t in matrix),
                         'failed': sum(t['method'] == method and t['task_id'] in failed for t in matrix),
                         'expected': sum(t['method'] == method for t in matrix)} for method in config['methods']}
    result = {'completed_fits': len(done), 'failed_fits': len(failed), 'processed_fits': len(done) + len(failed),
              'unprocessed_fits': len(matrix) - len(done) - len(failed), 'expected_fits': len(matrix), 'validation': summary,
              'method_fit_coverage': coverage, 'grid_complete': len(done) + len(failed) == len(matrix),
              'validation_scope': 'all audited valid epochs, including before candidate numerical failure; nulls excluded per metric',
              'test_evaluated': False, 'statistical_unit': '5 shared development folds; descriptive sample SD, no significance inference'}
    write_json(run / 'validation_summary.json', result)
    return result


def source_manifest(six=False):
    files = ['src/release_pins.py', 'src/ccs_batch.py', 'experiments/run_ccs_paper5.py', 'configs/ccs_paper5.json',
             'tests/test_ccs_batch.py', 'tests/test_ccs_integrity.py', 'tests/verify_ccs_rng.py',
             'tests/test_ccs_constant.py',
             'tests/test_ccs_resume_import.py', 'experiments/audit_ccs_run.py',
             'src/ccs_rng_failure.py', 'tests/verify_ccs_failure_rng.py', 'tests/test_ccs_d006.py',
             'experiments/check_ccs_d006_failure.py',
             'tests/test_ccs_atomic_io.py',
             'original/GAR/models.py', 'original/GAR/loss.py', 'original/GAR/main.py', 'original/GAR/utils.py']
    if six:
        files.extend(['src/ccs_objectives.py', 'src/ccs_six_trace.py', 'experiments/run_ccs_six.py',
                      'experiments/summarize_ccs_grid.py',
                      'configs/ccs_six.json', 'tests/test_ccs_six_losses.py',
                      'tests/test_ccs_six_pipeline.py', 'experiments/verify_ccs_selection.py'])
    return {p: sha(ROOT / p) for p in files}


def prepare(run, config, x, y, data_info):
    pt = config.get('dataset') == 'parkinson-total'
    run.mkdir(parents=True, exist_ok=False)
    (run / 'fits').mkdir()
    write_json(run / 'config.json', config)
    write_json(run / 'tasks.json', tasks(config))
    if not pt:
        data_info['cache_file_sha256'] = sha(ROOT / 'original/GAR/data/CCS.npz')
        data_info['row_ids'] = 'Positions 0..823 of cached development arrays'
    data_info['duplicate_development_feature_rows'] = len(x) - len(np.unique(x, axis=0))
    splits = {}
    for f, (ti, vi) in enumerate(make_splits(len(x))):
        if set(ti) & set(vi) or sorted(list(ti) + list(vi)) != list(range(len(x))):
            raise ValueError('Development split overlap/gap')
        shared_x = set(map(tuple, x[ti])) & set(map(tuple, x[vi]))
        splits[str(f)] = {'train': ti.tolist(), 'validation': vi.tolist(),
                         'shared_feature_patterns': len(shared_x),
                         'validation_rows_with_training_feature_match': sum(tuple(a) in shared_x for a in x[vi]),
                         'train_sha256': array_hash(ti.astype(np.int64)), 'validation_sha256': array_hash(vi.astype(np.int64))}
    write_json(run / 'data_manifest.json', data_info)
    write_json(run / 'split_manifest.json', splits)
    git = subprocess.run(['git', 'status', '--short'], cwd=str(ROOT), capture_output=True, text=True)
    manifest = {'started_at': now(), 'command': subprocess.list2cmdline([sys.executable] + sys.argv),
                'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
                'torch': torch.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__,
                'sklearn': sklearn.__version__, 'psutil': psutil.__version__,
                'git_commit': None, 'git_note': 'Pinned source SHA256 snapshots define version',
                'git_status': git.stdout,
                'startup_available_bytes': psutil.virtual_memory().available}
    if pt:
        from src import pt_batch
        manifest.update(source_sha256=pt_batch.source_manifest(), run_id=run.name, approval_id=config['approval_id'],
                        device='cpu', cuda=torch.version.cuda, startup_free_bytes=shutil.disk_usage(run).free,
                        input_sha256={name: sha(run / name) for name in pt_batch.INPUTS})
        pt_batch.check_environment(manifest)
    else:
        manifest['source_sha256'] = source_manifest('reference_run' in config)
    if 'reference_run' in config:
        origin = ROOT / config['reference_run']
        for file in ('data_manifest.json', 'split_manifest.json'):
            if load_json(origin / file) != load_json(run / file):
                raise ValueError('D-006 frozen data or splits differ: ' + file)
        old = load_json(origin / 'manifest.json')
        for key in ('torch', 'numpy', 'scipy', 'sklearn', 'python'):
            if manifest[key] != old[key]:
                raise ValueError('Environment mismatch with D-006: ' + key)
        for name, digest in old['source_sha256'].items():
            if name.startswith('original/') and manifest['source_sha256'][name] != digest:
                raise ValueError('Original source drift: ' + name)
        # The author does not seed Python random. Emulate separate process
        # defaults once, then store the actual initial states to make them replayable.
        states = {t['call_id']: random.Random().getstate() for t in tasks(config)
                  if t['method'] == 'RankSim' and t['call_start']}
        if config.get('replay_rank_states'):
            archived = Path(config['replay_rank_states'])
            if sha(archived) != load_json(archived.parent / 'manifest.json')['rank_call_states_sha256']:
                raise ValueError('Archived RankSim state hash mismatch')
            replay = torch.load(str(archived), map_location='cpu')
            if set(replay) != set(states):
                raise ValueError('Archived RankSim call list mismatch')
            states = replay
        save_torch(run / 'rank_call_states.pt', states)
        manifest['rank_call_states_sha256'] = sha(run / 'rank_call_states.pt')
        manifest['reference_selection_sha256'] = sha(origin / 'selection_manifest_audited.json')
    write_json(run / 'manifest.json', manifest)
    snapshot = run / 'source_snapshot'
    for rel in manifest['source_sha256']:
        dest = snapshot / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / rel).read_bytes())


def import_approved_checkpoint(origin, run, config):
    """Import only the explicitly approved incidents, preserving the original evidence."""
    origin = Path(origin).resolve()
    known = {str((ROOT / 'results/A/A2a_CCS/paper5/ccs_20261213_0203').resolve()): (0, 13, 'Nonfinite evaluation metric'),
             str((ROOT / 'results/A/A2a_CCS/paper5/ccs_20261213_d005_resume').resolve()): (86, 33, 'Nonfinite MAE/RMSE'),
             str((ROOT / 'results/A/A2a_CCS/paper5/ccs_20261213_d006_resume').resolve()): (139, 5, 'progress.json.tmp')}
    if str(origin) not in known or origin == run.resolve():
        raise ValueError('No approval for this recovery source')
    n_complete, saved_epoch, expected_error = known[str(origin)]
    old_config = load_json(origin / 'config.json')
    metadata = ('amendment_id', 'constant_correlation_policy', 'continuation_approval_id', 'error_metric_policy', 'candidate_failure_policy')
    scientific = {k: v for k, v in config.items() if k not in metadata}
    if {k: v for k, v in old_config.items() if k not in metadata} != scientific:
        raise ValueError('Approved continuation cannot change frozen numerical config')
    incident = load_json(origin / 'INCIDENT.json')
    io_recovery = n_complete == 139
    if io_recovery:
        if incident['type'] != 'PermissionError' or expected_error not in incident['message'] or '[WinError 5]' not in incident['message']:
            raise ValueError('Unrecognized I/O incident requires review')
    elif incident['type'] != 'FloatingPointError' or incident['message'] != expected_error:
        raise ValueError('Different incident requires review')
    old_manifest = load_json(origin / 'manifest.json')
    for rel, value in old_manifest['source_sha256'].items():
        if rel.startswith('original/') and sha(ROOT / rel) != value:
            raise ValueError('Author source changed')
    for name in ('data_manifest.json', 'split_manifest.json', 'tasks.json'):
        if sha(origin / name) != sha(run / name):
            raise ValueError('Continuation data/splits/task order changed: ' + name)
    task = tasks(config)[n_complete]
    if incident['task'] != task or incident['completed_fits'] + incident.get('failed_fits', 0) != n_complete:
        raise ValueError('Unexpected reviewed incident position')
    progress_source = origin / ('progress.json.tmp' if io_recovery else 'progress.json')
    prior = load_json(progress_source)
    old_fit = origin / 'fits' / task['task_id']
    if prior['epoch'] != saved_epoch or sha(old_fit / 'resume.pt') != prior['resume_sha256']:
        raise ValueError('Approved recovery hash mismatch')
    checked = audit_fit(old_fit, task, dict(config, epochs=saved_epoch), make_splits(824)[task['fold']][0])
    cp = torch.load(str(old_fit / 'resume.pt'), map_location='cpu')
    if cp['scheduler']['last_epoch'] != saved_epoch or cp['optimizer']['param_groups'][0]['lr'] != task['lr']:
        raise ValueError('Recovery optimizer/scheduler mismatch')
    if not all(bool(torch.isfinite(v).all()) for v in cp['model'].values()):
        raise FloatingPointError('Nonfinite recovery parameters')
    for state in cp['optimizer']['state'].values():
        if not all(bool(torch.isfinite(v).all()) for v in state.values() if torch.is_tensor(v)):
            raise FloatingPointError('Nonfinite recovery optimizer state')
    target = run / 'fits' / task['task_id']
    shutil.copytree(str(old_fit), str(target))
    copied = {str(p.relative_to(old_fit)): sha(p) for p in old_fit.rglob('*') if p.is_file()}
    if not all(sha(target / p) == h for p, h in copied.items()):
        raise ValueError('Continuation copy mismatch')
    imported, imported_epochs = {}, saved_epoch
    for earlier in tasks(config)[:n_complete]:
        original_dir = origin / 'fits' / earlier['task_id']
        if (original_dir / 'FAILED.json').exists():
            earlier_audit = audit_failed(original_dir, earlier, config, make_splits(824)[earlier['fold']][0])
            imported_epochs += earlier_audit['valid_epochs']
        else:
            earlier_audit = audit_fit(original_dir, earlier, config, make_splits(824)[earlier['fold']][0])
            if earlier_audit != load_json(original_dir / 'COMPLETE.json'):
                raise ValueError('Imported completed fit audit changed')
            imported_epochs += earlier_audit['epochs']
        new_dir = run / 'fits' / earlier['task_id']
        shutil.copytree(str(original_dir), str(new_dir))
        inventory = {str(p.relative_to(original_dir)): sha(p) for p in original_dir.rglob('*') if p.is_file()}
        if not all(sha(new_dir / rel) == h for rel, h in inventory.items()):
            raise ValueError('Imported completed fit copy mismatch')
        imported[earlier['task_id']] = inventory
    write_json(run / 'IMPORTED_COMPLETED_FILES.json', imported)
    prior.update(status='approved_resume_ready', elapsed_seconds=incident['elapsed_seconds'])
    write_json(run / 'progress.json', prior)
    write_json(run / 'RESUME_LINEAGE.json', {'approval': config.get('continuation_approval_id', config['amendment_id']), 'origin': str(origin),
        'incident_sha256': sha(origin / 'INCIDENT.json'), 'origin_manifest_sha256': sha(origin / 'manifest.json'),
        'origin_config_sha256': sha(origin / 'config.json'), 'copied_fit_files': copied,
        'resume_from_epoch': saved_epoch, 'next_epoch': saved_epoch + 1, 'reused_complete_epochs': imported_epochs,
        'imported_completed_fits': incident['completed_fits'], 'imported_failed_fits': incident.get('failed_fits', 0),
        'progress_source': str(progress_source), 'progress_source_sha256': sha(progress_source),
        'imported_inventory_sha256': sha(run / 'IMPORTED_COMPLETED_FILES.json'),
        'elapsed_seconds_carried': incident['elapsed_seconds'], 'partial_audit': checked,
        'changed_source_files': [rel for rel, h in source_manifest().items() if old_manifest['source_sha256'].get(rel) != h],
        'policy': 'Restore model/SGD/scheduler/all RNG; preserve original incident/logs; no retraining of committed epochs'})
    return prior


def run_batch(run, config, resume=False, resume_from=None):
    six = 'reference_run' in config
    pt = config.get('dataset') == 'parkinson-total'
    torch.set_num_threads(config['cpu_threads'])
    torch.set_num_interop_threads(config['interop_threads'])
    if pt:
        from src import pt_batch
        pt_batch.preflight(run, config, resume, resume_from)
    if psutil.virtual_memory().available < config['startup_available_gib'] * GIB:
        raise ResourceStop('Startup available memory below 3.0 GiB; no training started')
    if pt:
        x, y, info = pt_batch.load_development(config)
    else:
        x, y, info = load_development(ROOT / 'original/GAR/data/CCS.npz')
        if (info['x_sha256'], info['y_sha256']) != (EXPECTED_X, EXPECTED_Y):
            raise ValueError('Development fingerprints differ from approved calibration')
    imported_prior = None
    if resume_from and resume:
        raise ValueError('Use either --resume or --resume-from')
    if not resume:
        prepare(run, config, x, y, info)
        if resume_from:
            imported_prior = import_approved_checkpoint(resume_from, run, config)
    else:
        sources = pt_batch.source_manifest() if pt else source_manifest(six)
        if config != load_json(run / 'config.json') or sources != load_json(run / 'manifest.json')['source_sha256']:
            raise ValueError('Resume config/source differs')
        if not pt and sha(ROOT / 'original/GAR/data/CCS.npz') != load_json(run / 'data_manifest.json')['cache_file_sha256']:
            raise ValueError('Resume cache archive changed')
        if (run / 'INCIDENT.json').exists():
            raise ValueError('Incident requires review; automatic resume forbidden')
    matrix = tasks(config)
    if six:
        for name in ('data_manifest.json', 'split_manifest.json'):
            if load_json(ROOT / config['reference_run'] / name) != load_json(run / name):
                raise ValueError('Frozen data/split identity changed')
        if (matrix != load_json(run / 'tasks.json') or
                sha(run / 'rank_call_states.pt') != load_json(run / 'manifest.json')['rank_call_states_sha256']):
            raise ValueError('Grid or archived RankSim initial states changed')
        rank_calls = torch.load(str(run / 'rank_call_states.pt'), map_location='cpu')
    data = TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.arange(len(x)))
    splits = make_splits(len(x))
    prior = imported_prior or (load_json(run / 'progress.json') if resume else {})
    if pt:
        pt_batch.verify_inputs(run, config)
    archived = origins(run) if pt else {}
    budget = Budget(run, config, prior.get('elapsed_seconds', 0))
    completed, failed = 0, 0
    current = None
    model = optimizer = scheduler = epoch = None
    try:
        for task in matrix:
            current = task
            model = optimizer = scheduler = None
            epoch = None
            directory = locate(run, archived, task['task_id'])
            if (directory / 'FAILED.json').exists():
                audit_failed(directory, task, config, splits[task['fold']][0])
                set_rng(torch.load(str(directory / 'rng_after_failure.pt'), map_location='cpu'))
                failed += 1
                continue
            if (directory / 'COMPLETE.json').exists():
                recorded = load_json(directory / 'COMPLETE.json')
                if sha(directory / 'resume.pt') != recorded['resume_sha256'] or recorded['task'] != task:
                    raise ValueError('Completed recovery file or identity changed')
                checked = audit_fit(directory, task, config, splits[task['fold']][0])
                if checked != recorded:
                    raise ValueError('Completed fit failed repeat audit')
                checkpoint = torch.load(str(directory / 'resume.pt'), map_location='cpu')
                set_rng(checkpoint['rng'])
                completed += 1
                continue
            if task['task_id'] in archived:
                raise ValueError('Refusing to write to an archived task')
            fit_start = budget.seconds()
            budget.check(disk=True)
            if task['call_start']:
                seed_call(config['seed'])
                if task['method'] == 'RankSim':
                    random.setstate(rank_calls[task['call_id']])
            train_ids, valid_ids = splits[task['fold']]
            train = DataLoader(Subset(data, train_ids.tolist()), batch_size=256, shuffle=True, drop_last=True, num_workers=0)
            valid = DataLoader(Subset(data, valid_ids.tolist()), batch_size=256, shuffle=False, drop_last=False, num_workers=0)
            initial_rng = get_rng()
            model = build_model(config)
            optimizer = torch.optim.SGD(model.parameters(), lr=task['lr'], momentum=config['momentum'], weight_decay=task['weight_decay'])
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=config['milestones'], gamma=config['gamma'])
            if task['method'] in SIX:
                criterion = Objective(task['method'], task['parameter'])
            elif task['method'] == 'GAR':
                criterion = GAR(alpha=task['parameter'], device='cpu')
            else:
                criterion = {'MAE': torch.nn.L1Loss, 'MSE': torch.nn.MSELoss}[task['method']]()
            best, start_epoch = {}, 1
            if directory.exists():
                cp = torch.load(str(directory / 'resume.pt'), map_location='cpu')
                if six or pt:
                    audit_fit(directory, task, dict(config, epochs=cp['epoch']), train_ids)
                    if cp['scheduler']['last_epoch'] != cp['epoch']:
                        raise ValueError('Partial optimizer schedule mismatch')
                if cp['task'] != task or cp['journal_sha256'] != sha(directory / 'epochs.jsonl'):
                    raise ValueError('Unsafe partial fit resume: journal mismatch')
                last = json.loads((directory / 'epochs.jsonl').read_text(encoding='utf-8').splitlines()[-1])
                if (last['epoch'] != cp['epoch'] or array_hash(cp['rng']['torch'].numpy()) != last['rng_after']
                        or prior.get('task') != task or prior.get('epoch') != cp['epoch']
                        or prior.get('resume_sha256') != sha(directory / 'resume.pt')):
                    raise ValueError('Unsafe partial fit resume: recovery state mismatch')
                write_json(run / 'RESTORED.json', {'task': task, 'epoch': cp['epoch'], 'next_epoch': cp['epoch'] + 1,
                           'model_sha256': model_hash(cp['model']), 'resume_sha256': sha(directory / 'resume.pt'),
                           'torch_rng_sha256': array_hash(cp['rng']['torch'].numpy()), 'at': now()})
                model.load_state_dict(cp['model'])
                optimizer.load_state_dict(cp['optimizer'])
                scheduler.load_state_dict(cp['scheduler'])
                set_rng(cp['rng'])
                best, start_epoch = cp['best'], cp['epoch'] + 1
            else:
                directory.mkdir()
                save_torch(directory / 'initial.pt', {'model': model.state_dict(), 'rng_before_initialization': initial_rng, 'rng': get_rng()})
                write_json(directory / 'task.json', dict(task, initial_state_sha256=model_hash(model.state_dict()),
                           split_sha256=sha(run / 'split_manifest.json'), data_sha256=sha(run / 'data_manifest.json')))
            terminated = False
            for epoch in range(start_epoch, config['epochs'] + 1):
                budget.check()
                tick = time.monotonic()
                epoch_rng, diagnostics = get_rng(), {}
                try:
                    row = epoch_step(model, optimizer, scheduler, criterion, train, valid, diagnostics, epoch,
                                     track_indices=pt)
                except NumericalFailure as error:
                    failure_path = directory / 'failure_state.pt'
                    save_torch(failure_path, {'task': task, 'attempted_epoch': epoch, 'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'rng_at_failure': get_rng(),
                        'rng_at_epoch_start': epoch_rng, 'diagnostics': diagnostics,
                        'gradients': {n: p.grad for n, p in model.named_parameters()}})
                    eligible = None
                    if epoch > 1:
                        eligible = audit_fit(directory, task, dict(config, epochs=epoch - 1), train_ids)
                    else:
                        (directory / 'epochs.jsonl').touch(exist_ok=True)
                        write_json(directory / 'selection.json', {})
                    correction = advance_failed_candidate(train, valid, epoch_rng, epoch, config['epochs'],
                                                          check=budget.check, ranksim=task['method'] == 'RankSim')
                    save_torch(directory / 'rng_after_failure.pt', get_rng())
                    record = {'status': 'failed', 'task': task, 'at': now(), 'type': type(error).__name__, 'message': str(error),
                        'attempted_epoch': epoch, 'valid_epochs': epoch - 1, 'stage': diagnostics.get('stage'),
                        'selection': eligible['selection'] if eligible else {}, 'eligible_audit': eligible,
                        'journal_sha256': sha(directory / 'epochs.jsonl'), 'failure_state_sha256': sha(failure_path),
                        'rng_correction': correction, 'rng_after_failure_sha256': sha(directory / 'rng_after_failure.pt'),
                        'policy': config['continuation_approval_id'], 'traceback': traceback.format_exc()}
                    write_json(directory / 'FAILED.json', record)
                    audit_failed(directory, task, config, train_ids)
                    failed += 1
                    terminated = True
                    if pt:
                        pt_batch.record_timing(run, task, budget, fit_start, completed, failed, epoch - 1, False)
                    write_json(run / 'progress.json', {'status': 'running', 'completed_fits': completed, 'failed_fits': failed,
                        'processed_fits': completed + failed, 'task': task, 'epoch': epoch - 1,
                        'elapsed_seconds': budget.seconds(), 'updated_at': now(), 'last_outcome': 'candidate_failed'})
                    print('{} processed {}/{} complete={} failed={} {} {}'.format(now(), completed + failed, len(matrix), completed, failed, task['task_id'], str(error)), flush=True)
                    break
                row.update(epoch=epoch, seconds=time.monotonic() - tick)
                if resume_from and task['task_id'] == 'MAE_lr0_wd1_f3_t2' and epoch == 34:
                    original_failure = torch.load(str(Path(resume_from) / 'failure_state.pt'), map_location='cpu')
                    if model_hash(model.state_dict()) != model_hash(original_failure['model']):
                        raise ValueError('Recovered epoch34 model differs from original failure state')
                    write_json(run / 'EPOCH34_RECHECK.json', {'model_matches_original_failure': True,
                        'numerical_checks': row['numerical_checks'], 'train_metrics': row['train_metrics'],
                        'validation': row['validation'], 'train_fallbacks': row['train_metric_fallbacks'],
                        'validation_fallbacks': row['validation_metric_fallbacks'],
                        'note': 'Actual recovered epoch34; no extra fit or optimizer replay outside the resumed trajectory'})
                changed = [m for m in METRICS if better(m, row['validation'][m], best.get(m, {}).get('value'))]
                if changed:
                    path = directory / ('epoch_{:03d}.pt'.format(epoch))
                    if path.exists():
                        raise ValueError('Refusing to overwrite historical checkpoint')
                    save_torch(path, {'model': model.state_dict(), 'epoch': epoch, 'task': task, 'validation': row['validation']})
                    ck_hash, state_hash = sha(path), model_hash(model.state_dict())
                    for m in changed:
                        best[m] = {'value': row['validation'][m], 'epoch': epoch, 'checkpoint': path.name,
                                   'sha256': ck_hash, 'model_sha256': state_hash}
                with (directory / 'epochs.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                save_torch(directory / 'resume.pt', {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                           'scheduler': scheduler.state_dict(), 'rng': get_rng(), 'epoch': epoch, 'task': task, 'best': best,
                           'journal_sha256': sha(directory / 'epochs.jsonl')})
                write_json(directory / 'selection.json', best)
                write_json(run / 'progress.json', {'status': 'running', 'completed_fits': completed, 'task': task,
                           'failed_fits': failed, 'processed_fits': completed + failed,
                           'epoch': epoch, 'elapsed_seconds': budget.seconds(), 'updated_at': now(),
                           'resume_sha256': sha(directory / 'resume.pt')})
                if epoch % 10 == 0:
                    budget.check(disk=True)
            if terminated:
                continue
            result = audit_fit(directory, task, config, train_ids)
            if pt:
                pt_batch.check_first(run, directory, result, config, x, y, valid_ids)
            write_json(directory / 'COMPLETE.json', result)
            completed += 1
            if pt:
                pt_batch.record_timing(run, task, budget, fit_start, completed, failed, epoch, True)
            print('{} processed {}/{} complete={} failed={} {} checked ({}s)'.format(now(), completed + failed, len(matrix), completed, failed, task['task_id'], round(budget.seconds(), 1)), flush=True)
            # The first group is an accepted formal fit, not an extra pilot.
            if completed == 1:
                write_json(run / 'FIRST_FIT_ACCEPTED.json', result)
            if six and task['call_start'] and task['weight_decay'] == config['weight_decays'][0] and task['lr'] == config['learning_rates'][0]:
                write_json(run / ('FIRST_COMPLETE_' + task['method'] + '.json'), result)
        budget.check(disk=True)
        summary = summarize(run, config, matrix)
        budget.check(disk=True)
        summary.update(status='grid_processed', complete_fit_epochs=completed * config['epochs'],
                       complete_fit_optimizer_steps=completed * config['epochs'] * config.get('steps_per_epoch', 2),
                       elapsed_seconds=budget.seconds(), artifacts_bytes=budget.size(), finished_at=now(),
                       min_available_bytes=budget.min_available, peak_rss_bytes=budget.peak_rss)
        write_json(run / 'COMPLETE.json', summary)
        write_json(run / 'STATUS.json', summary)
        write_json(run / 'progress.json', summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except BaseException as error:
        if isinstance(error, ResourceStop) and current is not None:
            # The last complete epoch remains the only recovery point.
            # Never treat an RNG-only partial replay as a committed epoch.
            write_json(run / 'STOP_CURSOR.json', {
                'last_progress': load_json(run / 'progress.json') if (run / 'progress.json').exists() else None,
                'current': current, 'epoch': epoch, 'seconds': budget.seconds(),
                'attempted_training': model is not None, 'reason': str(error)})
        incident = {'status': 'stopped', 'at': now(), 'type': type(error).__name__, 'message': str(error),
                    'traceback': traceback.format_exc(), 'task': current, 'completed_fits': completed,
                    'failed_fits': failed, 'processed_fits': completed + failed,
                    'elapsed_seconds': budget.seconds(), 'artifacts_bytes': budget.size(),
                    'min_available_bytes': budget.min_available, 'peak_rss_bytes': budget.peak_rss,
                    'resume_policy': 'No automatic restart after incident; preserve latest complete epoch and review first'}
        if hasattr(error, 'diagnostics'):
            incident['numerical_diagnostics'] = error.diagnostics
        # Preserve the actual failing state separately from the last committed epoch.
        # This safety path is best effort even when the original failure was I/O.
        try:
            if model is not None and optimizer is not None and scheduler is not None:
                save_torch(run / 'failure_state.pt', {'task': current, 'attempted_epoch': epoch,
                           'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                           'scheduler': scheduler.state_dict(), 'rng': get_rng()})
                incident['failure_state_sha256'] = sha(run / 'failure_state.pt')
        except OSError as preservation_error:
            incident['failure_state_write_error'] = repr(preservation_error)
        write_json(run / 'INCIDENT.json', incident)
        write_json(run / 'STATUS.json', incident)
        print(json.dumps(incident, ensure_ascii=False), flush=True)
        raise
    finally:
        budget.done.set()
        budget.thread.join(timeout=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume-from')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    config = load_json(ROOT / 'configs/ccs_paper5.json')
    if args.audit_only:
        for task in tasks(config):
            directory = run / 'fits' / task['task_id']
            check = audit_failed if (directory / 'FAILED.json').exists() else audit_fit
            check(directory, task, config, make_splits(824)[task['fold']][0])
        print(json.dumps(summarize(run, config, tasks(config)), ensure_ascii=False))
    else:
        run_batch(run, config, args.resume, args.resume_from)

