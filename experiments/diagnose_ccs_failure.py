"""Read-only CCS failure-state diagnosis; no optimization or sealed-test access."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ccs_batch as batch


def json_number(value):
    value = float(value)
    if math.isfinite(value):
        return value
    return 'NaN' if math.isnan(value) else ('Inf' if value > 0 else '-Inf')


def inspect_state(path, x, y, train_ids, valid_ids):
    checkpoint = torch.load(str(path), map_location='cpu')
    model = batch.build_model()
    model.load_state_dict(checkpoint['model'])
    model.eval()
    info = {
        'epoch': checkpoint.get('epoch', checkpoint.get('attempted_epoch')),
        'parameter_finite': all(bool(torch.isfinite(t).all()) for t in checkpoint['model'].values()),
        'parameter_max_abs': {k: json_number(t.abs().max()) for k, t in checkpoint['model'].items()},
        'optimizer_state_finite': all(bool(torch.isfinite(t).all())
                                      for state in checkpoint['optimizer']['state'].values()
                                      for t in state.values() if torch.is_tensor(t)),
        'forward': {},
    }
    for part, ids in [('fold_train_all', train_ids), ('fold_validation', valid_ids)]:
        with torch.no_grad():
            pred, _ = model(torch.from_numpy(x[ids]))
        predictions = pred.numpy()
        truth = y[ids]
        with np.errstate(all='ignore'):
            error = predictions - truth
            squared = error ** 2
            mae = np.abs(error).mean()
            rmse = squared.mean() ** 0.5
            error64 = predictions.astype(np.float64) - truth.astype(np.float64)
            rmse64 = np.sqrt(np.mean(error64 ** 2))
        info['forward'][part] = {
            'count': len(ids),
            'prediction_dtype': str(predictions.dtype),
            'predictions_all_finite': bool(np.isfinite(predictions).all()),
            'prediction_min': json_number(predictions.min()),
            'prediction_max': json_number(predictions.max()),
            'prediction_unique': len(np.unique(predictions)),
            'squared_error_finite_count': int(np.isfinite(squared).sum()),
            'float32_mae': json_number(mae),
            'float32_rmse': json_number(rmse),
            'diagnostic_float64_rmse': json_number(rmse64),
        }
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir')
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    output = run / 'FAILURE_DIAGNOSTIC.json'
    if output.exists():
        raise FileExistsError('Refusing to overwrite existing failure diagnosis: ' + str(output))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    incident = batch.load_json(run / 'INCIDENT.json')
    task = incident['task']
    fit = run / 'fits' / task['task_id']
    journal = fit / 'epochs.jsonl'
    failure = run / 'failure_state.pt'
    last_checkpoint = fit / 'resume.pt'
    expected_failure_sha = incident['failure_state_sha256']
    if batch.sha(failure) != expected_failure_sha:
        raise ValueError('Failure checkpoint hash does not match incident')
    input_hashes = {str(p.relative_to(run)): batch.sha(p)
                    for p in (run / 'INCIDENT.json', journal, failure, last_checkpoint)}
    rows = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()]
    x, y, data_manifest = batch.load_development(ROOT / 'original/GAR/data/CCS.npz')
    if data_manifest['x_sha256'] != batch.EXPECTED_X or data_manifest['y_sha256'] != batch.EXPECTED_Y:
        raise ValueError('Development fingerprints differ from approved input')
    train_ids, valid_ids = batch.make_splits(len(x))[task['fold']]
    report = {
        'recorded_at': batch.now(),
        'purpose': 'Read-only failure diagnosis; not model selection or formal validation result',
        'task': task,
        'keys_accessed': ['trX', 'trY'],
        'test_arrays_accessed': False,
        'optimizer_steps_executed': 0,
        'input_sha256': input_hashes,
        'script_sha256': batch.sha(Path(__file__)),
        'cpu_threads': 4,
        'interop_threads': 1,
        'last_durable_row': {k: rows[-1][k] for k in ('epoch', 'train_loss', 'train_metrics', 'validation')},
        'snapshots': {
            'last_complete_epoch': inspect_state(last_checkpoint, x, y, train_ids, valid_ids),
            'failure_final_state': inspect_state(failure, x, y, train_ids, valid_ids),
        },
        'float64_diagnostic_policy': (
            'float64 is used only to diagnose overflow of the approved float32 squared error. '
            'These values do not replace formal metrics, participate in selection, '
            'authorize a precision change, or authorize continuation.'),
        'limitations': (
            'Epoch34 online training predictions were generated before each optimizer update and were not saved. '
            'This forward pass uses the final failure state on all fold training rows and validation rows; '
            'it is supporting evidence, not replay or reconstruction of the original online training batches.'),
    }
    if not all(batch.sha(run / p) == digest for p, digest in input_hashes.items()):
        raise ValueError('A failure input changed during read-only diagnosis')
    report['input_files_unchanged'] = True
    batch.write_json(output, report)
    print(json.dumps({'output': str(output), 'task': task['task_id'],
                      'failure_state_finite': report['snapshots']['failure_final_state']['parameter_finite'],
                      'validation_forward': report['snapshots']['failure_final_state']['forward']['fold_validation']},
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
