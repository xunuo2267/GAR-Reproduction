"""Recheck D-007 RankSim validation checkpoints against float64 ranks, without training."""
from pathlib import Path
import json
import sys
import traceback
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b
import numpy as np
from scipy.stats import rankdata


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def main(run):
    cfg = b.load_json(run / 'config.json')
    b.torch.set_num_threads(cfg['cpu_threads'])
    b.torch.set_num_interop_threads(cfg['interop_threads'])
    x, y, info = b.load_development(b.ROOT / 'original/GAR/data/CCS.npz')
    manifest = b.load_json(run / 'data_manifest.json')
    check(all(manifest[k] == v for k, v in info.items()) and
          (info['x_sha256'], info['y_sha256']) == (b.EXPECTED_X, b.EXPECTED_Y), 'development mismatch')
    splits = b.make_splits(len(x))
    frozen = b.load_json(run / 'split_manifest.json')
    for fold, (_, vi) in enumerate(splits):
        check(vi.tolist() == frozen[str(fold)]['validation'], 'validation split mismatch')
    model = b.build_model().eval()
    tasks = [t for t in b.load_json(run / 'tasks.json') if t['method'] == 'RankSim']
    files, slots, constant, fallbacks, warnings_seen = 0, 0, 0, 0, []
    max_diff = 0.0
    for task in tasks:
        d = run / 'fits' / task['task_id']
        vi = splits[task['fold']][1]
        truth = y[vi].reshape(-1)
        journal = [json.loads(line) for line in (d / 'epochs.jsonl').read_text().splitlines()]
        selection = b.load_json(d / 'selection.json')
        slots += len(selection)
        for filename in sorted({v['checkpoint'] for v in selection.values()}):
            path = d / filename
            entries = [v for v in selection.values() if v['checkpoint'] == filename]
            check({v['sha256'] for v in entries} == {b.sha(path)}, str(path))
            record = journal[entries[0]['epoch'] - 1]
            model.load_state_dict(b.torch.load(str(path), map_location='cpu')['model'])
            with b.torch.no_grad():
                p = model(b.torch.from_numpy(x[vi]))[0].numpy().reshape(-1)
            check(np.isfinite(p).all(), str(path))
            stack = None
            with warnings.catch_warnings():
                warnings.filterwarnings('error', message='overflow encountered in reduce', category=RuntimeWarning)
                try:
                    scores = b.metrics(p, truth)
                except RuntimeWarning as err:
                    stack = [f.name for f in traceback.extract_tb(err.__traceback__)]
                    check('_contains_nan' in stack and 'spearmanr' in stack, stack)
                    warnings.filterwarnings('ignore', message='overflow encountered in reduce', category=RuntimeWarning)
                    scores = b.metrics(p, truth)
            check(scores == record['validation'], str(path))
            p64, y64 = p.astype(np.float64), truth.astype(np.float64)
            if record.get('validation_metric_fallbacks'):
                diff = p64 - y64
                check(scores['MAE'] == float(np.abs(diff).mean()) and
                      scores['RMSE'] == float(np.sqrt((diff ** 2).mean())), str(path))
                fallbacks += 1
            if np.all(p == p[0]):
                check(scores['Pearson'] is None and scores['Spearman'] is None, str(path))
                constant += 1
            else:
                ref = {'Pearson': np.corrcoef(y64, p64)[0, 1],
                       'Spearman': np.corrcoef(rankdata(y64), rankdata(p64))[0, 1]}
                for k, v in ref.items():
                    check(abs(scores[k] - v) <= 1e-12, (path, k, scores[k], v))
                    max_diff = max(max_diff, float(abs(scores[k] - v)))
            if stack:
                warnings_seen.append(dict(task=task['task_id'], checkpoint=filename, stack=stack,
                                          max_abs_pred=float(np.abs(p).max()), all_predictions_finite=True,
                                          validation=scores, fallback=record['validation_metric_fallbacks']))
            files += 1
    check(len(tasks) == 225 and slots == 900, 'incomplete local selection')
    print(json.dumps(dict(checked_at=b.now(), script_sha256=b.sha(__file__), test_arrays_accessed=False,
                          run=str(run), tasks=len(tasks), local_metric_slots=slots, checkpoint_files=files,
                          constant_prediction_files=constant, float64_error_files=fallbacks,
                          max_abs_correlation_difference=max_diff, reduction_warning_files=warnings_seen,
                          checks_passed=True), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
