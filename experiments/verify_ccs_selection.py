"""Rebuild CCS validation selections from journals; never fit or write into run directories.

python -B experiments/verify_ccs_selection.py --output NEW_DIRECTORY D006_RUN [D007_RUN]
Run after the corresponding selection_manifest_audited.json has been produced.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b


METRICS = ('MAE', 'RMSE', 'Pearson', 'Spearman')
COMMON = ('learning_rates', 'weight_decays', 'seed', 'folds', 'epochs', 'batch_size',
          'momentum', 'milestones', 'gamma', 'workers', 'cpu_threads', 'interop_threads',
          'tie_rule', 'preprocessing', 'test_rng_policy', 'constant_correlation_policy',
          'error_metric_policy', 'candidate_failure_policy', 'comparison_level')
RUN_FILES = ('config.json', 'tasks.json', 'data_manifest.json', 'split_manifest.json',
             'manifest.json', 'COMPLETE.json', 'selection_manifest.json',
             'selection_manifest_audited.json', 'validation_summary.json')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs(run, first, info, splits):
    old = run == first
    cfg = b.load_json(run / 'config.json')
    filename = 'configs/ccs_paper5.json' if old else 'configs/ccs_six.json'
    check(cfg == b.load_json(b.ROOT / filename), 'Frozen configuration differs: ' + filename)
    meta = b.load_json(run / 'manifest.json')
    model = 'original/GAR/models.py'
    check(meta['source_sha256'][model] == b.sha(b.ROOT / model), 'Author MLP source changed')
    data = b.load_json(run / 'data_manifest.json')
    check(all(data[k] == v for k, v in info.items()), 'Development arrays or preprocessing changed')
    indices = b.load_json(run / 'split_manifest.json')
    check(set(indices) == set(map(str, range(5))), 'Expected five folds')
    for fold, (train, valid) in enumerate(splits):
        for name, ids in [('train', train), ('validation', valid)]:
            rec = indices[str(fold)]
            check(rec[name] == ids.tolist() and rec[name + '_sha256'] == b.array_hash(ids.astype(b.np.int64)),
                  'Frozen split mismatch: {} fold {}'.format(name, fold))
    if not old:
        prev = b.load_json(first / 'config.json')
        check(all(cfg[k] == prev[k] for k in COMMON), 'Incompatible comparison settings')
        check(data == b.load_json(first / 'data_manifest.json') and
              indices == b.load_json(first / 'split_manifest.json'), 'Incompatible development data/splits')
        check(meta['reference_selection_sha256'] == b.sha(first / 'selection_manifest_audited.json'),
              'Reference selection manifest changed')
    plan = b.tasks(cfg)
    check(plan == b.load_json(run / 'tasks.json') and len(plan) == (675 if old else 1350),
          'Task identity/order changed')
    check({d.name for d in (run / 'fits').iterdir() if d.is_dir()} == {t['task_id'] for t in plan},
          'Missing or unexpected fit directory')
    return cfg, plan


def inspect_fit(run, task, hashes, allowed):
    """Audit committed epochs only. Lower is better after sign change for correlations."""
    name = task['task_id']
    directory = run / 'fits' / name
    identity = b.load_json(directory / 'task.json')
    check(all(identity[k] == v for k, v in task.items()) and
          identity['split_sha256'] == hashes['split_manifest.json'] and
          identity['data_sha256'] == hashes['data_manifest.json'], 'Task identity mismatch ' + name)
    failed = (directory / 'FAILED.json').is_file()
    check(failed != (directory / 'COMPLETE.json').is_file(), 'Missing or conflicting terminal marker ' + name)
    marker = directory / ('FAILED.json' if failed else 'COMPLETE.json')
    end = b.load_json(marker)
    check(end['task'] == task, 'Terminal task mismatch ' + name)
    count = end['valid_epochs'] if failed else 100
    if failed:
        check(end['type'] == 'NumericalFailure' and 0 <= count < 100 and
              end['attempted_epoch'] == count + 1 and end['rng_correction']['epochs_advanced'] == 100 - count,
              'Unexpected termination ' + name)
        for file in ('failure_state', 'rng_after_failure'):
            check(b.sha(directory / (file + '.pt')) == end[file + '_sha256'], 'Failure evidence changed ' + name)
    raw = (directory / 'epochs.jsonl').read_bytes()
    check(hashlib.sha256(raw).hexdigest() == end['journal_sha256'], 'Journal digest mismatch ' + name)
    lines = raw.splitlines()
    check(len(lines) == count, 'Journal length mismatch ' + name)
    local = {}
    for epoch, line in enumerate(lines, 1):
        row = json.loads(line)
        check(row['epoch'] == epoch and row['optimizer_steps'] == 2, 'Epoch/step mismatch ' + name)
        batches = row['batches']
        seen = {i for batch in batches for i in batch}
        check([len(batch) for batch in batches] == [256, 256] and len(seen) == 512 and seen <= allowed,
              'Training fold membership mismatch ' + name)
        if task['method'] == 'RNC':
            check(row['objective'] == ('representation' if epoch <= 50 else 'mae_finetuning'),
                  'RNC phase mismatch ' + name)
        values = row['validation']
        b.audit_metric_values(values, row.get('validation_metric_reasons', {}))
        for metric, value in values.items():
            if value is None:
                continue
            score = value if metric in ('MAE', 'RMSE') else -value
            if metric not in local or score < local[metric][0]:
                local[metric] = score, epoch, values
    saved = b.load_json(directory / 'selection.json')
    check(saved == end['selection'] and saved.keys() == local.keys(), 'Local selection coverage ' + name)
    if count:
        audit = end['eligible_audit'] if failed else end
        check(audit['epochs'] == count and audit['optimizer_steps'] == 2 * count and
              audit['journal_sha256'] == end['journal_sha256'] and audit['selection'] == saved,
              'Eligibility mismatch ' + name)
    for metric, (_, epoch, values) in local.items():
        item = saved[metric]
        check(item['epoch'] == epoch and item['value'] == values[metric] and
              item['checkpoint'] == 'epoch_{:03d}.pt'.format(epoch), 'Local selection mismatch ' + name)
    return end, failed, local


def verify_winner(run, item, logged, x, y, valid):
    path = run / item['path']
    check(b.sha(path) == item['sha256'], 'Checkpoint SHA256 mismatch ' + str(path))
    state = b.torch.load(str(path), map_location='cpu', weights_only=True)
    check(state['task'] == item['task'] and state['epoch'] == item['epoch'] and
          state['validation'] == logged and b.model_hash(state['model']) == item['model_sha256'],
          'Checkpoint metadata or model hash mismatch ' + str(path))
    model = b.build_model()
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    with b.torch.no_grad():
        prediction, _ = model(b.torch.from_numpy(x[valid]))
    recomputed = b.metrics(prediction.numpy(), y[valid])
    for key, value in logged.items():
        actual = recomputed[key]
        check((value is None and actual is None) or (value is not None and actual is not None and
              math.isclose(actual, value, rel_tol=1e-6, abs_tol=1e-7)), 'Validation mismatch ' + str(path))
    return recomputed


def verify_run(run, first, x, y, info, splits, selections, scores, failures):
    cfg, plan = verify_inputs(run, first, info, splits)
    hashes = {filename: b.sha(run / filename) for filename in RUN_FILES}
    summary = b.load_json(run / 'validation_summary.json')
    finished = b.load_json(run / 'COMPLETE.json')
    check(all(finished[k] == v for k, v in summary.items()) and summary['grid_complete'] and
          summary['test_evaluated'] is False, 'Incomplete or conflicting batch summary')
    if (run / 'GRID_REPORT.json').exists():
        grid = b.load_json(run / 'GRID_REPORT.json')
        check(grid['selection_source_sha256'] == hashes['selection_manifest_audited.json'] and
              grid['validation'] == summary['validation'], 'GRID_REPORT selection mismatch')
    if (run / 'RUN_AUDIT.json').exists():
        audit = b.load_json(run / 'RUN_AUDIT.json')
        check(audit['checks_passed'] and not audit['test_arrays_accessed'] and
              audit['source_validation_summary_sha256'] == hashes['validation_summary.json'], 'RUN_AUDIT mismatch')
    allowed = [set(train.tolist()) for train, _ in splits]
    coverage = {m: dict(completed=0, failed=0, expected=225) for m in cfg['methods']}
    winners, valid_epochs, pre_failure = {}, 0, 0
    for task in plan:
        m, f = task['method'], task['fold']
        end, failed, local = inspect_fit(run, task, hashes, allowed[f])
        status = 'failed' if failed else 'completed'
        coverage[m][status] += 1
        valid_epochs += end['valid_epochs'] if failed else 100
        if failed:
            pre_failure += end['valid_epochs']
            failures.append(dict(run=str(run), **task, valid_epochs=end['valid_epochs'],
                                 attempted_epoch=end['attempted_epoch'], stage=end['stage'], reason=end['message'],
                                 failure_state_sha256=end['failure_state_sha256']))
        for metric, (score, _, values) in local.items():
            key = m, f, metric
            if key not in winners or score < winners[key][0]:
                item = end['selection'][metric]
                path = Path('fits') / task['task_id'] / item['checkpoint']
                winners[key] = score, dict(item, task=task, path=str(path)), status, values
    check(coverage == summary['method_fit_coverage'] and len(plan) == summary['processed_fits'] and
          summary['unprocessed_fits'] == 0 and
          all(sum(c[k] for c in coverage.values()) == summary[k + '_fits'] for k in ('completed', 'failed')),
          'Batch coverage mismatch')
    rebuilt = {m: {str(f): {} for f in range(5)} for m in coverage}
    for (m, f, metric), (_, item, _, _) in winners.items():
        rebuilt[m][str(f)][metric] = item
    for folds in rebuilt.values():
        for fold in folds.values():
            for metric in METRICS:
                fold.setdefault(metric, dict(value=None, missing_reason='no_valid_audited_candidate'))
    check(rebuilt == b.load_json(run / 'selection_manifest.json'), 'Selection manifest differs from epochs')
    for (m, f, metric), (_, item, status, _) in winners.items():
        item['source_fit_status'] = status
    check(rebuilt == b.load_json(run / 'selection_manifest_audited.json'), 'Audited selection differs from epochs')
    for m, folds in rebuilt.items():
        for metric in METRICS:
            values = []
            for f in range(5):
                item = folds[str(f)][metric]
                values.append(item['value'])
                output = dict(run=str(run), method=m, fold=f, metric=metric, value=item['value'],
                              missing_reason=item.get('missing_reason'))
                if item['value'] is not None:
                    logged = winners[m, f, metric][3]
                    actual = verify_winner(run, item, logged, x, y, splits[f][1])
                    output.update(item['task'])
                    output.update({k: item[k] for k in ('epoch', 'path', 'sha256', 'model_sha256', 'source_fit_status')})
                    output.update(recomputed=actual[metric], abs_diff=abs(actual[metric] - item['value']))
                selections.append(output)
            missing = [i for i, v in enumerate(values) if v is None]
            avg = None if missing else statistics.mean(values)
            sd = None if missing else statistics.stdev(values)
            rec = summary['validation'][m][metric]
            check(values == rec['fold_values'] and rec['missing_folds'] == missing and
                  rec['valid_folds'] == 5 - len(missing), 'Fold values differ from validation summary')
            for label, val in [('mean', avg), ('std_ddof1', sd)]:
                check(rec[label] == val or (val is not None and rec[label] is not None and
                      math.isclose(rec[label], val, rel_tol=1e-12, abs_tol=1e-12)), 'Mean or SD mismatch')
            scores.append(dict(method=m, metric=metric, **coverage[m], valid_folds=5 - len(missing),
                               mean=avg, std_ddof1=sd, **{'fold_' + str(i): v for i, v in enumerate(values)}))
    return dict(directory=str(run), input_sha256=hashes, coverage=coverage, valid_epochs=valid_epochs,
                valid_epochs_before_failure=pre_failure, rng_only_epochs=len(plan) * 100 - valid_epochs,
                **{k: finished[k] for k in ('elapsed_seconds', 'artifacts_bytes', 'min_available_bytes', 'peak_rss_bytes')})


def distribution(methods, failures):
    """Denominators are planned fits at risk, not successful fits or epochs."""
    result = []
    for method in methods:
        rows = [t for t in failures if t['method'] == method]
        for lr in (None, 0.1, 0.01, 0.001, 0.0001, 0.00001):
            subset = [t for t in rows if lr is None or t['lr'] == lr]
            total = 225 if lr is None else 45
            for field, levels in [('all', ['all']), ('weight_decay', [0.001, 0.0001, 0.00001]),
                                  ('fold', range(5)), ('reason', None), ('attempted_epoch', None)]:
                counts = Counter(t.get(field, 'all') for t in subset)
                denom = total // len(levels) if levels is not None else total
                for level in levels or sorted(counts):
                    result.append(dict(method=method, lr=lr if lr is not None else 'all',
                                       dimension=field, level=level, planned=denom, failed=counts[level]))
    return result


def write_csv(path, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    with path.open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('old_run', type=Path)
    parser.add_argument('new_run', type=Path, nargs='?')
    args = parser.parse_args()
    runs = [args.old_run.resolve()] + ([args.new_run.resolve()] if args.new_run else [])
    out = args.output.resolve()
    check(not out.exists() and all(out != r and r not in out.parents for r in runs),
          'Use a new output directory outside the supplied runs')
    check(len(set(runs)) == len(runs), 'Duplicate run')
    cfg = b.load_json(b.ROOT / 'configs/ccs_paper5.json')
    b.torch.set_num_threads(cfg['cpu_threads'])
    b.torch.set_num_interop_threads(cfg['interop_threads'])
    x, y, info = b.load_development(b.ROOT / 'original/GAR/data/CCS.npz')
    check((info['x_sha256'], info['y_sha256']) == (b.EXPECTED_X, b.EXPECTED_Y), 'CCS array hash mismatch')
    splits = b.make_splits(len(x))
    selections, scores, failures = [], [], []
    records = [verify_run(r, runs[0], x, y, info, splits, selections, scores, failures) for r in runs]
    methods = [m for record in records for m in record['coverage']]
    check(len(set(methods)) == len(methods) and len(selections) == 20 * len(methods), 'Incomplete selection')
    verified = [s for s in selections if s['value'] is not None]
    tables = {'selection.csv': selections, 'validation.csv': scores, 'failures.csv': failures,
              'failure_distribution.csv': distribution(methods, failures)}
    out.mkdir(parents=True, exist_ok=False)
    for filename, rows in tables.items():
        write_csv(out / filename, rows)
    result = dict(checked_at=b.now(), checks_passed=True, command=subprocess.list2cmdline([sys.executable, '-B'] + sys.argv),
                  code_sha256={str(p): b.sha(p) for p in (Path(__file__).resolve(), Path(b.__file__))},
                  test_arrays_accessed=False, development=info, inputs=records, planned=225 * len(methods),
                  completed=225 * len(methods) - len(failures), failed=len(failures), unrun=0,
                  selection_slots=len(selections), verified_checkpoint_forwards=len(verified),
                  unique_checkpoints=len({(s['run'], s['path']) for s in verified}),
                  winners_by_status=dict(Counter(s['source_fit_status'] for s in verified)),
                  max_absolute_difference=max((s['abs_diff'] for s in verified), default=None),
                  missing=[s for s in selections if s['value'] is None], validation=scores,
                  table_sha256={filename: b.sha(out / filename) for filename in tables})
    b.write_json(out / 'SELECTION_AUDIT.json', result)
    from src.release_pins import freeze
    freeze(out / 'SELECTION_AUDIT.json')
    print(json.dumps({k: v for k, v in result.items() if k not in ('inputs', 'validation')}, indent=2))


if __name__ == '__main__':
    main()
