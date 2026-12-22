"""D-010. Rebuild nine-method validation results, without fitting or opening raw/test data."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.audit_pt_a import command_line
from experiments.verify_ccs_selection import check, distribution, write_csv
from src import ccs_batch as b, pt_batch as pt, pt_b_batch as pb
from src.pt_locations import locate, origins

METRICS = ('MAE', 'RMSE', 'Pearson', 'Spearman')
BATCHES = [256, 256, 256, 172]
TABLES = ('selection.csv', 'validation.csv', 'fits.csv', 'failures.csv', 'selection_manifest_audited.json')
COUNTS = ('valid_epochs', 'committed_steps', 'attempted_epoch_optimizer_steps', 'rng_only_epochs',
          'train_fallbacks', 'validation_fallbacks', 'train_constant_epochs', 'validation_constant_epochs')


def relative(path):
    return path.resolve().relative_to(b.ROOT).as_posix()


def index_csv(path, *columns):
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[c] for c in columns)
            check(key not in rows and None not in row, 'Duplicate or malformed row in ' + str(path))
            rows[key] = row
    return rows


def compare_csv(row, expected):
    for key, value in expected.items():
        check(row[key] == ('' if value is None else str(value)),
              'Mismatch in {} for {}: {} vs {}'.format(key, row.get('task_id', row.get('method')), row[key], value))


def rank(metric, value):
    return value if metric in ('MAE', 'RMSE') else -value


def replay(lines, validation_hash, slots):
    """The order of the journal fixes ties. Skip only evidenced undefined correlations."""
    local, counts = {}, Counter()
    for epoch, line in enumerate(lines, 1):
        r = json.loads(line)
        check(r['epoch'] == epoch and r['optimizer_steps'] == 14 and
              r['validation_batches'] == BATCHES and r['validation_order_sha256'] == validation_hash,
              'Epoch number, steps or validation order changed')
        b.audit_metric_values(r['validation'], r['validation_metric_reasons'])
        for part in ('train', 'validation'):
            counts[part + '_fallbacks'] += int(r[part + '_metric_fallbacks'].get('used', False))
            counts[part + '_constant_epochs'] += int(bool(r[part + '_metric_reasons']))
        for m, value in r['validation'].items():
            if value is None:
                continue
            counts[m + '_valid_epochs'] += 1
            if m not in local or rank(m, value) < rank(m, local[m]['value']):
                evidence = r['retained'] if slots else {'checkpoint': 'epoch_{:03d}.pt'.format(epoch)}
                check(evidence and (not slots or evidence['checkpoint'] in pb.SLOTS), 'Missing slot evidence')
                local[m] = dict(value=value, epoch=epoch, **evidence)
    return local, counts


def read_fit(folder, task, row, input_hashes, val_hash, slots):
    tid = task['task_id']
    ident = b.load_json(folder / 'task.json')
    check(all(ident[k] == v for k, v in task.items()) and
          ident['data_sha256'] == input_hashes['data_manifest.json'] and
          ident['split_sha256'] == input_hashes['split_manifest.json'], 'Task/split changed: ' + tid)
    failed = (folder / 'FAILED.json').is_file()
    check(failed != (folder / 'COMPLETE.json').is_file(), 'Non-unique terminal state: ' + tid)
    marker = folder / ('FAILED.json' if failed else 'COMPLETE.json')
    end = b.load_json(marker)
    n = end['valid_epochs'] if failed else 100
    raw = (folder / 'epochs.jsonl').read_bytes()
    lines = raw.splitlines()
    check(end['task'] == task and len(lines) == n and
          hashlib.sha256(raw).hexdigest() == end['journal_sha256'], 'Journal identity changed: ' + tid)
    best, counts = replay(lines, val_hash, slots)
    saved = b.load_json(folder / 'selection.json')
    check(saved == end['selection'] and saved.keys() == best.keys(), 'Local metric coverage: ' + tid)
    for metric, item in best.items():
        check(all(saved[metric][k] == v for k, v in item.items()), 'Local winner changed: ' + tid)
    fit = dict(task, status='failed' if failed else 'completed', valid_epochs=n, committed_steps=n * 14,
               rng_only_epochs=100 - n, selected_positions=len(best), terminal_sha256=b.sha(marker),
               journal_sha256=end['journal_sha256'],
               attempted_epoch_optimizer_steps=int(row['attempted_epoch_optimizer_steps']))
    for k in (*COUNTS[4:], *(m + '_valid_epochs' for m in METRICS)):
        fit[k] = counts[k]
    check(0 <= fit['attempted_epoch_optimizer_steps'] <= (14 if failed else 0), 'Partial step count: ' + tid)
    if n:
        prefix = end['eligible_audit'] if failed else end
        check(prefix['task'] == task and prefix['epochs'] == n and prefix['optimizer_steps'] == n * 14
              and prefix['selection'] == saved and prefix['journal_sha256'] == end['journal_sha256'],
              'Unverified candidate prefix: ' + tid)
    if failed:
        check(end['type'] == 'NumericalFailure' and 0 <= n < 100 and end['attempted_epoch'] == n + 1
              and end['rng_correction']['epochs_advanced'] == 100 - n, 'Invalid failure: ' + tid)
        for name in ('failure_state', 'rng_after_failure'):
            check(b.sha(folder / (name + '.pt')) == end[name + '_sha256'], 'Failure record changed: ' + tid)
        fit.update(attempted_epoch=n + 1, stage=end['stage'], reason=end['message'],
                   failure_state_sha256=end['failure_state_sha256'])
    compare_csv(row, fit)
    records = {}
    for m, item in saved.items():
        r = json.loads(lines[item['epoch'] - 1])
        keys = ('epoch', 'validation', 'validation_metric_reasons', 'validation_metric_fallbacks')
        records[m] = {k: r[k] for k in keys}
        if slots:
            records[m]['prediction_sha256'] = r['prediction_sha256']
    return fit, saved, records


def verify_selected(path, item, record, model, x, y, valid):
    check(b.sha(path) == item['sha256'], 'Changed checkpoint: ' + str(path))
    state = torch.load(str(path), map_location='cpu', weights_only=True)
    check(state['task'] == item['task'] and state['epoch'] == item['epoch'] == record['epoch']
          and state['validation'] == record['validation'] and b.model_hash(state['model']) == item['model_sha256'],
          'Changed checkpoint identity: ' + str(path))
    model.load_state_dict(state['model'], strict=True)
    with torch.no_grad():
        batches = torch.from_numpy(x[valid]).split(256)
        check([len(batch) for batch in batches] == BATCHES, 'Wrong validation lengths')
        pred = torch.cat([model(batch)[0] for batch in batches]).numpy()
    if 'prediction_sha256' in record:
        check(b.array_hash(pred) == record['prediction_sha256'], 'Validation predictions changed: ' + str(path))
    reasons, fallbacks = {}, {}
    values = b.metrics(pred, y[valid], reasons, fallbacks)
    check(reasons == record['validation_metric_reasons'] and fallbacks == record['validation_metric_fallbacks'],
          'Metric exception mismatch: ' + str(path))
    for k, v in values.items():
        expected = record['validation'][k]
        check(v == expected or (v is not None and expected is not None and
              math.isclose(v, expected, rel_tol=1e-6, abs_tol=1e-7)), 'Recomputed score mismatch: ' + str(path))
    return values


def summarize(values, ref):
    absent = [i for i, v in enumerate(values) if v is None]
    check(len(values) == 5 and values == ref['fold_values'] and absent == ref['missing_folds']
          and ref['valid_folds'] == 5 - len(absent), 'Fold results differ')
    stats = dict(valid_folds=5 - len(absent), mean=None if absent else statistics.mean(values),
                 std_ddof1=None if absent else statistics.stdev(values))
    for key in ('mean', 'std_ddof1'):
        v = stats[key]
        check(v == ref[key] or (v is not None and ref[key] is not None and
              math.isclose(v, ref[key], rel_tol=1e-12, abs_tol=1e-12)), 'Summary differs: ' + key)
    return dict(stats, **{'fold_' + str(f): v for f, v in enumerate(values)})


def verify_batch(batch, audit_dir, config, x, y, info, tables, merged):
    slots = batch == 'PT-b'
    base = pb.BASE if slots else pt.BASE
    audit_file = audit_dir / 'RUN_AUDIT.json'
    audit_hash = b.sha(audit_file)
    audit = b.load_json(audit_file)
    run = Path(audit['directory']).resolve()
    check(audit_dir.parent == run.parent == base and audit['checks_passed'] is True and
          audit['test_arrays_accessed'] is False and audit['test_evaluated'] is False and
          audit['unrun'] == audit['interrupted'] == 0 and audit['development_sha256'] == config['development_sha256']
          and audit['validation_batches'] == BATCHES, 'Audit scope mismatch: ' + batch)
    for directory, names, key in ((run, (*pt.INPUTS, 'manifest.json', 'COMPLETE.json', 'selection_manifest.json'),
                                    'input_sha256'), (audit_dir, TABLES, 'output_sha256')):
        for name in names:
            check(b.sha(directory / name) == audit[key][name], 'Changed audit input: ' + name)
    check(b.load_json(run / 'config.json') == config and config['dataset'] == 'parkinson-total'
          and config['target_index'] == 1, 'Wrong Total protocol')
    data, meta = b.load_json(run / 'data_manifest.json'), b.load_json(run / 'manifest.json')
    check(all(data[k] == v for k, v in info.items()) and meta['approval_id'] == config['approval_id']
          and meta['device'] == 'cpu' and meta['torch'] == torch.__version__
          and meta['numpy'] == np.__version__ and meta['scipy'] == b.scipy.__version__, 'Runtime or input drift')
    splits = b.make_splits(len(x))
    indices = b.load_json(run / 'split_manifest.json')
    for f, (tr, va) in enumerate(splits):
        check(tr.tolist() == indices[str(f)]['train'] and va.tolist() == indices[str(f)]['validation']
              and np.array_equal(va, np.arange(f * 940, (f + 1) * 940)), 'Fold change')
    tasks = b.tasks(config)
    archived = pb.origins(run) if slots else origins(run)
    task_ids = {t['task_id'] for t in tasks}
    check(tasks == b.load_json(run / 'tasks.json') and len(tasks) == audit['planned'] == (1350 if slots else 675)
          and {p.name for p in (run / 'fits').iterdir()} | set(archived) == task_ids, 'Incomplete task grid')
    fit_csv = index_csv(audit_dir / 'fits.csv', 'task_id')
    fail_csv = index_csv(audit_dir / 'failures.csv', 'task_id')
    score_csv = index_csv(audit_dir / 'validation.csv', 'method', 'metric')
    select_csv = index_csv(audit_dir / 'selection.csv', 'method', 'fold', 'metric')
    finished = b.load_json(run / 'COMPLETE.json')
    raw_manifest = b.load_json(run / 'selection_manifest.json')
    reviewed = b.load_json(audit_dir / 'selection_manifest_audited.json')
    fits, best = [], {}
    for n, task in enumerate(tasks, 1):
        tid, m, f = task['task_id'], task['method'], task['fold']
        folder = locate(run, archived, tid)
        row = fit_csv.pop((tid,))
        fit, saved, records = read_fit(folder, task, row, audit['input_sha256'],
                                       b.array_hash(splits[f][1].astype(np.int64)), slots)
        fits.append(fit)
        if fit['status'] == 'failed':
            check(fail_csv.pop((tid,)) == row, 'Failure CSV differs from fits: ' + tid)
            tables['failures.csv'].append(dict(fit, batch=batch, path=relative(folder / 'FAILED.json')))
        for metric, item in saved.items():
            k = m, f, metric
            if k not in best or rank(metric, item['value']) < rank(metric, best[k][0]['value']):
                path = folder / item['checkpoint']
                best[k] = dict(item, task=task, path=os.path.relpath(path, run)), fit['status'], records[metric]
        if n % 225 == 0:
            print(b.now(), batch, 'journals verified', n, 'of', len(tasks), flush=True)
    check(not fit_csv and not fail_csv, 'Extra fit/failure rows')
    model = b.build_model(config).eval()
    verified, scores, winners = [], [], Counter()
    for m in config['methods']:
        group = [g for g in fits if g['method'] == m]
        failed = sum(g['status'] == 'failed' for g in group)
        coverage = dict(completed=225 - failed, failed=failed, expected=225)
        check(len(group) == 225 and coverage == audit['coverage'][m] == finished['method_fit_coverage'][m],
              'Method coverage mismatch: ' + m)
        merged[m] = {str(f): {} for f in range(5)}
        counts = {k: sum(g[k] for g in group) for k in COUNTS}
        check(all(audit['by_method'][m][k] == v for k, v in counts.items()), 'Counts mismatch: ' + m)
        tables['counts.csv'].append(dict(batch=batch, method=m, **coverage, **counts))
        for metric in METRICS:
            values = []
            for f in range(5):
                k = m, f, metric
                candidates = [g[metric + '_valid_epochs'] for g in group if g['fold'] == f]
                check(len(candidates) == 45 and bool(sum(candidates)) == (k in best), 'Fold coverage mismatch')
                row = dict(method=m, fold=f, metric=metric, valid_candidates=sum(v > 0 for v in candidates),
                           valid_epochs=sum(candidates))
                if k in best:
                    item, status, record = best[k]
                    check(raw_manifest[m][str(f)][metric] == item and
                          reviewed[m][str(f)][metric] == dict(item, source_fit_status=status), 'Winner mismatch')
                    path = (run / item['path']).resolve()
                    check(path.parent == locate(run, archived, item['task']['task_id']).resolve(), 'Wrong owner')
                    actual = verify_selected(path, item, record, model, x, y, splits[f][1])[metric]
                    row.update(item['task'])
                    row.update({name: value for name, value in item.items() if name != 'task'})
                    row.update(source_fit_status=status, recomputed=actual, abs_diff=abs(actual - item['value']))
                    verified.append(row)
                    winners[status] += 1
                else:
                    item = dict(value=None, missing_reason='no_valid_audited_candidate')
                    check(raw_manifest[m][str(f)][metric] == reviewed[m][str(f)][metric] == item, 'Missing slot')
                    row.update(item)
                compare_csv(select_csv.pop((m, str(f), metric)), row)
                if k in best:
                    row['path'] = relative(path)
                    item = dict(item, path=row['path'], source_fit_status=status)
                merged[m][str(f)][metric] = item
                tables['selection.csv'].append(dict(row, batch=batch, run=relative(run)))
                values.append(item['value'])
            stats = summarize(values, finished['validation'][m][metric])
            score = dict(method=m, metric=metric, **coverage, **stats)
            compare_csv(score_csv.pop((m, metric)), score)
            tables['validation.csv'].append(score)
            scores.append(score)
    check(not score_csv and not select_csv and scores == audit['validation']
          and audit['verified_positions'] == len(verified) and audit['winners_by_status'] == dict(winners)
          and audit['unique_selected_checkpoints'] == len({row['path'] for row in verified})
          and audit['selection_slots'] == len(config['methods']) * 20, 'Batch validation differs')
    totals = {k: sum(g[k] for g in fits) for k in COUNTS}
    totals.update(completed=sum(g['status'] == 'completed' for g in fits),
                  failed=sum(g['status'] == 'failed' for g in fits),
                  valid_epochs_before_failure=sum(g['valid_epochs'] for g in fits if g['status'] == 'failed'))
    check(all(audit[k] == v for k, v in totals.items()) and finished['grid_complete'] is True
          and finished['test_evaluated'] is False and finished['processed_fits'] == len(tasks)
          and finished['completed_fits'] == totals['completed'] and finished['failed_fits'] == totals['failed']
          and b.sha(audit_file) == audit_hash, 'Terminal totals mismatch')
    guard = audit['clock_guard_seconds'] if slots else 0
    check(0 <= guard < finished['elapsed_seconds'], 'Invalid time reserve')
    return dict(batch=batch, directory=relative(run), audit=relative(audit_file), audit_sha256=audit_hash,
                input_sha256=audit['input_sha256'], output_sha256=audit['output_sha256'],
                clock_guard_seconds=guard, measured_seconds=finished['elapsed_seconds'] - guard,
                planned=len(tasks), elapsed_seconds=finished['elapsed_seconds'], **totals)


def merge(out):
    start = time.monotonic()
    check(out.parent == pb.BASE and not out.exists(), 'Use a fresh output directory under PT-b/paper5')
    check((pb.BASE / 'pt_b_audit/RUN_AUDIT.json').is_file(), 'Complete the PT-b audit before merging')
    cfg = pb.config_frozen()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    x, y, info = pt.load_development(cfg)
    tables = {name: [] for name in ('validation.csv', 'selection.csv', 'failures.csv', 'counts.csv')}
    merged = {}
    from experiments.run_pt_a import config_frozen
    inputs = [verify_batch(batch, directory, config, x, y, info, tables, merged)
              for batch, directory, config in [('PT-a', pb.ACCEPTED.parent, config_frozen()),
                                               ('PT-b', pb.BASE / 'pt_b_audit', cfg)]]
    for k in ('split_manifest.json', 'data_manifest.json'):
        check(inputs[0]['input_sha256'][k] == inputs[1]['input_sha256'][k], 'Mismatch across batches: ' + k)
    chosen = tables['selection.csv']
    check(len(merged) == 9 and len(chosen) == 180 and len(tables['validation.csv']) == 36, 'Missing methods')
    tables['failure_distribution.csv'] = distribution(list(merged), tables['failures.csv'])
    verified = [row for row in chosen if row['value'] is not None]
    totals = {k: sum(record[k] for record in inputs) for k in
              ('planned', 'completed', 'failed', 'valid_epochs_before_failure', 'elapsed_seconds',
               'clock_guard_seconds', 'measured_seconds', *COUNTS)}
    check(totals['planned'] == totals['completed'] + totals['failed'] == 2025
          and totals['failed'] == len(tables['failures.csv'])
          and totals['valid_epochs'] + totals['rng_only_epochs'] == 202500, 'Combined counts differ')
    check(sum(p.stat().st_size for p in pb.BASE.rglob('*') if p.is_file()) + 64 * 2**20
          <= cfg['max_artifact_bytes'], 'Insufficient artifact budget for merge')
    out.mkdir(exist_ok=False)
    for name, rows in tables.items():
        write_csv(out / name, rows)
    manifest = out / 'selection_manifest_audited.json'
    b.write_json(manifest, merged)
    result = dict(checked_at=b.now(), checks_passed=True, command=command_line(), executable=sys.executable,
                  code_sha256={relative(p): b.sha(p) for p in (Path(__file__), Path(b.__file__), Path(pt.__file__),
                               Path(pb.__file__), b.ROOT / 'src/pt_locations.py',
                               b.ROOT / 'experiments/audit_pt_a.py',
                               b.ROOT / 'experiments/verify_ccs_selection.py', b.ROOT / 'original/GAR/models.py')},
                  inputs=inputs, test_arrays_accessed=False, test_evaluated=False, development=info,
                  path_base='repository root', unrun=0, interrupted=0, **totals,
                  optimizer_step_calls=totals['committed_steps'] + totals['attempted_epoch_optimizer_steps'],
                  selection_slots=len(chosen), verified_positions=len(verified), validation_batches=BATCHES,
                  unique_selected_checkpoints=len({r['path'] for r in verified}),
                  winners_by_status=dict(Counter(r['source_fit_status'] for r in verified)),
                  max_absolute_difference=max((r['abs_diff'] for r in verified), default=None),
                  missing=[r for r in chosen if r['value'] is None], validation=tables['validation.csv'],
                  output_sha256={name: b.sha(out / name) for name in (*tables, manifest.name)},
                  elapsed_audit_seconds=time.monotonic() - start)
    b.write_json(out / 'SELECTION_AUDIT.json', result)
    from src.release_pins import freeze
    freeze(out / 'SELECTION_AUDIT.json')
    print(json.dumps({k: v for k, v in result.items() if k not in ('inputs', 'validation', 'development')}, indent=2))


def self_test():
    """Synthetic journals only. Verify first ties, nulls, strict improvements, slots, paths and SD."""
    null = dict(reason='constant_prediction', prediction_finite=True, prediction_unique=1,
                truth_unique=3, sample_count=940)
    sample = [(1., 4., None, None), (2., 3., .1, .1), (1., 5., .9, .5), (4., 6., .7, .8)]
    rows = [dict(epoch=i, validation=dict(zip(METRICS, values)), validation_batches=BATCHES,
                 validation_order_sha256='val', optimizer_steps=14, train_metric_reasons={},
                 validation_metric_reasons={'Pearson': null, 'Spearman': null} if i == 1 else {},
                 train_metric_fallbacks={}, validation_metric_fallbacks={},
                 retained=dict(checkpoint='slot_%d.pt' % i)) for i, values in enumerate(sample, 1)]
    for slots in (False, True):
        local, counts = replay(map(json.dumps, rows), 'val', slots)
        check([local[k]['epoch'] for k in METRICS] == [1, 2, 3, 4] and counts['Pearson_valid_epochs'] == 3,
              'Metric or tie rule')
        check(local['MAE']['checkpoint'] == ('slot_1.pt' if slots else 'epoch_001.pt'), 'Checkpoint choice')
        check(not replay([], 'val', slots)[0], 'Zero-epoch failure')
    vals = [1., 2., 3., 4., 5.]
    summarize(vals, dict(fold_values=vals, missing_folds=[], valid_folds=5, mean=3., std_ddof1=math.sqrt(2.5)))
    vals[0] = None
    summarize(vals, dict(fold_values=vals, missing_folds=[0], valid_folds=4, mean=None, std_ddof1=None))
    for base in (pt.BASE, pb.BASE):
        check(relative(base / 'later/../before/file.pt') == relative(base / 'before/file.pt'), 'Owner path')
    rows[0]['validation_metric_reasons'] = {}
    try:
        replay(map(json.dumps, rows), 'val', False)
    except ValueError:
        print('PASS: synthetic journals, invalid-null rejection, first ties, both storage layouts, folds, paths')
    else:
        raise ValueError('Missing null evidence accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--output', type=Path, default=pb.BASE / 'nine_audit')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        merge(args.output.resolve())
