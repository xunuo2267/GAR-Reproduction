"""Rebuild PT-a validation selections from committed journals and saved weights.

Run after the batch closes. Only the development export is read. No fit,
optimizer step, original data archive or test iterator is needed. The input
directory is read-only. RUN_AUDIT.json is written last, after all checks pass.
"""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b, pt_batch as pt
from src.pt_locations import origins, locate
from src.ccs_rng_failure import rng_hashes
from experiments.run_pt_a import config_frozen
from experiments.verify_ccs_selection import check, distribution, write_csv


ROOT = b.ROOT / 'results/A/PT-a/paper5'
METRICS = ('MAE', 'RMSE', 'Pearson', 'Spearman')
CP_COLUMNS = ['task_id', 'epoch', 'sha256', 'model_sha256', 'improved',
              'max_abs_diff', *METRICS]


def read_state(path):
    # Local training state contains NumPy + Python RNG objects.
    return torch.load(str(path), map_location='cpu')


def command_line():
    if sys.platform == 'win32':
        # Python 3.8 has no sys.orig_argv, and sys.argv omits interpreter flags.
        import ctypes
        get = ctypes.windll.kernel32.GetCommandLineW
        get.restype = ctypes.c_wchar_p
        return get()
    return subprocess.list2cmdline(getattr(sys, 'orig_argv', [sys.executable] + sys.argv))


def inputs(run, cfg):
    check(cfg == b.load_json(run / 'config.json') and cfg['dataset'] == 'parkinson-total'
          and cfg['methods'] == ['MAE', 'MSE', 'GAR'] and cfg['seed'] == 123
          and cfg['epochs'] == 100 and cfg['steps_per_epoch'] == 14, 'Unexpected PT-a configuration')
    meta = b.load_json(run / 'manifest.json')
    check(meta['approval_id'] == cfg['approval_id'] and meta['device'] == 'cpu'
          and meta['torch'] == torch.__version__ and meta['numpy'] == np.__version__
          and meta['scipy'] == b.scipy.__version__, 'PT-a manifest or environment mismatch')
    pt.check_environment(meta)
    check(meta['source_sha256'] == pt.source_manifest(), 'Training source drift')
    for name, digest in meta['source_sha256'].items():
        check(b.sha(run / 'source_snapshot' / name) == digest, 'Source snapshot changed: ' + name)
    for name in pt.INPUTS:
        check(b.sha(run / name) == meta['input_sha256'][name], 'Input changed: ' + name)
    x, y, info = pt.load_development(cfg)
    data = b.load_json(run / 'data_manifest.json')
    check(all(data[k] == v for k, v in info.items()) and
          data['duplicate_development_feature_rows'] == 4700 - len(np.unique(x, axis=0)),
          'Development metadata changed')
    splits = b.make_splits(len(x))
    indices = b.load_json(run / 'split_manifest.json')
    for f, (tr, va) in enumerate(splits):
        check(np.array_equal(va, np.arange(940 * f, 940 * (f + 1)))
              and np.array_equal(tr, np.setdiff1d(np.arange(4700), va)), 'Incorrect fold')
        for key, ids in [('train', tr), ('validation', va)]:
            fold = indices[str(f)]
            check(fold[key] == ids.tolist() and fold[key + '_sha256'] == b.array_hash(ids.astype(np.int64)),
                  'Split digest or positions differ')
    tasks = b.tasks(cfg)
    check(len(tasks) == 675 and tasks == b.load_json(run / 'tasks.json') and
          {p.name for p in (run / 'fits').iterdir()} | set(origins(run)) == {t['task_id'] for t in tasks},
          'Incomplete or unexpected task list')
    return x, y, splits, tasks, meta['input_sha256']


def initialize(directory, cfg, task, previous, hashes):
    initial = read_state(directory / 'initial.pt')
    expected = previous or initial['rng_before_initialization']
    if task['call_start']:
        expected = dict(expected, torch=torch.Generator().manual_seed(123).get_state(),
                        numpy=np.random.RandomState(123).get_state())
    check(rng_hashes(initial['rng_before_initialization']) == rng_hashes(expected), 'Initial RNG mismatch')
    b.set_rng(expected)
    model = b.build_model(cfg).eval()
    state = b.get_rng()
    check(rng_hashes(initial['rng']) == rng_hashes(state), 'Post-initialization RNG mismatch')
    digest = b.model_hash(model.state_dict())
    identity = dict(task, initial_state_sha256=digest, data_sha256=hashes['data_manifest.json'],
                    split_sha256=hashes['split_manifest.json'])
    check(b.model_hash(initial['model']) == digest and b.load_json(directory / 'task.json') == identity,
          'Initial model or task identity mismatch')
    return model, state


def itinerary(state, train):
    """Simulate the global CPU draws and private RandomSampler permutation."""
    rng = torch.Generator()
    rng.set_state(state['torch'])

    def draw():
        return torch.empty((), dtype=torch.int64).random_(generator=rng).item()

    draw()  # train iterator
    local = torch.Generator().manual_seed(draw())
    order = train[torch.randperm(3760, generator=local).numpy()].astype(np.int64)
    train_end = rng.get_state()
    draw()  # validation iterator
    validation = rng.get_state()
    draw()  # sealed sequential iterator compensation
    return dict(state, torch=rng.get_state()), order, train_end, validation


def check_failure(directory, task, record, state, train):
    correction = record['rng_correction']
    attempted = record['valid_epochs'] + 1
    scene = read_state(directory / 'failure_state.pt')
    diag, stage = scene['diagnostics'], record['stage']
    check(record['type'] == 'NumericalFailure' and record['status'] == 'failed' and
          scene['task'] == task and scene['attempted_epoch'] == record['attempted_epoch'] == attempted
          and diag['stage'] == stage and 1 <= attempted <= 100, 'Failure identity mismatch')
    check(rng_hashes(scene['rng_at_epoch_start']) == correction['restored_epoch_rng'] == rng_hashes(state)
          and correction['discarded_failure_rng'] == rng_hashes(scene['rng_at_failure']),
          'Failure rewind mismatch')
    check(correction['failed_epoch'] == attempted and correction['total_epochs'] == 100
          and correction['model_forwards'] == correction['optimizer_steps'] == 0
          and correction['test_arrays_accessed'] is False and
          correction['epochs_advanced'] == len(correction['epochs']) == 101 - attempted,
          'Failure replay range or scope mismatch')

    # Confirm the recorded nonfinite quantity, including the first-epoch case.
    tensors = {'training_prediction': [diag['last_prediction']],
               'validation_prediction': [diag['last_prediction']],
               'training_loss': [diag.get('last_loss')],
               'training_gradient': scene['gradients'].values(),
               'training_parameters': scene['model'].values()}
    check(stage in tensors and torch.isfinite(diag['last_truth']).all() and
          any(t is not None and not torch.isfinite(t).all() for t in tensors[stage]),
          'Failure lacks nonfinite tensor evidence')
    checks = diag.get('completed_step_checks', [])
    check(all(math.isfinite(c['loss']) and c['prediction_finite'] and c['gradient_finite']
              and c['parameter_finite'] for c in checks), 'Failed-epoch prefix is not finite')
    for e, row in enumerate(correction['epochs'], attempted):
        check(e == row['epoch'] and row['rng_before'] == rng_hashes(state), 'Replay start mismatch')
        nxt, order, training_rng, validation_rng = itinerary(state, train)
        if e == attempted:
            if stage == 'validation_prediction':
                check(len(checks) == 14, 'Incomplete training prefix at validation failure')
                at_failure = validation_rng
            else:
                check(len(checks) < 14 and diag['last_batch_ids'] == order[:3584].reshape(14, 256)[len(checks)].tolist(),
                      'Failed training batch differs from expected order')
                at_failure = training_rng
            check(rng_hashes(dict(state, torch=at_failure)) == correction['discarded_failure_rng'],
                  'Partial epoch consumed unexpected RNG')
        check(row['train_order_sha256'] == b.array_hash(order[:3584]) and
              (row['train_batches'], row['train_samples'], row['validation_batches'], row['validation_samples'])
              == (14, 3584, 4, 940) and row['rng_after'] == rng_hashes(nxt), 'Replay order or end mismatch')
        state = nxt
    check(rng_hashes(state) == correction['final_rng'] == rng_hashes(read_state(directory / 'rng_after_failure.pt')),
          'Failure end RNG differs')
    # A parameter failure is detected immediately after optimizer.step().
    return state, len(checks) + int(stage == 'training_parameters')


def check_resume(directory, task, rows, state):
    cp = read_state(directory / 'resume.pt')
    group, sched = cp['optimizer']['param_groups'][0], cp['scheduler']
    check(sched['last_epoch'] == len(rows) and sched['gamma'] == 0.1 and
          sched['milestones'] == Counter([50, 75]) and group['lr'] == rows[-1]['lr_next'] and
          group['weight_decay'] == task['weight_decay'] and group['momentum'] == 0.9 and
          rng_hashes(cp['rng']) == rng_hashes(state), 'Recovery state differs')
    values = list(cp['model'].values()) + [v['momentum_buffer'] for v in cp['optimizer']['state'].values()]
    check(len(values) == 20 and all(torch.isfinite(v).all() for v in values), 'Invalid model or SGD state')


def recheck(path, task, row, model, vx, vy, improved):
    """One model at a time, preserving validation minibatch sizes and order."""
    cp = torch.load(str(path), map_location='cpu', weights_only=True)
    check(cp['task'] == task and cp['epoch'] == row['epoch'] and cp['validation'] == row['validation'],
          'Checkpoint metadata differs: ' + str(path))
    model.load_state_dict(cp['model'], strict=True)
    with torch.no_grad():
        predictions = torch.cat([model(batch)[0] for batch in vx], dim=0).numpy()
    reasons, fallbacks = {}, {}
    values = b.metrics(predictions, vy, reasons, fallbacks)
    check(reasons == row['validation_metric_reasons'] and fallbacks == row['validation_metric_fallbacks'],
          'Validation exception evidence differs: ' + str(path))
    delta = 0.
    for k, expected in row['validation'].items():
        actual = values[k]
        if actual is None and expected is None:
            continue
        check(actual is not None and expected is not None and
              math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-7),
              'Validation metric mismatch {} {}'.format(path, k))
        delta = max(delta, abs(actual - expected))
    return dict(task_id=task['task_id'], epoch=row['epoch'], sha256=b.sha(path),
                model_sha256=b.model_hash(cp['model']), improved=','.join(improved),
                max_abs_diff=delta, **values)


def score(metric, value):
    return value if metric in ('MAE', 'RMSE') else -value


def inspect(directory, task, cfg, hashes, x, y, split, previous, writer):
    train, valid = split
    failed = (directory / 'FAILED.json').is_file()
    check(failed != (directory / 'COMPLETE.json').is_file(), 'Missing or conflicting terminal marker')
    if failed:
        record = b.audit_failed(directory, task, cfg, train)
        count = record['valid_epochs']
    else:
        record = b.audit_fit(directory, task, cfg, train)
        check(record == b.load_json(directory / 'COMPLETE.json'), 'Completed audit differs')
        count = 100
    model, state = initialize(directory, cfg, task, previous, hashes)
    with (directory / 'epochs.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    check(len(rows) == count, 'Journal count mismatch')
    vx, vy = torch.from_numpy(x[valid]).split(256), y[valid]
    local, files, values, counts = {}, set(), {}, Counter()
    max_diff = 0.
    for row in rows:
        nxt, order, _, _ = itinerary(state, train)
        check(row['rng_before'] == b.array_hash(state['torch'].numpy()) and
              row['rng_after'] == b.array_hash(nxt['torch'].numpy()) and
              row['batches'] == order[:3584].reshape(14, 256).tolist() and
              row['dropped_sha256'] == b.array_hash(np.sort(order[3584:])), 'Batch or RNG mismatch')
        state = nxt
        for part in ('train', 'validation'):
            counts[part + '_fallbacks'] += int(row[part + '_metric_fallbacks'].get('used', False))
            counts[part + '_constant_epochs'] += int(bool(row[part + '_metric_reasons']))
        improved = []
        for metric, value in row['validation'].items():
            if value is None:
                continue
            counts[metric + '_valid_epochs'] += 1
            if metric not in local or score(metric, value) < score(metric, local[metric]['value']):
                improved.append(metric)
        if improved:
            name = 'epoch_{:03d}.pt'.format(row['epoch'])
            files.add(name)
            cp = recheck(directory / name, task, row, model, vx, vy, improved)
            writer.writerow(cp)
            max_diff = max(max_diff, cp['max_abs_diff'])
            for metric in improved:
                local[metric] = dict(value=row['validation'][metric], epoch=row['epoch'], checkpoint=name,
                                     sha256=cp['sha256'], model_sha256=cp['model_sha256'])
                values[metric] = cp[metric]
    check(files == {p.name for p in directory.glob('epoch_*.pt')}, 'Unexpected checkpoint set')
    check(local == record['selection'] == b.load_json(directory / 'selection.json'), 'Local winners differ')
    if rows:
        check_resume(directory, task, rows, state)
    extra_steps = 0
    if failed:
        state, extra_steps = check_failure(directory, task, record, state, train)
    fit = dict(**task, status='failed' if failed else 'completed', valid_epochs=count,
               committed_steps=14 * count, attempted_epoch_optimizer_steps=extra_steps,
               rng_only_epochs=100 - count, checkpoints=len(files), selected_positions=len(local),
               max_abs_diff=max_diff, journal_sha256=record['journal_sha256'],
               terminal_sha256=b.sha(directory / ('FAILED.json' if failed else 'COMPLETE.json')),
               initial_sha256=b.sha(directory / 'initial.pt'))
    for key in ['train_fallbacks', 'validation_fallbacks', 'train_constant_epochs', 'validation_constant_epochs',
                *(m + '_valid_epochs' for m in METRICS)]:
        fit[key] = counts[key]
    if failed:
        fit.update(attempted_epoch=record['attempted_epoch'], stage=record['stage'], reason=record['message'],
                   failure_state_sha256=record['failure_state_sha256'])
    return state, fit, local, values


def compare_grid(run, summary, methods, fits, winners):
    rebuilt = {m: {str(f): {} for f in range(5)} for m in methods}
    coverage, scores, choices = {}, [], []
    for m in methods:
        group = [fit for fit in fits if fit['method'] == m]
        check(len(group) == 225, 'Unexpected method count')
        completed = sum(g['status'] == 'completed' for g in group)
        coverage[m] = dict(completed=completed, failed=225-completed, expected=225)
        for metric in METRICS:
            values = []
            for f in range(5):
                key = m, f, metric
                candidates = [g for g in group if g['fold'] == f]
                check(len(candidates) == 45, 'Missing fold candidates')
                valid = [g for g in candidates if g[metric + '_valid_epochs'] > 0]
                check(bool(valid) == (key in winners), 'No winner for eligible candidate')
                row = dict(method=m, fold=f, metric=metric, valid_candidates=len(valid),
                           valid_epochs=sum(g[metric + '_valid_epochs'] for g in valid))
                if key in winners:
                    item, status, actual = winners[key]
                    row.update(item['task'])
                    row.update(item)
                    row.pop('task')
                    row.update(source_fit_status=status, recomputed=actual,
                               abs_diff=abs(actual - item['value']))
                else:
                    item = dict(value=None, missing_reason='no_valid_audited_candidate')
                    row.update(item)
                rebuilt[m][str(f)][metric] = item
                choices.append(row)
                values.append(item['value'])
            missing = [i for i, v in enumerate(values) if v is None]
            mean = statistics.mean(values) if not missing else None
            sd = statistics.stdev(values) if not missing else None
            ref = summary['validation'][m][metric]
            check(values == ref['fold_values'] and ref['missing_folds'] == missing and
                  ref['valid_folds'] == 5-len(missing), 'Fold winners differ from summary')
            for name, number in [('mean', mean), ('std_ddof1', sd)]:
                check(ref[name] == number or (number is not None and ref[name] is not None and
                      math.isclose(number, ref[name], rel_tol=1e-12, abs_tol=1e-12)), 'Summary mismatch')
            scores.append(dict(method=m, metric=metric, **coverage[m], valid_folds=5-len(missing),
                               mean=mean, std_ddof1=sd, **{'fold_' + str(f): v for f, v in enumerate(values)}))
    check(coverage == summary['method_fit_coverage'] and
          rebuilt == b.load_json(run / 'selection_manifest.json'), 'Coverage or global selection differs')
    for (m, f, metric), (_, status, _) in winners.items():
        rebuilt[m][str(f)][metric]['source_fit_status'] = status
    return rebuilt, scores, choices


def check_terminal(run, fits):
    summary = b.load_json(run / 'validation_summary.json')
    terminal = b.load_json(run / 'COMPLETE.json')
    completed = sum(fit['status'] == 'completed' for fit in fits)
    check(all(terminal[k] == v for k, v in summary.items()) and
          terminal == b.load_json(run / 'STATUS.json') == b.load_json(run / 'progress.json') and
          summary['processed_fits'] == summary['expected_fits'] == len(fits) == 675 and
          summary['unprocessed_fits'] == 0 and summary['grid_complete'] and
          summary['completed_fits'] == completed and summary['failed_fits'] == 675-completed and
          terminal['complete_fit_epochs'] == 100*completed and
          terminal['complete_fit_optimizer_steps'] == 1400*completed and summary['test_evaluated'] is False,
          'Batch status mismatch')
    records = [json.loads(line) for line in (run / 'timing.jsonl').read_text(encoding='utf-8').splitlines()]
    check(len(records) == len(fits), 'Missing timing records')
    for n, (fit, t) in enumerate(zip(fits, records), 1):
        check(t['task_id'] == fit['task_id'] and t['method'] == fit['method'] and t['processed'] == n
              and t['epochs'] == fit['valid_epochs'] and t['full'] == (fit['status'] == 'completed')
              and 0 <= t['seconds'] <= t['elapsed'] <= terminal['elapsed_seconds'],
              'Timing record mismatch: ' + fit['task_id'])
    for method in summary['method_fit_coverage']:
        first = next((f for f in fits if f['method'] == method and f['status'] == 'completed'), None)
        path = run / ('FIRST_COMPLETE_' + method + '.json')
        if first is None:
            check(not path.exists(), 'Unexpected first-completion marker: ' + method)
            continue
        marker = b.load_json(path)
        saved = b.load_json(locate(run, origins(run), first['task_id']) / 'COMPLETE.json')
        begin = 940 * first['fold']
        check(all(marker[k] == v for k, v in saved.items()) and
              marker['recomputed'] == {k: v['value'] for k, v in saved['selection'].items()} and
              marker['validation_sha256'] == b.array_hash(np.arange(begin, begin + 940, dtype=np.int64)),
              'First complete fit check differs: ' + method)
    return summary


def audit(run, out):
    start = time.monotonic()
    check(run.parent == ROOT and out.parent == ROOT and not out.exists(),
          'Use an existing PT-a run and a new sibling output directory')
    cfg = config_frozen()
    check((run / 'COMPLETE.json').is_file() and not (run / 'INCIDENT.json').exists(),
          'Full audit requires an uninterrupted terminal batch')
    check(sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()) + 64 * 1024 ** 2
          <= cfg['max_artifact_bytes'], 'Less than 64 MiB available for the audit')
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_num_interop_threads(cfg['interop_threads'])
    x, y, splits, tasks, hashes = inputs(run, cfg)
    files = [*pt.INPUTS, 'manifest.json', 'selection_manifest.json', 'validation_summary.json',
             'timing.jsonl', 'COMPLETE.json', 'STATUS.json', 'progress.json']
    files.extend(p.name for p in run.glob('FIRST_COMPLETE_*.json'))
    archived = origins(run)
    if archived:
        files.extend(['fit_origins.json','RESTORED.json','RESUME_LINEAGE.json'])
    input_hashes = {name: b.sha(run / name) for name in files}
    fits, winners, state = [], {}, None
    out.mkdir(exist_ok=False)
    with (out / 'checkpoints.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=CP_COLUMNS)
        writer.writeheader()
        for n, task in enumerate(tasks, 1):
            m, f = task['method'], task['fold']
            directory = locate(run, archived, task['task_id'])
            try:
                state, fit, local, actual = inspect(directory, task, cfg, hashes, x, y, splits[f], state, writer)
            except Exception as exc:
                raise RuntimeError('PT-a audit failed at ' + task['task_id']) from exc
            fits.append(fit)
            for metric, item in local.items():
                key = m, f, metric
                if key not in winners or score(metric, item['value']) < score(metric, winners[key][0]['value']):
                    path = Path(os.path.relpath(directory, run)) / item['checkpoint']
                    winners[key] = dict(item, task=task, path=str(path)), fit['status'], actual[metric]
            if n % 45 == 0:
                print(b.now(), 'audited', n, 'of 675', flush=True)
    summary = check_terminal(run, fits)
    rebuilt, scores, choices = compare_grid(run, summary, cfg['methods'], fits, winners)
    failures = [fit for fit in fits if fit['status'] == 'failed']
    tables = {'validation.csv': scores, 'selection.csv': choices, 'fits.csv': fits, 'failures.csv': failures,
              'failure_distribution.csv': distribution(cfg['methods'], failures)}
    for name, rows in tables.items():
        write_csv(out / name, rows)
    b.write_json(out / 'selection_manifest_audited.json', rebuilt)
    output_hashes = {name: b.sha(out / name) for name in [*tables, 'checkpoints.csv', 'selection_manifest_audited.json']}
    check({name: b.sha(run / name) for name in files} == input_hashes and
          pt.source_manifest() == b.load_json(run / 'manifest.json')['source_sha256'], 'Run changed during audit')
    verified = [row for row in choices if row['value'] is not None]
    totals = ('valid_epochs', 'committed_steps', 'attempted_epoch_optimizer_steps', 'rng_only_epochs',
              'checkpoints', 'selected_positions', 'train_fallbacks', 'validation_fallbacks',
              'train_constant_epochs', 'validation_constant_epochs')
    by_method = {m: {k: sum(fit[k] for fit in fits if fit['method'] == m) for k in totals}
                 for m in cfg['methods']}
    counts = {k: sum(fit[k] for fit in fits) for k in totals}
    check(counts['valid_epochs'] + counts['rng_only_epochs'] == 67500 and len(choices) == 60,
          'Epoch or selection accounting mismatch')
    result = dict(checked_at=b.now(), checks_passed=True, directory=str(run),
                  command=command_line(), executable=sys.executable,
                  code_sha256={name: b.sha(b.ROOT / name) for name in
                               ['experiments/audit_pt_a.py', 'experiments/verify_ccs_selection.py']},
                  input_sha256=input_hashes, output_sha256=output_hashes, development_sha256=cfg['development_sha256'],
                  test_arrays_accessed=False, test_evaluated=False, planned=675, completed=675-len(failures),
                  failed=len(failures), unrun=0, interrupted=0, coverage=summary['method_fit_coverage'],
                  by_method=by_method, **counts,
                  optimizer_step_calls=counts['committed_steps'] + counts['attempted_epoch_optimizer_steps'],
                  valid_epochs_before_failure=sum(fit['valid_epochs'] for fit in failures),
                  rng_initializations=len(fits), validation_batches=[256, 256, 256, 172],
                  checkpoint_max_abs_diff=max(fit['max_abs_diff'] for fit in fits),
                  selection_slots=len(choices), verified_positions=len(verified),
                  unique_selected_checkpoints=len({s['path'] for s in verified}),
                  winners_by_status=dict(Counter(s['source_fit_status'] for s in verified)),
                  max_absolute_difference=max((s['abs_diff'] for s in verified), default=None),
                  missing=[s for s in choices if s['value'] is None], validation=scores,
                  elapsed_audit_seconds=time.monotonic()-start)
    b.write_json(out / 'RUN_AUDIT.json', result)
    from src.release_pins import freeze
    freeze(out / 'RUN_AUDIT.json')
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_sha256', 'output_sha256', 'validation')},
                     indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=pt.RUN)
    parser.add_argument('--output', type=Path, default=ROOT / 'pt_a_audit')
    args = parser.parse_args()
    audit(args.run_dir.resolve(), args.output.resolve())
