"""D-011 independent verification of one complete Motor batch.

Read only terminal run segments and the signed Motor development export.
Rebuild every validation score, retained prediction and fold winner, then
publish RUN_AUDIT.json last. This entry point performs no optimization.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.audit_pt_a import CP_COLUMNS, METRICS, command_line, compare_grid, read_state, score
from experiments.audit_pt_b import COUNTS, check_failure, check_resume, check_weights, inspect_journal
from experiments.verify_ccs_selection import check, distribution, write_csv
from src import ccs_batch as b, pm_batch as pm, pm_data, pt_batch as pt, pt_b_batch as pb
from src.ccs_rng_failure import rng_hashes
from src.pt_locations import locate


METHODS = {'PM-a': ['MAE', 'MSE', 'GAR'],
           'PM-b': ['Huber', 'Focal-MAE', 'Focal-MSE', 'RankSim', 'RNC', 'ConR']}


def audit_hashes():
    files = ('experiments/audit_pm.py', 'experiments/audit_pt_b.py', 'experiments/audit_pt_a.py',
             'experiments/verify_ccs_selection.py', 'src/pm_data.py', 'src/pm_batch.py',
             'src/pt_locations.py', 'src/ccs_batch.py', 'src/ccs_rng_failure.py',
             'src/pt_batch.py', 'src/pt_b_batch.py')
    return {name: b.sha(b.ROOT / name) for name in files}


def initialize(directory, cfg, task, previous, hashes):
    initial = read_state(directory / 'initial.pt')
    expected = previous or initial['rng_before_initialization']
    if task['call_start']:
        expected = dict(expected, torch=torch.Generator().manual_seed(123).get_state(),
                        numpy=np.random.RandomState(123).get_state())
    check(rng_hashes(initial['rng_before_initialization']) == rng_hashes(expected), 'Initial RNG mismatch')
    b.set_rng(expected)
    model = pm.build_model(cfg).eval()
    state = b.get_rng()
    check(rng_hashes(initial['rng']) == rng_hashes(state), 'Post-initialization RNG mismatch')
    digest = b.model_hash(model.state_dict())
    identity = dict(task, initial_state_sha256=digest, data_sha256=hashes['data_manifest.json'],
                    split_sha256=hashes['split_manifest.json'])
    check(b.model_hash(initial['model']) == digest and b.load_json(directory / 'task.json') == identity,
          'Initial model or task identity mismatch')
    return model, state


def inspect(directory, task, cfg, hashes, x, y, split, previous, writer, rank_calls):
    train, valid = split
    failed = (directory / 'FAILED.json').is_file()
    check(failed != (directory / 'COMPLETE.json').is_file(), 'Missing or conflicting terminal marker')
    if failed:
        record = pb.audit_failed(directory, task, cfg, train)
        pending = b.load_json(directory / 'PENDING.json')
        check(record['policy'] == cfg['approval_id'] and
              pending == {k: record[k] for k in ('type', 'message', 'at', 'traceback')},
              'Failure policy or original failure report mismatch')
        count = record['valid_epochs']
    else:
        record = pb.audit_fit(directory, task, cfg, train)
        check(record == b.load_json(directory / 'COMPLETE.json'), 'Completed audit differs')
        count = cfg['epochs']
    if task['method'] == 'RankSim' and task['call_start']:
        previous = dict(previous or {}, python=rank_calls[task['call_id']])
    model, state = initialize(directory, cfg, task, previous, hashes)
    head = {k: v.clone() for k, v in model.state_dict().items() if k.startswith('fc.')}
    with (directory / 'epochs.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    raw = (directory / 'predictions.f32').read_bytes()
    check(len(rows) == count and len(raw) == 940 * 4 * count and
          hashlib.sha256(raw).hexdigest() == record['predictions_sha256'], 'Prediction journal mismatch')
    predictions = np.frombuffer(raw, dtype='<f4').reshape(count, 940)
    counts = Counter()
    state, local, retained = inspect_journal(rows, predictions, task, train, valid, y, state, counts)
    check(local == record['selection'] == b.load_json(directory / 'selection.json'), 'Local winners differ')
    vx, vy = torch.from_numpy(x[valid]).split(256), y[valid]
    actual, maximum = check_weights(directory, task, retained, local, model, head, vx, vy, writer)
    if rows:
        check_resume(directory, task, rows, state, head, model, vx, vy)
        counts['resume_forward_rechecks'] = 1
    extra_steps = 0
    if failed:
        state, extra_steps, replayed = check_failure(directory, task, record, state, train, y)
        counts['replayed_rank_choice_calls'] = replayed
    fit = dict(**task, status='failed' if failed else 'completed', valid_epochs=count,
               committed_steps=14 * count, attempted_epoch_optimizer_steps=extra_steps,
               rng_only_epochs=cfg['epochs'] - count, checkpoints=len(retained), selected_positions=len(local),
               max_abs_diff=maximum, journal_sha256=record['journal_sha256'],
               terminal_sha256=b.sha(directory / ('FAILED.json' if failed else 'COMPLETE.json')),
               initial_sha256=b.sha(directory / 'initial.pt'), predictions_sha256=record['predictions_sha256'])
    for key in [*COUNTS, *(m + '_valid_epochs' for m in METRICS)]:
        fit[key] = counts[key]
    if failed:
        fit.update(attempted_epoch=record['attempted_epoch'], stage=record['stage'], reason=record['message'],
                   failure_state_sha256=record['failure_state_sha256'])
    return state, fit, local, actual


def inputs(run, cfg, archived):
    batch = cfg['batch']
    check(cfg == b.load_json(run / 'config.json') and cfg['dataset'] == 'parkinson-motor' and
          cfg['target_index'] == 0 and cfg['approval_id'] == 'D-011' and cfg['methods'] == METHODS[batch] and
          cfg['seed'] == 123 and cfg['epochs'] == 100 and cfg['steps_per_epoch'] == 14 and
          cfg['checkpoint_slots'] == 5, 'Unexpected Motor configuration')
    meta = b.load_json(run / 'manifest.json')
    check(meta['approval_id'] == cfg['approval_id'] and meta['device'] == 'cpu' and
          meta['torch'] == torch.__version__ and meta['numpy'] == np.__version__ and
          meta['scipy'] == b.scipy.__version__ and meta['run_id'] == run.name and
          meta['accepted_total_sha256'] == cfg['accepted_total_sha256'] and
          meta['predecessor_sha256'] == pm.predecessor(batch), 'Motor manifest or environment mismatch')
    check(meta['source_sha256'] == pm.source_manifest(), 'Motor training source drift')
    pt.verify_inputs(run, cfg)
    x, y, info = pm_data.load_development(cfg)
    data = b.load_json(run / 'data_manifest.json')
    check(all(data[k] == v for k, v in info.items()) and
          data['duplicate_development_feature_rows'] == 4700 - len(np.unique(x, axis=0)),
          'Development metadata changed')
    splits = b.make_splits(len(x))
    indices = b.load_json(run / 'split_manifest.json')
    for f, (tr, va) in enumerate(splits):
        check(np.array_equal(va, np.arange(940 * f, 940 * (f + 1))) and
              np.array_equal(tr, np.setdiff1d(np.arange(4700), va)), 'Incorrect fold')
        for key, ids in [('train', tr), ('validation', va)]:
            fold = indices[str(f)]
            check(fold[key] == ids.tolist() and fold[key + '_sha256'] == b.array_hash(ids.astype(np.int64)),
                  'Split digest or positions differ')
    tasks = b.tasks(cfg)
    check(len(tasks) == 225 * len(cfg['methods']) and tasks == b.load_json(run / 'tasks.json') and
          set(archived) == {t['task_id'] for t in tasks[:len(archived)]} and
          {p.name for p in (run / 'fits').iterdir()} == {t['task_id'] for t in tasks[len(archived):]},
          'Incomplete or unexpected task list')
    check(b.sha(run / 'rank_call_states.pt') == meta['rank_call_states_sha256'], 'RankSim states changed')
    rank_calls = read_state(run / 'rank_call_states.pt')
    check(isinstance(rank_calls, dict) and len(rank_calls) == (15 if 'RankSim' in cfg['methods'] else 0) and
          set(rank_calls) == {t['call_id'] for t in tasks if t['method'] == 'RankSim' and t['call_start']},
          'RankSim state coverage mismatch')
    check(len(set(rank_calls.values())) == len(rank_calls), 'Reused RankSim initial state')
    for state in rank_calls.values():
        random.Random(0).setstate(state)
    return x, y, splits, tasks, meta['input_sha256'], rank_calls


def check_terminal(run, archived, fits, cfg):
    planned = 225 * len(cfg['methods'])
    summary = b.load_json(run / 'validation_summary.json')
    terminal = b.load_json(run / 'COMPLETE.json')
    completed = sum(fit['status'] == 'completed' for fit in fits)
    check(all(terminal[k] == v for k, v in summary.items()) and
          terminal == b.load_json(run / 'STATUS.json') == b.load_json(run / 'progress.json') and
          summary['processed_fits'] == summary['expected_fits'] == len(fits) == planned and
          summary['unprocessed_fits'] == 0 and summary['grid_complete'] and
          summary['completed_fits'] == completed and summary['failed_fits'] == planned - completed and
          0 <= terminal['elapsed_seconds'] <= cfg['max_training_seconds'] and
          0 <= terminal['artifacts_bytes'] <= cfg['max_artifact_bytes'] and
          terminal['complete_fit_epochs'] == 100*completed and
          terminal['complete_fit_optimizer_steps'] == 1400*completed and summary['test_evaluated'] is False,
          'Batch status mismatch')
    records = [json.loads(line) for line in (run / 'timing.jsonl').read_text(encoding='utf-8').splitlines()]
    check(len(records) == len(fits), 'Missing timing records')
    last_elapsed = 0.
    for n, (fit, t) in enumerate(zip(fits, records), 1):
        check(t['task_id'] == fit['task_id'] and t['method'] == fit['method'] and t['processed'] == n
              and t['epochs'] == fit['valid_epochs'] and t['full'] == (fit['status'] == 'completed')
              and t['elapsed'] >= last_elapsed and 0 <= t['seconds'] <= t['elapsed'] <= terminal['elapsed_seconds'],
              'Timing record mismatch: ' + fit['task_id'])
        last_elapsed = t['elapsed']
    for method in cfg['methods']:
        first = next((f for f in fits if f['method'] == method and f['status'] == 'completed'), None)
        path = run / ('FIRST_COMPLETE_' + method + '.json')
        if first is None:
            check(not path.exists(), 'Unexpected first-completion marker: ' + method)
            continue
        marker = b.load_json(path)
        saved = b.load_json(locate(run, archived, first['task_id']) / 'COMPLETE.json')
        begin = 940 * first['fold']
        check(all(marker[k] == v for k, v in saved.items()) and
              marker['recomputed'] == {k: v['value'] for k, v in saved['selection'].items()} and
              marker['validation_sha256'] == b.array_hash(np.arange(begin, begin + 940, dtype=np.int64)),
              'First complete fit check differs: ' + method)
    return summary


def audit(run, out):
    start = time.monotonic()
    batch = run.parent.parent.name
    check(batch in METHODS and run.parent == pm.base(batch) and out.parent == run.parent and not out.exists(),
          'Use an existing PM-a or PM-b run and a new sibling output directory')
    cfg = pm.config_frozen(batch)
    check(cfg['batch'] == batch and (run / 'COMPLETE.json').is_file() and not (run / 'INCIDENT.json').exists(),
          'Full audit requires a completed terminal batch')
    check(sum(p.stat().st_size for p in run.parent.rglob('*') if p.is_file()) + 64 * 1024 ** 2
          <= cfg['max_artifact_bytes'], 'Less than 64 MiB available for audit')
    code_hashes = audit_hashes()
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_num_interop_threads(cfg['interop_threads'])
    archived = pm.origins(run)
    x, y, splits, tasks, hashes, rank_calls = inputs(run, cfg, archived)
    history = pm.check_lineage(run, tasks)
    planned, methods = len(tasks), cfg['methods']
    files = [*pt.INPUTS, 'manifest.json', 'selection_manifest.json', 'validation_summary.json',
             'timing.jsonl', 'COMPLETE.json', 'STATUS.json', 'progress.json', 'rank_call_states.pt','CLOCK.json']
    files.extend(p.name for p in run.glob('FIRST_COMPLETE_*.json'))
    files.extend(n for n in ('fit_origins.json', 'RESTORED.json', 'RESUME_LINEAGE.json') if (run / n).is_file())
    input_hashes = {name: b.sha(run / name) for name in files}
    fits, winners, state = [], {}, None
    out.mkdir(exist_ok=False)
    with (out / 'checkpoints.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=[*CP_COLUMNS, 'checkpoint', 'prediction_sha256'])
        writer.writeheader()
        for n, task in enumerate(tasks, 1):
            m, f = task['method'], task['fold']
            directory = locate(run, archived, task['task_id'])
            try:
                state, fit, local, actual = inspect(directory, task, cfg, hashes, x, y, splits[f],
                                                    state, writer, rank_calls)
            except Exception as exc:
                raise RuntimeError(batch + ' audit failed at ' + task['task_id']) from exc
            fits.append(fit)
            for metric, item in local.items():
                key = m, f, metric
                if key not in winners or score(metric, item['value']) < score(metric, winners[key][0]['value']):
                    path = Path(os.path.relpath(directory, run)) / item['checkpoint']
                    winners[key] = dict(item, task=task, path=str(path)), fit['status'], actual[metric]
            if n % 45 == 0:
                print(b.now(), 'audited', n, 'of', planned, flush=True)
    summary = check_terminal(run, archived, fits, cfg)
    rebuilt, scores, choices = compare_grid(run, summary, methods, fits, winners)
    failures = [fit for fit in fits if fit['status'] == 'failed']
    tables = {'validation.csv': scores, 'selection.csv': choices, 'fits.csv': fits, 'failures.csv': failures,
              'failure_distribution.csv': distribution(methods, failures)}
    for name, rows in tables.items():
        write_csv(out / name, rows)
    b.write_json(out / 'selection_manifest_audited.json', rebuilt)
    output_hashes = {name: b.sha(out / name) for name in [*tables, 'checkpoints.csv', 'selection_manifest_audited.json']}
    check({name: b.sha(run / name) for name in files} == input_hashes and
          pm.source_manifest() == b.load_json(run / 'manifest.json')['source_sha256'] and
          code_hashes == audit_hashes(), 'Run or code changed during audit')
    verified = [row for row in choices if row['value'] is not None]
    totals = ('valid_epochs', 'committed_steps', 'attempted_epoch_optimizer_steps', 'rng_only_epochs',
              'checkpoints', 'selected_positions', *COUNTS)
    by_method = {m: {k: sum(fit[k] for fit in fits if fit['method'] == m) for k in totals} for m in methods}
    counts = {k: sum(fit[k] for fit in fits) for k in totals}
    check(counts['valid_epochs'] + counts['rng_only_epochs'] == planned * cfg['epochs'] and
          counts['prediction_rechecks'] == counts['valid_epochs'] and
          counts['rnc_representation_epochs'] + counts['rnc_mae_finetuning_epochs'] ==
          by_method.get('RNC', {}).get('valid_epochs', 0) and
          len(choices) == len(methods) * 5 * len(METRICS) and
          counts['checkpoints'] <= min(5 * planned, counts['strict_improvements']),
          'Epoch or selection accounting mismatch')
    excluded=sum(item['excluded_seconds'] for item in history)+b.load_json(run/'CLOCK.json')['excluded_seconds']
    charged=b.load_json(run/'COMPLETE.json')['elapsed_seconds']
    check(pm.check_lineage(run,tasks)==history, 'Clock or continuation history changed during audit')
    result = dict(checked_at=b.now(), checks_passed=True, directory=str(run),
                  clock_approval='D-012',excluded_seconds=excluded,measured_seconds=charged+excluded,
                  elapsed_seconds=charged,
                  command=command_line(), executable=sys.executable,
                  batch=batch, code_sha256=code_hashes,
                  input_sha256=input_hashes, output_sha256=output_hashes, development_sha256=cfg['development_sha256'],
                  test_arrays_accessed=False, test_evaluated=False, planned=planned, completed=planned-len(failures),
                  failed=len(failures), unrun=0, interrupted=0, coverage=summary['method_fit_coverage'],
                  by_method=by_method, **counts, rank_initial_states=len(rank_calls), continuations=history,
                  clock_guard_seconds=sum(link['clock_guard_seconds'] for link in history),
                  superseded_revisions=counts['strict_improvements'] - counts['checkpoints'],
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
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_sha256', 'output_sha256', 'validation')},
                     indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.run_dir.resolve(), args.output.resolve())
