"""D-010 independent validation audit. Read PT-b and the shared development export.

Reconstruct all committed validation metrics from recorded float32 predictions.
Only retained weight files can be forwarded again; overwritten slot revisions
are checked against the prediction and selection journals. No optimization or
access to the original data archive or test arrays.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.audit_pt_a import (CP_COLUMNS, METRICS, command_line, compare_grid,
                                    initialize, itinerary, read_state, score)
from experiments.verify_ccs_selection import check, distribution, write_csv
from src import ccs_batch as b, pt_batch as pt, pt_b_batch as pb
from src.ccs_rng_failure import rng_hashes
from src.pt_locations import locate


METHODS = ['Huber', 'Focal-MAE', 'Focal-MSE', 'RankSim', 'RNC', 'ConR']
N = 1350
SLOTS = {'slot_{}.pt'.format(i) for i in range(5)}
COUNTS = ('strict_improvements', 'improved_metrics', 'prediction_rechecks', 'resume_forward_rechecks',
          'train_fallbacks', 'validation_fallbacks', 'train_constant_epochs', 'validation_constant_epochs',
          'rank_choice_calls', 'replayed_rank_choice_calls', 'rank_tied_batches',
          'rnc_representation_epochs', 'rnc_mae_finetuning_epochs', 'rnc_unused_nonfinite')


def rank_choices(python_state, order, y, batches=14):
    """Rebuild choice indices from ordered lists, independently of torch.unique.

    Every label (singletons included) triggers a draw if any label repeats.
    A failed epoch may have only entered the ranking loss on a prefix.
    """
    rng = random.Random(0)
    rng.setstate(python_state)
    calls = tied = 0
    for ids in order[:3584].reshape(14, 256)[:batches]:
        groups = {}
        for i, label in enumerate(y[ids, 0].tolist()):
            groups.setdefault(label, []).append(i)
        if len(groups) < 256:
            tied += 1
            for label in sorted(groups):
                rng.choice(groups[label])
            calls += len(groups)
    return rng.getstate(), calls, tied


def trace_epoch(state, train, y, rank):
    nxt, order, training_rng, validation_rng = itinerary(state, train)
    calls = tied = 0
    if rank:
        nxt['python'], calls, tied = rank_choices(state['python'], order, y)
    return nxt, order, training_rng, validation_rng, calls, tied


def phase(method, epoch):
    if method != 'RNC':
        return method
    return 'representation' if epoch <= 50 else 'mae_finetuning'


def check_steps(method, epoch, steps):
    expected = ['fc.weight', 'fc.bias'] if phase(method, epoch) == 'representation' else []
    for c in steps:
        check(c['disconnected'] == expected and c['prediction_finite'] and c['gradient_finite']
              and c['parameter_finite'] and math.isfinite(c['loss']), 'Numerical or phase evidence mismatch')
        if method == 'RNC':
            check(isinstance(c['unused_term_finite'], bool), 'Missing RNC inactive loss evidence')


def check_failure(directory, task, record, state, train, y):
    correction = record['rng_correction']
    attempted = record['valid_epochs'] + 1
    scene = read_state(directory / 'failure_state.pt')
    diag, stage = scene['diagnostics'], record['stage']
    method = task['method']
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
    tensors = {'training_prediction': [diag['last_prediction']],
               'validation_prediction': [diag['last_prediction']],
               'training_feature': [diag.get('last_features')],
               'training_loss': [diag.get('last_loss')],
               'training_gradient': scene['gradients'].values(),
               'training_parameters': scene['model'].values()}
    check(stage in tensors and torch.isfinite(diag['last_truth']).all() and
          any(t is not None and not torch.isfinite(t).all() for t in tensors[stage]),
          'Failure lacks nonfinite tensor evidence')
    checks = diag.get('completed_step_checks', [])
    check_steps(method, attempted, checks)
    if stage != 'training_prediction':
        check(diag['objective'] == phase(method, attempted), 'Failed-epoch objective mismatch')
    replayed = 0
    for e, row in enumerate(correction['epochs'], attempted):
        check(e == row['epoch'] and row['rng_before'] == rng_hashes(state), 'Replay start mismatch')
        nxt, order, tr_rng, va_rng, calls, _ = trace_epoch(state, train, y, method == 'RankSim')
        replayed += calls
        if e == attempted:
            if stage == 'validation_prediction':
                check(len(checks) == 14, 'Incomplete training prefix at validation failure')
                partial = dict(nxt, torch=va_rng)
            else:
                check(len(checks) < 14 and diag['last_batch_ids'] == order[:3584].reshape(14, 256)[len(checks)].tolist(),
                      'Failed training batch differs from expected order')
                partial = dict(state, torch=tr_rng)
                if method == 'RankSim':
                    entered = int(stage not in ('training_prediction', 'training_feature'))
                    partial['python'], _, _ = rank_choices(state['python'], order, y, len(checks) + entered)
            check(rng_hashes(partial) == correction['discarded_failure_rng'], 'Unexpected partial RNG consumption')
        check(row['train_order_sha256'] == b.array_hash(order[:3584]) and
              (row['train_batches'], row['train_samples'], row['validation_batches'], row['validation_samples'])
              == (14, 3584, 4, 940) and row['rng_after'] == rng_hashes(nxt)
              and row.get('rank_choice_calls', 0) == calls, 'Replay order, RankSim draws or end mismatch')
        state = nxt
    check(rng_hashes(state) == correction['final_rng'] == rng_hashes(read_state(directory / 'rng_after_failure.pt')),
          'Failure end RNG differs')
    return state, len(checks) + int(stage == 'training_parameters'), replayed


def check_resume(directory, task, rows, state, head, model, vx, vy):
    cp = read_state(directory / 'resume.pt')
    group, sched = cp['optimizer']['param_groups'][0], cp['scheduler']
    check(sched['last_epoch'] == len(rows) and sched['gamma'] == 0.1 and
          sched['milestones'] == Counter([50, 75]) and group['lr'] == rows[-1]['lr_next'] and
          group['weight_decay'] == task['weight_decay'] and group['momentum'] == 0.9 and
          rng_hashes(cp['rng']) == rng_hashes(state), 'Recovery state differs')
    representation = phase(task['method'], len(rows)) == 'representation'
    if representation:
        check(all(torch.equal(cp['model'][k], v) for k, v in head.items()), 'RNC changed the disconnected head')
    buffers = cp['optimizer']['state']
    check(len(group['params']) == len(cp['model']) == 10 and
          set(buffers) == set(group['params'][:8 if representation else 10]), 'Unexpected momentum coverage')
    values = list(cp['model'].values()) + [v['momentum_buffer'] for v in buffers.values()]
    check(all(torch.isfinite(v).all() for v in values), 'Invalid model or SGD state')
    model.load_state_dict(cp['model'], strict=True)
    with torch.no_grad():
        predictions = torch.cat([model(batch)[0] for batch in vx], dim=0).numpy()
    verify_predictions(predictions, rows[-1], vy)


def verify_predictions(predictions, row, truth):
    check(b.array_hash(predictions) == row['prediction_sha256'], 'Validation prediction digest mismatch')
    reasons, fallbacks = {}, {}
    values = b.metrics(predictions, truth, reasons, fallbacks)
    check(values == row['validation'] and reasons == row['validation_metric_reasons'] and
          fallbacks == row['validation_metric_fallbacks'], 'Validation metrics or exception evidence differ')
    return values


def inspect_journal(rows, predictions, task, train, valid, y, state, counts):
    method = task['method']
    local, retained = {}, {}
    valid_hash = b.array_hash(valid.astype(np.int64))
    truth = y[valid]
    for e, (row, pred) in enumerate(zip(rows, predictions), 1):
        nxt, order, _, _, calls, tied = trace_epoch(state, train, y, method == 'RankSim')
        check(row['epoch'] == e and row['rng_start'] == rng_hashes(state) and row['rng_end'] == rng_hashes(nxt)
              and row['rng_before'] == row['rng_start']['torch'] and row['rng_after'] == row['rng_end']['torch']
              and row['batches'] == order[:3584].reshape(14, 256).tolist()
              and row['dropped_sha256'] == b.array_hash(np.sort(order[3584:]))
              and row['validation_batches'] == [256, 256, 256, 172]
              and row['validation_order_sha256'] == valid_hash, 'Batch order or RNG mismatch')
        state = nxt
        counts['rank_choice_calls'] += calls
        counts['rank_tied_batches'] += tied
        steps = row['numerical_checks']
        check(row['objective'] == phase(method, e) and row['optimizer_steps'] == len(steps) == 14,
              'Objective or step count mismatch')
        check_steps(method, e, steps)
        if method == 'RNC':
            counts['rnc_' + row['objective'] + '_epochs'] += 1
            counts['rnc_unused_nonfinite'] += sum(not c['unused_term_finite'] for c in steps)
        for part in ('train', 'validation'):
            counts[part + '_fallbacks'] += int(row[part + '_metric_fallbacks'].get('used', False))
            counts[part + '_constant_epochs'] += int(bool(row[part + '_metric_reasons']))
        values = verify_predictions(pred, row, truth)
        counts['prediction_rechecks'] += 1
        improved = []
        for metric, value in values.items():
            if value is None:
                continue
            counts[metric + '_valid_epochs'] += 1
            if metric not in local or score(metric, value) < score(metric, local[metric]['value']):
                improved.append(metric)
        saved = row['retained']
        if not improved:
            check(saved is None, 'Weight recorded without a strict improvement')
            continue
        counts['strict_improvements'] += 1
        counts['improved_metrics'] += len(improved)
        busy = {item['checkpoint'] for item in local.values()}
        check(saved is not None and saved['checkpoint'] == min(SLOTS - busy),
              'Improving epoch lacks an unoccupied slot')
        retained[saved['checkpoint']] = row, improved
        for metric in improved:
            local[metric] = dict(value=values[metric], epoch=e, **saved)
    return state, local, retained


def check_weights(directory, task, retained, local, model, head, vx, vy, writer):
    """Verify the final revision of each slot, including unselected weights."""
    check({p.name for p in directory.glob('slot_*.pt')} == set(retained), 'Retained file set differs')
    actual, maximum = {}, 0.
    for slot, (row, improved) in sorted(retained.items()):
        path = directory / slot
        saved = row['retained']
        check(b.sha(path) == saved['sha256'], 'Slot file hash mismatch: ' + slot)
        cp = torch.load(str(path), map_location='cpu', weights_only=True)
        check(cp['task'] == task and cp['epoch'] == row['epoch'] and
              cp['validation'] == row['validation'] and b.model_hash(cp['model']) == saved['model_sha256'],
              'Slot metadata or model mismatch: ' + slot)
        if row['objective'] == 'representation':
            check(all(torch.equal(cp['model'][k], v) for k, v in head.items()), 'Early RNC head changed')
        model.load_state_dict(cp['model'], strict=True)
        with torch.no_grad():
            pred = torch.cat([model(batch)[0] for batch in vx], dim=0).numpy()
        # Per-element byte equality via SHA-256 is stricter than a metric tolerance.
        values = verify_predictions(pred, row, vy)
        delta = max(abs(v - row['validation'][m]) for m, v in values.items() if v is not None)
        maximum = max(maximum, delta)
        writer.writerow(dict(task_id=task['task_id'], epoch=row['epoch'], improved=','.join(improved),
                             prediction_sha256=b.array_hash(pred), max_abs_diff=delta, **saved, **values))
        for metric, item in local.items():
            if item['checkpoint'] == slot:
                check(item['epoch'] == row['epoch'] and values[metric] == item['value'],
                      'Final selection points to a superseded revision')
                actual[metric] = values[metric]
    check(actual.keys() == local.keys(), 'Incomplete winner verification')
    return actual, maximum


def inspect(directory, task, cfg, hashes, x, y, split, previous, writer, rank_calls):
    train, valid = split
    failed = (directory / 'FAILED.json').is_file()
    check(failed != (directory / 'COMPLETE.json').is_file(), 'Missing or conflicting terminal marker')
    if failed:
        record = pb.audit_failed(directory, task, cfg, train)
        count = record['valid_epochs']
    else:
        record = pb.audit_fit(directory, task, cfg, train)
        check(record == b.load_json(directory / 'COMPLETE.json'), 'Completed audit differs')
        count = 100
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
               rng_only_epochs=100 - count, checkpoints=len(retained), selected_positions=len(local),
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
    check(cfg == b.load_json(run / 'config.json') and cfg['dataset'] == 'parkinson-total' and
          cfg['batch'] == 'PT-b' and cfg['methods'] == METHODS and cfg['seed'] == 123 and
          cfg['epochs'] == 100 and cfg['steps_per_epoch'] == 14 and cfg['checkpoint_slots'] == 5,
          'Unexpected PT-b configuration')
    meta = b.load_json(run / 'manifest.json')
    check(meta['approval_id'] == cfg['approval_id'] and meta['device'] == 'cpu' and
          meta['torch'] == torch.__version__ and meta['numpy'] == np.__version__ and
          meta['scipy'] == b.scipy.__version__ and meta['accepted_pt_a_sha256'] == cfg['accepted_pt_a_sha256'],
          'PT-b manifest or environment mismatch')
    pt.verify_inputs(run, cfg)
    check(meta['source_sha256'] == pb.source_manifest(), 'PT-b training source drift')
    # Use accepted PT-a input digests only. Never reopen a PT-a fit.
    approved = b.load_json(pb.ACCEPTED)
    for name in ('data_manifest.json', 'split_manifest.json'):
        check(meta['input_sha256'][name] == approved['input_sha256'][name], 'Inputs differ from PT-a')
    x, y, info = pt.load_development(cfg)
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
    check(len(tasks) == N and tasks == b.load_json(run / 'tasks.json') and
          set(archived) == {t['task_id'] for t in tasks[:len(archived)]} and
          {p.name for p in (run / 'fits').iterdir()} == {t['task_id'] for t in tasks[len(archived):]},
          'Incomplete or unexpected task list')
    check(b.sha(run / 'rank_call_states.pt') == meta['rank_call_states_sha256'], 'RankSim states changed')
    rank_calls = read_state(run / 'rank_call_states.pt')
    check(len(rank_calls) == 15 and
          set(rank_calls) == {t['call_id'] for t in tasks if t['method'] == 'RankSim' and t['call_start']},
          'RankSim state coverage mismatch')
    return x, y, splits, tasks, meta['input_sha256'], rank_calls


def check_lineage(run, tasks):
    """Check each imported prefix, including a candidate resumed more than once."""
    history, visited = [], set()
    current = run
    while current != pb.RUN:
        check(current not in visited and current.parent == pb.BASE, 'Invalid continuation chain')
        visited.add(current)
        meta = b.load_json(current / 'manifest.json')
        link = current / 'RESUME_LINEAGE.json'
        check(b.sha(link) == meta['lineage_sha256'], 'Modified continuation record')
        lineage = b.load_json(link)
        origin = Path(lineage['origin']).resolve()
        check(origin.parent == pb.BASE and origin.name.startswith(pb.RUN.name), 'Invalid segment origin')
        prior = b.load_json(origin / 'manifest.json')
        check(all(prior[k] == meta[k] for k in ('source_sha256', 'input_sha256', 'rank_call_states_sha256'))
              and b.sha(origin / 'rank_call_states.pt') == meta['rank_call_states_sha256'],
              'Incompatible archived segment')
        check(b.sha(origin / 'INCIDENT.json') == lineage['incident_sha256'], 'Incident fingerprint differs')
        incident = b.load_json(origin / 'INCIDENT.json')
        guard = incident.get('clock_guard_seconds', 0)
        if incident['type'] == 'ExternalInterruption':
            first_exit = origin.name == pb.RUN.name + '_r4'
            snapshot = (pb.BASE / 'audit_pt_b_exit_snapshot.py' if first_exit
                        else current / 'exit_audit_source.py')
            previous_guard = incident.get('prior_guard_seconds', 0)
            check(incident.get('post_event_report') is True and incident['exact_exit_time'] is None
                  and incident['progress_sha256'] == b.sha(origin / 'progress.json')
                  and incident['manifest_sha256'] == b.sha(origin / 'manifest.json')
                  and incident['timing_sha256'] == b.sha(origin / 'timing.jsonl')
                  and incident['measured_seconds'] + previous_guard == lineage['partial']['elapsed_seconds']
                  and incident['resume_sha256'] == lineage['partial']['resume_sha256']
                  and incident['review_tool_sha256'] == meta['exit_review_sha256'] ==
                  b.sha(current / 'exit_review_source.py')
                  and incident['audit_tool_sha256'] == b.sha(snapshot)
                  and (previous_guard, guard) == ((0, 1468) if first_exit else (1468, 179))
                  and lineage['partial']['elapsed_seconds'] + guard == incident['elapsed_seconds'],
                  'Post-event review or time reserve mismatch')
        else:
            check(incident['type'] == 'ResourceStop' and guard == 0, 'Unexpected stop type')
        if 'review_sha256' in meta:
            proof = pb.BASE / (origin.name + '_review.json')
            check(b.sha(proof) == meta['review_sha256'] and
                  b.sha(current / 'memory_review_source.py') == meta['review_source_sha256'] and
                  b.load_json(proof)['incident_sha256'] == lineage['incident_sha256'],
                  'Memory stop review mismatch')
        count = lineage['carried_tasks']
        check(incident['processed_fits'] == count and 0 <= count <= N and
              incident['elapsed_seconds'] == lineage['carried_seconds'], 'Inconsistent carried budget or count')
        old = pb.origins(origin)
        prefix = {t['task_id']: old.get(t['task_id'], origin.name) for t in tasks[:count]}
        check(pb.origins(current) == prefix, 'Archived fit owner or prefix changed')
        for relative, digest in lineage['copied'].items():
            original = (origin / relative).resolve()
            check(origin in original.parents and b.sha(original) == digest, 'Changed continuation source')
            # Mutable slot, resume and selection files can advance after import.
            # Logs must retain every byte of their original committed prefixes.
            if original.name in ('epochs.jsonl', 'predictions.f32', 'timing.jsonl'):
                with (current / relative).open('rb') as stream:
                    carried = stream.read(original.stat().st_size)
                check(hashlib.sha256(carried).hexdigest() == digest, 'Changed imported prefix: ' + relative)
            elif original.name in ('initial.pt', 'task.json') or original.name.startswith('FIRST_COMPLETE_'):
                check(b.sha(current / relative) == digest, 'Changed imported immutable file: ' + relative)
        partial = lineage['partial']
        if partial:
            task = tasks[count]
            folder = origin / 'fits' / task['task_id']
            check(partial['task'] == task and partial == b.load_json(origin / 'progress.json')
                  and b.sha(folder / 'resume.pt') == partial['resume_sha256'], 'Partial fit identity changed')
            restored = b.load_json(current / 'RESTORED.json')
            cp = read_state(folder / 'resume.pt')
            check(restored['task'] == task and restored['epoch'] == cp['epoch'] == partial['epoch']
                  and restored['next_epoch'] == cp['epoch'] + 1 and restored['rng'] == rng_hashes(cp['rng'])
                  and restored['resume_sha256'] == partial['resume_sha256']
                  and restored['model_sha256'] == b.model_hash(cp['model']), 'Restored state mismatch')
        history.append(dict(segment=current.name, origin=origin.name, carried_tasks=count,
                            kind=incident['type'], clock_guard_seconds=guard,
                            carried_seconds=lineage['carried_seconds'], lineage_sha256=meta['lineage_sha256'],
                            incident_sha256=lineage['incident_sha256'],
                            resumed_epoch=partial['epoch'] + 1 if partial else None))
        current = origin
    check(not pb.origins(current), 'Unexpected owner index in initial run')
    return list(reversed(history))


def check_terminal(run, archived, fits):
    summary = b.load_json(run / 'validation_summary.json')
    terminal = b.load_json(run / 'COMPLETE.json')
    completed = sum(fit['status'] == 'completed' for fit in fits)
    check(all(terminal[k] == v for k, v in summary.items()) and
          terminal == b.load_json(run / 'STATUS.json') == b.load_json(run / 'progress.json') and
          summary['processed_fits'] == summary['expected_fits'] == len(fits) == N and
          summary['unprocessed_fits'] == 0 and summary['grid_complete'] and
          summary['completed_fits'] == completed and summary['failed_fits'] == N-completed and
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
    for method in METHODS:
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
    check(run.parent == pb.BASE and out.parent == pb.BASE and not out.exists(),
          'Use an existing PT-b run and a new sibling output directory')
    cfg = pb.config_frozen()
    check((run / 'COMPLETE.json').is_file() and not (run / 'INCIDENT.json').exists(),
          'Full audit requires a completed terminal batch')
    check(sum(p.stat().st_size for p in pb.BASE.rglob('*') if p.is_file()) + 64 * 1024 ** 2
          <= cfg['max_artifact_bytes'], 'Less than 64 MiB available for audit')
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_num_interop_threads(cfg['interop_threads'])
    archived = pb.origins(run)
    x, y, splits, tasks, hashes, rank_calls = inputs(run, cfg, archived)
    history = check_lineage(run, tasks)
    files = [*pt.INPUTS, 'manifest.json', 'selection_manifest.json', 'validation_summary.json',
             'timing.jsonl', 'COMPLETE.json', 'STATUS.json', 'progress.json', 'rank_call_states.pt']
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
                raise RuntimeError('PT-b audit failed at ' + task['task_id']) from exc
            fits.append(fit)
            for metric, item in local.items():
                key = m, f, metric
                if key not in winners or score(metric, item['value']) < score(metric, winners[key][0]['value']):
                    path = Path(os.path.relpath(directory, run)) / item['checkpoint']
                    winners[key] = dict(item, task=task, path=str(path)), fit['status'], actual[metric]
            if n % 45 == 0:
                print(b.now(), 'audited', n, 'of', N, flush=True)
    summary = check_terminal(run, archived, fits)
    rebuilt, scores, choices = compare_grid(run, summary, METHODS, fits, winners)
    failures = [fit for fit in fits if fit['status'] == 'failed']
    tables = {'validation.csv': scores, 'selection.csv': choices, 'fits.csv': fits, 'failures.csv': failures,
              'failure_distribution.csv': distribution(METHODS, failures)}
    for name, rows in tables.items():
        write_csv(out / name, rows)
    b.write_json(out / 'selection_manifest_audited.json', rebuilt)
    output_hashes = {name: b.sha(out / name) for name in [*tables, 'checkpoints.csv', 'selection_manifest_audited.json']}
    check({name: b.sha(run / name) for name in files} == input_hashes and
          pb.source_manifest() == b.load_json(run / 'manifest.json')['source_sha256'], 'Run changed during audit')
    verified = [row for row in choices if row['value'] is not None]
    totals = ('valid_epochs', 'committed_steps', 'attempted_epoch_optimizer_steps', 'rng_only_epochs',
              'checkpoints', 'selected_positions', *COUNTS)
    by_method = {m: {k: sum(fit[k] for fit in fits if fit['method'] == m) for k in totals} for m in METHODS}
    counts = {k: sum(fit[k] for fit in fits) for k in totals}
    check(counts['valid_epochs'] + counts['rng_only_epochs'] == 135000 and
          counts['prediction_rechecks'] == counts['valid_epochs'] and
          counts['rnc_representation_epochs'] + counts['rnc_mae_finetuning_epochs'] ==
          by_method['RNC']['valid_epochs'] and len(choices) == 120, 'Epoch or selection accounting mismatch')
    result = dict(checked_at=b.now(), checks_passed=True, directory=str(run),
                  command=command_line(), executable=sys.executable,
                  code_sha256={name: b.sha(b.ROOT / name) for name in
                               ['experiments/audit_pt_b.py', 'experiments/audit_pt_a.py',
                                'experiments/verify_ccs_selection.py']},
                  input_sha256=input_hashes, output_sha256=output_hashes, development_sha256=cfg['development_sha256'],
                  test_arrays_accessed=False, test_evaluated=False, planned=N, completed=N-len(failures),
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
    parser.add_argument('--run-dir', type=Path, default=pb.RUN)
    parser.add_argument('--output', type=Path, default=pb.BASE / 'pt_b_audit')
    args = parser.parse_args()
    audit(args.run_dir.resolve(), args.output.resolve())
