"""D-011. Rebuild and reload Motor validation winners after both batch audits."""
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import audit_pm as audit, audit_pm_b, merge_pt_total as mt
from src import local_recovery as pm_recovery
from experiments.verify_ccs_selection import check, distribution, write_csv
from src import ccs_batch as b, pm_batch as pm, pt_batch as pt, pt_b_batch as pb
from src.pt_locations import locate


COUNTS = tuple(dict.fromkeys((*mt.COUNTS, 'checkpoints', 'selected_positions', *audit.COUNTS)))
OUTPUTS = {*mt.TABLES, 'checkpoints.csv', 'failure_distribution.csv'}


def code_hashes():
    files = pm.source_manifest()
    files.update(audit_pm_b.audit_hashes())
    for name in ('experiments/merge_pt_total.py', 'experiments/merge_pm.py', 'tests/test_merge_pm.py'):
        files[name] = b.sha(b.ROOT / name)
    return files


def check_audit(run, directory, report, cfg):
    batch = cfg['batch']
    expected = len(cfg['methods']) * 20
    check(run.parent == directory.parent == pm.base(batch) and report['batch'] == batch
          and report['checks_passed'] is True and report['test_arrays_accessed'] is False
          and report['test_evaluated'] is False and report['unrun'] == report['interrupted'] == 0
          and report['development_sha256'] == cfg['development_sha256']
          and report['validation_batches'] == mt.BATCHES and report['missing'] == []
          and report['selection_slots'] == report['verified_positions'] == expected
          and report['max_absolute_difference'] == report['checkpoint_max_abs_diff'] == 0
          and report['code_sha256'] == (audit if batch=='PM-a' else audit_pm_b).audit_hashes(),
          'Wrong Motor audit scope: ' + batch)
    needed = {*pt.INPUTS, 'manifest.json', 'COMPLETE.json', 'selection_manifest.json',
              'validation_summary.json', 'timing.jsonl', 'rank_call_states.pt'}
    check(needed <= report['input_sha256'].keys() and set(report['output_sha256']) == OUTPUTS,
          'Incomplete audit fingerprints')
    for folder, key in ((run, 'input_sha256'), (directory, 'output_sha256')):
        for name, digest in report[key].items():
            check(Path(name).name == name and b.sha(folder / name) == digest,
                  'Modified audited file: ' + str(folder / name))


def read_fit(folder, task, row, hashes, validation_hash, checkpoints):
    """Replay the committed journal. Compare the surviving slot inventory separately."""
    tid = task['task_id']
    fit, local, records = mt.read_fit(folder, task, row, hashes, validation_hash, slots=True)
    slots = {p.name for p in folder.glob('slot_*.pt')}
    check(slots <= set(pb.SLOTS) and {item['checkpoint'] for item in local.values()} <= slots,
          'Unexpected or missing Motor slot: ' + tid)
    for name in slots:
        proof = checkpoints.pop((tid, name))
        check(proof['sha256'] == b.sha(folder / name) and float(proof['max_abs_diff']) == 0,
              'Changed retained weight: ' + tid)
        for metric, item in local.items():
            if item['checkpoint'] == name:
                mt.compare_csv(proof, dict(epoch=item['epoch'], sha256=item['sha256'],
                                           model_sha256=item['model_sha256'],
                                           prediction_sha256=records[metric]['prediction_sha256'],
                                           **records[metric]['validation']))
    fit.update(checkpoints=len(slots), initial_sha256=b.sha(folder / 'initial.pt'),
               predictions_sha256=b.sha(folder / 'predictions.f32'), max_abs_diff=0.)
    # The independent batch audit already reconstructed RNG draws and score exceptions.
    # Carry its signed per-fit counts and cross-check their method and batch totals.
    for key in COUNTS:
        if key not in fit:
            fit[key] = int(row[key])
    n = fit['valid_epochs']
    check(fit['prediction_rechecks'] == n and fit['resume_forward_rechecks'] == int(n > 0)
          and len(slots) <= fit['strict_improvements'] <= n
          and fit['strict_improvements'] <= fit['improved_metrics'] <= 4 * fit['strict_improvements']
          and (folder / 'predictions.f32').stat().st_size == n * pb.PRED_BYTES,
          'Inconsistent Motor epoch or slot counts: ' + tid)
    mt.compare_csv(row, fit)
    return fit, local, records


def select(best, run, folder, task, status, local, records):
    """Call in frozen task order. A tie keeps the first eligible fit, including failed prefixes."""
    for metric, item in local.items():
        key = task['method'], task['fold'], metric
        if key not in best or mt.rank(metric, item['value']) < mt.rank(metric, best[key][0]['value']):
            path = folder / item['checkpoint']
            best[key] = dict(item, task=task, path=os.path.relpath(path, run)), status, records[metric]


def reload_winners(run, archived, cfg, best, model, x, y, splits):
    """Forward each position independently, including weights shared by several metrics."""
    keys = {(m, f, metric) for m in cfg['methods'] for f in range(5) for metric in mt.METRICS}
    check(best.keys() == keys, 'Missing or extra Motor selection positions')
    winners = {}
    for key, (item, status, record) in best.items():
        method, fold, metric = key
        task = item['task']
        folder = locate(run, archived, task['task_id'])
        path = (run / item['path']).resolve()
        check((task['method'], task['fold']) == (method, fold)
              and item['checkpoint'] in pb.SLOTS and path.name == item['checkpoint']
              and path.parent == folder.resolve() and run.parent in path.parents,
              'Wrong Motor checkpoint owner')
        actual = mt.verify_selected(path, item, record, model, x, y, splits[fold][1])
        check(actual == record['validation'] and actual[metric] == item['value'],
              'Motor validation changed after reload')
        winners[key] = item, status, actual[metric]
    return winners


def verify_batch(cfg, tables, merged):
    batch, methods = cfg['batch'], cfg['methods']
    directory = pm.base(batch) / 'audit'
    marker = directory / 'RUN_AUDIT.json'
    fingerprint = b.sha(marker)
    report = b.load_json(marker)
    run = Path(report['directory']).resolve()
    check_audit(run, directory, report, cfg)
    archived = pm.origins(run)
    x, y, splits, tasks, hashes, rank_states = audit.inputs(run, cfg, archived)
    check(len(tasks) == report['planned'] == pm.LIMITS[batch][2]
          and len(rank_states) == report['rank_initial_states']
          and (pm if batch=='PM-a' else pm_recovery).check_lineage(run, tasks) == report['continuations'],
          'Motor task or lineage drift')
    fit_rows = mt.index_csv(directory / 'fits.csv', 'task_id')
    failed_rows = mt.index_csv(directory / 'failures.csv', 'task_id')
    checkpoints = mt.index_csv(directory / 'checkpoints.csv', 'task_id', 'checkpoint')
    fits, best = [], {}
    for i, task in enumerate(tasks, 1):
        tid = task['task_id']
        folder = locate(run, archived, tid)
        row = fit_rows.pop((tid,))
        valid_hash = b.array_hash(splits[task['fold']][1].astype(np.int64))
        fit, local, records = read_fit(folder, task, row, hashes, valid_hash, checkpoints)
        fits.append(fit)
        if fit['status'] == 'failed':
            check(failed_rows.pop((tid,)) == row, 'Inconsistent failure record: ' + tid)
            tables['failures.csv'].append(dict(fit, batch=batch, path=mt.relative(folder / 'FAILED.json')))
        select(best, run, folder, task, fit['status'], local, records)
        if i % 225 == 0:
            print(b.now(), batch, 'journals verified', i, 'of', len(tasks), flush=True)
    check(not fit_rows and not failed_rows and not checkpoints, 'Extra Motor fit, failure or slot records')
    winners = reload_winners(run, archived, cfg, best, pm.build_model(cfg).eval(), x, y, splits)
    finished = b.load_json(run / 'COMPLETE.json')
    rebuilt, scores, choices = audit.compare_grid(run, finished, methods, fits, winners)
    check(rebuilt == b.load_json(directory / 'selection_manifest_audited.json')
          and scores == report['validation'] and report['coverage'] == finished['method_fit_coverage']
          and len({r['path'] for r in choices}) == report['unique_selected_checkpoints']
          and dict(Counter(r['source_fit_status'] for r in choices)) == report['winners_by_status'],
          'Motor selection manifest or coverage changed')
    score_rows = mt.index_csv(directory / 'validation.csv', 'method', 'metric')
    choice_rows = mt.index_csv(directory / 'selection.csv', 'method', 'fold', 'metric')
    for row in scores:
        mt.compare_csv(score_rows.pop((row['method'], row['metric'])), row)
    for row in choices:
        method, fold, metric = row['method'], str(row['fold']), row['metric']
        mt.compare_csv(choice_rows.pop((method, fold, metric)), row)
        # The original manifests are relative to their terminal run, including ../ archived fits.
        # Publish repository paths pointing directly to those same files, without copying weights.
        row['path'] = mt.relative(run / row['path'])
        rebuilt[method][fold][metric]['path'] = row['path']
        tables['selection.csv'].append(dict(row, batch=batch, run=mt.relative(run)))
    check(not score_rows and not choice_rows and not merged.keys() & rebuilt.keys(),
          'Unexpected scores, choices or duplicate methods')
    tables['validation.csv'].extend(scores)
    merged.update(rebuilt)
    for method in methods:
        counts = {k: sum(fit[k] for fit in fits if fit['method'] == method) for k in COUNTS}
        check(counts == report['by_method'][method], 'Motor method counts changed: ' + method)
        tables['counts.csv'].append(dict(batch=batch, method=method, **report['coverage'][method], **counts,
                                        superseded_revisions=counts['strict_improvements'] - counts['checkpoints']))
    totals = {k: sum(fit[k] for fit in fits) for k in COUNTS}
    failed = [fit for fit in fits if fit['status'] == 'failed']
    totals.update(completed=len(fits) - len(failed), failed=len(failed),
                  valid_epochs_before_failure=sum(fit['valid_epochs'] for fit in failed),
                  superseded_revisions=totals['strict_improvements'] - totals['checkpoints'],
                  optimizer_step_calls=totals['committed_steps'] + totals['attempted_epoch_optimizer_steps'])
    check(all(report[k] == v for k, v in totals.items()) and finished['grid_complete'] is True
          and finished['test_evaluated'] is False and finished['processed_fits'] == len(fits)
          and finished['completed_fits'] == totals['completed'] and finished['failed_fits'] == len(failed)
          and report['clock_guard_seconds'] == sum(v['clock_guard_seconds'] for v in report['continuations'])
          and 0 < finished['elapsed_seconds'] <= cfg['max_training_seconds'],
          'Motor terminal totals or runtime changed')
    check_audit(run, directory, report, cfg)
    check(b.sha(marker) == fingerprint, 'Motor audit changed during merge')
    excluded=sum(item['excluded_seconds'] for item in report['continuations'])+b.load_json(run/'CLOCK.json')['excluded_seconds']
    check(report['clock_approval']=='D-012' and report['excluded_seconds']==excluded
          and report['measured_seconds']==finished['elapsed_seconds']+excluded-report['clock_guard_seconds']
          and report['elapsed_seconds']==finished['elapsed_seconds'], 'Timing evidence mismatch')
    return dict(batch=batch, directory=mt.relative(run), audit=mt.relative(marker), audit_sha256=fingerprint,
                input_sha256=report['input_sha256'], output_sha256=report['output_sha256'],
                clock_guard_seconds=report['clock_guard_seconds'], measured_seconds=report['measured_seconds'],
                excluded_seconds=excluded, planned=len(tasks),
                elapsed_seconds=finished['elapsed_seconds'], **totals)


def merge():
    start = time.monotonic()
    out = pm.base('PM-b') / 'nine_audit'
    check(not out.exists(), 'Refusing to overwrite an existing Motor merge')
    configs = [pm.config_frozen(batch) for batch in ('PM-a', 'PM-b')]
    for cfg in configs:
        base = pm.base(cfg['batch'])
        check((base / 'audit/RUN_AUDIT.json').is_file() and cfg['cpu_threads'] == 4
              and cfg['interop_threads'] == 1, 'Missing Motor audit or wrong thread count')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    code = code_hashes()
    tables = {name: [] for name in ('validation.csv', 'selection.csv', 'failures.csv', 'counts.csv')}
    merged = {}
    inputs = [verify_batch(cfg, tables, merged) for cfg in configs]
    for name in ('split_manifest.json', 'data_manifest.json'):
        check(inputs[0]['input_sha256'][name] == inputs[1]['input_sha256'][name],
              'Motor batches used different ' + name)
    check(inputs[0]['audit_sha256'] == pm.predecessor('PM-b'), 'PM-a handoff changed')
    chosen = tables['selection.csv']
    check(len(merged) == 9 and len(chosen) == 180 and len(tables['validation.csv']) == 36
          and all(r['value'] == r['recomputed'] and r['abs_diff'] == 0 for r in chosen),
          'Incomplete Motor validation or changed recomputation')
    tables['failure_distribution.csv'] = distribution(list(merged), tables['failures.csv'])
    totals = {k: sum(record[k] for record in inputs) for k in
              ('planned', 'completed', 'failed', 'valid_epochs_before_failure', 'elapsed_seconds',
               'clock_guard_seconds', 'measured_seconds', 'excluded_seconds','superseded_revisions', 'optimizer_step_calls', *COUNTS)}
    check(totals['planned'] == totals['completed'] + totals['failed'] == 2025
          and totals['failed'] == len(tables['failures.csv'])
          and totals['valid_epochs'] + totals['rng_only_epochs'] == 202500
          and totals['committed_steps'] == 14 * totals['valid_epochs'], 'Motor combined counts differ')
    cfg = configs[1]
    reserve = cfg['reserve_mib'] * 2**20
    check(sum(p.stat().st_size for p in out.parent.rglob('*') if p.is_file()) + reserve
          <= cfg['max_artifact_bytes'] and shutil.disk_usage(out.parent).free
          >= cfg['volume_floor_gib'] * b.GIB + reserve, 'Insufficient space for Motor merge')
    out.mkdir(exist_ok=False)
    for name, rows in tables.items():
        write_csv(out / name, rows)
    manifest = out / 'selection_manifest_audited.json'
    b.write_json(manifest, merged)
    check(code_hashes() == code and all(b.sha(b.ROOT / r['audit']) == r['audit_sha256'] for r in inputs),
          'Code or batch audit changed during merge')
    result = dict(checked_at=b.now(), checks_passed=True, command=audit.command_line(), executable=sys.executable,
                  approval_id='D-011', clock_approval='D-012',code_sha256=code, inputs=inputs, test_arrays_accessed=False,
                  test_evaluated=False, development=b.load_json(b.ROOT / inputs[0]['directory'] / 'data_manifest.json'),
                  development_sha256=cfg['development_sha256'], path_base='repository root',
                  unrun=0, interrupted=0, **totals, selection_slots=len(chosen),
                  verified_positions=len(chosen), validation_batches=mt.BATCHES,
                  unique_selected_checkpoints=len({r['path'] for r in chosen}),
                  winners_by_status=dict(Counter(r['source_fit_status'] for r in chosen)),
                  max_absolute_difference=max(r['abs_diff'] for r in chosen), missing=[],
                  validation=tables['validation.csv'],
                  output_sha256={name: b.sha(out / name) for name in (*tables, manifest.name)},
                  elapsed_audit_seconds=time.monotonic() - start)
    b.write_json(out / 'SELECTION_AUDIT.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('inputs', 'validation', 'development')}, indent=2))


if __name__ == '__main__':
    if len(sys.argv) != 1:
        raise SystemExit('Usage: python -B -X utf8 -u experiments/merge_pm.py')
    merge()
