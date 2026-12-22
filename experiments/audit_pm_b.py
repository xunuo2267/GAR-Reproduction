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


from experiments import audit_pm
from experiments.audit_pm import inputs, inspect, check_terminal
from src.local_recovery import check_lineage, recovery_sources, runtime_sources


def audit_hashes():
    return dict(audit_pm.audit_hashes(), **recovery_sources(), **runtime_sources(),
                **{'experiments/audit_pm_b.py': b.sha(Path(__file__))})


def audit(run, out):
    start = time.monotonic()
    batch = run.parent.parent.name
    check(batch=='PM-b' and run.parent == pm.base(batch) and out.parent == run.parent and not out.exists(),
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
    history = check_lineage(run, tasks)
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
    check(check_lineage(run,tasks)==history, 'Clock or continuation history changed during audit')
    guard=sum(link['clock_guard_seconds'] for link in history)
    check(guard>=165 and history[0]['clock_guard_seconds']==165, 'Changed PM-b reserve')
    result = dict(checked_at=b.now(), checks_passed=True, directory=str(run),
                  clock_approval='D-012',excluded_seconds=excluded,measured_seconds=charged+excluded-guard,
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
