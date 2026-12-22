"""Read-only D-010 handoff check. No third-party packages, model loads or data arrays."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/A/PT-b/paper5'
NINE = BASE / 'nine_audit'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name):
    with (NINE / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check_outputs():
    proof = read(NINE / 'SELECTION_AUDIT.json')
    budget = read(BASE / 'motor_budget.json')
    check(budget['source_sha256'] == sha(NINE / 'SELECTION_AUDIT.json') and
          budget['script_sha256'] == sha(ROOT / 'experiments/budget_motor.py'), 'Budget source mismatch')
    check(proof['checks_passed'] and not proof['test_arrays_accessed'] and not proof['test_evaluated']
          and proof['unrun'] == proof['interrupted'] == 0, 'Scope or completion mismatch')
    for k, value in proof['output_sha256'].items():
        check(sha(NINE / k) == value, k)
    for entry in proof['inputs']:
        check(sha(ROOT / entry['audit']) == entry['audit_sha256'], 'Batch audit mismatch')
    manifest = read(NINE / 'selection_manifest_audited.json')
    selected = table('selection.csv')
    scores = table('validation.csv')
    failures = table('failures.csv')
    check(len(manifest) == 9 and len(selected) == proof['verified_positions'] == 180 and
          len(scores) == 36 and len(failures) == proof['failed'] and
          len({r['task_id'] for r in failures}) == len(failures), 'Coverage')
    by_key = {}
    for row in selected:
        method, metric, fold = row['method'], row['metric'], row['fold']
        item = manifest[method][fold][metric]
        path = ROOT / item['path']
        check(item['path'] == row['path'] and sha(path) == row['sha256'] == item['sha256'] and
              item['value'] == float(row['value']) == float(row['recomputed']) and
              item['epoch'] == int(row['epoch']) and item['task']['task_id'] == row['task_id'] and
              item['source_fit_status'] == row['source_fit_status'], 'Selection: ' + str(path))
        by_key[method, metric, fold] = item['value']
    check(len(by_key) == 180 and len({r['path'] for r in selected}) ==
          proof['unique_selected_checkpoints'], 'Selection cardinality')
    check(len({(r['method'], r['metric']) for r in scores}) == 36, 'Duplicate summary row')
    for row in scores:
        vals = [by_key[row['method'], row['metric'], str(i)] for i in range(5)]
        check(vals == [float(row['fold_' + str(i)]) for i in range(5)] and
              math.isclose(statistics.mean(vals), float(row['mean']), abs_tol=1e-12, rel_tol=0) and
              math.isclose(statistics.stdev(vals), float(row['std_ddof1']), abs_tol=1e-12, rel_tol=0),
              'Fold or summary mismatch')
    for row in failures:
        check(sha(ROOT / row['path']) == row['terminal_sha256'] and
              int(row['valid_epochs']) + 1 == int(row['attempted_epoch']), 'Failure: ' + row['task_id'])
    count = Counter(r['method'] for r in failures)
    coverage = table('counts.csv')
    check(len(coverage) == 9 and all(int(r['failed']) == count[r['method']] == 225-int(r['completed'])
                                    for r in coverage), 'Failure distribution')
    for key in ('completed', 'failed', 'valid_epochs', 'committed_steps', 'rng_only_epochs',
                'attempted_epoch_optimizer_steps'):
        check(sum(int(r[key]) for r in coverage) == proof[key], 'Count: ' + key)
    print('Verified 180 selections, 36 summaries,', len(failures), 'failure records.')
    return budget['batches']['PM-b']['clock']


def check_resources(clock):
    report = read(BASE / 'pt_b_audit/RUN_AUDIT.json')
    final = Path(report['directory'])
    cfg = read(final / 'config.json')
    total = read(final / 'COMPLETE.json')
    run = final
    seen = set()
    costs, guards, samples, peaks = [], [], [], []
    while True:
        check(run.parent == BASE and run not in seen, 'Invalid lineage')
        seen.add(run)
        marker = total if run == final else read(run / 'INCIDENT.json')
        step = run / 'RESUME_LINEAGE.json'
        prior = read(step) if step.is_file() else None
        guard = marker.get('clock_guard_seconds', 0)
        start = prior['carried_seconds'] if prior else 0
        cost = marker['elapsed_seconds'] - start - guard
        check(cost >= 0, 'Negative segment time')
        costs.append(cost)
        guards.append(guard)
        samples.append(marker['min_available_bytes'])
        peaks.append(marker['peak_rss_bytes'])
        if not prior:
            break
        run = Path(prior['origin'])
        check(sha(run / 'INCIDENT.json') == prior['incident_sha256'], 'Source incident')
    check(len(seen) == 1 + len(report['continuations']) and sum(guards) == clock['guard_seconds']
          and math.isclose(sum(costs), clock['seconds'], abs_tol=1e-6, rel_tol=0)
          and sum(guards) + clock['seconds'] == total['elapsed_seconds'] < cfg['max_training_seconds']
          and min(samples) == clock['min_available_bytes'] and max(peaks) == clock['peak_rss_bytes'],
          'Resource balance')
    start = datetime.fromisoformat(read(run / 'manifest.json')['started_at'])
    end = datetime.fromisoformat(total['finished_at'])
    files = [f for f in BASE.rglob('*') if f.is_file()]
    size = sum(f.stat().st_size for f in files)
    slots = [p for p in files if p.name.startswith('slot_') and p.suffix == '.pt']
    check(size < cfg['max_artifact_bytes'] and len(slots) >= report['checkpoints'], 'File budget')
    print(json.dumps(dict(segments=len(seen), measured_seconds=sum(costs), reserve_seconds=sum(guards),
                          charged_seconds=total['elapsed_seconds'], calendar_seconds=(end-start).total_seconds(),
                          peak_rss_bytes=max(peaks), min_sampled_bytes=min(samples),
                          batch_files=len(files), batch_bytes=size, retained_slots=report['checkpoints'],
                          slots_including_archives=len(slots),
                          manifest_sha256=sha(NINE / 'selection_manifest_audited.json')), indent=2))


if __name__ == '__main__':
    check_resources(check_outputs())
