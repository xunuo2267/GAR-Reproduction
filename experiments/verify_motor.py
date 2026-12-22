"""Read-only Motor handoff. Standard library only, no arrays, model execution or fits."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/A'
MOTOR = BASE / 'PM-b/paper5/nine_audit'
TOTAL = BASE / 'PT-b/paper5/nine_audit'
COMPARISON = MOTOR.parent / 'comparison'
import sys
sys.path.insert(0, str(ROOT))
from src.release_pins import pinned
METRICS = ('MAE', 'RMSE', 'Pearson', 'Spearman')
METHODS = ('MAE', 'MSE', 'GAR', 'Huber', 'Focal-MAE', 'Focal-MSE', 'RankSim', 'RNC', 'ConR')


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def same(x, y):
    return math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=0)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(folder):
    proof = read(folder / 'SELECTION_AUDIT.json')
    require(proof['checks_passed'] and not proof['test_evaluated'] and not proof['test_arrays_accessed']
            and proof['verified_positions'] == 180 and proof['planned'] == 2025
            and proof['unrun'] == proof['interrupted'] == proof['max_absolute_difference'] == 0, folder)
    for name, fingerprint in proof['output_sha256'].items():
        require(digest(folder / name) == fingerprint, name)
    return proof


def check_batch(name):
    folder = BASE / name / 'paper5'
    proof = read(folder / 'audit/RUN_AUDIT.json')
    final = Path(proof['directory'])
    cfg = read(final / 'config.json')
    end = read(final / 'COMPLETE.json')
    require(final.parent == folder and proof['checks_passed'] and proof['batch'] == name, name)
    for key, fingerprint in proof['output_sha256'].items():
        require(digest(folder / 'audit' / key) == fingerprint, key)
    previous = raw = guard = excluded = 0
    stops = Counter()
    chain = proof['continuations']
    for step in chain:
        origin = folder / step['origin']
        incident = read(origin / 'INCIDENT.json')
        link = folder / step['segment'] / 'RESUME_LINEAGE.json'
        require(digest(link) == step['lineage_sha256'] and
                digest(origin / 'INCIDENT.json') == step['incident_sha256'] == read(link)['incident_sha256']
                and incident['processed_fits'] == step['carried_tasks'], origin)
        extra = incident.get('clock_guard_seconds', 0)
        elapsed = incident['elapsed_seconds'] - previous - extra
        skipped = step['excluded_seconds']
        if (origin / 'CLOCK.json').is_file():
            clock = read(origin / 'CLOCK.json')
            require(clock['excluded_seconds'] == skipped and same(clock['segment_raw_seconds'], elapsed + skipped), origin)
            elapsed += skipped
        require(elapsed >= 0 and same(previous + elapsed + extra - skipped, step['carried_seconds']), origin)
        stops[incident['message']] += 1
        raw += elapsed
        guard += extra
        excluded += skipped
        previous = step['carried_seconds']
    clock = read(final / 'CLOCK.json')
    require(same(clock['prior_charged'], previous), final)
    raw += clock['segment_raw_seconds']
    excluded += clock['excluded_seconds']
    charged = raw - excluded + guard
    require(same(raw, proof['measured_seconds']) and excluded == proof['excluded_seconds'] and
            guard == proof['clock_guard_seconds'] and same(charged, end['elapsed_seconds'])
            and same(charged, proof['elapsed_seconds']) and charged < cfg['max_training_seconds'], 'clock ' + name)
    size = files = slots = 0
    for path in folder.rglob('*'):
        if path.is_file():
            files += 1
            size += path.stat().st_size
            slots += int(path.match('slot_*.pt'))
    require(size + cfg['reserve_mib'] * 2**20 < cfg['max_artifact_bytes'] and slots >= proof['checkpoints'], name)
    return dict(batch=name, files=files, bytes=size, slots=slots, segments=len(chain)+1, stops=dict(stops),
                raw=raw, excluded=excluded, guard=guard, charged=charged)


def choices(proof):
    manifest = read(MOTOR / 'selection_manifest_audited.json')
    selected = table(MOTOR / 'selection.csv')
    index = {}
    for row in selected:
        method, metric, fold = row['method'], row['metric'], row['fold']
        item = manifest[method][fold][metric]
        path = ROOT / item['path']
        require(path == ROOT / row['path'] and digest(path) == item['sha256'] == row['sha256']
                and item['value'] == float(row['value']) == float(row['recomputed'])
                and int(row['epoch']) == item['epoch'] and item['task']['task_id'] == row['task_id']
                and item['source_fit_status'] == row['source_fit_status'], path)
        index[method, metric, fold] = item['value']
    require(len(selected) == len(index) == 180 and
            len({r['path'] for r in selected}) == proof['unique_selected_checkpoints'], 'selection coverage')
    failures = table(MOTOR / 'failures.csv')
    counts = table(MOTOR / 'counts.csv')
    require(len({r['task_id'] for r in failures}) == len(failures) == proof['failed'] == 2025-proof['completed'],
            'failure inventory')
    for row in failures:
        path = ROOT / row['path']
        require(digest(path) == row['terminal_sha256'] and
                digest(path.parent / 'failure_state.pt') == row['failure_state_sha256'] and
                int(row['valid_epochs']) + 1 == int(row['attempted_epoch']), path)
    failed = Counter(row['method'] for row in failures)
    require(len(counts) == 9 and {r['method'] for r in counts} == set(METHODS), 'method inventory')
    for row in counts:
        require(int(row['failed']) == failed[row['method']] == 225-int(row['completed']), row['method'])
    for key in ('completed', 'failed', 'valid_epochs', 'committed_steps', 'attempted_epoch_optimizer_steps',
                'rng_only_epochs'):
        require(sum(int(r[key]) for r in counts) == proof[key], key)
    return index


def compare(index):
    meta = read(COMPARISON / 'comparison.json')
    pairs = COMPARISON / 'paired_validation.csv'
    require(meta['script_sha256'] == digest(ROOT / 'experiments/compare_parkinson.py')
            and meta['table_sha256'] == digest(pairs), 'comparison identity')
    scores = {}
    for folder, label in ((TOTAL, 'total'), (MOTOR, 'motor')):
        require(digest(folder / 'SELECTION_AUDIT.json') == meta[label]['audit_sha256'], folder)
        rows = table(folder / 'validation.csv')
        require(len(rows) == 36, folder)
        for row in rows:
            method, metric = row['method'], row['metric']
            vals = [float(row['fold_'+str(i)]) for i in range(5)]
            if folder == MOTOR:
                require(vals == [index[method, metric, str(i)] for i in range(5)], row)
            require(same(statistics.mean(vals), row['mean']) and
                    same(statistics.stdev(vals), row['std_ddof1']), row)
            scores[label, method, metric] = vals
    rows = table(pairs)
    require(len(rows) == 36 and {(r['method'], r['metric']) for r in rows}
            == {(m, k) for m in METHODS for k in METRICS}, 'paired coverage')
    for row in rows:
        method, metric = row['method'], row['metric']
        errors = metric in ('MAE', 'RMSE')
        vals = [scores[label, method, metric] for label in ('motor', 'total')]
        delta = [a-b for a, b in zip(*vals)]
        favorable = sum((v < 0 if errors else v > 0) for v in delta)
        require(favorable == int(row['motor_favorable_folds'])
                and same(statistics.mean(delta), row['motor_minus_total'])
                and same(statistics.stdev(delta), row['paired_delta_sd'])
                and all(same(d, row['delta_fold_'+str(i)]) for i, d in enumerate(delta)), row)
        for label, values in zip(('motor', 'total'), vals):
            value = statistics.mean(values)
            require(same(value, row[label]), row)
            if errors:
                require(same(value/meta[label]['sd_ddof0'], row[label+'_error_per_sd']), row)


def main():
    require(digest(TOTAL / 'SELECTION_AUDIT.json') == pinned(BASE / 'PT-b/paper5/nine_audit/SELECTION_AUDIT.json'), 'Total identity')
    total, motor = evidence(TOTAL), evidence(MOTOR)
    require(all(total['development'][k] == motor['development'][k]
                for k in ('ids_sha256', 'x_sha256', 'validation_ids_sha256')), 'fold integrity')
    require({r['batch'] for r in motor['inputs']} == {'PM-a', 'PM-b'}, 'Motor inputs')
    for batch in motor['inputs']:
        require(digest(ROOT / batch['audit']) == batch['audit_sha256'], batch['audit'])
        print(json.dumps(check_batch(batch['batch'])))
    compare(choices(motor))
    print('Verified 180 Motor selections,', motor['failed'], 'failure records, 36 paired comparisons.')


if __name__ == '__main__':
    main()
