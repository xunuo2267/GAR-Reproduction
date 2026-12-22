"""Post-selection descriptive contrasts of the two signed development tasks."""
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/A'
METRICS = ('MAE', 'RMSE', 'Pearson', 'Spearman')


def check(ok):
    if not ok:
        raise ValueError('Inconsistent development data or validation evidence')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load(prefix):
    folder = BASE / (prefix+'-b') / 'paper5/nine_audit'
    summary = folder/'SELECTION_AUDIT.json'
    proof = read(summary)
    import sys
    sys.path.insert(0, str(ROOT))
    from src.release_pins import pinned
    check(sha(summary)==pinned(summary) if prefix=='PT' else proof['approval_id']=='D-011')
    check(proof['checks_passed'] and proof['verified_positions']==180 and proof['planned']==2025
          and proof['max_absolute_difference']==proof['unrun']==proof['interrupted']==0
          and not proof['test_evaluated'] and not proof['test_arrays_accessed'])
    for name, value in proof['output_sha256'].items():
        check(sha(folder/name)==value)
    meta = proof['development']
    path = BASE / (prefix+'-a') / 'paper5/development/y.npy'
    check(sha(path)==meta['export_sha256']['y.npy'])
    y = np.load(str(path), allow_pickle=False)
    check(y.shape==(4700,1) and hashlib.sha256(y.tobytes()).hexdigest()==meta['y_sha256'])
    y = y.astype(np.float64).ravel()
    sd = float(y.std(ddof=0))
    check(math.isfinite(sd) and sd>0)
    values = {}
    choices = rows(folder/'selection.csv')
    check(len(choices)==180)
    index = {(r['method'],r['metric'],int(r['fold'])):r for r in choices}
    for row in rows(folder/'validation.csv'):
        key = row['method'], row['metric']
        series = [float(row['fold_'+str(f)]) for f in range(5)]
        check(key not in values and all(float(index[key+(f,)]['value'])==v for f,v in enumerate(series))
              and math.isclose(mean(series),float(row['mean']),abs_tol=1e-12)
              and math.isclose(stdev(series),float(row['std_ddof1']),abs_tol=1e-12))
        values[key] = series
    failures = rows(folder/'failures.csv')
    check(len(values)==36 and len(failures)==proof['failed'])
    counts = Counter(r['method'] for r in failures)
    info = dict(audit_sha256=sha(summary),target=meta['target'],y_sha256=meta['y_sha256'],
                sd_ddof0=sd,mean=float(y.mean()),minimum=float(y.min()),maximum=float(y.max()),
                failed=len(failures),failed_by_method=dict(counts),
                failed_by_lr=dict(Counter(r['lr'] for r in failures)),
                failed_by_stage=dict(Counter(r['stage'] for r in failures)),
                nonempty_failed_fits=sum(int(r['valid_epochs'])>0 for r in failures),
                selection_by_lr=dict(Counter(r['lr'] for r in choices)))
    return meta, info, values, index


def contrast(total,motor,total_sd,motor_sd,metric):
    check(len(total)==len(motor)==5 and metric in METRICS)
    error = metric in ('MAE','RMSE')
    gap = [m-t for m,t in zip(motor,total)]
    return dict(total=mean(total),motor=mean(motor),motor_minus_total=mean(gap),
                paired_delta_sd=stdev(gap),motor_favorable_folds=sum((v<0 if error else v>0) for v in gap),
                total_error_per_sd=mean(total)/total_sd if error else None,
                motor_error_per_sd=mean(motor)/motor_sd if error else None,
                **{'delta_fold_'+str(i):value for i,value in enumerate(gap)})


def memory_causes(prior):
    """Count both generations of resource protection, excluding time and external exits."""
    causes = Counter()
    for event in prior:
        if event['type'] != 'ResourceStop':
            continue
        if event['message'] == 'Available memory below 2.0 GiB':
            causes['legacy_physical'] += 1
        elif event.get('resource_sample', {}).get('cause') and event.get('automatic_restart'):
            causes[event['resource_sample']['cause']] += 1
    return dict(causes)


def resources(batch):
    base = BASE / batch / 'paper5'
    audit = read(base/'audit/RUN_AUDIT.json')
    run = Path(audit['directory'])
    end = read(run/'COMPLETE.json')
    cfg = read(run/'config.json')
    prior = [read(base/link['origin']/'INCIDENT.json') for link in audit['continuations']]
    logs = [read(p) for p in sorted(base.glob('pm_*_d011_r*/manifest.json'))]
    check(len(logs)==len(prior)+1 and end['elapsed_seconds']<=cfg['max_training_seconds'])
    start = datetime.fromisoformat(logs[0]['started_at'])
    finish = datetime.fromisoformat(end['finished_at'])
    owners = read(run/'fit_origins.json') if (run/'fit_origins.json').exists() else {}
    active = positions = 0
    for task in read(run/'tasks.json'):
        name = task['task_id']
        local = read(base/owners.get(name,run.name)/'fits'/name/'selection.json')
        active += len({x['checkpoint'] for x in local.values()})
        positions += len(local)
    check(positions==audit['selected_positions'] and active<=audit['checkpoints'])
    causes = memory_causes(prior)
    return dict(batch=batch,started_at=logs[0]['started_at'],finished_at=end['finished_at'],
                training_seconds=end['elapsed_seconds'],training_cap=cfg['max_training_seconds'],
                measured_seconds=audit['measured_seconds'],excluded_seconds=audit['excluded_seconds'],
                clock_guard_seconds=audit['clock_guard_seconds'],
                span_seconds=(finish-start).total_seconds(),audit_seconds=audit['elapsed_audit_seconds'],
                min_available_bytes=min(s['min_available_bytes'] for s in prior+[end]),
                peak_rss_bytes=max(s['peak_rss_bytes'] for s in prior+[end]),
                memory_stops=sum(causes.values()),memory_stop_causes=causes,
                incident_times=[s.get('at',s.get('observed_absent_at')) for s in prior],
                active_slots=active,stale_slots=audit['checkpoints']-active,
                physical_slots=sum(1 for _ in base.glob('pm_*_d011_r*/fits/*/slot_*.pt')),
                **{k:audit[k] for k in ('completed','failed','valid_epochs','valid_epochs_before_failure',
                   'committed_steps','attempted_epoch_optimizer_steps','rng_only_epochs','strict_improvements',
                   'checkpoints','selected_positions','unique_selected_checkpoints','verified_positions')})


def main():
    ta,t,tv,tc = load('PT')
    ma,m,mv,mc = load('PM')
    check(tv.keys()==mv.keys() and all(ta[k]==ma[k] for k in
          ('ids_sha256','x_sha256','validation_ids_sha256')) and ta['y_sha256']!=ma['y_sha256'])
    output = []
    for key in mv:
        method,metric = key
        diffs = contrast(tv[key],mv[key],t['sd_ddof0'],m['sd_ddof0'],metric)
        paired = [(tc[key+(f,)],mc[key+(f,)]) for f in range(5)]
        output.append(dict(method=method,metric=metric,**diffs,
                           same_lr_folds=sum(a['lr']==b['lr'] for a,b in paired),
                           same_trajectory_folds=sum(a['task_id']==b['task_id'] for a,b in paired)))
    evidence = dict(at=datetime.now().astimezone().isoformat(),script_sha256=sha(Path(__file__)),
                    scope='Descriptive only. Motor minus Total on shared validation rows. No test evaluation.',
                    scaling='Mean validation error divided by development target SD (ddof=0). No refitting.',
                    total=t,motor=m,resources=[resources(batch) for batch in ('PM-a','PM-b')])
    out = BASE/'PM-b/paper5/comparison'
    out.mkdir(exist_ok=False)
    with (out/'paired_validation.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    evidence['table_sha256'] = sha(out/'paired_validation.csv')
    with (out/'comparison.json').open('x', encoding='utf8') as stream:
        json.dump(evidence,stream,ensure_ascii=False,allow_nan=False,indent=2)
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':
    check(len(sys.argv)==1)
    main()
