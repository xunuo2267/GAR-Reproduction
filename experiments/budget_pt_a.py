"""Estimate unapproved Parkinson batches from audited D-009 measurements only."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median, mean
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pt_locations import origins, locate

BASE = Path(__file__).resolve().parents[1] / 'results/A/PT-a/paper5'
GIB = 2 ** 30
METHODS = ('MAE', 'MSE', 'GAR')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profile(records):
    if not records:
        return {'n': 0, 'seconds': 0, 'bytes': 0}
    seconds = sorted(r['seconds'] for r in records)
    return dict(n=len(records), seconds=sum(seconds), median=median(seconds), mean=mean(seconds),
                p90=seconds[math.ceil(.9*len(seconds))-1], bytes=sum(r['bytes'] for r in records),
                mean_mib=mean(r['bytes'] for r in records)/2**20,
                mean_weights=mean(r['checkpoints'] for r in records))


def forecast(records, overhead):
    full = [r for r in records if r['full']]
    stats = {m: profile([r for r in full if r['method']==m]) for m in METHODS}
    # Two full-duration, no-failure scenarios. For unmeasured methods use
    # the slowest base method as a proxy and retain original planning margins.
    if any(stats[m]['n']==0 for m in METHODS):
        raise ValueError('Full-duration timing missing, cannot project this batch')
    seconds, storage = {}, {}
    for case, key in [('typical','median'), ('high','p90')]:
        times = [stats[m][key] + overhead for m in METHODS]
        if case == 'high':
            times = [1.2 * t for t in times]
        baseline = max(times)
        # Huber and the two focal losses share the observed baseline. Keep
        # the original incremental allowances above a 14/28-second baseline.
        additions = [81,86,6] if case == 'typical' else [162,117,12]
        extra = [baseline]*3 + [baseline + t for t in additions]
        seconds[case] = dict(per_fit_s=dict(zip(METHODS + ('Huber','Focal-MAE','Focal-MSE',
                                                           'RankSim','RNC','ConR'),times+extra)),
                             three_hours=225*sum(times)/3600, six_hours=225*sum(extra)/3600)
    # Mean observed size for 100-epoch jobs. Substitute 100 saved weights
    # per fit and the largest non-weight footprint for a high-storage case.
    storage['typical_fit_mib'] = mean(r['bytes'] for r in full)/2**20
    storage['max_nonweight_mib'] = max(r['other_bytes'] for r in records)/2**20
    storage['max_weight_bytes'] = max(r['max_weight_bytes'] for r in full)
    storage['high_fit_mib'] = (storage['max_nonweight_mib'] + 100*storage['max_weight_bytes']/2**20)
    projections = {}
    for batch, n in [('PT-b',1350), ('PM-a',675), ('PM-b',1350)]:
        k = 'three_hours' if n==675 else 'six_hours'
        projections[batch] = dict(fits=n, typical_hours=seconds['typical'][k], high_hours=seconds['high'][k],
                                  typical_gib=n*storage['typical_fit_mib']/1024,
                                  high_gib=n*storage['high_fit_mib']/1024)
    return dict(time_inputs=seconds, storage_inputs=storage, projections=projections,
                scope='No failure discount. PM uses PT proxy. Six methods unmeasured. No authorization.')


def main(run, audit, output):
    if any(p.parent != BASE for p in (run,audit,output)) or output.exists():
        raise ValueError('Use PT-a run, audit and a new local output file')
    proof = read(audit/'RUN_AUDIT.json')
    if not proof['checks_passed'] or proof['planned']!=675 or proof['directory']!=str(run):
        raise ValueError('PT-a audit required')
    for folder, key in [(run,'input_sha256'),(audit,'output_sha256')]:
        if any(digest(folder/name)!=sha for name,sha in proof[key].items()):
            raise ValueError('Audit input or output changed')
    terminal = read(run/'COMPLETE.json')
    records = [json.loads(line) for line in (run/'timing.jsonl').read_text(encoding='utf-8').splitlines()]
    with (audit/'fits.csv').open(encoding='utf-8-sig',newline='') as stream:
        fits = list(csv.DictReader(stream))
    if len(records)!=675 or len(fits)!=675:
        raise ValueError('Unexpected fit count')
    last = 0
    archive = origins(run)
    for row, fit in zip(records, fits):
        files = list(locate(run,archive,row['task_id']).iterdir())
        weights = [p.stat().st_size for p in files if p.match('epoch_*.pt')]
        if (row['task_id']!=fit['task_id'] or row['full']!=(fit['status']=='completed') or
                len(weights)!=int(fit['checkpoints']) or row['seconds']>row['elapsed']-last+1e-6):
            raise ValueError('Inconsistent timing or weight inventory')
        size = sum(p.stat().st_size for p in files)
        row.update(bytes=size, checkpoints=len(weights), other_bytes=size-sum(weights),
                   max_weight_bytes=max(weights, default=0))
        last = row['elapsed']
    interrupted, segment = [], run
    while (segment/'RESUME_LINEAGE.json').exists():
        restored = read(segment/'RESTORED.json')
        segment = Path(read(segment/'RESUME_LINEAGE.json')['origin'])
        if segment.parent!=BASE or len(interrupted)>675:
            raise ValueError('Invalid lineage')
        old = read(segment/'INCIDENT.json')
        n = old['processed_fits']
        if restored['task'] != old['task'] or records[n]['task_id'] != old['task']['task_id']:
            raise ValueError('Restored item differs')
        # Stage 1 had no individual timing yet for its last partial fit.
        # Charge the entire gap after the preceding recorded item to that fit.
        earlier = read(segment/'RESUME_LINEAGE.json') if (segment/'RESUME_LINEAGE.json').exists() else {}
        prefix = old['elapsed_seconds'] - max(records[n-1]['elapsed'],earlier.get('carried_seconds',0))
        records[n]['seconds'] += prefix
        interrupted.append(dict(task_id=records[n]['task_id'], prefix_seconds_including_stop=prefix,
                                min_available_bytes=old['min_available_bytes'],peak_rss_bytes=old['peak_rss_bytes']))
    by_method = {m: {name: profile([r for r in records if r['method']==m and r['full']==flag])
                     for name,flag in [('full',True),('failed',False)]} for m in METHODS}
    overhead = terminal['elapsed_seconds'] - sum(r['seconds'] for r in records)
    if overhead < -1e-6:
        raise ValueError('Overlapping timings')
    result = dict(audit_sha256=digest(audit/'RUN_AUDIT.json'), script_sha256=digest(Path(__file__)),
                  timing_sha256=digest(run/'timing.jsonl'), total_seconds=terminal['elapsed_seconds'],
                  unassigned_seconds=overhead, audit_seconds=proof['elapsed_audit_seconds'],
                  interrupted=interrupted, methods=by_method, **forecast(records, overhead/675))
    with output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=BASE/'pt_20261215_d009')
    parser.add_argument('--audit',type=Path,default=BASE/'pt_a_audit')
    parser.add_argument('--output',type=Path,default=BASE/'budget.json')
    args = parser.parse_args()
    main(args.run.resolve(),args.audit.resolve(),args.output.resolve())
