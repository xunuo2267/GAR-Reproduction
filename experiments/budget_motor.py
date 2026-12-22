"""Motor planning scenarios from the two approved Total audits. No model/data reads."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/A/PT-b/paper5'
MIB=2**20
GIB=2**30


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        yield from csv.DictReader(stream)


def read_timing(run,done):
    timing=[json.loads(s) for s in (run/'timing.jsonl').read_text().splitlines()]
    check(len(timing)==done['expected_fits'],'Time inventory mismatch')
    segments=[done]
    guard=0
    external=0
    recovered=0.
    while (run/'RESUME_LINEAGE.json').exists():
        link=load(run/'RESUME_LINEAGE.json')
        parent=Path(link['origin'])
        check(parent.parent==run.parent and parent!=run and len(segments)<100,'Invalid segment')
        run=parent
        old=load(run/'INCIDENT.json')
        segments.append(old)
        reserve=old.get('clock_guard_seconds',0)
        if old['type']=='ExternalInterruption':
            carried=old['measured_seconds']+old.get('prior_guard_seconds',0)
            check(old['post_event_report'] and reserve>0 and carried+reserve==old['elapsed_seconds']
                  and carried==load(run/'progress.json')['elapsed_seconds']
                  and old['progress_sha256']==sha(run/'progress.json'), 'Unverified clock guard')
            guard+=reserve
            external+=1
        else:
            check(reserve==0,'Unexpected clock correction')
        check(0<=old['elapsed_seconds']<=done['elapsed_seconds'],'Clock mismatch')
        n=old['processed_fits']
        check(link['carried_seconds']==old['elapsed_seconds'] and
              ('incident_sha256' not in link or link['incident_sha256']==sha(run/'INCIDENT.json'))
              and ('carried_tasks' not in link or link['carried_tasks']==n),
              'Clock or owner mismatch in continuation')
        partial=link.get('partial',link)
        if partial is not None:
            check(n<len(timing) and old['task']==load(run/'tasks.json')[n] and
                  timing[n]['task_id']==old['task']['task_id'] and
                  sha(run/'fits'/old['task']['task_id']/'resume.pt')==partial['resume_sha256'],
                  'Cannot attribute the interrupted prefix')
            previous=timing[n-1]['elapsed'] if n else 0
            if (run/'RESUME_LINEAGE.json').exists():
                previous=max(previous,load(run/'RESUME_LINEAGE.json')['carried_seconds'])
            part=old['elapsed_seconds']-previous-reserve
            check(part>=0,'Negative prefix time')
            timing[n]['seconds']+=part
            recovered+=part
    measured=done['elapsed_seconds']-guard
    misc=measured-sum(r['seconds'] for r in timing)
    check(misc>=-1e-6,'Clock accounting overlap')
    return timing,dict(seconds=measured,accounted_upper_seconds=done['elapsed_seconds'],
                        guard_seconds=guard,external_interruptions=external,recovered_prefix_seconds=recovered,
                        misc_seconds=misc,resource_stops=len(segments)-1-external,
                        min_available_bytes=min(r['min_available_bytes'] for r in segments),
                        peak_rss_bytes=max(r['peak_rss_bytes'] for r in segments))


def storage_policy(audit_dir,audit,run,batch):
    owners=load(run/'fit_origins.json') if (run/'fit_origins.json').is_file() else {}
    records={}
    for row in csv_rows(audit_dir/'fits.csv'):
        key=row['task_id']
        path=run.parent/owners.get(key,run.name)/'fits'/key
        files={p.name:p.stat().st_size for p in path.iterdir()}
        prefix='slot_' if batch=='PT-b' else 'epoch_'
        weights={name:size for name,size in files.items() if name.startswith(prefix) and name.endswith('.pt')}
        check(len(weights)==int(row['checkpoints']), 'Weight count mismatch')
        records[key]=dict(full=row['status']=='completed',file_bytes=sum(files.values()),
                          weights=weights,used={},best={},method=row['method'],
                          valid_epochs=int(row['valid_epochs']),failed_steps=int(row['attempted_epoch_optimizer_steps']))
    # Apply the exact D-010 free-slot rule to the audited D-009 improvement history.
    if batch=='PT-a':
        for row in csv_rows(audit_dir/'checkpoints.csv'):
            r=records[row['task_id']]
            free=min(set(range(5))-set(r['best'].values()))
            r['used'][free]=r['weights']['epoch_%03d.pt'%int(row['epoch'])]
            for metric in row['improved'].split(','):
                r['best'][metric]=free
    count=total_bytes=remaining_bytes=0
    for entry in records.values():
        weights=entry['weights']
        size=sum(weights.values())
        count+=len(weights)
        total_bytes+=size
        kept=sum(entry['used'].values()) if batch=='PT-a' else size
        remaining_bytes+=kept
        # For PM-a conservatively retain old log size plus 512 B/epoch for new
        # evidence, and add the 940 raw validation predictions to every epoch.
        fixed=entry['file_bytes']-size
        if batch=='PT-a':
            fixed+=entry['valid_epochs']*(940*4+512)
        entry.update(compact_bytes=fixed+kept,nonweight_bytes=fixed)
    check(count==audit['checkpoints'],'File census differs from audit')
    return records,dict(physical_slot_or_epoch_files=count,weight_bytes=total_bytes,
                        fit_bytes=sum(r['file_bytes'] for r in records.values()),
                        weight_bytes_under_slot_policy=remaining_bytes,
                        compact_fit_bytes=sum(r['compact_bytes'] for r in records.values()),
                        max_weight_bytes=max(max(r['weights'].values(),default=0) for r in records.values()))


def project(evidence):
    batch=evidence['batch']
    run=ROOT/evidence['directory']
    report=ROOT/evidence['audit']
    check(sha(report)==evidence['audit_sha256'], 'Audit drift')
    audit=load(report)
    check(audit['checks_passed'] and not audit['test_evaluated'],'Unverified report')
    for name in ('fits.csv','checkpoints.csv','validation.csv','selection.csv'):
        check(sha(report.parent/name)==audit['output_sha256'][name], 'Input CSV drift')
    for name in ('COMPLETE.json','timing.jsonl','config.json'):
        check(sha(run/name)==audit['input_sha256'][name], 'Input drift')
    cfg=load(run/'config.json')
    timing,timeinfo=read_timing(run,load(run/'COMPLETE.json'))
    check(timeinfo['seconds']==evidence['measured_seconds'] and
          timeinfo['guard_seconds']==evidence['clock_guard_seconds'] and
          timeinfo['accounted_upper_seconds']==evidence['elapsed_seconds'], 'Time totals differ')
    fits,space=storage_policy(report.parent,audit,run,batch)
    check(len(fits)==len(timing)==len(cfg['methods'])*225, 'Incomplete grid')
    for n,t in enumerate(timing,1):
        r=fits[t['task_id']]
        check('seconds' not in r and t['processed']==n and r['full']==t['full'] and t['epochs']==r['valid_epochs']
              and r['method']==t['method'] and t['seconds']>=0,'Timing order mismatch')
        r['seconds']=t['seconds']
    methods={}
    typical=high=storage=0
    overhead=timeinfo['misc_seconds']/len(timing)
    for m in cfg['methods']:
        items=[r for r in fits.values() if r['method']==m]
        full=[r for r in items if r['full']]
        failed=[r for r in items if not r['full']]
        check(len(items)==225 and full,'No full-length reference jobs for '+m)
        sec=sorted(r['seconds'] for r in full)
        p90=sec[math.ceil(.90*len(sec))-1]
        total=sum(r['seconds'] for r in items)
        typical+=225*(median(sec)+overhead)
        high+=225*1.2*(p90+overhead)
        avg_bytes=mean(r['compact_bytes'] for r in full)
        storage+=225*avg_bytes
        methods[m]=dict(completed=len(full),failed=len(failed),seconds=total,median_full=median(sec),
                        p90_full=p90,failed_seconds=sum(r['seconds'] for r in failed),
                        mean_compact_mib=avg_bytes/MIB)
    high_bytes=(max(r['nonweight_bytes'] for r in fits.values())+5*space['max_weight_bytes'])*len(timing)
    # Compare retained selection weights to the old "save every improvement" count.
    if batch=='PT-b':
        space['save_all_count']=audit['strict_improvements']
        space['avoided_revisions']=audit['strict_improvements']-space['physical_slot_or_epoch_files']
        space['extra_prediction_bytes']=audit['valid_epochs']*940*4
        space['estimated_avoided_weight_bytes']=space['avoided_revisions']*space['weight_bytes']/audit['checkpoints']
    return dict(reference=batch,methods=methods,clock=timeinfo,storage=space,
                projected=dict(fits=len(timing),typical_hours=typical/3600,high_hours=high/3600,
                               typical_gib=storage/GIB,high_gib=high_bytes/GIB))


def main(summary,output):
    evidence=load(summary)
    check(evidence['checks_passed'] and evidence['selection_slots']==180 and not evidence['test_evaluated'],
          'Complete nine-method audit required')
    batches={entry['batch'].replace('PT-','PM-'):project(entry) for entry in evidence['inputs']}
    check(set(batches)=={'PM-a','PM-b'},'Incorrect reference batches')
    total={k:sum(row['projected'][k] for row in batches.values()) for k in batches['PM-a']['projected']}
    result=dict(source_sha256=sha(summary),script_sha256=sha(Path(__file__)),assumption='All full length. '
                'Median or 1.2 x nearest-rank P90 including allocated overhead. Compact slots for both batches. '
                'Motor not measured. Fit directories only, no additional copies, audits or interruptions.',
                batches=batches,total=total)
    check(output.parent==BASE and not output.exists(),'Use a new PT-b output file')
    with output.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--summary',type=Path,default=BASE/'nine_audit/SELECTION_AUDIT.json')
    parser.add_argument('--output',type=Path,default=BASE/'motor_budget.json')
    args=parser.parse_args()
    main(args.summary.resolve(),args.output.resolve())
