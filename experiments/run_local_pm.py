"""D-011 Motor worker. A segment never overwrites an earlier one."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b, pt_batch as pt, pt_b_batch as pb
from src.ccs_rng_failure import rng_hashes
from src.pt_b_batch import require
from src import pm_batch as pm, pm_data, pm_clock
from experiments.run_pt_b import checkpoint
from src.pt_locations import locate
from src.local_recovery import check_lineage, recovery_sources, runtime_sources, check_pressure, check_exit
from src.runtime_guard import Sampler, Monitor, PRESSURE
from experiments.local_supervisor import publish, load_job
from datetime import datetime
import math
import os
import time
import traceback
import numpy as np
from torch.utils.data import DataLoader, Subset, TensorDataset
from experiments.run_pm import open_fit, numeric_failure, finish_failure, timing
from experiments.run_pt_b import summarize
from experiments.review_pm_exit import verify_exit, FIRST
from experiments.run_pm import import_prefix


def review(origin,digest,cfg):
    require(origin.parent==pm.base(cfg['batch']) and origin==pm.segment(cfg['batch'], int(origin.name.split('_r')[-1])) and
            b.sha(origin/'INCIDENT.json')==digest, 'Unknown incident')
    inc=b.load_json(origin/'INCIDENT.json')
    special=inc['type']=='ExternalInterruption'
    if special:
        check_exit(origin,inc)
    else:
        require(inc['type']=='ResourceStop' and check_pressure(inc)
                and inc['automatic_restart'] and b.load_json(origin/'STATUS.json')==inc,'Invalid memory incident')
    require(inc['elapsed_seconds']<cfg['max_training_seconds'],'Time budget exhausted')
    pt.verify_inputs(origin,cfg)
    meta=b.load_json(origin/'manifest.json')
    require(pm_clock.sources_match(origin,meta['source_sha256'],pm.source_manifest())
            and b.load_json(origin/'config.json')==cfg
            and meta['rank_call_states_sha256']==b.sha(origin/'rank_call_states.pt'), 'Recovery input drift')
    n=inc['processed_fits']
    matrix=b.tasks(cfg)
    check_lineage(origin,matrix)
    owners=pm.origins(origin)
    require(not (origin/'COMPLETE.json').exists() and 0<=n<=len(matrix), 'Unexpected prior status')
    archived={}
    counts=[0,0]
    timing=[json.loads(s) for s in (origin/'timing.jsonl').read_text().splitlines()] if n else []
    require(len(timing)==n,'Partial timing inventory')
    splits=b.make_splits(4700)
    for i,t in enumerate(matrix[:n]):
        d=locate(origin,owners,t['task_id'])
        failed=(d/'FAILED.json').exists()
        check=pb.audit_failed if failed else pb.audit_fit
        result=check(d,t,cfg,splits[t['fold']][0])
        require(result==b.load_json(d/('FAILED.json' if failed else 'COMPLETE.json')) and
                timing[i]['task_id']==t['task_id'] and timing[i]['full']!=failed,'Prior fit mismatch')
        archived[t['task_id']]=d.parent.parent.name
        counts[int(failed)]+=1
    require(counts==[inc['completed_fits'],inc['failed_fits']],'Incident count mismatch')
    partial=None
    if n<len(matrix):
        t=matrix[n]
        d=origin/'fits'/t['task_id']
        if d.exists():
            cursor=b.load_json(origin/'progress.json')
            if cursor.get('replay'):
                require(cursor['task']==inc['task']==t and cursor['processed_fits']==n and
                        cursor['failure_state_sha256']==b.sha(d/'failure_state.pt') and
                        cursor['pending_sha256']==b.sha(d/'PENDING.json') and
                        inc['progress_sha256']==b.sha(origin/'progress.json') and not (d/'FAILED.json').exists(),
                        'Invalid pending numerical replay')
                state=torch.load(str(d/'failure_state.pt'),map_location='cpu')
                require(state['task']==t and state['attempted_epoch']==cursor['epoch']+1,
                        'Invalid failure epoch')
                if cursor['epoch']:
                    pb.audit_fit(d,t,dict(cfg,epochs=cursor['epoch']),splits[t['fold']][0])
                return inc,archived,cursor
            require(not (d/'failure_state.pt').exists() and not (d/'FAILED.json').exists(),
                    'Numerical failure requires separate review')
            cp=checkpoint(d,t,cfg,splits[t['fold']][0],cursor)
            require(inc['task']==t and inc['progress_sha256']==b.sha(origin/'progress.json')
                    and cursor['processed_fits']==n and cursor['elapsed_seconds']<=inc['elapsed_seconds']
                    and (special or b.sha(origin/'failure_state.pt')==inc['failure_state_sha256']), 'Interrupted task mismatch')
            if special:
                require(inc['model_sha256']==b.model_hash(cp['model']),'Mismatch in post-event model')
                return inc,archived,cursor
            state=torch.load(str(origin/'failure_state.pt'),map_location='cpu')
            require(b.model_hash(state['model'])==b.model_hash(cp['model']) and state['scheduler']==cp['scheduler']
                    and rng_hashes(state['rng'])==rng_hashes(cp['rng'])
                    and state['optimizer']['param_groups']==cp['optimizer']['param_groups']
                    and all(torch.equal(s['momentum_buffer'],state['optimizer']['state'][k]['momentum_buffer'])
                            for k,s in cp['optimizer']['state'].items()),'Not a clean epoch boundary')
            partial=cursor
    print(b.now(),'reviewed',n,'terminal fits, committed epoch',partial and partial['epoch'],flush=True)
    return inc,archived,partial


def gate(run,cfg,policy):
    used=sum(f.stat().st_size for f in run.parent.rglob('*') if f.is_file())
    left=cfg['max_artifact_bytes']-used
    require(left>cfg['reserve_mib']*2**20 and
            shutil.disk_usage(run.parent).free>=cfg['volume_floor_gib']*b.GIB+left,'Space budget')
    s=Sampler()
    monitor=Monitor(policy)
    try:
        while True:
            row=s.read()
            why,_=monitor.update(row,time.monotonic())
            publish(run.parent/'worker_wait.json',dict(run=run.name,at=b.now(),waiting=bool(why),reason=why,**row))
            if not why:
                return row['available_bytes']
            time.sleep(1)
    finally:
        s.close()


class LocalBudget(pm.Budget):
    def __init__(self,run,cfg,elapsed):
        self.policy=load_job(cfg['batch'])
        self.sample=None
        self.monitor_error=None
        super().__init__(run,cfg,elapsed)

    def poll(self):
        try:
            m=Monitor(self.policy)
            s=Sampler()
            try:
                while not self.done.wait(.05):
                    row=s.read()
                    self.min_available=min(row['available_bytes'],self.min_available)
                    self.peak_rss=max(self.peak_rss,self.proc.memory_info().rss)
                    why,cause=m.update(row,time.monotonic())
                    if cause and not self.low.is_set():
                        self.sample=dict(row,at=b.now(),cause=cause)
                        self.low.set()
            finally:
                s.close()
        except Exception as exc:
            self.monitor_error=repr(exc)

    def check(self,disk=False):
        if self.monitor_error:
            raise RuntimeError(self.monitor_error)
        if self.seconds()>=self.config['max_training_seconds']:
            raise b.ResourceStop('Training time budget exhausted')
        if disk:
            reserve=self.config['reserve_mib']*2**20
            if (self.size()+reserve>=self.config['max_artifact_bytes']
                    or shutil.disk_usage(self.run).free<self.config['volume_floor_gib']*b.GIB+reserve):
                raise b.ResourceStop('Insufficient artifact allowance or volume space')
        if self.low.is_set():
            raise b.ResourceStop(PRESSURE)


def record_exit(origin,cfg):
    """A missing parent is not an incident until an intact checkpoint has been checked."""
    require(not any((origin/n).exists() for n in ('INCIDENT.json','COMPLETE.json','CLOCK.json')),
            'Worker already stopped normally')
    cursor=b.load_json(origin/'progress.json')
    t=cursor['task']
    matrix=b.tasks(cfg)
    n=cursor['processed_fits']
    when=b.now()
    gap=math.ceil((datetime.fromisoformat(when)-datetime.fromisoformat(cursor['updated_at'])).total_seconds())
    require(gap>=0 and cursor['elapsed_seconds']+gap<cfg['max_training_seconds'],'Cannot bound missing time')
    timing_rows=[json.loads(row) for row in (origin/'timing.jsonl').read_text().splitlines()]
    require(len(timing_rows)==n and cursor['status'] in ('running','replaying'),'Inconsistent progress')
    folder=origin/'fits'/t['task_id']
    model_hash=None
    if n<len(matrix) and matrix[n]==t:
        require(not any((folder/name).exists() for name in ('COMPLETE.json','FAILED.json')) and
                not list(folder.glob('*.tmp')), 'Partial commit requires inspection')
        if cursor.get('replay'):
            require(cursor['failure_state_sha256']==b.sha(folder/'failure_state.pt')
                    and cursor['pending_sha256']==b.sha(folder/'PENDING.json'),'Replay fingerprint mismatch')
        else:
            cp=checkpoint(folder,t,cfg,b.make_splits(4700)[t['fold']][0],cursor)
            model_hash=b.model_hash(cp['model'])
    else:
        require(n and matrix[n-1]==t and (n==len(matrix) or not (origin/'fits'/matrix[n]['task_id']).exists()),
                'Unexpected incomplete fit')
    checks={k:b.sha(origin/k) for k in ('manifest.json','progress.json','timing.jsonl','rank_call_states.pt')}
    inc=dict(type='ExternalInterruption',status='stopped',post_event_report=True,automatic_restart=True,
             observed_absent_at=when,exact_exit_time=None,message='Verified cursor after supervisor or worker exit',
             clock_guard_seconds=gap,elapsed_seconds=cursor['elapsed_seconds']+gap,model_sha256=model_hash,
             min_available_bytes=min(row['min_available'] for row in timing_rows),sha256=checks,
             peak_rss_bytes=max(row['peak_rss'] for row in timing_rows),progress_sha256=checks['progress.json'],
             **{k:cursor[k] for k in ('task','completed_fits','failed_fits','processed_fits','epoch')})
    check_exit(origin,inc)
    with (origin/'INCIDENT.json').open('x',encoding='utf8') as f:
        json.dump(inc,f,allow_nan=False,indent=2)
    return b.sha(origin/'INCIDENT.json')


def run_grid(run,cfg,x,y,prior=None,partial=None):
    matrix=b.tasks(cfg)
    splits=b.make_splits(len(x))
    data=TensorDataset(torch.from_numpy(x),torch.from_numpy(y),torch.arange(len(x)))
    rank_states=torch.load(str(run/'rank_call_states.pt'),map_location='cpu')
    archive=pm.origins(run)
    counts=[prior['completed_fits'],prior['failed_fits']] if prior else [0,0]
    require(set(archive)=={t['task_id'] for t in matrix[:sum(counts)]},'Noncontiguous archive')
    if archive:
        prev=matrix[sum(counts)-1]
        d=locate(run,archive,prev['task_id'])
        if (d/'FAILED.json').exists():
            b.set_rng(torch.load(str(d/'rng_after_failure.pt'),map_location='cpu'))
        else:
            b.set_rng(torch.load(str(d/'resume.pt'),map_location='cpu')['rng'])
    budget=LocalBudget(run,cfg,prior['elapsed_seconds'] if prior else 0)
    task=model=opt=sched=epoch=None
    try:
        for task in matrix[sum(counts):]:
            start=budget.seconds()
            model=opt=sched=epoch=None
            if not partial:
                budget.check(disk=True)
            folder=run/'fits'/task['task_id']
            train_ids,valid_ids=splits[task['fold']]
            train=DataLoader(Subset(data,train_ids.tolist()),batch_size=256,shuffle=True,drop_last=True)
            valid=DataLoader(Subset(data,valid_ids.tolist()),batch_size=256,shuffle=False,drop_last=False)
            if partial and partial.get('replay'):
                b.write_json(run/'RESTORED.json',dict(partial=partial,at=b.now()))
                b.write_json(run/'progress.json',partial)
                epoch,detail=finish_failure(folder,task,cfg,train,valid,train_ids,budget)
                first,full=cfg['epochs']+1,False
            else:
                model,opt,sched,obj,best,first=open_fit(folder,task,cfg,train_ids,run,partial,rank_states)
                if partial:
                    epoch=first-1
                    b.write_json(run/'progress.json',dict(partial,elapsed_seconds=budget.seconds()))
                    budget.check(disk=True)
                full=True
            partial=None
            for epoch in range(first,cfg['epochs']+1):
                tick=time.monotonic()
                state,diag=b.get_rng(),{}
                try:
                    row,pred=pb.capture_validation(model,opt,sched,obj,train,valid,diag,epoch)
                except b.NumericalFailure as error:
                    numeric_failure(folder,task,epoch,model,opt,sched,state,diag,error,budget,counts)
                    epoch,detail=finish_failure(folder,task,cfg,train,valid,train_ids,budget)
                    full=False
                    break
                row.update(epoch=epoch,seconds=time.monotonic()-tick)
                best=pb.commit(folder,task,row,pred,best,model,opt,sched)
                b.write_json(run/'progress.json',dict(status='running',task=task,completed_fits=counts[0],
                             failed_fits=counts[1],processed_fits=sum(counts),epoch=epoch,updated_at=b.now(),
                             elapsed_seconds=budget.seconds(),resume_sha256=b.sha(folder/'resume.pt')))
                budget.check(disk=epoch%10==0)
            if full:
                record=pb.audit_fit(folder,task,cfg,train_ids)
                pm.check_first(run,folder,record,cfg,x,y,valid_ids)
                b.write_json(folder/'COMPLETE.json',record)
                detail='checked'
            counts[int(not full)]+=1
            epochs=cfg['epochs'] if full else epoch-1
            timing(run,task,budget,start,counts,epochs,full)
            b.write_json(run/'progress.json',dict(status='running',task=task,completed_fits=counts[0],
                         failed_fits=counts[1],processed_fits=sum(counts),epoch=epochs,updated_at=b.now(),
                         elapsed_seconds=budget.seconds(),last_outcome=detail))
            print(b.now(),'processed',str(sum(counts))+'/'+str(len(matrix)),'complete',counts[0],
                  'failed',counts[1],task['task_id'],detail,round(budget.seconds(),3),flush=True)
        summarize(run,cfg,matrix,archive,counts,budget)
    except BaseException as error:
        incident=dict(status='stopped',at=b.now(),type=type(error).__name__,message=str(error),
                      traceback=traceback.format_exc(),task=task,epoch=epoch,completed_fits=counts[0],
                      failed_fits=counts[1],processed_fits=sum(counts),elapsed_seconds=budget.seconds(),
                      min_available_bytes=budget.min_available,peak_rss_bytes=budget.peak_rss,
                      artifacts_bytes=budget.size(),automatic_restart=isinstance(error,b.ResourceStop)
                      and str(error)==PRESSURE)
        if budget.sample:
            incident['resource_sample']=budget.sample
        if (run/'progress.json').exists():
            incident['progress_sha256']=b.sha(run/'progress.json')
        if model is not None and opt is not None and sched is not None:
            try:
                b.save_torch(run/'failure_state.pt',dict(task=task,attempted_epoch=epoch,model=model.state_dict(),
                             optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=b.get_rng()))
                incident['failure_state_sha256']=b.sha(run/'failure_state.pt')
            except OSError as problem:
                incident['preservation_error']=repr(problem)
        b.write_json(run/'INCIDENT.json',incident)
        b.write_json(run/'STATUS.json',incident)
        print(json.dumps(incident),flush=True)
        raise
    finally:
        budget.done.set()
        budget.thread.join(timeout=1)
        b.write_json(run/'CLOCK.json',budget.clock.evidence())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('batch', choices=pm.LIMITS)
    parser.add_argument('--segment',type=int,required=True)
    parser.add_argument('--incident-sha256')
    parser.add_argument('--verify-exit',action='store_true')
    args=parser.parse_args()
    policy=load_job(args.batch)
    cfg=pm.config_frozen(args.batch)
    require(args.batch=='PM-b' and args.segment>0 and (bool(args.incident_sha256)!=args.verify_exit), 'Invalid segment')
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_num_interop_threads(cfg['interop_threads'])
    run=pm.segment(args.batch,args.segment)
    require(not run.exists(),'Refusing duplicate Motor run')
    pm.predecessor(args.batch)
    x,y,info=pm_data.load_development(cfg)
    origin=None
    gate(run,cfg,policy)
    if args.segment:
        origin=pm.segment(args.batch,args.segment-1)
        if args.verify_exit:
            args.incident_sha256=record_exit(origin,cfg)
        reviewed=review(origin,args.incident_sha256,cfg)
    meta=pm.prepare(run,cfg,x,info,gate(run,cfg,policy),origin)
    meta['recovery_sha256']=recovery_sources()
    meta['runtime_sha256']=runtime_sources()
    meta['runtime_approval']=policy['approval']
    for name,digest in dict(meta['recovery_sha256'],**meta['runtime_sha256']).items():
        target=run/'source_snapshot'/name
        require(not target.exists(),'Duplicate recovery snapshot')
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(b.ROOT/name,target)
        require(b.sha(target)==digest,'Recovery script copy failed')
    prior,partial=import_prefix(origin,run,meta,reviewed)
    gate(run,cfg,policy)
    print(b.now(),'starting',run.name,flush=True)
    run_grid(run,cfg,x,y,prior,partial)


if __name__=='__main__':
    main()
