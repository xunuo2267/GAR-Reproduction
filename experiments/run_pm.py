"""D-011 Motor worker. A segment never overwrites an earlier one."""
import argparse
import json
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b, pt_batch as pt, pt_b_batch as pb
from src.ccs_rng_failure import advance_failed_candidate, rng_hashes
from src.pt_b_batch import require
from src import pm_batch as pm, pm_data, pm_clock
from src.pm_batch import Objective
from experiments.run_pt_b import checkpoint, summarize
from src.pt_locations import locate


def review(origin,digest,cfg):
    require(origin.parent==pm.base(cfg['batch']) and origin==pm.segment(cfg['batch'], int(origin.name.split('_r')[-1])) and
            b.sha(origin/'INCIDENT.json')==digest, 'Unknown incident')
    inc=b.load_json(origin/'INCIDENT.json')
    special=pm_clock.authorized(origin)
    require(inc['type']=='ResourceStop' and pm_clock.charge(origin,inc)<cfg['max_training_seconds']
            and (special or (inc['message']==pm.LOW and inc['min_available_bytes']<2*b.GIB)),
            'Recovery requires a verified memory stop or the approved clock correction')
    pt.verify_inputs(origin,cfg)
    meta=b.load_json(origin/'manifest.json')
    require(pm_clock.sources_match(origin,meta['source_sha256'],pm.source_manifest())
            and b.load_json(origin/'config.json')==cfg
            and meta['rank_call_states_sha256']==b.sha(origin/'rank_call_states.pt'), 'Recovery input drift')
    n=inc['processed_fits']
    matrix=b.tasks(cfg)
    pm.check_lineage(origin,matrix)
    owners=pm.origins(origin)
    require((special or inc['automatic_restart']) and b.load_json(origin/'STATUS.json')==inc
            and not (origin/'COMPLETE.json').exists() and 0<=n<=len(matrix), 'Unexpected prior status')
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
                    and b.sha(origin/'failure_state.pt')==inc['failure_state_sha256'], 'Interrupted task mismatch')
            state=torch.load(str(origin/'failure_state.pt'),map_location='cpu')
            require(b.model_hash(state['model'])==b.model_hash(cp['model']) and state['scheduler']==cp['scheduler']
                    and rng_hashes(state['rng'])==rng_hashes(cp['rng'])
                    and state['optimizer']['param_groups']==cp['optimizer']['param_groups']
                    and all(torch.equal(s['momentum_buffer'],state['optimizer']['state'][k]['momentum_buffer'])
                            for k,s in cp['optimizer']['state'].items()),'Not a clean epoch boundary')
            partial=cursor
    print(b.now(),'reviewed',n,'terminal fits, committed epoch',partial and partial['epoch'],flush=True)
    return inc,archived,partial


def import_prefix(origin,run,meta,reviewed):
    inc,archived,partial=reviewed
    files=[p for p in origin.iterdir() if p.name=='timing.jsonl' or p.name.startswith(('FIRST_COMPLETE_','budget_'))]
    if partial:
        d=origin/'fits'/partial['task']['task_id']
        files.extend(d.iterdir())
    copied={}
    for f in files:
        name=f.relative_to(origin)
        dest=run/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        require(not dest.exists() and f.is_file() and f.suffix!='.tmp','Invalid continuation target')
        shutil.copyfile(f,dest)
        copied[str(name)]=b.sha(f)
        require(b.sha(dest)==copied[str(name)],'Copy changed')
    b.write_json(run/'fit_origins.json',archived)
    original=inc['elapsed_seconds']
    inc=dict(inc,elapsed_seconds=pm_clock.charge(origin,inc))
    b.write_json(run/'RESUME_LINEAGE.json',dict(origin=str(origin),incident_sha256=b.sha(origin/'INCIDENT.json'),
                 raw_incident_seconds=original,clock_review_sha256=pm_clock.PROOF if pm_clock.authorized(origin) else None,
                 carried_seconds=inc['elapsed_seconds'],carried_tasks=inc['processed_fits'],partial=partial,copied=copied))
    meta.update(origins_sha256=b.sha(run/'fit_origins.json'),lineage_sha256=b.sha(run/'RESUME_LINEAGE.json'))
    b.write_json(run/'manifest.json',meta)
    require(pm.origins(run)==archived,'Prior owner mismatch')
    return inc,partial


def open_fit(folder,task,cfg,train_ids,run,partial,rank_states):
    if task['call_start']:
        b.seed_call(cfg['seed'])
        if task['method']=='RankSim':
            random.setstate(rank_states[task['call_id']])
    initial=b.get_rng()
    model=pm.build_model(cfg)
    opt=torch.optim.SGD(model.parameters(),lr=task['lr'],momentum=cfg['momentum'],weight_decay=task['weight_decay'])
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=cfg['milestones'],gamma=cfg['gamma'])
    criterion=Objective(task['method'],task['parameter'])
    if partial:
        cp=checkpoint(folder,task,cfg,train_ids,partial)
        model.load_state_dict(cp['model'])
        opt.load_state_dict(cp['optimizer'])
        sched.load_state_dict(cp['scheduler'])
        b.set_rng(cp['rng'])
        b.write_json(run/'RESTORED.json',dict(task=task,epoch=cp['epoch'],next_epoch=cp['epoch']+1,
                     resume_sha256=partial['resume_sha256'],model_sha256=b.model_hash(cp['model']),
                     at=b.now(),rng=rng_hashes()))
        return model,opt,sched,criterion,cp['best'],cp['epoch']+1
    folder.mkdir()
    b.save_torch(folder/'initial.pt',dict(model=model.state_dict(),rng_before_initialization=initial,rng=b.get_rng()))
    b.write_json(folder/'task.json',dict(task,initial_state_sha256=b.model_hash(model.state_dict()),
                 split_sha256=b.sha(run/'split_manifest.json'),data_sha256=b.sha(run/'data_manifest.json')))
    for file in ('epochs.jsonl','predictions.f32'):
        (folder/file).touch(exist_ok=False)
    return model,opt,sched,criterion,{},1


def numeric_failure(folder,task,epoch,model,opt,sched,epoch_rng,diag,error,budget,counts):
    # Preserve the observed failure before advancing any iterator. If memory runs
    # low during advancement, only that deterministic replay is restarted.
    path=folder/'failure_state.pt'
    b.save_torch(path,dict(task=task,attempted_epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
                 scheduler=sched.state_dict(),rng_at_failure=b.get_rng(),rng_at_epoch_start=epoch_rng,diagnostics=diag,
                 gradients={k:p.grad for k,p in model.named_parameters()}))
    b.write_json(folder/'PENDING.json',dict(type=type(error).__name__,message=str(error),at=b.now(),
                 traceback=traceback.format_exc()))
    b.write_json(budget.run/'progress.json',dict(status='replaying',task=task,epoch=epoch-1,replay=True,
                 processed_fits=sum(counts),completed_fits=counts[0],failed_fits=counts[1],
                 elapsed_seconds=budget.seconds(),failure_state_sha256=b.sha(path),updated_at=b.now(),
                 pending_sha256=b.sha(folder/'PENDING.json')))


def finish_failure(folder,task,cfg,train,valid,train_ids,budget):
    path=folder/'failure_state.pt'
    state=torch.load(str(path),map_location='cpu')
    pending=b.load_json(folder/'PENDING.json')
    epoch=state['attempted_epoch']
    b.set_rng(state['rng_at_failure'])
    epoch_rng=state['rng_at_epoch_start']
    diag=state['diagnostics']
    eligible=None
    if epoch>1:
        eligible=pb.audit_fit(folder,task,dict(cfg,epochs=epoch-1),train_ids)
    else:
        b.write_json(folder/'selection.json',{})
    correction=advance_failed_candidate(train,valid,epoch_rng,epoch,cfg['epochs'],check=budget.check,
                                        ranksim=task['method']=='RankSim')
    b.save_torch(folder/'rng_after_failure.pt',b.get_rng())
    record=dict(status='failed',task=task,**pending,
                attempted_epoch=epoch,valid_epochs=epoch-1,stage=diag['stage'],
                selection=eligible['selection'] if eligible else {},eligible_audit=eligible,
                journal_sha256=b.sha(folder/'epochs.jsonl'),predictions_sha256=b.sha(folder/'predictions.f32'),
                failure_state_sha256=b.sha(path),rng_correction=correction,
                rng_after_failure_sha256=b.sha(folder/'rng_after_failure.pt'),policy=cfg['approval_id'])
    b.write_json(folder/'FAILED.json',record)
    pb.audit_failed(folder,task,cfg,train_ids)
    return epoch,pending['message']


def timing(run,task,budget,start,counts,epochs,full):
    total=sum(counts)
    elapsed=budget.seconds()
    item=dict(task_id=task['task_id'],method=task['method'],processed=total,full=full,epochs=epochs,
              seconds=elapsed-start,elapsed=elapsed,at=b.now(),min_available=budget.min_available,
              peak_rss=budget.peak_rss)
    pb.append(run/'timing.jsonl',(json.dumps(item,allow_nan=False)+'\n').encode())
    if total%75==0 or total%225==15:
        records=[json.loads(s) for s in (run/'timing.jsonl').read_text().splitlines()]
        # Re-estimate using observed full fits and the published high case for unseen methods.
        fallback=dict(zip(("MAE","MSE","GAR")+b.SIX,[20,20,24,19.5,19.5,19.5,181.5,136.5,31.5]))
        remaining=0
        for method in budget.config['methods']:
            group=[r for r in records if r['method']==method]
            times=[r['seconds'] for r in group if r['full']]
            remaining+=(225-len(group))*(float(np.mean(times)) if times else fallback[method])
        summary=dict(processed=total,completed=counts[0],failed=counts[1],elapsed_seconds=elapsed,bytes=budget.size(),
                     projected_seconds_if_remaining_full=elapsed+remaining,
                     seconds_remaining=budget.config['max_training_seconds']-elapsed,
                     projection_only=True)
        b.write_json(run/('budget_%04d.json'%total),summary)
        print(b.now(),'budget',json.dumps(summary),flush=True)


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
    budget=pm.Budget(run,cfg,prior['elapsed_seconds'] if prior else 0)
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
                      and str(error)==pm.LOW)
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
    args=parser.parse_args()
    cfg=pm.config_frozen(args.batch)
    require(args.segment>=0 and bool(args.segment)==bool(args.incident_sha256), 'Invalid segment')
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_num_interop_threads(cfg['interop_threads'])
    run=pm.segment(args.batch,args.segment)
    require(not run.exists(),'Refusing duplicate Motor run')
    pm.predecessor(args.batch)
    x,y,info=pm_data.load_development(cfg)
    origin=None
    pm.gate(cfg)
    if args.segment:
        origin=pm.segment(args.batch,args.segment-1)
        reviewed=review(origin,args.incident_sha256,cfg)
    meta=pm.prepare(run,cfg,x,info,pm.gate(cfg),origin)
    prior,partial=import_prefix(origin,run,meta,reviewed) if origin else (None,None)
    pm.gate(cfg)
    print(b.now(),'starting',run.name,flush=True)
    run_grid(run,cfg,x,y,prior,partial)


if __name__=='__main__':
    main()
