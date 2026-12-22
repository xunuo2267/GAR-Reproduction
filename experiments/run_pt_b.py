"""D-010 CPU serial execution, with separate reviewed continuations."""
import argparse
import json
import os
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
from src.pt_b_objectives import Objective
from src.pt_locations import locate


def checkpoint(folder, task, cfg, train, cursor):
    path=folder/'resume.pt'
    require(cursor['resume_sha256']==b.sha(path) and cursor['task']==task,'Cursor mismatch')
    cp=torch.load(str(path),map_location='cpu')
    require(cp['epoch']==cursor['epoch'] and cp['task']==task,'Resume identity mismatch')
    pb.audit_fit(folder,task,dict(cfg,epochs=cp['epoch']),train)
    values=list(cp['model'].values())+[s['momentum_buffer'] for s in cp['optimizer']['state'].values()]
    require(all(torch.isfinite(v).all() for v in values),'Nonfinite recovery tensors')
    return cp


def review(origin,digest,cfg):
    require(origin.parent==pb.BASE and origin.name.startswith(pb.RUN.name) and
            b.sha(origin/'INCIDENT.json')==digest, 'Unknown incident')
    inc=b.load_json(origin/'INCIDENT.json')
    require(inc['type']=='ResourceStop' and inc['message']=='Available memory below 2.0 GiB'
            and inc['elapsed_seconds']<cfg['max_training_seconds'] and inc['min_available_bytes']<2*b.GIB,
            'Only an independently inspected memory stop is supported')
    pt.verify_inputs(origin,cfg)
    meta=b.load_json(origin/'manifest.json')
    require(meta['source_sha256']==pb.source_manifest() and b.load_json(origin/'config.json')==cfg
            and meta['rank_call_states_sha256']==b.sha(origin/'rank_call_states.pt'), 'Recovery input drift')
    n=inc['processed_fits']
    matrix=b.tasks(cfg)
    owners=pb.origins(origin)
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
            require(not (d/'failure_state.pt').exists() and not (d/'FAILED.json').exists(),
                    'Numerical failure requires separate review')
            cp=checkpoint(d,t,cfg,splits[t['fold']][0],cursor)
            require(inc['task']==t and cursor['processed_fits']==n and cursor['elapsed_seconds']<=inc['elapsed_seconds']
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
    b.write_json(run/'RESUME_LINEAGE.json',dict(origin=str(origin),incident_sha256=b.sha(origin/'INCIDENT.json'),
                 carried_seconds=inc['elapsed_seconds'],carried_tasks=inc['processed_fits'],partial=partial,copied=copied))
    meta.update(origins_sha256=b.sha(run/'fit_origins.json'),lineage_sha256=b.sha(run/'RESUME_LINEAGE.json'))
    b.write_json(run/'manifest.json',meta)
    require(pb.origins(run)==archived,'Prior owner mismatch')
    return inc,partial


def open_fit(folder,task,cfg,train_ids,run,partial,rank_states):
    if task['call_start']:
        b.seed_call(cfg['seed'])
        if task['method']=='RankSim':
            random.setstate(rank_states[task['call_id']])
    initial=b.get_rng()
    model=b.build_model(cfg)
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


def numeric_failure(folder,task,cfg,epoch,model,opt,sched,epoch_rng,diag,train,valid,train_ids,error,budget):
    path=folder/'failure_state.pt'
    b.save_torch(path,dict(task=task,attempted_epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
                 scheduler=sched.state_dict(),rng_at_failure=b.get_rng(),rng_at_epoch_start=epoch_rng,diagnostics=diag,
                 gradients={k:p.grad for k,p in model.named_parameters()}))
    eligible=None
    if epoch>1:
        eligible=pb.audit_fit(folder,task,dict(cfg,epochs=epoch-1),train_ids)
    else:
        b.write_json(folder/'selection.json',{})
    correction=advance_failed_candidate(train,valid,epoch_rng,epoch,cfg['epochs'],check=budget.check,
                                        ranksim=task['method']=='RankSim')
    b.save_torch(folder/'rng_after_failure.pt',b.get_rng())
    record=dict(status='failed',task=task,at=b.now(),type=type(error).__name__,message=str(error),
                attempted_epoch=epoch,valid_epochs=epoch-1,stage=diag['stage'],
                selection=eligible['selection'] if eligible else {},eligible_audit=eligible,
                journal_sha256=b.sha(folder/'epochs.jsonl'),predictions_sha256=b.sha(folder/'predictions.f32'),
                failure_state_sha256=b.sha(path),rng_correction=correction,
                rng_after_failure_sha256=b.sha(folder/'rng_after_failure.pt'),policy=cfg['approval_id'],
                traceback=traceback.format_exc())
    b.write_json(folder/'FAILED.json',record)
    pb.audit_failed(folder,task,cfg,train_ids)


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
        fallback=dict(zip(b.SIX,[19.5,19.5,19.5,181.5,136.5,31.5]))
        remaining=0
        for method in b.SIX:
            group=[r for r in records if r['method']==method]
            times=[r['seconds'] for r in group if r['full']]
            remaining+=(225-len(group))*(float(np.mean(times)) if times else fallback[method])
        summary=dict(processed=total,completed=counts[0],failed=counts[1],elapsed_seconds=elapsed,bytes=budget.size(),
                     projected_seconds_if_remaining_full=elapsed+remaining,
                     seconds_remaining=budget.config['max_training_seconds']-elapsed,
                     projection_only=True)
        b.write_json(run/('budget_%04d.json'%total),summary)
        print(b.now(),'budget',json.dumps(summary),flush=True)


def summarize(run,cfg,matrix,archive,counts,budget):
    selected={m:{str(k):{} for k in range(5)} for m in cfg['methods']}
    coverage={m:dict(expected=0,completed=0,failed=0) for m in selected}
    for t in matrix:
        d=locate(run,archive,t['task_id'])
        full=(d/'COMPLETE.json').is_file()
        require(full!=(d/'FAILED.json').is_file(),'Missing or competing terminal records')
        record=b.load_json(d/('COMPLETE.json' if full else 'FAILED.json'))
        require(record['task']==t and record['journal_sha256']==b.sha(d/'epochs.jsonl')
                and record['predictions_sha256']==b.sha(d/'predictions.f32'),'Modified terminal evidence')
        m=t['method']
        coverage[m]['expected']+=1
        coverage[m]['completed' if full else 'failed']+=1
        dest=selected[m][str(t['fold'])]
        for metric,item in record['selection'].items():
            if b.better(metric,item['value'],dest.get(metric,{}).get('value')):
                dest[metric]=dict(item,task=t,path=os.path.relpath(d/item['checkpoint'],run))
    results={}
    for m,folds in selected.items():
        results[m]={}
        for k in b.METRICS:
            values=[f.setdefault(k,dict(value=None,missing_reason='no_valid_audited_candidate'))['value']
                    for f in folds.values()]
            missing=[i for i,v in enumerate(values) if v is None]
            results[m][k]=dict(fold_values=values,missing_folds=missing,valid_folds=5-len(missing),
                               mean=None if missing else float(np.mean(values)),
                               std_ddof1=None if missing else float(np.std(values,ddof=1)))
    require([sum(row[k] for row in coverage.values()) for k in ('completed','failed')]==counts,
            'Terminal status counts differ')
    summary=dict(completed_fits=counts[0],failed_fits=counts[1],processed_fits=sum(counts),unprocessed_fits=0,
                 expected_fits=len(matrix),grid_complete=True,method_fit_coverage=coverage,validation=results,
                 validation_scope='All valid committed epochs including prefixes before numerical failures',
                 test_evaluated=False,statistical_unit='Shared development folds; sample SD only')
    b.write_json(run/'selection_manifest.json',selected)
    b.write_json(run/'validation_summary.json',summary)
    budget.check(disk=True)
    summary.update(status='grid_processed',complete_fit_epochs=counts[0]*cfg['epochs'],
                   complete_fit_optimizer_steps=counts[0]*cfg['epochs']*14,elapsed_seconds=budget.seconds(),
                   artifacts_bytes=budget.size(),finished_at=b.now(),min_available_bytes=budget.min_available,
                   peak_rss_bytes=budget.peak_rss)
    for name in ('COMPLETE.json','STATUS.json','progress.json'):
        b.write_json(run/name,summary)
    print(json.dumps(summary),flush=True)


def run_grid(run,cfg,x,y,prior=None,partial=None):
    matrix=b.tasks(cfg)
    splits=b.make_splits(len(x))
    data=TensorDataset(torch.from_numpy(x),torch.from_numpy(y),torch.arange(len(x)))
    rank_states=torch.load(str(run/'rank_call_states.pt'),map_location='cpu')
    archive=pb.origins(run)
    counts=[prior['completed_fits'],prior['failed_fits']] if prior else [0,0]
    require(set(archive)=={t['task_id'] for t in matrix[:sum(counts)]},'Noncontiguous archive')
    if archive:
        prev=matrix[sum(counts)-1]
        d=locate(run,archive,prev['task_id'])
        if (d/'FAILED.json').exists():
            b.set_rng(torch.load(str(d/'rng_after_failure.pt'),map_location='cpu'))
        else:
            b.set_rng(torch.load(str(d/'resume.pt'),map_location='cpu')['rng'])
    budget=b.Budget(run,cfg,prior['elapsed_seconds'] if prior else 0)
    task=model=opt=sched=epoch=None
    try:
        for task in matrix[sum(counts):]:
            start=budget.seconds()
            model=opt=sched=epoch=None
            budget.check(disk=True)
            folder=run/'fits'/task['task_id']
            train_ids,valid_ids=splits[task['fold']]
            train=DataLoader(Subset(data,train_ids.tolist()),batch_size=256,shuffle=True,drop_last=True)
            valid=DataLoader(Subset(data,valid_ids.tolist()),batch_size=256,shuffle=False,drop_last=False)
            model,opt,sched,obj,best,first=open_fit(folder,task,cfg,train_ids,run,partial,rank_states)
            partial=None
            full=True
            for epoch in range(first,cfg['epochs']+1):
                budget.check()
                tick=time.monotonic()
                state,diag=b.get_rng(),{}
                try:
                    row,pred=pb.capture_validation(model,opt,sched,obj,train,valid,diag,epoch)
                except b.NumericalFailure as error:
                    numeric_failure(folder,task,cfg,epoch,model,opt,sched,state,diag,train,valid,train_ids,error,budget)
                    full=False
                    detail=str(error)
                    break
                row.update(epoch=epoch,seconds=time.monotonic()-tick)
                best=pb.commit(folder,task,row,pred,best,model,opt,sched)
                b.write_json(run/'progress.json',dict(status='running',task=task,completed_fits=counts[0],
                             failed_fits=counts[1],processed_fits=sum(counts),epoch=epoch,updated_at=b.now(),
                             elapsed_seconds=budget.seconds(),resume_sha256=b.sha(folder/'resume.pt')))
                if epoch%10==0:
                    budget.check(disk=True)
            if full:
                record=pb.audit_fit(folder,task,cfg,train_ids)
                pt.check_first(run,folder,record,cfg,x,y,valid_ids)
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
                      artifacts_bytes=budget.size(),automatic_restart=False)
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


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--incident-sha256')
    parser.add_argument('--review-only',action='store_true')
    args=parser.parse_args()
    cfg=pb.config_frozen()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    x,y,info=pt.load_development(cfg)
    origin=None
    run=pb.RUN
    if args.resume_from:
        origin=args.resume_from.resolve()
        reviewed=review(origin,args.incident_sha256,cfg)
        if args.review_only:
            return
        number=1 if origin==pb.RUN else int(origin.name.split('_r')[-1])+1
        run=pb.BASE/(pb.RUN.name+'_r'+str(number))
    else:
        require(not args.review_only and not args.incident_sha256,'Missing recovery source')
    require(not run.exists(),'Refusing duplicate run')
    available=pb.gate(cfg)
    meta=pb.prepare(run,cfg,info,available,origin)
    prior,partial=import_prefix(origin,run,meta,reviewed) if origin else (None,None)
    pb.gate(cfg)
    print(b.now(),'starting',run.name,flush=True)
    run_grid(run,cfg,x,y,prior,partial)


if __name__=='__main__':
    main()
