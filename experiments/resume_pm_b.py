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
from src.pm_recovery import check_lineage, recovery_sources
from experiments.review_pm_exit import verify_exit, FIRST
from experiments.run_pm import import_prefix, run_grid


def review(origin,digest,cfg):
    require(origin.parent==pm.base(cfg['batch']) and origin==pm.segment(cfg['batch'], int(origin.name.split('_r')[-1])) and
            b.sha(origin/'INCIDENT.json')==digest, 'Unknown incident')
    inc=b.load_json(origin/'INCIDENT.json')
    special=origin==FIRST
    if special:
        verify_exit(origin,inc)
    else:
        require(inc['type']=='ResourceStop' and inc['message']==pm.LOW and inc['min_available_bytes']<2*b.GIB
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


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('batch', choices=pm.LIMITS)
    parser.add_argument('--segment',type=int,required=True)
    parser.add_argument('--incident-sha256')
    args=parser.parse_args()
    cfg=pm.config_frozen(args.batch)
    require(args.batch=='PM-b' and args.segment>0 and args.incident_sha256, 'Invalid segment')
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
    meta['recovery_sha256']=recovery_sources()
    for name,digest in meta['recovery_sha256'].items():
        target=run/'source_snapshot'/name
        require(not target.exists(),'Duplicate recovery snapshot')
        shutil.copyfile(b.ROOT/name,target)
        require(b.sha(target)==digest,'Recovery script copy failed')
    prior,partial=import_prefix(origin,run,meta,reviewed)
    pm.gate(cfg)
    print(b.now(),'starting',run.name,flush=True)
    run_grid(run,cfg,x,y,prior,partial)


if __name__=='__main__':
    main()
