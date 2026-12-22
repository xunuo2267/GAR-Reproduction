"""Read-only check of a D-009 memory stop at an epoch boundary. No optimization."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import audit_pt_a as audit
from experiments.run_pt_a import config_frozen
from src import ccs_batch as b, pt_batch as pt
from src.ccs_rng_failure import rng_hashes
from experiments.verify_ccs_selection import check


def compare(label, left, right):
    if isinstance(left, dict):
        check(left.keys() == right.keys(), label)
        for key in left:
            compare(label, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        check(len(left)==len(right), label)
        for x,y in zip(left,right):
            compare(label,x,y)
    elif torch.is_tensor(left):
        check(torch.equal(left,right),label)
    else:
        check(left == right, label)


def review(run, fingerprint):
    cfg = config_frozen()
    check(run.parent == pt.BASE and b.sha(run/'INCIDENT.json')==fingerprint, 'Unreviewed incident')
    incident = b.load_json(run/'INCIDENT.json')
    cursor = b.load_json(run/'STOP_CURSOR.json')
    progress = b.load_json(run/'progress.json')
    n = incident['processed_fits']
    tasks = b.tasks(cfg)
    task = tasks[n]
    e = progress['epoch']
    check(incident['type']=='ResourceStop' and
          incident['message']==cursor['reason']=='Available memory below 2.0 GiB'
          and 0 < incident['min_available_bytes'] < 2*b.GIB and
          incident['elapsed_seconds'] < cfg['max_training_seconds'] and
          incident['elapsed_seconds'] >= cursor['seconds'] >= progress['elapsed_seconds'] and
          progress==cursor['last_progress'] and incident['task']==task==progress['task']==cursor['current']
          and cursor['epoch']==e+1 and 1<=e<100, 'Not a committed inter-epoch memory stop')
    check(b.load_json(run/'config.json')==cfg and b.load_json(run/'tasks.json')==tasks and
          not list(run.rglob('*.tmp')), 'Unexpected plan or temporary files')
    pt.verify_inputs(run,cfg)
    manifest = b.load_json(run/'manifest.json')
    hashes = manifest['input_sha256']
    for k,v in manifest['source_sha256'].items():
        if k!='src/pt_batch.py':
            check(b.sha(b.ROOT/k)==v, 'Training implementation changed: '+k)
    x,y,info = pt.load_development(cfg)
    data = b.load_json(run/'data_manifest.json')
    check(all(data[k]==v for k,v in info.items()), 'Data metadata mismatch')
    check({p.name for p in (run/'fits').iterdir()}=={t['task_id'] for t in tasks[:n+1]}, 'Fit list differs')
    timing = [json.loads(s) for s in (run/'timing.jsonl').read_text().splitlines()]
    check(len(timing)==n,'Timing list differs')
    splits = b.make_splits(len(x))
    counts = Counter()
    prior = None
    for i,t in enumerate(tasks[:n+1]):
        folder = run/'fits'/t['task_id']
        train,val = splits[t['fold']]
        partial = i==n
        failed = (folder/'FAILED.json').is_file()
        check(int(failed)+int((folder/'COMPLETE.json').is_file())==int(not partial),'Terminal mismatch')
        if failed:
            record=b.audit_failed(folder,t,cfg,train)
            epochs=record['valid_epochs']
        else:
            epochs=e if partial else 100
            record=b.audit_fit(folder,t,dict(cfg,epochs=epochs),train)
            if not partial:
                check(record==b.load_json(folder/'COMPLETE.json'),'Completed audit differs')
        if not partial:
            counts['failed' if failed else 'completed']+=1
            check(timing[i]['task_id']==t['task_id'] and timing[i]['epochs']==epochs and
                  timing[i]['full']==(not failed),'Timing mismatch')
        counts['valid_epochs']+=epochs
        model,state=audit.initialize(folder,cfg,t,prior,hashes)
        rows=[json.loads(line) for line in (folder/'epochs.jsonl').read_text().splitlines()]
        for row in rows:
            nxt,order,_,_=audit.itinerary(state,train)
            check(row['rng_before']==b.array_hash(state['torch'].numpy()) and
                  row['rng_after']==b.array_hash(nxt['torch'].numpy()) and
                  row['batches']==order[:3584].reshape(14,256).tolist() and
                  row['dropped_sha256']==b.array_hash(np.sort(order[3584:])), 'RNG or order differs')
            state=nxt
        if rows:
            audit.check_resume(folder,t,rows,state)
        if failed:
            state,_=audit.check_failure(folder,t,record,state,train)
        prior=state
        if i%45==44:
            print(b.now(),'reviewed',i+1,flush=True)
    check(counts['completed']==incident['completed_fits']==progress['completed_fits'] and
          counts['failed']==incident['failed_fits']==progress['failed_fits'], 'Counts differ')
    check(b.sha(folder/'resume.pt')==progress['resume_sha256'] and
          b.sha(run/'failure_state.pt')==incident['failure_state_sha256'], 'Checkpoint changed')
    scene=audit.read_state(run/'failure_state.pt')
    cp=audit.read_state(folder/'resume.pt')
    check(scene['task']==cp['task']==task and scene['attempted_epoch']==e+1 and
          rng_hashes(scene['rng'])==rng_hashes(cp['rng'])==rng_hashes(prior), 'Partial RNG mismatch')
    for key in ['model','optimizer','scheduler']:
        compare(key,cp[key],scene[key])
    vx=torch.from_numpy(x[val]).split(256)
    for k,v in record['selection'].items():
        test=audit.recheck(folder/v['checkpoint'],task,rows[v['epoch']-1],model,vx,y[val],[k])
        check(test[k]==v['value'], 'Interrupted validation differs')
    inventory = {p.relative_to(run).as_posix():b.sha(p) for p in run.rglob('*') if p.is_file()}
    return dict(at=b.now(),origin=str(run),incident_sha256=fingerprint, command=audit.command_line(),
                script_sha256=b.sha(Path(__file__)), checks_passed=True,counts=dict(counts),
                interrupted=1, unstarted=675-n-1,task=task,committed_epoch=e,next_epoch=e+1,
                checkpoint_sha256=progress['resume_sha256'], model_sha256=b.model_hash(cp['model']),
                recovery_equal=['model','optimizer','scheduler','torch_rng','numpy_rng','python_rng'],
                elapsed_seconds=incident['elapsed_seconds'], inventory=inventory)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('fingerprint')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    result=review(args.run.resolve(),args.fingerprint)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    result.pop('inventory')
    print(json.dumps(result))
