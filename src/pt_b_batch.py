"""PT-b storage and integrity checks. No access to raw or sealed arrays."""
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from src import ccs_batch as b, pt_batch as pt
from src.ccs_rng_failure import rng_hashes
from src.pt_locations import locate

BASE = b.ROOT / 'results/A/PT-b/paper5'
RUN = BASE / 'pt_20261215_d010'
CONFIG = b.ROOT / 'configs/pt_b.json'
ACCEPTED = pt.BASE / 'pt_a_audit/RUN_AUDIT.json'
SLOTS = tuple('slot_%d.pt' % i for i in range(5))
PRED_BYTES = 940 * 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def config_frozen():
    require(b.sha(CONFIG)=='153eff00a2ed304e8f5f351a4bca028f3753d29ccfb5e3bf798f8e759fbf50f5',
            'D-010 configuration changed')
    from src.release_pins import export_pin, pinned
    cfg = dict(b.load_json(CONFIG), development_sha256=export_pin("PT"),
               accepted_pt_a_sha256=pinned(ACCEPTED))
    require(b.sha(ACCEPTED)==cfg['accepted_pt_a_sha256'], 'Unrecognized PT-a audit')
    audit = b.load_json(ACCEPTED)
    prior = Path(audit['directory'])
    require(audit['checks_passed'] and audit['verified_positions']==60 and not audit['test_evaluated'],
            'PT-a validation not available')
    for name in pt.INPUTS:
        require(b.sha(prior/name)==audit['input_sha256'][name], 'PT-a input drift')
    old = b.load_json(prior/'config.json')
    for key in old.keys() - {'approval_id','continuation_approval_id','methods','parameters',
                              'max_artifact_bytes','max_training_seconds'}:
        require(cfg[key]==old[key], 'PT-a protocol mismatch: '+key)
    return cfg


def source_manifest():
    files = (*pt.SOURCES,'configs/pt_b.json','src/pt_b_objectives.py','src/pt_b_batch.py',
             'experiments/run_pt_b.py','tests/test_pt_b_objectives.py','tests/test_pt_b.py')
    return {name:b.sha(b.ROOT/name) for name in files}


def origins(run):
    path = run/'fit_origins.json'
    if not path.exists():
        return {}
    require(b.sha(path)==b.load_json(run/'manifest.json')['origins_sha256'], 'Fit index changed')
    result = b.load_json(path)
    for name, owner in result.items():
        require(Path(name).name==name and Path(owner).name==owner and owner.startswith(RUN.name)
                and owner!=run.name and not (run/'fits'/name).exists(), 'Invalid prior fit location')
        folder = locate(run,result,name)
        require((folder/'COMPLETE.json').exists() != (folder/'FAILED.json').exists(), 'Unfinished source fit')
    return result


def gate(cfg):
    BASE.mkdir(parents=True, exist_ok=True)
    used = sum(f.stat().st_size for f in BASE.rglob('*') if f.is_file())
    left = cfg['max_artifact_bytes']-used
    if left <= cfg['reserve_mib']*2**20 or shutil.disk_usage(BASE).free < left + cfg['volume_floor_gib']*b.GIB:
        raise b.ResourceStop('Insufficient volume or PT-b allowance')
    start = time.monotonic()
    while True:
        available = psutil.virtual_memory().available
        print(b.now(),'startup_available_bytes',available,'wait_sec',round(time.monotonic()-start,1),flush=True)
        if available >= cfg['startup_available_gib']*b.GIB:
            return available
        time.sleep(10)


def prepare(run, cfg, info, available, origin=None):
    approved = b.load_json(ACCEPTED)
    prior = Path(approved['directory'])
    old = b.load_json(prior/'manifest.json')
    data = b.load_json(prior/'data_manifest.json')
    require(all(info[k]==data[k] for k in info), 'Total export differs')
    for key in ('data_manifest.json','split_manifest.json','manifest.json'):
        require(b.sha(prior/key)==approved['input_sha256'][key], 'PT-a metadata drift')
    indices = b.load_json(prior/'split_manifest.json')
    for k,(tr,va) in enumerate(b.make_splits(4700)):
        require(tr.tolist()==indices[str(k)]['train'] and va.tolist()==indices[str(k)]['validation'],
                'Unapproved train or validation indices')
    sources = source_manifest()
    require(all(sources[name]==digest for name,digest in old['source_sha256'].items()), 'PT-a code changed')
    meta = dict(started_at=b.now(), run_id=run.name, approval_id=cfg['approval_id'],
                python=sys.version, executable=sys.executable, platform=platform.platform(),
                torch=torch.__version__, numpy=np.__version__, scipy=b.scipy.__version__, sklearn=b.sklearn.__version__,
                psutil=psutil.__version__,device='cpu',cuda=torch.version.cuda,source_sha256=sources,
                command=subprocess.list2cmdline([sys.executable,'-B','-X','utf8','-u']+sys.argv),
                startup_available_bytes=available,startup_free_bytes=shutil.disk_usage(BASE).free,
                accepted_pt_a_sha256=b.sha(ACCEPTED),git_commit=None,
                git_status=subprocess.run(['git','status','--short'],cwd=str(b.ROOT),capture_output=True,text=True).stdout)
    pt.check_environment(meta)
    require(all(meta[k]==old[k] for k in ['python','torch','numpy','scipy','sklearn']), 'Runtime drift')
    run.mkdir(exist_ok=False)
    (run/'fits').mkdir()
    matrix = b.tasks(cfg)
    b.write_json(run/'config.json',cfg)
    b.write_json(run/'tasks.json',matrix)
    for key in ('data_manifest.json','split_manifest.json'):
        shutil.copyfile(prior/key,run/key)
        require(b.sha(run/key)==approved['input_sha256'][key],'Split copy failed')
    meta['input_sha256']={name:b.sha(run/name) for name in pt.INPUTS}
    calls = [t['call_id'] for t in matrix if t['method']=='RankSim' and t['call_start']]
    require(len(set(calls))==15,'RankSim call count')
    if origin is None:
        b.save_torch(run/'rank_call_states.pt',{key:random.Random().getstate() for key in calls})
    else:
        old_meta=b.load_json(origin/'manifest.json')
        require(old_meta['source_sha256']==sources and old_meta['input_sha256']==meta['input_sha256'],
                'Resume source/inputs changed')
        shutil.copyfile(origin/'rank_call_states.pt',run/'rank_call_states.pt')
        require(b.sha(run/'rank_call_states.pt')==old_meta['rank_call_states_sha256'],'RankSim state drift')
    meta['rank_call_states_sha256']=b.sha(run/'rank_call_states.pt')
    for name,digest in sources.items():
        dest=run/'source_snapshot'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(b.ROOT/name,dest)
        require(b.sha(dest)==digest,'Snapshot mismatch')
    b.write_json(run/'manifest.json',meta)
    pt.verify_inputs(run,cfg)
    return meta


def capture_validation(model, *args, **kwargs):
    """Observe the existing four eval forwards without another iterator or RNG draw."""
    predictions = []
    def collect(module, inputs, outputs):
        if not module.training:
            predictions.append(outputs[0].detach().flatten().cpu().numpy().copy())
    handle = model.register_forward_hook(collect)
    try:
        row = b.epoch_step(model,*args,track_indices=True,**kwargs)
    finally:
        handle.remove()
    require([len(v) for v in predictions]==[256,256,256,172],'Unexpected validation forwards')
    pred = np.concatenate(predictions)
    require(pred.dtype==np.float32 and np.isfinite(pred).all(),'Unexpected validation data')
    return row,pred.tobytes()


def improve(values,best):
    return [m for m in b.METRICS if b.better(m,values[m],best.get(m,{}).get('value'))]


def free_slot(best):
    busy={item['checkpoint'] for item in best.values()}
    return next(name for name in SLOTS if name not in busy)


def retain(folder,task,row,best,model):
    """A write cannot change any file needed by the previous committed epoch."""
    changes=improve(row['validation'],best)
    row['retained']=None
    if not changes:
        return best
    path=folder/free_slot(best)
    state=model.state_dict()
    b.save_torch(path,dict(model=state,task=task,epoch=row['epoch'],validation=row['validation']))
    evidence=dict(checkpoint=path.name,sha256=b.sha(path),model_sha256=b.model_hash(state))
    row['retained']=evidence
    updated=best.copy()
    for m in changes:
        updated[m]=dict(evidence,epoch=row['epoch'],value=row['validation'][m])
    return updated


def append(path, data):
    with path.open('ab') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def commit(folder,task,row,prediction,best,model,opt,sched):
    require(len(prediction)==PRED_BYTES,'Incorrect validation record size')
    row['prediction_sha256']=hashlib.sha256(prediction).hexdigest()
    best=retain(folder,task,row,best,model)
    append(folder/'predictions.f32',prediction)
    append(folder/'epochs.jsonl',(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n').encode())
    # The atomically published snapshot is authoritative. Selection and progress are mirrors.
    b.save_torch(folder/'resume.pt',dict(model=model.state_dict(), optimizer=opt.state_dict(),
                 scheduler=sched.state_dict(),rng=b.get_rng(),task=task,epoch=row['epoch'],best=best,
                 journal_sha256=b.sha(folder/'epochs.jsonl'),predictions_sha256=b.sha(folder/'predictions.f32')))
    b.write_json(folder/'selection.json',best)
    return best


def audit_fit(directory,task,config,train_ids):
    rows=[json.loads(line) for line in (directory/'epochs.jsonl').read_text(encoding='utf8').splitlines()]
    require([r['epoch'] for r in rows]==list(range(1,config['epochs']+1)), 'Epoch journal differs')
    predictions=(directory/'predictions.f32').read_bytes()
    require(len(predictions)==len(rows)*PRED_BYTES,'Bad prediction count')
    val=np.arange(940*task['fold'],940*(task['fold']+1),dtype=np.int64)
    allowed=set(train_ids.tolist())
    require(allowed==set(range(4700))-set(val),'Wrong training fold')
    slots,best,previous={},{},None
    lr=task['lr']
    for row in rows:
        epoch=row['epoch']
        require(row['prediction_sha256']==hashlib.sha256(predictions[(epoch-1)*PRED_BYTES:epoch*PRED_BYTES]).hexdigest(),
                'Prediction fingerprint mismatch')
        for k in ('train','validation'):
            b.audit_metric_values(row['validation' if k=='validation' else 'train_metrics'], row[k+'_metric_reasons'])
            fb=row[k+'_metric_fallbacks']
            require(not fb or (fb['used'] and fb['dtype']=='float64' and fb['cast_before_subtract']
                    and fb['reason']=='nonfinite_float32_error_arithmetic'),'Invalid arithmetic fallback')
        if epoch in config['milestones']:
            lr*=config['gamma']
        phase=('representation' if epoch<=50 else 'mae_finetuning') if task['method']=='RNC' else task['method']
        missing=['fc.weight','fc.bias'] if phase=='representation' else []
        checks=row['numerical_checks']
        require(row['objective']==phase and row['optimizer_steps']==len(checks)==14 and row['lr_next']==lr
                and all(c['disconnected']==missing and math.isfinite(c['loss']) and c['gradient_finite']
                        and c['parameter_finite'] and c['prediction_finite'] for c in checks)
                and math.isfinite(row['train_loss']) and row['train_loss']==float(np.mean([c['loss'] for c in checks])),
                'Objective, steps or numerical evidence mismatch')
        require((not previous or previous==row['rng_start']) and row['rng_start']['torch']==row['rng_before']
                and row['rng_end']['torch']==row['rng_after'] and row['rng_start']['numpy']==row['rng_end']['numpy']
                and (task['method']=='RankSim' or row['rng_start']['python']==row['rng_end']['python']), 'RNG discontinuity')
        previous=row['rng_end']
        batches=np.asarray(row['batches'],dtype=np.int64)
        used=set(batches.ravel().tolist())
        require(batches.shape==(14,256) and len(used)==3584 and used<=allowed
                and b.array_hash(np.array(sorted(allowed-used),dtype=np.int64))==row['dropped_sha256']
                and row['validation_batches']==[256,256,256,172] and row['validation_order_sha256']==b.array_hash(val),
                'Batch or fold mismatch')
        changes=improve(row['validation'],best)
        evidence=row['retained']
        require(bool(changes)==(evidence is not None),'Invalid improvement record')
        if changes:
            name=free_slot(best)
            require(evidence['checkpoint']==name,'Committed winner was put at risk')
            slots[name]=row
            for m in changes:
                best[m]=dict(evidence,epoch=epoch,value=row['validation'][m])
    require(best==b.load_json(directory/'selection.json'),'Selection differs from journal')
    require(set(slots)=={p.name for p in directory.glob('slot_*.pt')},'Slot inventory differs')
    for name,row in slots.items():
        path=directory/name
        require(b.sha(path)==row['retained']['sha256'],'Slot file changed')
        saved=torch.load(str(path),map_location='cpu')
        require(saved['task']==task and saved['epoch']==row['epoch'] and saved['validation']==row['validation']
                and b.model_hash(saved['model'])==row['retained']['model_sha256'],'Slot contents differ')
    cp=torch.load(str(directory/'resume.pt'),map_location='cpu')
    require(cp['task']==task and cp['best']==best and cp['epoch']==config['epochs']
            and cp['journal_sha256']==b.sha(directory/'epochs.jsonl') and rng_hashes(cp['rng'])==previous
            and cp['predictions_sha256']==b.sha(directory/'predictions.f32')
            and cp['scheduler']['last_epoch']==len(rows) and cp['optimizer']['param_groups'][0]['lr']==lr,
            'Recovery and journal differ')
    return dict(task=task,epochs=len(rows),optimizer_steps=14*len(rows),selection=best,
                journal_sha256=cp['journal_sha256'],predictions_sha256=cp['predictions_sha256'],
                resume_sha256=b.sha(directory/'resume.pt'))


def audit_failed(directory,task,config,train_ids):
    record=b.load_json(directory/'FAILED.json')
    require(record['task']==task and record['attempted_epoch']==record['valid_epochs']+1,'Failure identity mismatch')
    for key,name in [('failure_state','failure_state.pt'),('rng_after_failure','rng_after_failure.pt'),
                     ('journal','epochs.jsonl'),('predictions','predictions.f32')]:
        require(b.sha(directory/name)==record[key+'_sha256'],'Corrupted failure evidence: '+key)
    if record['valid_epochs']:
        audited=audit_fit(directory,task,dict(config,epochs=record['valid_epochs']),train_ids)
        require(audited==record['eligible_audit'] and audited['selection']==record['selection'],'Invalid eligible prefix')
    else:
        require(not record['selection'] and not b.load_json(directory/'selection.json') and
                not any((directory/k).stat().st_size for k in ('epochs.jsonl','predictions.f32')) and
                not list(directory.glob('slot_*.pt')), 'A zero-epoch failure cannot provide candidates')
    state=torch.load(str(directory/'rng_after_failure.pt'),map_location='cpu')
    require(rng_hashes(state)==record['rng_correction']['final_rng'],'Failure RNG mismatch')
    return record
