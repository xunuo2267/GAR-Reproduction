"""Start one reviewed PT-a segment. No automatic restart on another incident."""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_pt_a import config_frozen
from experiments.verify_ccs_selection import check
from src import ccs_batch as b, pt_batch as pt
from src.pt_locations import origins, locate


def verify(target):
    lineage = b.load_json(target/'RESUME_LINEAGE.json')
    review = pt.BASE/lineage['inventory_file']
    check(b.sha(review)==lineage['review_sha256'], 'Review changed')
    record = b.load_json(review)
    origin = Path(record['origin'])
    restored = b.load_json(target/'RESTORED.json')
    check(restored['task']==record['task'] and restored['next_epoch']==record['next_epoch'] and
          restored['resume_sha256']==record['checkpoint_sha256'] and
          restored['model_sha256']==record['model_sha256'], 'Restored checkpoint differs')
    archived = origins(target)
    task_id = record['task']['task_id']
    prefix = 'fits/'+task_id+'/'
    for name,value in record['inventory'].items():
        src = origin/name
        check(b.sha(src)==value, 'Original changed: '+name)
        if name in ['timing.jsonl',prefix+'epochs.jsonl']:
            check((target/name).read_bytes().startswith(src.read_bytes()), 'Copied journal differs')
        elif name.startswith(prefix) and name not in [prefix+'resume.pt', prefix+'selection.json']:
            check(b.sha(target/name)==value,'Copied evidence changed')
        elif name.startswith('fits/') and not name.startswith(prefix):
            check(archived[Path(name).parts[1]]==origin.name,'Terminal reference changed')
    check(b.load_json(target/'manifest.json')['lineage_sha256']==b.sha(target/'RESUME_LINEAGE.json'),
          'Lineage changed')
    print(b.now(), 'verified predecessor', origin.name, 'resume epoch', restored['next_epoch'],
          'files',len(record['inventory']),flush=True)


def stage(number,review_digest):
    cfg = config_frozen()
    root = pt.RUN.name
    target = pt.BASE/(root+'_r'+str(number))
    origin = pt.BASE/(root+'_r'+str(number-1))
    index = pt.BASE/('review_%d.json'%number)
    check(number>=2 and not target.exists() and b.sha(index)==review_digest,'Invalid target or review')
    record = b.load_json(index)
    check(record['checks_passed'] and record['origin']==str(origin) and
          record['incident_sha256']==b.sha(origin/'INCIDENT.json'), 'Memory stop not reviewed')
    inc = b.load_json(origin/'INCIDENT.json')
    n = inc['processed_fits']
    tasks = b.tasks(cfg)
    check(inc['type']=='ResourceStop' and inc['message']=='Available memory below 2.0 GiB'
          and record['elapsed_seconds']==inc['elapsed_seconds']<cfg['max_training_seconds']
          and record['task']==tasks[n]==inc['task'], 'Recovery scope differs')
    rng = b.load_json(pt.BASE/'rng_selfcheck_02.json')
    check(rng['status']=='passed' and all(b.sha(b.ROOT/p)==v for p,v in rng['sha256'].items()),
          'Stale random path test')
    before = b.load_json(origin/'manifest.json')
    pt.verify_inputs(origin,cfg)
    current = pt.source_manifest()
    changes = sorted(p for p in current if current[p]!=before['source_sha256'].get(p))
    permitted = {'src/pt_locations.py','src/ccs_batch.py','src/pt_batch.py','tests/test_pt_batch.py'}
    check(set(changes) <= (permitted if number==2 else set()), 'Unexpected source drift')
    for name,digest in record['inventory'].items():
        check(b.sha(origin/name)==digest, 'Reviewed source changed: '+name)
    used=sum(p.stat().st_size for p in pt.BASE.rglob('*') if p.is_file())
    check(used+128*2**20 < cfg['max_artifact_bytes'] and
          shutil.disk_usage(pt.BASE).free >= cfg['max_artifact_bytes']-used+16*b.GIB, 'Disk requirement')
    x,y,info = pt.load_development(cfg)
    b.prepare(target,cfg,x,y,info)
    meta = b.load_json(target/'manifest.json')
    check(meta['input_sha256']==before['input_sha256'], 'Plan, development or split drift')
    previous = origins(origin)
    archived = {t['task_id']:locate(origin,previous,t['task_id']).parent.parent.name for t in tasks[:n]}
    b.write_json(target/'fit_origins.json',archived)
    prefix = 'fits/'+tasks[n]['task_id']+'/'
    for name,digest in record['inventory'].items():
        if (name.startswith(prefix) or name.startswith('FIRST_') or name.startswith('budget_')
                or name=='timing.jsonl'):
            dest = target/name
            check(not dest.exists(), 'Refusing overwrite')
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(origin/name,dest)
            check(b.sha(dest)==digest, 'Invalid copied prefix')
    cursor = b.load_json(origin/'progress.json')
    check(cursor['epoch']==record['committed_epoch'] and cursor['resume_sha256']==record['checkpoint_sha256']
          and cursor['processed_fits']==n, 'Prior cursor mismatch')
    cursor.update(elapsed_seconds=inc['elapsed_seconds'],status='reviewed_memory_stop')
    b.write_json(target/'progress.json',cursor)
    lineage = dict(origin=str(origin),review_sha256=review_digest,inventory_file=index.name,
                   carried_seconds=inc['elapsed_seconds'],carried_tasks=n,task=tasks[n],
                   next_epoch=record['next_epoch'],resume_sha256=record['checkpoint_sha256'],
                   changes=changes,original_manifest_sha256=b.sha(origin/'manifest.json'),
                   recovery_code_sha256=b.sha(Path(__file__)),copied_at=b.now())
    b.write_json(target/'RESUME_LINEAGE.json',lineage)
    meta.update(lineage_sha256=b.sha(target/'RESUME_LINEAGE.json'),origins_sha256=b.sha(target/'fit_origins.json'),
                startup_note='Preparation sample only. See console for post-import memory gate.')
    b.write_json(target/'manifest.json',meta)
    check(origins(target)==archived, 'Invalid owner inventory')
    print(b.now(),json.dumps(lineage),flush=True)
    return target,cfg


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('number',type=int)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--review-sha256')
    group.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    if args.verify_only:
        verify(pt.BASE/(pt.RUN.name+'_r'+str(args.number)))
    else:
        # The sole permitted target is a fresh, signed sibling of this incident.
        target,config=stage(args.number,args.review_sha256)
        pt.RUN=target
        b.run_batch(target,config,resume=True)
