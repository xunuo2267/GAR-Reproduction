"""Isolated D-009 continuation after explicit review of the 13:42 memory stop."""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_pt_a import config_frozen
from experiments.verify_ccs_selection import check
from src import ccs_batch as b, pt_batch as pt

ORIGIN = pt.RUN
TARGET = pt.BASE / 'pt_20261215_d009_r1'
REVIEW = pt.BASE / 'review_1.json'
REVIEW_HASH = 'a89968825b4b5bdeeb04749add7220e4d7982b588b70cc885ae521c21be23ff0'
HISTORY = ('INCIDENT.json', 'STOP_CURSOR.json', 'STATUS.json', 'failure_state.pt', 'progress.json',
           'manifest.json')


def verified_origin():
    cfg = config_frozen()
    check(b.sha(REVIEW)==REVIEW_HASH, 'Wrong recovery review')
    decision = b.load_json(REVIEW)
    check(decision['checks_passed'] and decision['origin']==str(ORIGIN) and
          decision['script_sha256']==b.sha(b.ROOT/'experiments/review_pt_stop.py') and
          decision['next_epoch']==17 and decision['task']==b.tasks(cfg)[180], 'Review mismatch')
    manifest = b.load_json(ORIGIN/'manifest.json')
    check(manifest['source_sha256']==pt.source_manifest(), 'Frozen code changed')
    check(b.load_json(ORIGIN/'config.json')==cfg and b.load_json(ORIGIN/'tasks.json')==b.tasks(cfg),
          'Plan changed')
    pt.verify_inputs(ORIGIN,cfg)
    pt.load_development(cfg)
    check(b.load_json(ORIGIN/'INCIDENT.json')['elapsed_seconds']==decision['elapsed_seconds'],
          'Cumulative clock changed')
    return cfg,decision


def stage():
    cfg,report=verified_origin()
    check(not TARGET.exists(), 'Recovery target already exists')
    used=sum(p.stat().st_size for p in pt.BASE.rglob('*') if p.is_file())
    check(2*used+64*2**20<cfg['max_artifact_bytes'] and
          shutil.disk_usage(pt.BASE).free>cfg['max_artifact_bytes']-used+16*b.GIB, 'Recovery space')
    TARGET.mkdir()
    for name,expected in report['inventory'].items():
        path=ORIGIN/name
        check(b.sha(path)==expected,'Reviewed file changed: '+name)
        if name in HISTORY:
            continue
        dest=TARGET/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
        check(b.sha(dest)==expected,'Recovery copy differs: '+name)
    prior=b.load_json(ORIGIN/'progress.json')
    prior.update(elapsed_seconds=report['elapsed_seconds'],status='reviewed_memory_stop')
    b.write_json(TARGET/'progress.json',prior)
    manifest=b.load_json(ORIGIN/'manifest.json')
    lineage=dict(origin=str(ORIGIN), incident_sha256=report['incident_sha256'], review_sha256=REVIEW_HASH,
                 resume_sha256=report['checkpoint_sha256'], next_epoch=17, carried_seconds=report['elapsed_seconds'],
                 completed=168, failed=12, carried_epochs=16832, cumulative_root=str(pt.BASE),
                 recovery_code_sha256=b.sha(Path(__file__)), copied_at=b.now(),
                 original_manifest_sha256=b.sha(ORIGIN/'manifest.json'), inventory_file=REVIEW.name,
                 progress_sha256=b.sha(TARGET/'progress.json'))
    b.write_json(TARGET/'RESUME_LINEAGE.json',lineage)
    manifest.update(run_id=TARGET.name, original_command=manifest['command'],
                    command=str(Path(sys.executable))+' -B -X utf8 -u experiments/resume_pt_a.py continue-reviewed',
                    original_start=manifest['started_at'], recovery_lineage_sha256=b.sha(TARGET/'RESUME_LINEAGE.json'))
    b.write_json(TARGET/'manifest.json',manifest)
    print(json.dumps(lineage))


def verify_copies(report,after=False):
    lineage=b.load_json(TARGET/'RESUME_LINEAGE.json')
    check(lineage['review_sha256']==REVIEW_HASH and lineage['recovery_code_sha256']==b.sha(Path(__file__))
          and b.load_json(TARGET/'manifest.json')['recovery_lineage_sha256']==b.sha(TARGET/'RESUME_LINEAGE.json'),
          'Invalid lineage')
    if not after:
        check(b.sha(TARGET/'progress.json')==lineage['progress_sha256'],'Recovery already used or altered')
    else:
        restored=b.load_json(TARGET/'RESTORED.json')
        check(restored['task']==report['task'] and restored['next_epoch']==17 and
              restored['resume_sha256']==report['checkpoint_sha256'] and
              restored['model_sha256']==report['model_sha256'], 'Incorrect restoration')
    partial='fits/'+report['task']['task_id']+'/'
    for name,digest in report['inventory'].items():
        if name in HISTORY:
            check(b.sha(ORIGIN/name)==digest,'Incident metadata changed')
            continue
        if after and (name=='timing.jsonl' or name==partial+'epochs.jsonl'):
            old=(ORIGIN/name).read_bytes()
            check(b.sha(ORIGIN/name)==digest and (TARGET/name).read_bytes().startswith(old), 'Journal prefix changed')
        elif after and name in (partial+'resume.pt',partial+'selection.json'):
            check(b.sha(ORIGIN/name)==digest, 'Recovery originals changed')
        else:
            check(b.sha(TARGET/name)==digest, 'Recovery copy differs: '+name)
    print(b.now(), 'verified', len(report['inventory']), 'inventory positions, after =',after,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['stage','continue-reviewed','verify-prefix'])
    mode=parser.parse_args().mode
    if mode=='stage':
        stage()
        return
    cfg,report=verified_origin()
    verify_copies(report,after=mode=='verify-prefix')
    if mode=='continue-reviewed':
        # Bind the reviewed sibling as the sole allowed run in this process.
        # Same sampler, checkpoint checks, clock, RAM and disk gates as D-009.
        pt.RUN=TARGET
        b.run_batch(TARGET,cfg,resume=True)


if __name__=='__main__':
    main()
