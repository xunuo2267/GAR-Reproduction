"""Write a post-event record for the identified PM-b process exit. No training."""
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import pm_sequence as seq


BASE = seq.ROOT/'results/A/PM-b/paper5'
FIRST = BASE/'pm_b_d011_r000'
CHECKED = '2026-12-19T19:21:42.473142+08:00'
HASHES = {
    'progress.json':'1abd8f4eb8d2a0735259487f2f6ed8c2e8bb21169ad5586207cd3cc2541e875d',
    'manifest.json':'e9b80e6f4fbbcb6860874f255e24bb320d363465b8c45594a8763067ea74f96b',
    'timing.jsonl':'156ac19a018af00e31fcf7ac1be9ee11b7cc7ec5f28a8be66adf8f55d2eb1269',
    'rank_call_states.pt':'4d74f534b984600a84f9c16662d627b77c958583bc5182112e20f683a4fb5f30'}


def verify_exit(origin,inc):
    seq.require(origin==FIRST and inc['type']=='ExternalInterruption' and inc['post_event_report']
                and inc['review_sha256']==seq.digest(Path(__file__)) and inc['exact_exit_time'] is None
                and inc['sha256']==HASHES and all(seq.digest(origin/f)==h for f,h in HASHES.items()),
                'Unrecognized post-event record')
    cursor=seq.read(origin/'progress.json')
    folder=origin/'fits'/cursor['task']['task_id']
    guard=math.ceil((datetime.fromisoformat(CHECKED)-datetime.fromisoformat(cursor['updated_at'])).total_seconds())
    seq.require(inc['progress_sha256']==HASHES['progress.json'] and inc['observed_absent_at']==CHECKED
                and inc['measured_seconds']==cursor['elapsed_seconds'] and guard==inc['clock_guard_seconds']==165
                and cursor['elapsed_seconds']+guard==inc['elapsed_seconds'] and inc['task']==cursor['task']
                and inc['processed_fits']==cursor['processed_fits']==793 and inc['epoch']==cursor['epoch']==90
                and seq.digest(folder/'resume.pt')==cursor['resume_sha256']==inc['resume_sha256']
                and all(not (origin/f).exists() for f in ('CLOCK.json','COMPLETE.json','failure_state.pt'))
                and not list(folder.glob('*.tmp')) and not (folder/'FAILED.json').exists()
                and not (folder/'COMPLETE.json').exists(), 'Unverified origin or recovery cursor')
    return guard


def inspect():
    import torch
    from experiments.run_pt_b import checkpoint
    from src import pm_batch as pm, ccs_batch as b, pt_batch as pt, pt_b_batch as pb
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cfg=pm.config_frozen('PM-b')
    pt.verify_inputs(FIRST,cfg)
    meta=seq.read(FIRST/'manifest.json')
    seq.require(meta['source_sha256']==pm.source_manifest() and meta['predecessor_sha256']==pm.predecessor('PM-b')
                and cfg==seq.read(FIRST/'config.json') and not pm.origins(FIRST),'Source or batch mismatch')
    matrix=b.tasks(cfg)
    progress=seq.read(FIRST/'progress.json')
    times=[json.loads(s) for s in (FIRST/'timing.jsonl').read_text().splitlines()]
    n=len(times)
    seq.require(n==793 and {p.name for p in (FIRST/'fits').iterdir()}=={t['task_id'] for t in matrix[:n+1]},
                'Unexpected fit inventory')
    inc=dict(status='stopped',type='ExternalInterruption',post_event_report=True,exact_exit_time=None,
             message='Worker and supervisor absent. No in-process incident. Cause unknown.',
             observed_absent_at=CHECKED,measured_seconds=progress['elapsed_seconds'],clock_guard_seconds=165,
             elapsed_seconds=progress['elapsed_seconds']+165,sha256=HASHES,progress_sha256=HASHES['progress.json'],
             min_available_bytes=min(t['min_available'] for t in times),peak_rss_bytes=max(t['peak_rss'] for t in times),
             resource_scope='Samples through fit 793 only',review_sha256=seq.digest(Path(__file__)),
             **{key:progress[key] for key in ('task','epoch','resume_sha256','completed_fits','failed_fits','processed_fits')})
    verify_exit(FIRST,inc)
    splits=b.make_splits(4700)
    task=matrix[n]
    cp=checkpoint(FIRST/'fits'/task['task_id'],task,cfg,splits[task['fold']][0],progress)
    inc['model_sha256']=b.model_hash(cp['model'])
    failed=0
    for i,t in enumerate(matrix[:n]):
        folder=FIRST/'fits'/t['task_id']
        fail=(folder/'FAILED.json').exists()
        check=pb.audit_failed if fail else pb.audit_fit
        result=check(folder,t,cfg,splits[t['fold']][0])
        seq.require(result==seq.read(folder/('FAILED.json' if fail else 'COMPLETE.json')) and
                    times[i]['task_id']==t['task_id'] and times[i]['full']!=fail,'Prior fit mismatch')
        failed+=int(fail)
    seq.require(n-failed==inc['completed_fits'] and failed==inc['failed_fits'],'Count mismatch')
    verify_exit(FIRST,inc)
    inc['recorded_at']=seq.stamp()
    with (FIRST/'INCIDENT.json').open('x',encoding='utf8') as stream:
        json.dump(inc,stream,indent=2,allow_nan=False)
    print(inc['recorded_at'],n,failed,inc['clock_guard_seconds'],seq.digest(FIRST/'INCIDENT.json'))


if __name__ == "__main__":
    raise SystemExit("Historical exit review only. No local incident can be recorded by this release.")
