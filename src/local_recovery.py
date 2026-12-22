"""PM-b extension of D-011 lineage verification for the reviewed r000 exit."""
import hashlib
import os
from pathlib import Path

import torch
from experiments.review_pm_exit import FIRST, verify_exit
from src import ccs_batch as b, pm_clock
from src.ccs_rng_failure import rng_hashes
from src.pm_batch import LOW, base, segment, origins
from src.pt_b_batch import require


import math
from datetime import datetime
from src.runtime_guard import GIB, PRESSURE
from src.pm_recovery import verify_source, recovery_sources

POLICY='configs/local_jobs/PM-b.json'


def runtime_sources():
    return {n:b.sha(b.ROOT/n) for n in (POLICY,'experiments/local_supervisor.py',
            'experiments/run_local_pm.py','src/local_recovery.py','src/runtime_guard.py')}


def check_pressure(incident):
    if incident['message']==LOW:
        return incident['min_available_bytes']<2*GIB
    if incident['message']!=PRESSURE:
        return False
    p=b.load_json(b.ROOT/POLICY)
    sample=incident['resource_sample']
    a=sample['available_bytes']/GIB
    free=sample['commit_free_bytes']/GIB
    return dict(critical_physical=a<p['critical_available_gib'],
                critical_commit=free<p['critical_commit_free_gib'],
                sustained_physical=a<p['stop_gib'] and sample['low_seconds']>=p['low_seconds'],
                paging_pressure=sample['page_avg']>=p['page_limit_sec'] and (a<1.5 or free<2),
                no_page_counter=not sample['paging_valid'] and a<2).get(sample['cause'],False)


def check_exit(origin,incident):
    if origin==FIRST:
        return verify_exit(origin,incident)
    cursor=b.load_json(origin/'progress.json')
    gap=(datetime.fromisoformat(incident['observed_absent_at'])-datetime.fromisoformat(cursor['updated_at'])).total_seconds()
    guard=math.ceil(gap)
    require(incident['type']=='ExternalInterruption' and incident['post_event_report']
            and incident['task']==cursor['task'] and cursor['processed_fits']==incident['processed_fits']
            and guard>=0 and guard==incident['clock_guard_seconds']
            and cursor['elapsed_seconds']+guard==incident['elapsed_seconds']
            and all(b.sha(origin/k)==v for k,v in incident['sha256'].items())
            and incident['progress_sha256']==b.sha(origin/'progress.json'), 'External interruption drift')
    return guard


def check_lineage(run, tasks):
    """Check each imported prefix, including a candidate resumed more than once."""
    batch = run.parent.parent.name
    require(batch=='PM-b' and run.parent==FIRST.parent, 'Wrong recovery batch')
    directory = base(batch)
    first = segment(batch, 0)
    history, visited = [], set()
    current = run
    while current != first:
        require(current not in visited and current.parent == directory, 'Invalid continuation chain')
        visited.add(current)
        meta = b.load_json(current / 'manifest.json')
        link = current / 'RESUME_LINEAGE.json'
        require(b.sha(link) == meta['lineage_sha256'], 'Modified continuation record')
        lineage = b.load_json(link)
        origin = Path(lineage['origin']).resolve()
        require(origin.parent == directory and origin == segment(batch, int(current.name.split('_r')[-1])-1), 'Invalid segment origin')
        prior = b.load_json(origin / 'manifest.json')
        require(pm_clock.sources_match(origin,prior['source_sha256'],meta['source_sha256'])
              and all(prior[k] == meta[k] for k in ('input_sha256', 'rank_call_states_sha256'))
              and b.sha(origin / 'rank_call_states.pt') == meta['rank_call_states_sha256'],
              'Incompatible archived segment')
        require(b.sha(origin / 'INCIDENT.json') == lineage['incident_sha256'], 'Incident fingerprint differs')
        incident = b.load_json(origin / 'INCIDENT.json')
        guard = incident.get('clock_guard_seconds', 0)
        special = incident['type']=='ExternalInterruption'
        if special:
            require(check_exit(origin,incident)==guard and (lineage['partial'] is None or
                    lineage['partial']==b.load_json(origin/'progress.json')),
                    'PM-b external recovery mismatch')
        else:
            require(incident['type']=='ResourceStop' and guard==0 and check_pressure(incident), 'Unexpected incident')
        count = lineage['carried_tasks']
        require(incident['processed_fits'] == count and 0 <= count <= len(tasks) and
              pm_clock.charge(origin,incident)==lineage['carried_seconds'], 'Inconsistent carried budget or count')
        old = origins(origin)
        prefix = {t['task_id']: old.get(t['task_id'], origin.name) for t in tasks[:count]}
        require(origins(current) == prefix, 'Archived fit owner or prefix changed')
        for relative, digest in lineage['copied'].items():
            original = (origin / relative).resolve()
            require(origin in original.parents and b.sha(original) == digest, 'Changed continuation source')
            # Mutable slot, resume and selection files can advance after import.
            # Logs must retain every byte of their original committed prefixes.
            if original.name in ('epochs.jsonl', 'predictions.f32', 'timing.jsonl'):
                with (current / relative).open('rb') as stream:
                    carried = stream.read(original.stat().st_size)
                require(hashlib.sha256(carried).hexdigest() == digest, 'Changed imported prefix: ' + relative)
            elif original.name in ('initial.pt', 'task.json') or original.name.startswith('FIRST_COMPLETE_'):
                require(b.sha(current / relative) == digest, 'Changed imported immutable file: ' + relative)
        partial = lineage['partial']
        if partial and partial.get('replay'):
            folder = origin / 'fits' / tasks[count]['task_id']
            restored = b.load_json(current / 'RESTORED.json')
            require(partial == b.load_json(origin/'progress.json') and restored['partial'] == partial
                    and b.sha(folder/'failure_state.pt') == partial['failure_state_sha256']
                    and b.sha(folder/'PENDING.json') == partial['pending_sha256'], 'Replay input drift')
        elif partial:
            task = tasks[count]
            folder = origin / 'fits' / task['task_id']
            require(partial['task'] == task and partial == b.load_json(origin / 'progress.json')
                  and b.sha(folder / 'resume.pt') == partial['resume_sha256'], 'Partial fit identity changed')
            restored = b.load_json(current / 'RESTORED.json')
            cp = torch.load(str(folder / 'resume.pt'), map_location='cpu')
            require(restored['task'] == task and restored['epoch'] == cp['epoch'] == partial['epoch']
                  and restored['next_epoch'] == cp['epoch'] + 1 and restored['rng'] == rng_hashes(cp['rng'])
                  and restored['resume_sha256'] == partial['resume_sha256']
                  and restored['model_sha256'] == b.model_hash(cp['model']), 'Restored state mismatch')
        history.append(dict(segment=current.name, origin=origin.name, carried_tasks=count,
                            kind=incident['type'], clock_guard_seconds=guard,
                            message=incident['message'],excluded_seconds=0,
                            carried_seconds=lineage['carried_seconds'], lineage_sha256=meta['lineage_sha256'],
                            incident_sha256=lineage['incident_sha256'],
                            resumed_epoch=partial['epoch'] + 1 if partial else None))
        current = origin
    require(not origins(current), 'Unexpected owner index in initial run')
    for node in [run]+[directory/item['origin'] for item in history]:
        if node==first:
            verify_exit(node,b.load_json(node/'INCIDENT.json'))
        else:
            verify_source(node)
            meta=b.load_json(node/'manifest.json')
            if 'runtime_sha256' in meta:
                require(meta['runtime_sha256']==runtime_sources() and all(
                        b.sha(node/'source_snapshot'/k)==v for k,v in meta['runtime_sha256'].items()),
                        'Runtime source drift')
            if (node/'INCIDENT.json').is_file():
                inc=b.load_json(node/'INCIDENT.json')
                if inc['type']=='ExternalInterruption':
                    check_exit(node,inc)
                    continue
            carried = b.load_json(node/'RESUME_LINEAGE.json')['carried_seconds'] if node!=first else 0
            marker = node/('INCIDENT.json' if (node/'INCIDENT.json').exists() else 'COMPLETE.json')
            proof = b.load_json(node/'CLOCK.json')
            require(proof['paired']==(batch=='PM-b' and os.name=='nt'), 'Unexpected clock policy')
            excluded=pm_clock.verify(proof,carried,b.load_json(marker)['elapsed_seconds'])
            if node!=run:
                link=next(step for step in history if step['origin']==node.name)
                link.update(excluded_seconds=excluded,clock_sha256=b.sha(node/'CLOCK.json'))
    return list(reversed(history))
