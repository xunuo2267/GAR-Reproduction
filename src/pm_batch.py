"""Frozen D-011 Motor protocol, storage and recovery checks."""
import hashlib
import json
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

from src import pt_b_batch as pb
from src import pm_clock
from src.pt_b_batch import require
from src.pt_b_objectives import Objective as SixObjective


LIMITS = {'PM-a': (28800, 6, 675), 'PM-b': (108000, 12, 1350)}
ACCEPTED = pb.BASE / 'nine_audit/SELECTION_AUDIT.json'
TOTAL_SHA = '6ed6119ad7c7e029daae05b32ccdad8114a0ade8936b014996e847891011c8ff'
EXPORT_SHA = 'f7b6bc81605d7fb06344edfe21f221aae8a534750cfee6e928fa7bf0a67f27c0'
LOW = 'Available memory below 2.0 GiB'


def base(batch):
    require(batch in LIMITS, 'Unexpected batch')
    return b.ROOT / 'results/A' / batch / 'paper5'


def segment(batch, number):
    return base(batch) / ('pm_%s_d011_r%03d' % (batch[-1], number))


def config_frozen(batch):
    seconds, gib, n = LIMITS[batch]
    from src.release_pins import export_pin, pinned
    total = b.load_json(ACCEPTED)
    digest = pinned(ACCEPTED)
    require(total['checks_passed'] and total['verified_positions'] == 180 and not total['missing']
            and not total['test_arrays_accessed'] and not total['test_evaluated']
            and all(b.sha(ACCEPTED.parent / name) == value for name, value in total['output_sha256'].items()),
            'Total gate failed')
    six = pb.config_frozen()
    require(b.sha(pt.CONFIG) == 'fa66768bcfef78bbbd3b781b3f11d0264e2b9edc5a9989ebd53f10b14661247e', 'PT-a drift')
    expected = b.load_json(pt.CONFIG) if batch == 'PM-a' else six.copy()
    expected.pop('accepted_pt_a_sha256', None)
    expected.update(approval_id='D-011', continuation_approval_id='D-011', batch=batch,
                    max_training_seconds=seconds, max_artifact_bytes=gib*b.GIB,
                    dataset='parkinson-motor', target_index=0, unit='Motor UPDRS points',
                    preprocessing=six['preprocessing'].replace('Raw Total','Raw Motor'),
                    checkpoint_policy=six['checkpoint_policy'], checkpoint_slots=5,
                    development_sha256=EXPORT_SHA, accepted_total_sha256=TOTAL_SHA)
    cfg = b.load_json(b.ROOT / 'configs' / (batch.lower().replace('-', '_') + '.json'))
    require(cfg == expected and len(b.tasks(cfg)) == n, 'Unapproved Motor configuration')
    return dict(cfg, development_sha256=export_pin("PM"), accepted_total_sha256=digest)


def predecessor(batch):
    if batch == 'PM-a':
        from src.release_pins import pinned
        return pinned(ACCEPTED)
    from src.release_pins import export_pin
    path = base('PM-a') / 'audit/RUN_AUDIT.json'
    result = b.load_json(path)
    run = Path(result['directory']).resolve()
    require(run.parent == base('PM-a') and result['checks_passed'] and result['planned'] == 675
            and result['unrun'] == result['interrupted'] == 0 and result['verified_positions'] == 60
            and result['development_sha256'] == export_pin('PM') and not result['test_evaluated']
            and not result['test_arrays_accessed'] and result['checkpoint_max_abs_diff'] == 0,
            'Incomplete PM-a audit')
    for directory, key in ((run,'input_sha256'), (path.parent,'output_sha256')):
        require(all(b.sha(directory/name) == sha for name, sha in result[key].items()), 'PM-a audit drift')
    require(b.load_json(run/'config.json') == config_frozen('PM-a') and
            b.load_json(run/'manifest.json')['source_sha256'] == source_manifest(), 'PM-a protocol changed')
    return b.sha(path)


def source_manifest():
    files = ('configs/pm_a.json','configs/pm_b.json','src/pm_batch.py','src/pm_data.py',
             'experiments/run_pm.py','experiments/pm_sequence.py','experiments/prepare_pm.py',
             'tests/test_pm.py','tests/test_pm_data.py','src/pm_clock.py','tests/test_pm_clock.py')
    return dict(pb.source_manifest(), **{name:b.sha(b.ROOT/name) for name in files})


def build_model(cfg):
    require(cfg['dataset'] == 'parkinson-motor' and cfg['model'] == [19,128,256,128,64,1],
            'Unexpected Motor network')
    return b.MLP(input_dim=19, hidden_sizes=(128,256,128,64), num_classes=1)


class Objective(SixObjective):
    """Also record feature, gradient and RNG evidence for the first three methods."""
    def __init__(self, method, parameter):
        if method in b.SIX:
            super().__init__(method, parameter)
        else:
            self.method, self.parameter = method, parameter
            self.base = (b.GAR(alpha=parameter, device='cpu') if method == 'GAR'
                         else {'MAE': torch.nn.L1Loss, 'MSE': torch.nn.MSELoss}[method]())


class Budget(b.Budget):
    def __init__(self,run,config,elapsed=0):
        super().__init__(run,config,elapsed)
        self.clock=pm_clock.Clock(config['batch'],self.start,elapsed)

    def seconds(self):
        return self.clock.seconds()

    def check(self, disk=False):
        available = psutil.virtual_memory().available
        self.min_available = min(self.min_available, available)
        if available < self.config['stop_available_gib'] * b.GIB:
            self.low.set()
        if self.seconds() >= self.config['max_training_seconds']:
            raise b.ResourceStop('Training time budget exhausted')
        if disk:
            reserve = self.config['reserve_mib'] * 2**20
            if (self.size() + reserve >= self.config['max_artifact_bytes']
                    or shutil.disk_usage(self.run).free < self.config['volume_floor_gib']*b.GIB + reserve):
                raise b.ResourceStop('Insufficient artifact allowance or volume space')
        if self.low.is_set():
            raise b.ResourceStop(LOW)


def origins(run):
    path = run/'fit_origins.json'
    if not path.exists():
        return {}
    require(b.sha(path)==b.load_json(run/'manifest.json')['origins_sha256'], 'Fit index changed')
    result = b.load_json(path)
    batch = run.parent.parent.name
    allowed = {segment(batch,i).name for i in range(int(run.name.split('_r')[-1]))}
    for name, owner in result.items():
        require(Path(name).name==name and owner in allowed and not (run/'fits'/name).exists(),
                'Invalid prior fit location')
        folder = locate(run,result,name)
        require((folder/'COMPLETE.json').exists() != (folder/'FAILED.json').exists(), 'Unfinished source fit')
    return result


def gate(cfg):
    directory = base(cfg['batch'])
    directory.mkdir(parents=True, exist_ok=True)
    used = sum(f.stat().st_size for f in directory.rglob('*') if f.is_file())
    left = cfg['max_artifact_bytes']-used
    if left <= cfg['reserve_mib']*2**20 or shutil.disk_usage(directory).free < left + cfg['volume_floor_gib']*b.GIB:
        raise b.ResourceStop('Insufficient volume or Motor allowance')
    start = time.monotonic()
    while True:
        available = psutil.virtual_memory().available
        print(b.now(),'startup_available_bytes',available,'wait_sec',round(time.monotonic()-start,1),flush=True)
        if available >= cfg['startup_available_gib']*b.GIB:
            return available
        time.sleep(10)


def prepare(run, cfg, x, info, available, origin=None):
    approved = b.load_json(ACCEPTED)['inputs'][1]
    prior = b.ROOT / approved['directory']
    for name in ('manifest.json', 'split_manifest.json', 'data_manifest.json'):
        require(b.sha(prior/name) == approved['input_sha256'][name], 'Total input changed')
    old = b.load_json(prior/'manifest.json')
    data = b.load_json(prior/'data_manifest.json')
    require(all(info[k]==data[k] for k in ('x_sha256','ids_sha256','validation_ids_sha256'))
            and info['y_sha256'] != data['y_sha256'], 'Unexpected target or input mismatch')
    info['duplicate_development_feature_rows'] = len(x)-len(np.unique(x,axis=0))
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
                startup_available_bytes=available,startup_free_bytes=shutil.disk_usage(run.parent).free,
                accepted_total_sha256=cfg['accepted_total_sha256'], predecessor_sha256=predecessor(cfg["batch"]),git_commit=None,
                git_status=subprocess.run(['git','status','--short'],cwd=str(b.ROOT),capture_output=True,text=True).stdout)
    pt.check_environment(meta)
    require(all(meta[k]==old[k] for k in ['python','torch','numpy','scipy','sklearn']), 'Runtime drift')
    run.mkdir(exist_ok=False)
    (run/'fits').mkdir()
    matrix = b.tasks(cfg)
    b.write_json(run/'config.json',cfg)
    b.write_json(run/'tasks.json',matrix)
    b.write_json(run/'data_manifest.json',info)
    shutil.copyfile(prior/'split_manifest.json',run/'split_manifest.json')
    require(b.sha(run/'split_manifest.json')==approved['input_sha256']['split_manifest.json'],'Split copy failed')
    meta['input_sha256']={name:b.sha(run/name) for name in pt.INPUTS}
    calls = [t['call_id'] for t in matrix if t['method']=='RankSim' and t['call_start']]
    require(len(set(calls))==(15 if cfg['batch']=='PM-b' else 0),'RankSim call count')
    if origin is None:
        b.save_torch(run/'rank_call_states.pt',{key:random.Random().getstate() for key in calls})
    else:
        old_meta=b.load_json(origin/'manifest.json')
        require(pm_clock.sources_match(origin,old_meta['source_sha256'],sources)
                and old_meta['input_sha256']==meta['input_sha256'],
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


def check_first(run, directory, result, config, x, y, valid):
    """Validate the first full candidate of EACH method without moving any RNG."""
    path = run / ('FIRST_COMPLETE_' + result['task']['method'] + '.json')
    if path.exists():
        return
    if result['epochs'] != config['epochs'] or result['optimizer_steps'] != config['epochs'] * 14:
        raise ValueError('Expected full schedule x 14 steps')
    state = b.get_rng()
    try:
        model = build_model(config).eval()
        checks = {}
        with torch.no_grad():
            for metric, slot in result['selection'].items():
                ck = torch.load(str(directory / slot['checkpoint']), map_location='cpu')
                model.load_state_dict(ck['model'])
                pred = np.concatenate([model(torch.from_numpy(x[valid[i:i+256]]))[0].numpy()
                                       for i in range(0, len(valid), 256)])
                values = b.metrics(pred, y[valid])
                if values != ck['validation'] or values[metric] != slot['value']:
                    raise ValueError('First full fit validation mismatch')
                checks[metric] = values[metric]
    finally:
        b.set_rng(state)
    b.write_json(path, dict(result, recomputed=checks, validation_sha256=b.array_hash(valid.astype(np.int64)),
                            bytes_before_marker=sum(p.stat().st_size for p in directory.iterdir())))


def check_lineage(run, tasks):
    """Check each imported prefix, including a candidate resumed more than once."""
    batch = run.parent.parent.name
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
        special = pm_clock.authorized(origin)
        require(incident['type']=='ResourceStop' and guard==0 and
                (special or (incident['message']==LOW and incident['min_available_bytes'] < 2*b.GIB)),
                'Unexpected incident')
        if special:
            require(lineage['clock_review_sha256']==pm_clock.PROOF and
                    lineage['raw_incident_seconds']==incident['elapsed_seconds'], 'Missing D-012 evidence')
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
                            message=incident['message'],excluded_seconds=30300 if special else 0,
                            carried_seconds=lineage['carried_seconds'], lineage_sha256=meta['lineage_sha256'],
                            incident_sha256=lineage['incident_sha256'],
                            resumed_epoch=partial['epoch'] + 1 if partial else None))
        current = origin
    require(not origins(current), 'Unexpected owner index in initial run')
    for node in [run]+[directory/item['origin'] for item in history]:
        if 'src/pm_clock.py' in b.load_json(node/'manifest.json')['source_sha256']:
            carried = b.load_json(node/'RESUME_LINEAGE.json')['carried_seconds'] if node!=first else 0
            marker = node/('INCIDENT.json' if (node/'INCIDENT.json').exists() else 'COMPLETE.json')
            proof = b.load_json(node/'CLOCK.json')
            require(proof['paired']==(batch=='PM-b' and os.name=='nt'), 'Unexpected clock policy')
            excluded=pm_clock.verify(proof,carried,b.load_json(marker)['elapsed_seconds'])
            if node!=run:
                link=next(step for step in history if step['origin']==node.name)
                link.update(excluded_seconds=excluded,clock_sha256=b.sha(node/'CLOCK.json'))
    return list(reversed(history))
