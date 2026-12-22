"""D-008. The fixed gate is claimed once before reading held-out arrays.
freeze checks only training artifacts. audit uses only stored scalars and hashes.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from collections import defaultdict

import numpy as np
import scipy
from scipy import stats
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b

BASE = b.ROOT
RUN = BASE / 'results/A/A2c_CCS/d008_20261215'
PREFLIGHT = RUN / 'preflight'
ACCEPTED = BASE / 'results/A/A2b_CCS/paper5/nine_audit'
FREEZE = RUN / 'FREEZE.json'
ONCE = RUN / 'test_once'
NPZ = BASE / 'original/GAR/data/CCS.npz'
TABLE = BASE / 'configs/ccs_table1.json'
from src.release_pins import pinned
CACHE_HASH = 'e8199924628f3f4502f0a48955d4619bb836d7d1c35b982e2da478b65d84caae'
METHODS = ('MAE','MSE','Huber','Focal-MAE','Focal-MSE','RankSim','RNC','ConR','GAR')
METRICS = ('MAE','RMSE','Pearson','Spearman')
read, sha = b.load_json, b.sha


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def write(path, obj):
    with path.open('x', encoding='utf-8') as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())


def csv_read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csv_write(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def provenance():
    return dict(time=b.now(), command=subprocess.list2cmdline([sys.executable, '-B', '-X', 'utf8'] + sys.argv),
                python=sys.version, os=platform.platform(), torch=str(torch.__version__),
                numpy=np.__version__, scipy=scipy.__version__, cpu_threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads())


def check_slots(rows):
    expected = {(m, str(f), k) for m in METHODS for f in range(5) for k in METRICS}
    keys = [(r['method'], r['fold'], r['metric']) for r in rows]
    require(len(keys) == len(expected) and set(keys) == expected, 'duplicate or missing slot')
    require(45 <= len({(r['run'], r['path']) for r in rows}) <= 180, 'checkpoint coverage')
    for r in rows:
        require(not r['missing_reason'] and r['source_fit_status'] in ('completed', 'failed') and
                float(r['abs_diff']) == 0 and float(r['value']) == float(r['recomputed'])
                and math.isfinite(float(r['value'])), 'invalid selection')
        require(Path(r['path']) == Path('fits') / r['task_id'] / ('epoch_%03d.pt' % int(r['epoch'])),
                'checkpoint location')


def history(start):
    steps, path = [], start
    for epoch in (5, 33, 13):
        line = read(path / 'RESUME_LINEAGE.json')
        restored = read(path / 'RESTORED.json')
        origin = Path(line['origin'])
        for key, filename in [('origin_manifest', 'manifest.json'), ('origin_config', 'config.json'),
                              ('incident', 'INCIDENT.json')]:
            require(sha(origin / filename) == line[key + '_sha256'], filename)
        task = restored['task']['task_id']
        before = origin / 'fits' / task
        after = path / 'fits' / task
        for name, h in line['copied_fit_files'].items():
            require(sha(before / name) == h, before / name)
        prefix = (before / 'epochs.jsonl').read_bytes()
        require(len(prefix.splitlines()) == epoch and (after / 'epochs.jsonl').read_bytes().startswith(prefix)
                and epoch == restored['epoch'] == line['resume_from_epoch']
                and epoch+1 == restored['next_epoch'] == line['next_epoch']
                and sha(before / 'resume.pt') == restored['resume_sha256'], 'resume boundary')
        inventory = {}
        if 'imported_inventory_sha256' in line:
            file = path / 'IMPORTED_COMPLETED_FILES.json'
            require(sha(file) == line['imported_inventory_sha256'], file)
            inventory = read(file)
            require(len(inventory) == line['imported_completed_fits'] + line.get('imported_failed_fits', 0),
                    'import count')
            for fit, files in inventory.items():
                for name, h in files.items():
                    require(h == sha(origin/'fits'/fit/name) == sha(path/'fits'/fit/name), (fit, name))
        steps.append(dict(source=str(origin), destination=str(path), task=task, through_epoch=epoch,
                          imported_fits=len(inventory), imported_files=sum(map(len, inventory.values())),
                          resume_sha256=restored['resume_sha256'], evidence_sha256=sha(path/'RESUME_LINEAGE.json')))
        path = origin
    return steps[::-1]


def freeze_inputs():
    accepted = ACCEPTED / 'SELECTION_AUDIT.json'
    digest = pinned(accepted)
    a = read(accepted)
    current = read(PREFLIGHT/'SELECTION_AUDIT.json')
    require(all(current[k] == v for k,v in a.items() if k not in ('checked_at','command')), 'preflight audit')
    require(a['checks_passed'] and not a['test_arrays_accessed']
            and a['planned'] == a['completed'] + a['failed'] == 2025
            and a['unrun'] == 0 and not a['missing'] and a['max_absolute_difference'] == 0
            and a['selection_slots'] == a['verified_checkpoint_forwards'] == 180
            and len(a['inputs']) == 2, 'D-007 scope')
    paths = {}
    def pin(file, expected=None):
        file = Path(file)
        actual = sha(file)
        require(expected is None or expected == actual, file)
        paths[file.relative_to(BASE).as_posix()] = actual
    pin(accepted, digest)
    pin(PREFLIGHT/'SELECTION_AUDIT.json')
    for name, h in a['table_sha256'].items():
        for d in (PREFLIGHT, ACCEPTED):
            pin(d/name, h)
    for f,h in a['code_sha256'].items():
        pin(f,h)
    pin(TABLE)
    paper = read(TABLE)
    # The article is referenced, not redistributed. Verify the table transcription
    # independently of the optional PDF, which can be absent from a fresh checkout.
    require(sha(TABLE) == '62cf82f7a1e7bca0cbb631a746370ef77f1e1050e29dda1f92f387f5b3ce05f3', 'Table 1 config')
    if (BASE/paper['source']).exists():
        pin(BASE/paper['source'], paper['sha256'])
    require(tuple(paper['table1']) == METHODS and tuple(paper['metrics']) == METRICS, 'paper order')
    pin(BASE/'original/GAR/GAR-analysis.ipynb', '54d042a4df25d3dcee5b461869d43999ca480faa7c6697b35c738e53e91518b7')
    pin(Path(__file__).resolve())
    pin(BASE/'tests/test_ccs_d008.py')
    pin(BASE/'protocols/EXPERIMENT_PROTOCOL.md')
    runs = [Path(d['directory']) for d in a['inputs']]
    lineage = history(runs[0]) if (runs[0] / 'RESUME_LINEAGE.json').exists() else []
    snapshots = {}
    for p in [Path(s['source']) for s in lineage] + runs:
        meta = read(p/'manifest.json')
        pin(p/'manifest.json')
        for f,h in meta['source_sha256'].items():
            pin(p/'source_snapshot'/f, h)
            if p == runs[1] or f.startswith('original/'):
                pin(BASE/f, h)
        snapshots[p.name] = len(meta['source_sha256'])
        for file in ('RESUME_LINEAGE.json','RESTORED.json','IMPORTED_COMPLETED_FILES.json','INCIDENT.json'):
            if (p/file).is_file():
                pin(p/file)
    for d,p,fn in zip(a['inputs'],runs,['ccs_paper5.json','ccs_six.json']):
        for file,h in d['input_sha256'].items():
            pin(p/file, h)
        for file in ('RUN_AUDIT.json','GRID_REPORT.json'):
            pin(p/file)
        cfg = read(p/'config.json')
        require(cfg == read(BASE/'configs'/fn), 'config differs')
        require(read(p/'data_manifest.json')['cache_file_sha256'] == CACHE_HASH, 'cache hash')
        meta = read(p/'manifest.json')
        env = provenance()
        require(all(meta[k] == env[k] for k in ('python','torch','numpy','scipy')), 'environment drift')
        audit = read(p/'RUN_AUDIT.json')
        require(audit['checks_passed'] and not audit['test_arrays_accessed']
                and audit['selected_checkpoint_forward_rechecks'] == 4*len(read(p/'tasks.json'))
                and audit['candidate_initial_rng_transition_checks'] == len(read(p/'tasks.json')), 'batch audit')
    require(sha(runs[0]/'selection_manifest_audited.json') == meta['reference_selection_sha256'], 'reference')
    pin(runs[1]/'rank_call_states.pt', meta['rank_call_states_sha256'])
    rows = csv_read(ACCEPTED/'selection.csv')
    check_slots(rows)
    require(len({(r['run'],r['path']) for r in rows}) == a['unique_checkpoints'], 'distinct weights')
    for r in rows:
        require(Path(r['run']) in runs, 'unknown run')
        pin(Path(r['run']) / r['path'], r['sha256'])
    alpha = [[float(r['parameter']) for r in sorted(rows,key=lambda t:t['fold'])
              if r['method']=='GAR' and r['metric']==k] for k in METRICS]
    require(sha(NPZ) == CACHE_HASH, 'archive digest')
    return dict(approval='independent-reproduction', run_id=RUN.name, frozen=provenance(), test_arrays_accessed=False,
                git_status=subprocess.run(['git','status','--short'], cwd=BASE, text=True, capture_output=True).stdout,
                cache_sha256=CACHE_HASH, accepted_audit_sha256=digest, files=paths, resumes=lineage,
                source_snapshots=snapshots, selection_sha256=sha(ACCEPTED/'selection.csv'),
                valid_epochs=sum(r['valid_epochs'] for r in a['inputs']),
                slots=180, unique_checkpoints=a['unique_checkpoints'], alpha=alpha, table4_match=alpha==paper['table4_alpha'],
                rule='one forward per file, only assigned metric per slot, test %.4f then mean and population SD')


def load_models(rows):
    models = {}
    for r in rows:
        path = Path(r['run']) / r['path']
        if path not in models:
            data = path.read_bytes()
            require(hashlib.sha256(data).hexdigest() == r['sha256'], path)
            state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
            model = b.build_model()
            model.load_state_dict(state['model'], strict=True)
            model.eval()
            require(all(torch.isfinite(p).all().item() for p in model.parameters()), path)
            models[path] = (model, state)
        model, state = models[path]
        require(state['task']['task_id'] == r['task_id'] and state['task']['method'] == r['method']
                and state['task']['fold'] == int(r['fold']) and state['epoch'] == int(r['epoch'])
                and b.model_hash(state['model']) == r['model_sha256']
                and state['validation'][r['metric']] == float(r['value']), 'model provenance')
    return {p:v[0] for p,v in models.items()}


def claim(directory, digest):
    directory.mkdir(exist_ok=False)
    write(directory/'OPENED.json', dict(approval='independent-reproduction', freeze_sha256=digest, **provenance()))


def duplicates(x, y, z, w):
    def groups(a,c):
        g = defaultdict(list)
        for row,label in zip(a,c.reshape(-1)):
            g[tuple(row)].append(float(label))
        return g
    left, right = groups(x,y), groups(z,w)
    common = left.keys() & right.keys()
    return dict(shared_patterns=len(common), left_rows=sum(len(left[t]) for t in common),
                right_rows=sum(len(right[t]) for t in common),
                right_rows_with_identical_xy=sum(v in left[t] for t in common for v in right[t]),
                right_rows_with_any_different_y=sum(any(v != u for u in left[t]) for t in common for v in right[t]),
                right_duplicate_extra_rows=len(z)-len(right),
                right_inconsistent_patterns=sum(len(set(v))>1 for v in right.values()))


def data_check(data):
    arrays = {}
    manifest = {}
    for key, shape in [('trX',(824,8)), ('trY',(824,1)), ('teX',(206,8)), ('teY',(206,1))]:
        raw = data[key]
        require(raw.shape == shape and np.isfinite(raw).all(), (key,raw.shape))
        v = raw.astype(np.float32)
        require(np.isfinite(v).all(), 'cast '+key)
        arrays[key] = v
        manifest[key] = dict(shape=list(shape), original_dtype=str(raw.dtype), raw_sha256=b.array_hash(raw),
                             float32_sha256=b.array_hash(v))
    x,y,z,w = (arrays[k] for k in ('trX','trY','teX','teY'))
    require(b.array_hash(x)==b.EXPECTED_X and b.array_hash(y)==b.EXPECTED_Y and
            len(np.unique(w)) > 1, 'development hash or test labels')
    report = dict(arrays=manifest, cache_sha256=CACHE_HASH, missing_or_nonfinite=0,
                  preprocessing='cast float32 only; y in original CCS units; no refit',
                  identity='separate cache positions tr[0:824], te[0:206]; external IDs/groups unknown',
                  test_position_sha256=b.array_hash(np.arange(206,dtype=np.int64)),
                  development_vs_test=duplicates(x,y,z,w), folds={})
    for i,(train,valid) in enumerate(b.make_splits(len(x))):
        report['folds'][str(i)] = dict(train_vs_test=duplicates(x[train],y[train],z,w),
                                      valid_vs_test=duplicates(x[valid],y[valid],z,w),
                                      train_vs_valid=duplicates(x[train],y[train],x[valid],y[valid]))
    return z,w,report


def assigned_score(k, pred, truth):
    """Compute only this slot's test outcome. Verify formulas against the same in-memory predictions."""
    p, y = pred.reshape(-1), truth.reshape(-1)
    require(p.shape==y.shape and np.isfinite(p).all() and np.isfinite(y).all(), 'nonfinite or misaligned')
    x, t = p.astype(np.float64), y.astype(np.float64)
    fallback = False
    if k in ('MAE','RMSE'):
        with np.errstate(over='ignore', invalid='ignore'):
            v = float(np.abs(p-y).mean() if k=='MAE' else ((p-y)**2).mean() ** 0.5)
        d = x-t
        ref = float(np.abs(d).mean() if k=='MAE' else np.sqrt(np.mean(d**2)))
        if not math.isfinite(v):
            fallback, v = True, ref
        require(math.isclose(v, ref, rel_tol=1e-6, abs_tol=1e-7), 'error formula check')
    else:
        require(k in ('Pearson','Spearman') and np.ptp(t)>0, 'invalid correlation')
        if np.all(p==p[0]):
            return dict(test_value=None, log4=None, reason='constant_prediction', fallback=False,
                        check64=None, prediction_value=float(p[0]))
        if k=='Spearman':
            v = float(stats.spearmanr(y,p)[0])
            x,t = stats.rankdata(x),stats.rankdata(t)
        else:
            v = float(np.corrcoef(y,p,rowvar=False)[0,1])
        x,t = x-x.mean(), t-t.mean()
        ref = float(np.dot(x,t)/(np.linalg.norm(x)*np.linalg.norm(t)))
        require(abs(v-ref) < 1e-12, 'correlation formula check')
    require(math.isfinite(v) and math.isfinite(ref), 'nonfinite score')
    return dict(test_value=v, log4='%.4f' % v, reason='', fallback=fallback, check64=ref, prediction_value=None)


def score_once(rows, models, x, y, path):
    slots = defaultdict(list)
    for index,r in enumerate(rows):
        slots[Path(r['run'])/r['path']].append((index,r))
    require(set(slots)==set(models), 'model set')
    tensor = torch.from_numpy(x)
    with path.open('x', encoding='utf-8') as out, torch.no_grad():
        for p, members in slots.items():
            pred = models[p](tensor)[0].numpy()
            require(pred.shape == y.shape and np.isfinite(pred).all(), 'prediction '+str(p))
            event = dict(path=str(p), checkpoint_sha256=members[0][1]['sha256'],
                         prediction_sha256=b.array_hash(pred), n=len(pred), scores=[])
            for i, r in members:
                s = assigned_score(r['metric'], pred, y)
                event['scores'].append(dict(slot=i, metric=r['metric'], **s))
            out.write(json.dumps(event,allow_nan=False)+'\n')
            out.flush()
        os.fsync(out.fileno())


def read_scores(rows, path):
    events = [json.loads(l) for l in path.read_text('utf-8').splitlines()]
    require(len(events)==len({e['path'] for e in events})==len({(r['run'], r['path']) for r in rows}), 'forward coverage')
    scored = {}
    for event in events:
        require(event['n']==206 and len(event['prediction_sha256'])==64 and event['scores'], 'prediction evidence')
        for score in event['scores']:
            i = score['slot']
            r = rows[i]
            require(0<=i<len(rows) and i not in scored and score['metric']==r['metric']
                    and str(Path(r['run'])/r['path'])==event['path']
                    and r['sha256']==event['checkpoint_sha256'], 'slot mapping')
            val = score['test_value']
            if val is None:
                require(score['reason']=='constant_prediction' and r['metric'] in METRICS[2:]
                        and math.isfinite(score['prediction_value']), 'null test score')
            else:
                require(math.isfinite(val) and score['log4']=='%.4f'%val and not score['reason']
                        and math.isclose(val,score['check64'],rel_tol=1e-6,abs_tol=1e-7),'score')
            scored[i] = dict(r, prediction_sha256=event['prediction_sha256'], **score)
    require(set(scored)==set(range(180)), 'missing test results')
    return [scored[i] for i in range(180)]


def evaluate(digest):
    require(not ONCE.exists(), 'D-008 already claimed. Use audit only.')
    frozen = read(FREEZE)
    require(digest == sha(FREEZE) and frozen['approval']=='independent-reproduction', 'freeze digest')
    for name,h in frozen['files'].items():
        require(sha(BASE/name)==h, 'frozen input changed '+name)
    rows = csv_read(ACCEPTED/'selection.csv')
    check_slots(rows)
    models = load_models(rows)
    archive = NPZ.read_bytes()
    require(hashlib.sha256(archive).hexdigest()==CACHE_HASH, 'cache changed')
    claim(ONCE, digest)
    start = time.monotonic()
    try:
        with np.load(io.BytesIO(archive), allow_pickle=False) as data:
            x,y,report = data_check(data)
        write(ONCE/'data_check.json',report)
        score_once(rows, models, x, y, ONCE/'forwards.jsonl')
        scored = read_scores(rows,ONCE/'forwards.jsonl')
        require(sha(FREEZE)==digest and sha(ACCEPTED/'selection.csv')==frozen['selection_sha256'],'freeze drift')
        result = dict(checks_passed=True, finished=b.now(), seconds=time.monotonic()-start, test_rows=len(y),
                      forward_count=len(models), slots=len(scored), nulls=sum(r['test_value'] is None for r in scored),
                      float64_fallbacks=sum(r['fallback'] for r in scored),
                      sha256={f:sha(ONCE/f) for f in ['OPENED.json','data_check.json','forwards.jsonl']})
        write(ONCE/'SCORED.json',result)
        print(json.dumps(result))
    except BaseException:
        write(ONCE/'INCIDENT.json', dict(time=b.now(),trace=traceback.format_exc()))
        raise


def aggregate(values):
    a = np.asarray(values, dtype=np.float64)
    require(len(a)==5 and np.isfinite(a).all(), 'incomplete five-fold group')
    q = np.array([float('%.4f'%v) for v in a])
    return dict(raw_mean=float(a.mean()), raw_sd=float(a.std(ddof=0)), mean=float(q.mean()),
                sd=float(q.std(ddof=0)), printed_mean=float(np.around(q.mean(),3)),
                printed_sd=float(np.around(q.std(ddof=0),3)))


def summarize(rows, paper):
    results, gains, alphas = [], [], []
    for i,k in enumerate(METRICS):
        vals = {}
        for m in METHODS:
            group = sorted([r for r in rows if r['method']==m and r['metric']==k],key=lambda r:int(r['fold']))
            require([int(r['fold']) for r in group]==list(range(5)), 'fold coverage')
            pm,ps = paper['table1'][m][i]
            rec = dict(metric=k,method=m, paper_mean=pm,paper_sd=ps,
                       valid_folds=sum(r['test_value'] is not None for r in group))
            for field in ['raw_mean','raw_sd','mean','sd','printed_mean','printed_sd','delta_mean','delta_sd',
                          'printed_delta_mean','printed_delta_sd']:
                rec[field] = None
            if rec['valid_folds']==5:
                v = [r['test_value'] for r in group]
                rec.update(aggregate(v))
                rec.update(delta_mean=rec['mean']-pm,delta_sd=rec['sd']-ps,
                           printed_delta_mean=round(rec['printed_mean']-pm,3),
                           printed_delta_sd=round(rec['printed_sd']-ps,3))
                vals[m] = np.array([float(r['log4']) for r in group])
            results.append(rec)
            if m=='GAR':
                for f,r in enumerate(group):
                    ref = paper['table4_alpha'][i][f]
                    alphas.append(dict(metric=k,fold=f,paper_fold=f+1,alpha=float(r['parameter']),
                                       paper_alpha=ref,match=float(r['parameter'])==ref,task_id=r['task_id']))
        if len(vals)!=9:
            continue
        direction = -1 if i<2 else 1
        best = max(METHODS[:-1],key=lambda m: direction*vals[m].mean())
        peer = max(METHODS[:-1],key=lambda m: direction*paper['table1'][m][i][0])
        targets = paper['gains_and_p_against_MAE_then_best'][k]
        for j,ref in enumerate(['MAE',best]):
            a,other = vals['GAR'],vals[ref]
            pct = float(100*direction*(a.mean()-other.mean())/other.mean())
            p = float(stats.mstats.ttest_ind(a,other,equal_var=True)[1])
            require(math.isfinite(pct) and 0<=p<=1, 'comparison statistic')
            gains.append(dict(metric=k,reference='MAE' if j==0 else 'best_other',method=ref,
                              paper_method='MAE' if j==0 else peer,gain_percent=pct,
                              gain_print=float(np.around(pct,2)),paper_gain_percent=targets[j],
                              p_descriptive_only=p,p_print=float(np.around(p,2)),paper_p_print=targets[j+2]))
    return results,gains,alphas


def audit(out):
    """Recreate tables from scalar events. No model loading or CCS cache access."""
    frozen,score = read(FREEZE),read(ONCE/'SCORED.json')
    require(sha(FREEZE)==read(ONCE/'OPENED.json')['freeze_sha256'] and score['checks_passed'], 'freeze chain')
    for f,h in score['sha256'].items():
        require(sha(ONCE/f)==h,f)
    for f in [TABLE,ACCEPTED/'selection.csv',ACCEPTED/'failures.csv',Path(__file__).resolve()]:
        require(sha(f)==frozen['files'][f.relative_to(BASE).as_posix()],f)
    rows = csv_read(ACCEPTED/'selection.csv')
    check_slots(rows)
    scored = read_scores(rows,ONCE/'forwards.jsonl')
    summary,gains,alpha = summarize(scored,read(TABLE))
    failures = csv_read(ACCEPTED/'failures.csv')
    impact = []
    for m in METHODS:
        f = [r for r in failures if r['method']==m]
        kept = sum(int(r['valid_epochs']) for r in f)
        impact.append(dict(method=m,planned=225,completed=225-len(f),failed=len(f),retained_epochs=kept,
                           uncommitted_epochs=100*len(f)-kept,valid_epochs=(225-len(f))*100+kept,
                           selected_from_failure=sum(r['source_fit_status']=='failed' for r in rows if r['method']==m)))
    require(sum(r['valid_epochs'] for r in impact)==frozen['valid_epochs'],'coverage')
    out.mkdir(parents=True,exist_ok=False)
    tables = {'test_slots.csv':scored,'table1.csv':summary,'table4_alpha.csv':alpha,'failure_impact.csv':impact}
    if gains:
        tables['gains.csv'] = gains
    for name,table in tables.items():
        csv_write(out/name,table)
    result = dict(**provenance(), approval='independent-reproduction', checks_passed=True, no_model_or_test_array_access_in_audit=True,
                  slots=len(scored), actual_forwards=score['forward_count'], summary_rows=len(summary),
                  missing=score['nulls'], table4_matches=sum(r['match'] for r in alpha),
                  files={name:sha(out/name) for name in tables}, freeze_sha256=sha(FREEZE),
                  score_sha256=sha(ONCE/'SCORED.json'), raw_events_sha256=score['sha256']['forwards.jsonl'])
    write(out/'AUDIT.json',result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['freeze','evaluate','audit'])
    parser.add_argument('--freeze-sha256')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.mode == 'freeze':
        require(not FREEZE.exists() and not ONCE.exists(),'already frozen')
        frozen = freeze_inputs()
        write(FREEZE,frozen)
        print('Frozen SHA256',sha(FREEZE),'slots',frozen['slots'],'files',len(frozen['files']))
    elif args.mode == 'evaluate':
        evaluate(args.freeze_sha256)
    else:
        audit(args.out or (RUN/'tables'))
