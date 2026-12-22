"""D-008 read-only independent table check. Does not load arrays, test samples or models."""
import csv
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from scipy.special import stdtr

base = Path(__file__).resolve().parents[1]
run = base/'results/A/A2c_CCS/d008_20261215'
nine = base/'results/A/A2b_CCS/paper5/nine_audit'
once, tables = run/'test_once', run/'tables'


def read(p):
    return json.loads(p.read_text('utf-8-sig'))


def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as inp:
        return list(csv.DictReader(inp))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(v, msg):
    if not v:
        raise ValueError(msg)


def main():
    seal, opening = read(run/'FREEZE.json'), read(once/'OPENED.json')
    scored, audit = read(once/'SCORED.json'), read(tables/'AUDIT.json')
    check(seal['frozen']['time'] < opening['time'] < scored['finished'] < audit['time'], 'time')
    check(opening['freeze_sha256']==sha(run/'FREEZE.json')==audit['freeze_sha256'], 'freeze')
    check(sha(once/'SCORED.json')==audit['score_sha256'] and
          sha(once/'forwards.jsonl')==audit['raw_events_sha256'], 'score chain')
    for d, files in [(once,scored['sha256']),(tables,audit['files'])]:
        for name,h in files.items():
            check(sha(d/name)==h, name)
    for p in [nine/'selection.csv',nine/'failures.csv',base/'configs/ccs_table1.json',
              run/'preflight/selection.csv',base/'experiments/ccs_final.py']:
        check(sha(p)==seal['files'][p.relative_to(base).as_posix()],p)
    check(sha(nine/'selection.csv')==seal['selection_sha256']==sha(run/'preflight/selection.csv'), 'inventory')
    frozen = rows(nine/'selection.csv')
    slots = rows(tables/'test_slots.csv')
    events = [json.loads(s) for s in (once/'forwards.jsonl').read_text('utf-8').splitlines()]
    check(len(frozen)==len(slots)==180 and len(events)==len(set(e['path'] for e in events))==seal['unique_checkpoints'], 'size')
    values, params = {}, {}
    for event in events:
        check(event['n']==206,'row count')
        for s in event['scores']:
            i = s['slot']
            r,t = frozen[i], slots[i]
            check(all(t[k]==v for k,v in r.items()) and i==int(t['slot']) and
                  t['metric']==s['metric'] and t['prediction_sha256']==event['prediction_sha256'] and
                  r['sha256']==event['checkpoint_sha256'] and event['path']==str(Path(r['run'])/r['path']),
                  'mapping')
            key = r['method'],r['metric'],int(r['fold'])
            check(key not in values and float(t['test_value'])==s['test_value'] and
                  t['log4']==s['log4']==format(s['test_value'],'.4f') and
                  math.isclose(float(t['check64']),s['test_value'],rel_tol=1e-6,abs_tol=1e-7)
                  and not s['reason'] and not s['fallback'],key)
            values[key] = s['test_value']
            params[key] = float(r['parameter'])
    paper = read(base/'configs/ccs_table1.json')
    metrics = paper['metrics']
    methods = list(paper['table1'])
    means, deviations, matched = {}, Counter(), Counter()
    def close(x,y,col):
        d = abs(float(x)-float(y))
        check(d<1e-12, (col,x,y))
        deviations[col] = max(deviations[col],d)
    summary = rows(tables/'table1.csv')
    for row in summary:
        m,k = row['method'],row['metric']
        v = [values[m,k,i] for i in range(5)]
        log = [round(x,4) for x in v]
        means[m,k] = statistics.mean(log)
        pm,ps = paper['table1'][m][metrics.index(k)]
        for field,a,b in [('mean',statistics.mean,pm),('sd',statistics.pstdev,ps)]:
            close(row['paper_'+field],b,'paper')
            close(row['raw_'+field],a(v),'raw')
            close(row[field],a(log),'log')
            close(row['delta_'+field],a(log)-b,'delta')
            close(row['printed_'+field],round(a(log),3),'printed')
            close(row['printed_delta_'+field],round(a(log),3)-b,'printed_delta')
            matched[field] += int(float(row['printed_'+field])==b)
        matched['both'] += int(float(row['printed_mean'])==pm and float(row['printed_sd'])==ps)
    check(len(summary)==len(means)==36,'summary')
    comparisons = rows(tables/'gains.csv')
    check(len(set((r['metric'],r['reference']) for r in comparisons))==len(comparisons)==8,'gains count')
    for r in comparisons:
        k = r['metric']
        sign = -1 if k in metrics[:2] else 1
        best=max(methods[:-1],key=lambda m:sign*means[m,k])
        j = int(r['reference']=='best_other')
        ref = best if j else 'MAE'
        check(r['method']==ref,'reference')
        g = sign*100*(means['GAR',k]/means[ref,k]-1)
        u,w = [[round(values[m,k,i],4) for i in range(5)] for m in ('GAR',ref)]
        t = (statistics.mean(u)-statistics.mean(w))/math.sqrt((statistics.variance(u)+statistics.variance(w))/5)
        p = 2*stdtr(8,-abs(t))
        close(r['gain_percent'],g,'gain')
        close(r['p_descriptive_only'],p,'p')
        source=paper['gains_and_p_against_MAE_then_best'][k]
        close(r['paper_gain_percent'],source[j],'gain_paper')
        close(r['paper_p_print'],source[j+2],'p_paper')
        close(r['gain_print'],round(g,2),'gain_display')
        close(r['p_print'],round(p,2),'p_display')
    alpha = rows(tables/'table4_alpha.csv')
    check(len(set((r['metric'],r['fold']) for r in alpha))==len(alpha)==20,'alpha count')
    for r in alpha:
        k,i = r['metric'],int(r['fold'])
        check(params['GAR',k,i]==float(r['alpha']) and
              r['match']==str(float(r['alpha'])==float(r['paper_alpha'])) and float(r['paper_alpha'])==
              paper['table4_alpha'][metrics.index(k)][i] and int(r['paper_fold'])==i+1,'alpha')
    failed = rows(nine/'failures.csv')
    impact = rows(tables/'failure_impact.csv')
    check(len(impact)==len({r['method'] for r in impact})==9,'methods')
    for r in impact:
        f = [a for a in failed if a['method']==r['method']]
        kept = sum(int(a['valid_epochs']) for a in f)
        check(int(r['failed'])==len(f) and int(r['completed'])==225-len(f) and
              int(r['retained_epochs'])==kept and int(r['valid_epochs'])==22500-100*len(f)+kept and
              int(r['uncommitted_epochs'])==100*len(f)-kept and int(r['selected_from_failure'])==
              sum(a['source_fit_status']=='failed' for a in frozen if a['method']==r['method']), 'coverage')
    result = dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(), python=sys.version,
                  program_sha256=sha(Path(__file__)),checks_passed=True,read_test_data=False,
                  tables_audit_sha256=sha(tables/'AUDIT.json'),selection_slots=len(values),
                  assigned_metrics_per_forward=Counter(len(e['scores']) for e in events),
                  statistic_groups=len(means),gains_and_p=len(comparisons),alpha=len(alpha),methods=len(impact),
                  max_abs_error=dict(deviations),paper_matches=dict(matched))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
