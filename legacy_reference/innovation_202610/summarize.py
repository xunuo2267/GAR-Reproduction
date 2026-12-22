"""从已公开的验证曲线和逐次表检查十月选模、配对与诊断，无模型依赖。"""
import csv
from collections import Counter
import hashlib
import math
from pathlib import Path
from statistics import mean, stdev
import zipfile

HERE = Path(__file__).resolve().parent
DATA = HERE / 'source/outputs/GAR-course-final-materials/data'
KEY = ('experiment', 'seed', 'fold', 'pollution_percent', 'method')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp, delimiter='\t' if path.suffix == '.tsv' else ','))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(actual, target):
    require(math.isclose(float(actual), float(target), rel_tol=1e-10, abs_tol=1e-10),
            (actual, target))


def key(row):
    return tuple(row[name] for name in KEY)


def selected_mae():
    runs = read(HERE / 'runs.tsv')
    curves = read(HERE / 'mae_by_epoch.csv')
    expected = {'EXP-003': 100, 'EXP-004': 240, 'EXP-005': 18}
    require(Counter(row['experiment'] for row in runs) == expected, 'experiment counts')
    records = {key(row): row for row in runs}
    require(len(records) == len(runs) == len(curves) == len(set(map(key, curves))), 'duplicate key')
    values = {}
    for row in curves:
        k = key(row)
        selection = records[k]
        series = [float(row[f'mae_{i:03d}']) for i in range(1, 101)]
        require(all(math.isfinite(v) and v >= 0 for v in series), k)
        best = min(series)
        require(series.index(best) + 1 == int(selection['best_epoch_1based']), k)
        require(best == float(selection['validation_mae']), k)
        values[k] = best
    print('已从 35,800 个逐轮验证 MAE 复核 358 个最早最优轮次及数值。')
    return values


def adaptive(values):
    rows = read(DATA / 'adaptive_seed_fivefold_summary.csv')
    methods = sorted(set(r['method'] for r in rows))
    require(len(methods) == 5 and len(rows) == 15, 'EXP-003')
    print('\nEXP-003 筛选后 75 个位置（含种子 11 已用的 25 个），三种子的五折验证 MAE 均值')
    for method in methods:
        scores = []
        for seed in ('11', '22', '33'):
            value = mean(values['EXP-003', seed, str(f), '', method] for f in range(5))
            saved, = [r for r in rows if r['method'] == method and r['seed'] == seed]
            close(value, saved['mae'])
            scores.append(value)
        print(f'{method:<18} {mean(scores):.6f}')


def wine(values):
    for r in read(DATA / 'wine_all_240_best_metrics.csv'):
        close(values['EXP-004', r['seed'], r['fold'], r['pollution_percent'], r['method']],
              r['validation_mae'])
    saved = read(DATA / 'wine_method_rate_summary.csv')
    methods = ('GAR', 'Scale-GAR', 'H-GAR', 'MH-GAR')
    print('\nEXP-004 验证 MAE（分），括号内为 3 个种子五折均值的样本标准差')
    for rate in ('0', '5', '10', '20'):
        paired = {}
        for method in methods:
            series = [values['EXP-004', seed, str(fold), rate, method]
                      for seed in ('11', '22', '33') for fold in range(5)]
            paired[method] = series
            summaries = [mean(series[j:j+5]) for j in (0, 5, 10)]
            row, = [r for r in saved if r['pollution_percent'] == rate and r['method'] == method]
            close(mean(summaries), row['mean_of_seed_fivefold_means'])
            close(stdev(summaries), row['sd_between_seed_fivefold_means'])
            print(f'{rate:>2}% {method:<10} {mean(summaries):.6f} ({stdev(summaries):.6f})')
        for ref in ('GAR', 'Scale-GAR', 'MH-GAR'):
            delta = [a-b for a, b in zip(paired[ref], paired['H-GAR'])]
            print(f'    {ref} − H-GAR 配对均差 {mean(delta):+.6f}，正差 {sum(v > 0 for v in delta)}/15')


def ccs(values):
    shifts = read(DATA / 'ccs_stage_d_posthoc_shift.csv')
    require(len(shifts) == 12, 'Stage D')
    print('\nEXP-005 两折验证 MAE（MPa），平移为训练残差中位数事后诊断')
    for method in ('GAR', 'Scale-GAR', 'H-GAR'):
        for rate in ('0', '10', '20'):
            raw = [values['EXP-005', '11', fold, rate, method] for fold in ('0', '1')]
            detail = ''
            if rate != '0':
                shifted = []
                for f in range(2):
                    row, = [r for r in shifts if (r['method'], r['pollution_percent'], r['fold'])
                            == (method, rate, str(f))]
                    close(raw[f], row['mae_before'])
                    require(row['test_labels_used'] == row['validation_labels_used_to_choose_shift']
                            == 'False', 'unexpected shift inputs')
                    shifted.append(float(row['mae_after']))
                detail = f'，平移后 {mean(shifted):.6f}'
            print(f'{rate:>2}% {method:<10} {mean(raw):.6f}{detail}')


def main():
    manifest = {r['relative_path']: r['sha256'] for r in read(HERE / 'inventory.tsv')}
    with zipfile.ZipFile(HERE / 'figures.zip') as z:
        require(len(z.namelist()) == len(manifest) == 90, 'figures.zip size')
        for name, sha in manifest.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == sha, name)
    values = selected_mae()
    adaptive(values)
    wine(values)
    ccs(values)


if __name__ == '__main__':
    main()
