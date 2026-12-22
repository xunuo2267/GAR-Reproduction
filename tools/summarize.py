"""Audit released scalar records. No model imports, test inputs or inference."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, pstdev, stdev

E = Path(__file__).resolve().parents[1] / "evidence"
METRICS = ("MAE", "RMSE", "Pearson", "Spearman")


def read(rel):
    with (E / rel).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t" if rel.endswith(".tsv") else ","))


def require(ok, where):
    if not ok:
        raise ValueError(str(where))


def same(a, b):
    require(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12), (a, b))


def key(row):
    return row["method"], row["metric"], int(row["fold"])


def report(data, precision):
    print("方法           MAE         RMSE        Pearson     Spearman")
    for method in sorted(set(k[0] for k in data)):
        print(f"{method:12}", "  ".join(f"{data[method, metric][0]:.{precision}f}"
              f"({data[method, metric][1]:.{precision}f})" for metric in METRICS))


def validation(task, label, n, status):
    rows = read(task + "/selection.csv")
    selected = {key(r): r for r in rows}
    failures = Counter(r["method"] for r in read(task + "/failures.csv"))
    require(len(selected) == len(rows) == n * 20, task)
    stats = {}
    for r in read(task + "/validation.csv"):
        m, metric = r["method"], r["metric"]
        control = status[label, m]
        require(int(r["completed"]) == int(control["跑满100轮"]) and
                int(r["failed"]) == failures[m] == int(control["数值失败"]), m)
        values = []
        for i in range(5):
            record = selected[m, metric, i]
            x = float(record["value"])
            same(x, record["recomputed"])
            same(x, r["fold_" + str(i)])
            values.append(x)
        mu, sd = mean(values), stdev(values)
        same(mu, r["mean"])
        same(sd, r["std_ddof1"])
        same(mu, control[metric + "验证均值"])
        same(sd, control[metric + "验证样本标准差"])
        stats[m, metric] = mu, sd
    require(len(stats) == n * 4, task)
    print(f"\n{label} 验证，均值(样本标准差)，{len(selected)} 个选模位置")
    report(stats, 4)
    return selected


def test_table(selected):
    paper = json.loads((E.parent / "configs/ccs_table1.json").read_text(encoding="utf8"))
    slots = read("ccs/test/test_slots.csv")
    require(len(slots) == len(set(map(key, slots))) == 180, "CCS slots")
    require(len(set(r["sha256"] for r in slots)) == 155, "CCS weights")
    recorded = {}
    for r in slots:
        s = selected[key(r)]
        require(all(r[k] == s[k] for k in ("sha256", "task_id", "epoch", "value")), key(r))
        same(r["log4"], format(float(r["test_value"]), ".4f"))
        recorded[key(r)] = float(r["log4"])
    stats = {}
    equals = both = 0
    for row in read("ccs/test/table1.csv"):
        m, metric = row["method"], row["metric"]
        printed = paper["table1"][m][paper["metrics"].index(metric)]
        same(printed[0], row["paper_mean"])
        same(printed[1], row["paper_sd"])
        values = [recorded[m, metric, i] for i in range(5)]
        mu, sd = mean(values), pstdev(values)
        same(mu, row["mean"])
        same(sd, row["sd"])
        same(round(mu, 3), row["printed_mean"])
        same(round(sd, 3), row["printed_sd"])
        hit = round(mu, 3) == float(row["paper_mean"])
        equals += int(hit)
        both += int(hit and round(sd, 3) == float(row["paper_sd"]))
        stats[m, metric] = mu, sd
    require((len(stats), equals, both) == (36, 13, 12), "paper comparison")
    print("\nCCS 已存最终测试分数，均值(总体标准差)，与论文均值相同 13/36，两项同时相同 12/36")
    report(stats, 3)
    alphas = read("ccs/test/table4_alpha.csv")
    require(len({(r["metric"], r["fold"]) for r in alphas}) == len(alphas) == 20, "alpha")
    for r in alphas:
        k, i = r["metric"], int(r["fold"])
        same(selected["GAR", k, i]["parameter"], r["alpha"])
        same(paper["table4_alpha"][METRICS.index(k)][i], r["paper_alpha"])
        same(r["alpha"], r["paper_alpha"])
    gains = read("ccs/test/gains.csv")
    require(len({(r["metric"], r["reference"]) for r in gains}) == len(gains) == 8, "gains")
    print("GAR 的 20 个 α 均与原论文表 4 相符。相对最优其他方法的增益")
    for r in gains:
        k = r["metric"]
        sign = -1 if k in METRICS[:2] else 1
        best = max((m for m in paper["table1"] if m != "GAR"), key=lambda m: sign * stats[m, k][0])
        ref = best if r["reference"] == "best_other" else "MAE"
        require(ref == r["method"], k)
        gain = 100 * sign * (stats["GAR", k][0] / stats[ref, k][0] - 1)
        same(gain, r["gain_percent"])
        if r["reference"] == "best_other":
            print(f"{k:10} {ref:8} {gain:.2f}%")
    failed = read("ccs/failures.csv")
    for row in read("ccs/test/failure_impact.csv"):
        records = [r for r in failed if r["method"] == row["method"]]
        kept = sum(int(r["valid_epochs"]) for r in records)
        same(kept, row["retained_epochs"])
        same(100 * (225 - len(records)) + kept, row["valid_epochs"])


def main():
    for row in read("sources.tsv"):
        f = E / row["public_file"]
        require(hashlib.sha256(f.read_bytes()).hexdigest() == row["public_sha256"], f)
    checks = [json.loads(f.read_text(encoding="utf8")) for f in sorted(E.glob("a0/*/report.json"))]
    require([c["status"] for c in checks] == ["failed", "passed", "passed"], "A0")
    last = checks[-1]
    require(len(last["regular_cases"]) == 9 and len(last["boundary_observations"]) == 18, "A0")
    print("A0 历史记录，首次未通过、修正与补充通过。最大中心差分误差",
          max(x["max_unscaled_finite_difference_abs_diff"] for x in last["regular_cases"]))
    status = {(r["任务"], r["训练方法"]): r for r in read("status.csv")}
    require(len(status) == 27, "status.csv")
    for row in status.values():
        require(sum(int(row[k]) for k in ("跑满100轮", "数值失败", "断点暂停", "未开始")) ==
                int(row["计划"]) == 225, row["训练方法"])
    ccs = validation("ccs", "CCS", 9, status)
    test_table(ccs)
    validation("total", "Total", 9, status)
    validation("motor", "Motor", 3, status)
    incident = json.loads((E / "motor_partial/INCIDENT.json").read_text(encoding="utf8"))
    series = [json.loads(line) for line in
              (E / "motor_partial/timing.jsonl").read_text(encoding="utf8").splitlines()]
    require(len(series) == len({r["task_id"] for r in series}) == incident["processed_fits"] == 908
            and incident["epoch"] == 27 and incident["status"] == "stopped", "PM-b")
    counts = Counter((r["method"], r["full"]) for r in series)
    for (target, m), row in status.items():
        if target == "Motor" and row["核验选模位置"] == "0":
            require(counts[m, True] == int(row["跑满100轮"]) and
                    counts[m, False] == int(row["数值失败"]), m)
    print("\nMotor 后六法仅核对进度，908 项终态，第 909 项停在第 27 轮。")


if __name__ == "__main__":
    main()
