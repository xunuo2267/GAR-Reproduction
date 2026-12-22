"""Portable driver for new, independent CPU runs. --plan never imports ML libraries."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import traceback

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[2]
EXP = SOURCE / "experiments"
UPSTREAM = ROOT / "original/GAR"
MODEL_LF_HASH = "a39567fec99c584aecbe29d41db058434bf74c6e3116dd5304bfc8c3ea5365b1"
SEEDS = (11, 22, 33)
METHODS = ("GAR", "Scale-GAR", "H-GAR", "MH-GAR")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_config(name):
    return json.loads((EXP / name).read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def configurations():
    files = ["exp003_phase1_config.json"] + [
        f"exp003_phase2_seed_{s}_config.json" for s in SEEDS[1:]]
    adaptive = [read_config("adaptive_alpha/" + f) for f in files]
    early = read_config("robust_gar/phase1_run_config.json")["scope"]
    wine = read_config("robust_gar/phase2c/config.json")
    ccs = read_config("ccs_stage_b/config.json")
    for cfg, seed in zip(adaptive, SEEDS):
        t = cfg["training"]
        require((t["seed"], t["epochs"], t["batch_size"], t["learning_rate"]) ==
                (seed, 100, 256, 0.1), "EXP-003 settings")
        require(t["milestones_epochs"] == [50, 75] and t["gamma"] == 0.1 and
                t["optimizer"] == "SGD" and t["drop_last_train"], "EXP-003 optimizer")
        require(len(cfg["runs"]) == (10 if seed == 11 else 5), "EXP-003 width")
    for cfg in (wine, ccs):
        require((cfg["epochs"], cfg["batch_size"], cfg["alpha"], cfg["huber_kappa"],
                 cfg["drop_last"], cfg["momentum"], cfg["weight_decay"]) ==
                (100, 256, 0.2, 2, True, 0.9, 0.0001), "frozen training settings")
    phase_a = read_config("robust_gar/phase2a_config.json")["planned_phase2a"]
    phase_b = read_config("robust_gar/phase2b_scale_gar/config.json")["planned_training"]
    require(phase_a["folds"] == [2, 3, 4] and phase_a["approved_trainings"] == 36
            and phase_b["methods_to_add"] == ["Scale-GAR"] and phase_b["planned_runs"] == 20,
            "EXP-004 phase 2A/2B")
    require(wine["scheduler"]["milestones"] == ccs["milestones"] == [50, 75]
            and wine["scheduler"]["gamma"] == ccs["scheduler_gamma"] == 0.1, "scheduler")
    require(early["folds"] == [0, 1] and early["planned_runs"] == 24, "EXP-004 phase 1")
    protocol = read_config("ccs_stage_a/config.json")["candidate"]
    diagnostic = read_config("ccs_stage_d/config.json")
    require(diagnostic["folds"] == ccs["folds"] == protocol["folds"] and
            diagnostic["methods"] == ccs["methods"] == protocol["methods"]
            and diagnostic["pollution_percent"] == [10, 20], "EXP-005 protocol")
    require(wine["learning_rate"] == ccs["initial_learning_rate"] == 0.1, "learning rate")
    require(wine["approved_training_seeds"] == [22, 33] and
            wine["methods"] == list(METHODS) and ccs["methods"] == list(METHODS[:3]),
            "training matrix")
    require(ccs["training_seed"] == 11 and ccs["folds"] == [0, 1], "EXP-005 scope")
    jobs = [("003", seed, f, "", run["run_id"])
            for cfg, seed in zip(adaptive, SEEDS) for run in cfg["runs"] for f in range(5)]
    jobs.extend(("004", s, f, r, m) for s in SEEDS for f in wine["folds"]
                for r in wine["pollution_percent"] for m in wine["methods"])
    jobs.extend(("005", 11, f, r, m) for f in ccs["folds"]
                for r in ccs["pollution_percent"] for m in ccs["methods"])
    with (SOURCE.parent / "runs.tsv").open(encoding="utf-8") as fp:
        keys = [(x["experiment"][-3:], int(x["seed"]), int(x["fold"]),
                 int(x["pollution_percent"]) if x["pollution_percent"] else "", x["method"])
                for x in csv.DictReader(fp, delimiter="\t")]
    require(len(keys) == len(jobs) == len(set(keys)) == 358 and set(keys) == set(jobs),
            "planned methods/seeds/folds/rates differ from historical run keys")
    return adaptive, wine, ccs


def dependencies():
    global np, torch, StandardScaler, KFold, alpha, first, later, scale, calib, ccs_b, ccs_c, ccs_d
    global clean_fold_label_scale, generate_pollution, fixed_batches
    import numpy as np
    import torch
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from experiments.adaptive_alpha import train_exp003 as alpha
    from experiments.robust_gar import train_phase1 as first, phase2a_train as later
    from experiments.robust_gar.phase2b_scale_gar import train_phase2b as scale, calibrate as calib
    from experiments.robust_gar.phase2c.calibrate import fixed_batches
    from experiments.robust_gar.pollution import clean_fold_label_scale, generate_pollution
    from experiments.ccs_stage_b import train as ccs_b
    from experiments.ccs_stage_c import diagnose as ccs_c
    from experiments.ccs_stage_d import diagnose as ccs_d
    import inspect
    for function, arity in ((first.train_one, 9), (later.train_one, 9), (alpha.train_fold, 9),
                            (ccs_b.train_one, 3), (ccs_c.diagnose, 3), (ccs_d.diagnose, 3)):
        inspect.signature(function).bind(*([None] * arity))
    require(all(v == UPSTREAM for v in (first.ORIGINAL, later.ORIGINAL, alpha.ORIGINAL_DIR,
                                         ccs_b.ORIGINAL)), "upstream path mismatch")


def split(source, out, is_ccs):
    # CSV bytes are hashed in full. Only the development rows are converted to numbers.
    n, d, held = (1030, 8, 206) if is_ccs else (4898, 11, 979)
    order = np.random.RandomState(123).permutation(n).astype(np.int64)
    outer = order[held:]
    selected = set(outer.tolist())
    x, y = np.full((n, d), np.nan), np.full((n, 1), np.nan)
    with source.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.reader(fp, delimiter="," if is_ccs else ";")
        require(len(next(reader)) == d+1, "source header")
        count = 0
        for i, row in enumerate(reader):
            count += 1
            if i in selected:
                x[i] = row[:-1]
                y[i, 0] = float(row[-1])
    require(count == n and np.isfinite(x[outer]).all() and np.isfinite(y[outer]).all(),
            "source rows")
    folds, scales = {}, {}
    for f, (a, b) in enumerate(KFold(5, shuffle=False).split(outer)):
        tr, val = outer[a], outer[b]
        require(not set(tr) & set(val) and set(tr) | set(val) == selected, "split overlap")
        folds[f"fold_{f}_train_positions"] = a
        folds[f"fold_{f}_validation_positions"] = b
        folds[f"fold_{f}_train_indices"] = tr
        folds[f"fold_{f}_validation_indices"] = val
        if is_ccs and f > 1:
            continue
        scaler = StandardScaler().fit(x[tr])
        scales[f"fold_{f}_mean"] = scaler.mean_
        scales[f"fold_{f}_scale"] = scaler.scale_
    np.savez(out/"partitions.npz", outer_train=outer, **folds, **scales)
    return x, y, outer, folds, scales


def calibrations(data, cfg, out, is_ccs):
    x, y, outer, folds, _ = data
    base = out / "stage_a"
    (base / "protocol/pollution").mkdir(parents=True)
    groups, duplicates = {}, {}
    matrix = []
    for f in cfg["folds"]:
        tr, val = folds[f"fold_{f}_train_indices"], folds[f"fold_{f}_validation_indices"]
        standard = StandardScaler().fit(x[tr])
        xx = standard.transform(x[tr]).astype(np.float32)
        vx = standard.transform(x[val]).astype(np.float32)
        if is_ccs:
            duplicates[f"fold{f}_train_vs_validation"] = ccs_b.cross_duplicate_stats(x, tr, val)
            order_hash, steps = ccs_b.batch_order_hash(tr)
            require(steps == 200, "CCS batch count")
        sy, rule, _ = clean_fold_label_scale(y[tr, 0])
        delta = cfg["huber_kappa"] * sy
        for pct in cfg["pollution_percent"]:
            random_seed = (51000 if is_ccs else 41000) + 100*f + pct
            noise = generate_pollution(y[tr, 0], tr, pct/100, sy, random_seed)
            artifact = f"protocol/pollution/fold{f}_{pct}pct.npz"
            np.savez(base/artifact, **noise, train_raw_indices=tr, validation_raw_indices=val)
            dirty = noise["corrupted_train_labels"].astype(np.float32).reshape(-1, 1)
            for seed in ((11,) if is_ccs else SEEDS):
                ccs_b.seed_all(seed)
                model = ccs_b.original_mlp_class()(input_dim=x.shape[1], hidden_sizes=(16, 32, 16, 8),
                                                   activation="elu", num_classes=1).cpu()
                positions = (calib.fixed_training_batches(len(tr)) if seed == 11
                             else fixed_batches(len(tr), seed))
                proof = calib.calibrate_on_training_arrays(xx, dirty, positions, model, delta)
                require(proof["float32_weighted_match_relative_error"] <= 1e-6, "calibration error")
                record = dict(seed=seed, fold=f, pollution_percent=pct, pollution_seed=random_seed,
                              label_scale=sy, label_scale_rule=rule, huber_delta=delta,
                              gamma_preflight=proof["gamma"], artifact=artifact,
                              artifact_sha256=digest(base/artifact).upper(),
                              fixed_batch_raw_indices_sha256=sha256(tr[positions].tobytes()).hexdigest(),
                              gamma_float32_weighted_match_relative_error=proof[
                                  "float32_weighted_match_relative_error"], calibration=proof)
                matrix.append(record)
                if is_ccs:
                    groups[f, pct] = dict(train_indices=tr, validation_indices=val, train_x=xx,
                        validation_x=vx, validation_y=y[val].astype(np.float32), train_y=dirty,
                        gamma_row=record, model_hash=ccs_b.model_initial_hash(model),
                        batch_order_100epoch_sha256=order_hash, steps=steps)
    write(base/"calibrations.json", matrix)
    return matrix, groups, duplicates


def adaptive(data, configs, out):
    for cfg in configs:
        seed = cfg["training"]["seed"]
        folder = out / f"seed_{seed}"
        folder.mkdir()
        write(folder/"config.json", cfg)
        for run in cfg["runs"]:
            for f in range(5):
                summary = alpha.train_fold(cfg, run, f, *data, folder)
                yield seed, f, "", run["run_id"], summary


def wine(data, cfg, out):
    matrix, _, _ = calibrations(data, cfg, out, False)
    origins = {1: read_config("robust_gar/config.json"), 2: read_config("robust_gar/phase2a_config.json")}
    original = later.RobustGARLoss
    # Each method for a fold and pollution rate reads the same artifact.
    phases = [(11, (0, 1), ("GAR", "H-GAR", "MH-GAR")),
              (11, (2, 3, 4), ("GAR", "H-GAR", "MH-GAR")),
              (11, range(5), ("Scale-GAR",)), (22, range(5), METHODS), (33, range(5), METHODS)]
    for seed, active_folds, methods in phases:
        for method in methods:
            for row in matrix:
                if row["seed"] != seed or row["fold"] not in active_folds:
                    continue
                f, pct = row["fold"], row["pollution_percent"]
                trainer = first if seed == 11 and f < 2 and method != "Scale-GAR" else later
                gamma, delta = row["gamma_preflight"], row["huber_delta"]
                info = dict(experiment_id="EXP-004-replay", method=method, fold=f,
                            pollution_rate=pct/100, pollution_seed=row["pollution_seed"],
                            delta=delta, gamma=gamma if method == "Scale-GAR" else None,
                            model_initialization_seed=seed, dataloader_shuffle_seed=seed,
                            pollution_artifact=str(out/"stage_a"/row["artifact"]),
                            pollution_artifact_sha256=row["artifact_sha256"], alpha=0.2)
                try:
                    if method == "Scale-GAR":
                        scale.ScaleCriterion.gamma = gamma
                        scale.ScaleCriterion.delta = delta
                        later.RobustGARLoss = scale.ScaleCriterion
                    summary = trainer.train_one(origins[1 if trainer is first else 2], info, {},
                                                *data, out/f"seed_{seed}")
                finally:
                    later.RobustGARLoss = original
                yield seed, f, pct, method, summary


def concrete(data, cfg, out):
    _, groups, duplicates = calibrations(data, cfg, out, True)
    for (f, pct), group in groups.items():
        for method in cfg["methods"]:
            row = dict(experiment_id="EXP-005-replay", fold=f, pollution_percent=pct,
                       training_seed=11, method=method, learning_rate=0.1,
                       pollution_seed=group["gamma_row"]["pollution_seed"],
                       shared_pollution_sha256=group["gamma_row"]["artifact_sha256"])
            summary = ccs_b.train_one(row, group, out/"stage_b/results"/f"fold{f}")
            yield 11, f, pct, method, summary
    ccs_c.diagnose(groups, out, duplicates)
    ccs_d.diagnose(groups, out, duplicates)


def summarize_new(out, expected):
    """Summarize new validation runs independently, with no historical values as inputs."""
    from collections import defaultdict
    from statistics import mean
    with (out / "validation.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    keys = {(r["seed"], r["fold"], r["pollution_percent"], r["method"]) for r in rows}
    require(len(keys) == len(rows) == expected, "incomplete or duplicated new records")
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"], r["seed"], r["pollution_percent"]].append(float(r["validation_mae"]))
    with (out / "by_seed.csv").open("x", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["method", "seed", "pollution_percent", "fold_count", "validation_mae"])
        for group, scores in sorted(groups.items()):
            require(len(scores) == (2 if expected == 18 else 5), "incomplete fold group")
            writer.writerow([*group, len(scores), mean(scores)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="verify unique historical keys only")
    mode.add_argument("--check-imports", action="store_true", help="no data, models or fits")
    mode.add_argument("--train", choices=["003", "004", "005"], help="explicit full training request")
    parser.add_argument("--csv", type=Path, help="unmodified UCI source")
    parser.add_argument("--out", type=Path, help="must not exist")
    args = parser.parse_args()
    cfg = configurations()
    print("EXP-003: 100 | EXP-004: 240 | EXP-005: 18 | 358 unique run keys verified")
    if args.plan:
        return
    dependencies()
    if args.check_imports:
        print("Historical modules imported. No models or data loaded.")
        return
    if not args.csv or not args.out:
        parser.error("--train requires --csv and --out")
    is_ccs = args.train == "005"
    raw = read_config("ccs_stage_a/config.json")["source"] if is_ccs else cfg[0][0]["dataset"]
    require(digest(args.csv).upper() == raw["raw_csv_sha256"], "unexpected UCI source digest")
    model = (UPSTREAM/"models.py").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(model).hexdigest() == MODEL_LF_HASH, "expected GAR commit 981c33cc589b models.py")
    torch.set_num_threads(1)
    out = args.out.resolve()
    out.mkdir(parents=True)
    tasks = {"003": (adaptive, cfg[0], 100), "004": (wine, cfg[1], 240), "005": (concrete, cfg[2], 18)}
    task, settings, count = tasks[args.train]
    try:
        write(out/"run.json", dict(experiment=args.train, active_settings=settings,
              command=sys.argv, python=sys.version, torch=torch.__version__, numpy=np.__version__,
              input_sha256=digest(args.csv), models_sha256_lf=MODEL_LF_HASH,
              selection="minimum clean validation MAE", heldout_evaluation=False,
              source_hashes={p.relative_to(SOURCE).as_posix(): digest(p)
                             for p in SOURCE.rglob("*") if p.suffix in (".py", ".json")}))
        data = split(args.csv, out, is_ccs)
        completed = 0
        with (out/"validation.csv").open("x", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(["seed", "fold", "pollution_percent", "method", "best_epoch_1based",
                             "validation_mae", "validation_rmse", "validation_pearson",
                             "validation_spearman", "validation_full_kl_loss"])
            for seed, f, rate, method, result in task(data, settings, out):
                metrics = result["best_epoch_metrics" if args.train == "003" else "best_checkpoint_metrics"]
                epoch = result["best_epoch"] + int(args.train == "003")
                writer.writerow([seed, f, rate, method, epoch] + [
                    metrics["validation_" + k] for k in ("mae", "rmse", "pearson", "spearman", "full_kl_loss")])
                fp.flush()
                completed += 1
        require(completed == count, "unexpected completed run count")
        summarize_new(out, count)
        write(out/"complete.json", dict(runs=completed, sha256=digest(out/"validation.csv")))
    except BaseException:
        (out/"STOPPED.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
