"""October core routines. Use source/replay.py as the public entry point."""
from __future__ import annotations
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset
from experiments.robust_gar.pollution import hash_file
from experiments.robust_gar.robust_gar import CenterConvergenceError, RobustGARLoss
HERE = Path(__file__).absolute().parent
ROOT = HERE.parent.parent
ORIGINAL = ROOT.parents[2] / "original/GAR"


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(str(temporary), str(path))


def write_csv(path, rows):
    if not rows:
        return
    temporary = Path(path).with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def load_original_class(filename, class_name):
    spec = importlib.util.spec_from_file_location("frozen_" + filename, str(ORIGINAL / filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def finite(value, name):
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError("nonfinite {}: {}".format(name, number))
    return number


def metrics(pred, truth):
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(truth, dtype=np.float64).reshape(-1)
    return {
        "mae": finite(np.abs(p-y).mean(), "MAE"),
        "rmse": finite(np.sqrt(np.square(p-y).mean()), "RMSE"),
        "pearson": finite(np.corrcoef(y, p)[0, 1], "Pearson"),
        "spearman": finite(stats.spearmanr(y, p)[0], "Spearman"),
    }


def evaluate(model, loader, method, delta):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            prediction, _ = model(x)
            predictions.append(prediction)
            targets.append(y)
        prediction = torch.cat(predictions)
        target = torch.cat(targets)
        result = metrics(prediction.numpy(), target.numpy())
        _, info = RobustGARLoss(method, delta)(prediction, target, return_info=True)
    result.update({
        "original_scaled_loss": finite(info["original_scaled_loss"], "eval scaled loss"),
        "full_kl_loss": finite(info["full_kl_loss"], "eval full KL"),
        "components": info["components"],
        "kl_weights": info["kl_weights"],
        "m_center_solver": info["m_center_solver"],
    })
    return result


def baseline_parity():
    target = torch.tensor([[1.], [2.], [3.], [4.], [5.], [6.]], dtype=torch.float64)
    value = [[0.8], [2.4], [2.6], [4.2], [4.9], [6.4]]
    reference_prediction = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    candidate_prediction = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    reference = load_original_class("loss.py", "GAR")(alpha=0.2, version="GAR", device="cpu")
    a = reference(reference_prediction, target)
    b = RobustGARLoss("GAR")(candidate_prediction, target)
    ga = torch.autograd.grad(a, reference_prediction)[0]
    gb = torch.autograd.grad(b, candidate_prediction)[0]
    if not torch.allclose(a, b, atol=1e-10, rtol=1e-10) or not torch.allclose(ga, gb, atol=1e-10, rtol=1e-9):
        raise RuntimeError("frozen GAR value/gradient mismatch")
    return {"reference_loss": float(a), "candidate_loss": float(b),
            "max_gradient_difference": float((ga-gb).abs().max())}


def train_one(config, run, input_paths, raw_x, raw_y, outer_train, folds, scalers, outdir):
    method, fold, rate = run["method"], int(run["fold"]), float(run["pollution_rate"])
    run_id = "{}_fold{}_pollution{}pct".format(method.replace("-", "_"), fold, int(round(rate*100)))
    run_dir = outdir / run_id
    if run_dir.exists():
        raise RuntimeError("refusing to overwrite {}".format(run_dir))
    run_dir.mkdir(parents=True)
    train_indices = folds["fold_{}_train_indices".format(fold)]
    val_indices = folds["fold_{}_validation_indices".format(fold)]
    if not np.array_equal(train_indices, outer_train[folds["fold_{}_train_positions".format(fold)]]):
        raise RuntimeError("fold train indices mismatch")
    if not np.array_equal(val_indices, outer_train[folds["fold_{}_validation_positions".format(fold)]]):
        raise RuntimeError("fold validation indices mismatch")
    pollution_path = Path(run["pollution_artifact"])
    if hash_file(pollution_path) != run["pollution_artifact_sha256"]:
        raise RuntimeError("shared pollution artifact hash mismatch")
    with np.load(str(pollution_path)) as artifact:
        if not np.array_equal(artifact["selected_raw_indices"], train_indices[artifact["selected_train_positions"]]):
            raise RuntimeError("pollution indices inconsistent with fold")
        if not np.array_equal(artifact["clean_train_labels"], raw_y[train_indices, 0]):
            raise RuntimeError("pollution clean labels mismatch")
        train_y = artifact["corrupted_train_labels"].astype(np.float32).reshape(-1, 1)
    scaler = StandardScaler().fit(raw_x[train_indices])
    np.testing.assert_array_equal(scaler.mean_, scalers["fold_{}_mean".format(fold)])
    np.testing.assert_array_equal(scaler.scale_, scalers["fold_{}_scale".format(fold)])
    train_x = scaler.transform(raw_x[train_indices]).astype(np.float32)
    val_x = scaler.transform(raw_x[val_indices]).astype(np.float32)
    val_y = raw_y[val_indices].astype(np.float32)
    train_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    val_ds = TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y))
    seed = int(run["model_initialization_seed"])
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True,
                              num_workers=0, generator=torch.Generator().manual_seed(run["dataloader_shuffle_seed"]))
    train_eval = DataLoader(train_ds, batch_size=256, shuffle=False, drop_last=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, drop_last=False, num_workers=0)
    if len(train_loader) != 12:
        raise RuntimeError("EXP-003 step count mismatch")
    total_steps = len(train_loader) * 100
    MLP = load_original_class("models.py", "MLP")
    model = MLP(input_dim=11, hidden_sizes=(16, 32, 16, 8), activation="elu", num_classes=1).cpu()
    initial_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest().upper()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 75], gamma=0.1)
    delta = float(run["delta"])
    criterion = RobustGARLoss(method, delta=delta)
    run_config = dict(run)
    run_config.update({"command": " ".join([sys.executable] + sys.argv),
                       "run_id": run_id, "epochs": 100, "batch_size": 256, "drop_last": True,
                       "total_steps": total_steps, "total_steps_formula": "len(train_loader)*epochs",
                       "model_initial_parameters_sha256": initial_hash,
                       "model_source_sha256": hash_file(ORIGINAL / "models.py"),
                       "candidate_loss_sha256": hash_file(HERE / "robust_gar.py"),
                       "trainer_sha256": hash_file(HERE / "phase2a_train.py"),
                       "validation_labels_clean": True, "test_set_used": False})
    atomic_json(run_dir / "run_config.json", run_config)
    epochs = []
    steps = []
    best = None
    counters = {"nonfinite_loss_batches": 0, "nonfinite_gradient_batches": 0,
                "nonfinite_gradient_elements": 0, "m_center_failures": 0,
                "training_exceptions": 0}
    start = time.perf_counter()
    global_step = 0
    for epoch in range(100):
        epoch_start = time.perf_counter()
        model.train()
        for batch, (x, y) in enumerate(train_loader):
            optimizer.zero_grad()
            prediction, _ = model(x)
            try:
                loss, info = criterion(prediction, y, return_info=True)
            except CenterConvergenceError:
                counters["m_center_failures"] += 1
                atomic_json(run_dir / "failure_counters.json", counters)
                raise
            except Exception:
                counters["training_exceptions"] += 1
                atomic_json(run_dir / "failure_counters.json", counters)
                raise
            if not torch.isfinite(loss):
                counters["nonfinite_loss_batches"] += 1
                atomic_json(run_dir / "failure_counters.json", counters)
                raise RuntimeError("nonfinite loss at {}".format(global_step))
            loss.backward()
            invalid = sum(int((~torch.isfinite(p.grad)).sum().item()) for p in model.parameters() if p.grad is not None)
            if invalid:
                counters["nonfinite_gradient_batches"] += 1
                counters["nonfinite_gradient_elements"] += invalid
                atomic_json(run_dir / "failure_counters.json", counters)
                raise RuntimeError("nonfinite gradient at {}".format(global_step))
            optimizer.step()
            solver = info["m_center_solver"]
            steps.append({"epoch": epoch+1, "batch": batch, "step": global_step,
                          "scaled_loss": info["original_scaled_loss"], "full_kl_loss": info["full_kl_loss"],
                          **{"component_"+k: v for k,v in info["components"].items()},
                          **{"weight_"+k: v for k,v in info["kl_weights"].items()},
                          "m_center_iterations": solver["iterations"] if solver else "",
                          "m_center_converged": solver["converged"] if solver else "",
                          "m_center_optimality_residual": solver["optimality_residual"] if solver else ""})
            global_step += 1
        scheduler.step()
        train_result = evaluate(model, train_eval, method, delta)
        val_result = evaluate(model, val_loader, method, delta)
        epoch_steps = steps[-len(train_loader):]
        row = {"run_id": run_id, "epoch": epoch+1,
               "learning_rate": float(optimizer.param_groups[0]["lr"]),
               "train_mae": train_result["mae"], "train_rmse": train_result["rmse"],
               "train_pearson": train_result["pearson"], "train_spearman": train_result["spearman"],
               "validation_mae": val_result["mae"], "validation_rmse": val_result["rmse"],
               "validation_pearson": val_result["pearson"], "validation_spearman": val_result["spearman"],
               "train_batch_scaled_loss": float(np.mean([s["scaled_loss"] for s in epoch_steps])),
               "train_batch_full_kl_loss": float(np.mean([s["full_kl_loss"] for s in epoch_steps])),
               "validation_full_kl_loss": val_result["full_kl_loss"],
               **{"validation_component_"+k: v for k,v in val_result["components"].items()},
               **{"validation_weight_"+k: v for k,v in val_result["kl_weights"].items()},
               "m_center_iterations_mean": float(np.mean([s["m_center_iterations"] for s in epoch_steps])) if method == "MH-GAR" else "",
               "m_center_optimality_residual_max": float(np.max([s["m_center_optimality_residual"] for s in epoch_steps])) if method == "MH-GAR" else "",
               "seconds": time.perf_counter() - epoch_start}
        epochs.append(row)
        if best is None or row["validation_mae"] < best["validation_mae"]:
            best = copy.deepcopy(row)
            torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "epoch": epoch+1,
                        "validation_metrics": val_result, "run_config": run_config}, str(run_dir / "best_checkpoint.pt"))
        write_csv(run_dir / "epoch_metrics.csv", epochs)
        write_csv(run_dir / "step_trace.csv", steps)
        if epoch+1 in (1, 25, 50, 75, 100):
            print("{} epoch={} val_mae={:.6f}".format(run_id, epoch+1, row["validation_mae"]), flush=True)
    if global_step != total_steps:
        raise RuntimeError("optimizer step count mismatch")
    solver_steps = [s for s in steps if s["m_center_converged"] != ""]
    summary = {"run_id": run_id, "method": method, "fold": fold, "pollution_rate": rate,
               "best_epoch": best["epoch"], "best_validation_mae": best["validation_mae"],
               "best_checkpoint_metrics": best, "total_optimizer_steps": global_step,
               "elapsed_seconds": time.perf_counter()-start, "counters": counters,
               "m_center_iterations_mean": float(np.mean([s["m_center_iterations"] for s in solver_steps])) if solver_steps else None,
               "m_center_iterations_max": int(max(s["m_center_iterations"] for s in solver_steps)) if solver_steps else None,
               "m_center_optimality_residual_max": float(max(s["m_center_optimality_residual"] for s in solver_steps)) if solver_steps else None,
               "m_center_convergence_rate": float(np.mean([s["m_center_converged"] for s in solver_steps])) if solver_steps else None,
               "run_config": str(run_dir / "run_config.json"),
               "checkpoint_path": str(run_dir / "best_checkpoint.pt"),
               "epoch_metrics_path": str(run_dir / "epoch_metrics.csv"),
               "step_trace_path": str(run_dir / "step_trace.csv")}
    atomic_json(run_dir / "summary.json", summary)
    return summary
