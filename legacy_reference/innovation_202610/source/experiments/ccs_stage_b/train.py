"""October core routines. Use source/replay.py as the public entry point."""
from __future__ import annotations
from collections import Counter
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
ROOT = Path(__file__).resolve().parents[2]
from experiments.robust_gar.phase2a_train import metrics
from experiments.robust_gar.robust_gar import RobustGARLoss
from experiments.robust_gar.phase2b_scale_gar.scale_gar import ScaleGARLoss
HERE = Path(__file__).resolve().parent
ORIGINAL = ROOT.parents[2] / "original/GAR"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def json_write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def csv_write(path, rows):
    if not rows:
        return
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def original_mlp_class():
    spec = importlib.util.spec_from_file_location("exp005_original_models", ORIGINAL / "models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MLP


def model_initial_hash(model):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest().upper()


def cross_duplicate_stats(x, a_indices, b_indices):
    a = Counter(tuple(x[i].tolist()) for i in a_indices)
    b = Counter(tuple(x[i].tolist()) for i in b_indices)
    common = a.keys() & b.keys()
    return {
        "identical_input_vector_unique_count": len(common),
        "identical_input_vector_pair_count": int(sum(a[k] * b[k] for k in common)),
        "matched_rows_on_first_side": int(sum(a[k] for k in common)),
        "matched_rows_on_second_side": int(sum(b[k] for k in common)),
    }


def batch_order_hash(raw_train_indices, epochs=100):
    ds = TensorDataset(torch.arange(len(raw_train_indices)))
    loader = DataLoader(ds, batch_size=256, shuffle=True, drop_last=True,
                        num_workers=0, generator=torch.Generator().manual_seed(11))
    h = hashlib.sha256()
    for _ in range(epochs):
        for (pos,) in loader:
            h.update(raw_train_indices[pos.numpy()].astype(np.int64).tobytes())
    return h.hexdigest().upper(), len(loader) * epochs


def method_criterion(method, delta, gamma):
    if method == "Scale-GAR":
        return ScaleGARLoss(gamma=gamma)
    return RobustGARLoss(method=method, delta=delta)


def forward_metrics(model, loader, criterion):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            p, _ = model(x)
            preds.append(p)
            targets.append(y)
        p = torch.cat(preds)
        y = torch.cat(targets)
        _, info = criterion(p, y, return_info=True)
    out = metrics(p.numpy(), y.numpy())
    out.update({
        "full_kl_loss": float(info["full_kl_loss"]),
        "scaled_loss": float(info["original_scaled_loss"]),
        "components": info["components"], "weights": info["kl_weights"],
    })
    return out


def train_one(row, group, output):
    method, fold, pct = row["method"], row["fold"], row["pollution_percent"]
    run_id = f"{method.replace('-', '_')}_fold{fold}_{pct}pct"
    target = output / run_id
    if target.exists():
        raise RuntimeError("refusing to overwrite " + str(target))
    target.mkdir(parents=True)
    seed_all(11)
    model = original_mlp_class()(input_dim=8, hidden_sizes=(16, 32, 16, 8), activation="elu", num_classes=1).cpu()
    if model_initial_hash(model) != group["model_hash"]:
        raise RuntimeError("initial model differs between methods")
    gamma = float(group["gamma_row"]["gamma_preflight"])
    delta = float(group["gamma_row"]["huber_delta"])
    criterion = method_criterion(method, delta, gamma)
    train_ds = TensorDataset(torch.from_numpy(group["train_x"]), torch.from_numpy(group["train_y"]),
                             torch.from_numpy(group["train_indices"].astype(np.int64)))
    val_ds = TensorDataset(torch.from_numpy(group["validation_x"]), torch.from_numpy(group["validation_y"]))
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True,
                              num_workers=0, generator=torch.Generator().manual_seed(11))
    train_eval = DataLoader(TensorDataset(torch.from_numpy(group["train_x"]), torch.from_numpy(group["train_y"])),
                            batch_size=256, shuffle=False, drop_last=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, drop_last=False, num_workers=0)
    steps_expected = len(train_loader) * 100
    if steps_expected != group["steps"]:
        raise RuntimeError("DataLoader optimizer step count changed")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 75], gamma=0.1)
    run_config = {
        **row, "run_id": run_id, "epochs": 100, "batch_size": 256, "drop_last": True,
        "optimizer": "SGD", "momentum": 0.9, "weight_decay": 1e-4,
        "scheduler": "MultiStepLR", "milestones": [50,75], "scheduler_gamma": 0.1,
        "optimizer_steps": steps_expected, "optimizer_steps_formula": "len(train_loader)*epochs",
        "alpha": 0.2, "huber_kappa": 2.0, "huber_delta": delta,
        "frozen_gamma": gamma if method == "Scale-GAR" else None,
        "model_initial_parameters_sha256": group["model_hash"],
        "batch_order_100epoch_sha256": group["batch_order_100epoch_sha256"],
        "trainer_sha256": sha(__file__),
        "robust_loss_sha256": sha(ROOT / "experiments/robust_gar/robust_gar.py"),
        "scale_loss_sha256": sha(ROOT / "experiments/robust_gar/phase2b_scale_gar/scale_gar.py"),
        "validation_labels_clean": True, "test_labels_read": False,
        "command": " ".join([sys.executable] + sys.argv),
    }
    json_write(target / "run_config.json", run_config)
    epochs = []
    trace = []
    counters = {"nonfinite_loss_batches":0, "nonfinite_gradient_batches":0,
                "nonfinite_gradient_elements":0,"nonfinite_parameter_batches":0,"exceptions":0}
    t0 = time.perf_counter()
    best = None
    step = 0
    h = hashlib.sha256()
    for epoch in range(1, 101):
        epoch_t0 = time.perf_counter()
        model.train()
        used_lr = float(optimizer.param_groups[0]["lr"])
        for batch, (xx, yy, raw_ids) in enumerate(train_loader):
            h.update(raw_ids.numpy().astype(np.int64).tobytes())
            optimizer.zero_grad()
            pred, _ = model(xx)
            try:
                loss, info = criterion(pred, yy, return_info=True)
            except Exception:
                counters["exceptions"] += 1
                json_write(target / "failure_counters.json", counters)
                raise
            if not torch.isfinite(loss):
                counters["nonfinite_loss_batches"] += 1
                json_write(target / "failure_counters.json", counters)
                raise RuntimeError(f"nonfinite loss at step {step}")
            if abs(float(loss)) > 1e12:
                raise RuntimeError(f"catastrophic loss magnitude at step {step}")
            loss.backward()
            bad = sum(int((~torch.isfinite(p.grad)).sum()) for p in model.parameters() if p.grad is not None)
            if bad:
                counters["nonfinite_gradient_batches"] += 1
                counters["nonfinite_gradient_elements"] += bad
                json_write(target / "failure_counters.json", counters)
                raise RuntimeError(f"nonfinite gradient at step {step}")
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                counters["nonfinite_parameter_batches"] += 1
                json_write(target / "failure_counters.json", counters)
                raise RuntimeError(f"nonfinite model parameter at step {step}")
            components, weights = info["components"], info["kl_weights"]
            trace.append({
                "epoch":epoch,"batch":batch,"step":step,"training_lr":used_lr,
                "scaled_loss":info["original_scaled_loss"],"full_kl_loss":info["full_kl_loss"],
                **{f"component_{k}":float(v) for k,v in components.items()},
                **{f"kl_weight_{k}":float(v) for k,v in weights.items()},
                **{f"p_over_L_{k}":float(weights[k]/components[k]) for k in components},
                "gamma":gamma if method=="Scale-GAR" else "",
            })
            step += 1
        scheduler.step()
        train = forward_metrics(model, train_eval, criterion)
        validation = forward_metrics(model, val_loader, criterion)
        last = trace[-len(train_loader):]
        erow = {
            "epoch":epoch,"training_lr":used_lr,"next_lr":float(optimizer.param_groups[0]["lr"]),
            **{f"train_{k}":train[k] for k in ("mae","rmse","pearson","spearman","full_kl_loss","scaled_loss")},
            **{f"validation_{k}":validation[k] for k in ("mae","rmse","pearson","spearman","full_kl_loss","scaled_loss")},
            **{f"validation_component_{k}":v for k,v in validation["components"].items()},
            **{f"validation_kl_weight_{k}":v for k,v in validation["weights"].items()},
            "train_batch_full_kl_loss":float(np.mean([s["full_kl_loss"] for s in last])),
            "train_batch_scaled_loss":float(np.mean([s["scaled_loss"] for s in last])),
            "elapsed_seconds":time.perf_counter()-epoch_t0,
        }
        if not all(math.isfinite(v) for v in erow.values() if isinstance(v, (float,int))):
            raise RuntimeError("nonfinite epoch metric")
        epochs.append(erow)
        if best is None or erow["validation_mae"] < best["validation_mae"]:
            best = copy.deepcopy(erow)
            torch.save({"model_state_dict":copy.deepcopy(model.state_dict()),
                        "best_epoch":epoch,"validation_metrics":validation,
                        "run_config":run_config}, target / "best_checkpoint.pt")
        csv_write(target / "epoch_metrics.csv", epochs)
        csv_write(target / "step_trace.csv", trace)
        if epoch in (1,25,50,75,100):
            print(f"{run_id} epoch={epoch} val_MAE={erow['validation_mae']:.6f} lr={used_lr:.4g}",flush=True)
    if step != steps_expected:
        raise RuntimeError("optimizer step count incomplete")
    if h.hexdigest().upper() != group["batch_order_100epoch_sha256"]:
        raise RuntimeError("actual training batch order differs from common audited order")
    summary = {"run_id":run_id,"method":method,"fold":fold,"pollution_percent":pct,
               "best_epoch":best["epoch"],"best_validation_mae":best["validation_mae"],
               "best_checkpoint_metrics":best,"optimizer_steps":step,
               "elapsed_seconds":time.perf_counter()-t0,"counters":counters,
               "actual_batch_order_100epoch_sha256":h.hexdigest().upper(),
               "gamma":gamma if method=="Scale-GAR" else None,
               "gamma_calibration_relative_error":group["gamma_row"]["gamma_float32_weighted_match_relative_error"],
               "run_config":str(target / "run_config.json"),
               "checkpoint":str(target / "best_checkpoint.pt"),
               "epoch_metrics":str(target / "epoch_metrics.csv"),
               "step_trace":str(target / "step_trace.csv")}
    json_write(target / "summary.json", summary)
    return summary
