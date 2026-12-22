"""October core routines. Use source/replay.py as the public entry point."""
from __future__ import annotations
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset
from experiments.adaptive_alpha.adaptive_gar import AdaptiveGARLoss, EntropyGuidedAlpha, FixedAlpha, LinearAlpha, component_losses, full_kl_loss, original_scaled_loss, solve_entropy_alpha
SCRIPT_DIR = Path(__file__).absolute().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
ORIGINAL_DIR = PROJECT_ROOT.parents[2] / "original/GAR"


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(str(temporary), str(path))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def load_original_mlp():
    path = ORIGINAL_DIR / "models.py"
    spec = importlib.util.spec_from_file_location("frozen_gar_models", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MLP


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def finite_float(value, name):
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError("non-finite {}: {}".format(name, result))
    return result


def regression_metrics(prediction, target):
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    difference = prediction - target
    values = {
        "mae": np.abs(difference).mean(),
        "rmse": np.sqrt(np.square(difference).mean()),
        "pearson": np.corrcoef(target, prediction, rowvar=False)[0, 1],
        "spearman": stats.spearmanr(target, prediction)[0],
    }
    return {key: finite_float(value, key) for key, value in values.items()}


def build_strategy(run, total_steps):
    family = run["family"]
    if family == "fixed":
        return FixedAlpha(run["alpha"])
    if family == "linear":
        return LinearAlpha(total_steps=total_steps, start=run["start"], end=run["end"])
    if family == "entropy":
        return EntropyGuidedAlpha(
            target_entropy=run["target_entropy"], bounds=(0.2, 3.0)
        )
    raise ValueError("unknown run family: {}".format(family))


def eval_selection(run, components, total_steps, last_step):
    family = run["family"]
    if family == "fixed":
        alpha = float(run["alpha"])
        entropy = float(
            build_strategy(run, total_steps).select(components.detach(), step=0).entropy
        )
        return alpha, entropy, "fixed"
    if family == "linear":
        selection = build_strategy(run, total_steps).select(
            components.detach(), step=max(0, min(last_step, total_steps - 1))
        )
        return selection.alpha, selection.entropy, selection.location
    selection = solve_entropy_alpha(
        components.detach(), run["target_entropy"], bounds=(0.2, 3.0)
    )
    return selection.alpha, selection.entropy, selection.location


def evaluate(model, loader, run, total_steps, last_step):
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for features, target in loader:
            prediction, _ = model(features)
            predictions.append(prediction.cpu())
            targets.append(target.cpu())
    prediction = torch.cat(predictions, dim=0)
    target = torch.cat(targets, dim=0)
    metrics = regression_metrics(prediction.numpy(), target.numpy())
    components = component_losses(prediction, target)
    alpha, entropy, location = eval_selection(
        run, components, total_steps=total_steps, last_step=last_step
    )
    metrics.update({
        "original_scaled_loss": finite_float(
            original_scaled_loss(components, alpha).item(), "eval original scaled loss"
        ),
        "full_kl_loss": finite_float(
            full_kl_loss(components, alpha).item(), "eval full KL loss"
        ),
        "alpha": finite_float(alpha, "eval alpha"),
        "weight_entropy": finite_float(entropy, "eval entropy"),
        "alpha_location": location,
    })
    return metrics


def make_loaders(raw_x, raw_y, train_indices, val_indices, frozen_scalers, fold, seed, batch_size):
    scaler = StandardScaler().fit(raw_x[train_indices])
    np.testing.assert_array_equal(scaler.mean_, frozen_scalers["fold_{}_mean".format(fold)])
    np.testing.assert_array_equal(scaler.scale_, frozen_scalers["fold_{}_scale".format(fold)])
    train_x = scaler.transform(raw_x[train_indices]).astype(np.float32)
    val_x = scaler.transform(raw_x[val_indices]).astype(np.float32)
    train_y = raw_y[train_indices].astype(np.float32)
    val_y = raw_y[val_indices].astype(np.float32)
    train_dataset = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    val_dataset = TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        generator=generator,
    )
    train_eval_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0
    )
    return train_loader, train_eval_loader, val_loader


def train_fold(config, run, fold, raw_x, raw_y, outer_train, folds, frozen_scalers, output_dir):
    seed = int(config["training"]["seed"])
    epochs = int(config["training"]["epochs"])
    batch_size = int(config["training"]["batch_size"])
    train_positions = folds["fold_{}_train_positions".format(fold)]
    val_positions = folds["fold_{}_validation_positions".format(fold)]
    train_indices = outer_train[train_positions]
    val_indices = outer_train[val_positions]

    set_seed(seed)
    train_loader, train_eval_loader, val_loader = make_loaders(
        raw_x, raw_y, train_indices, val_indices, frozen_scalers, fold, seed, batch_size
    )
    loader_length = len(train_loader)
    total_steps = loader_length * epochs
    if loader_length != math.floor(len(train_indices) / batch_size):
        raise RuntimeError("drop_last loader length is inconsistent")

    MLP = load_original_mlp()
    model = MLP(
        input_dim=config["model"]["input_dim"],
        hidden_sizes=tuple(config["model"]["hidden_sizes"]),
        activation=config["model"]["activation"].lower(),
        num_classes=config["model"]["output_dim"],
    ).cpu()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        momentum=config["training"]["momentum"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=config["training"]["milestones_epochs"],
        gamma=config["training"]["gamma"],
    )
    strategy = build_strategy(run, total_steps=total_steps)
    criterion = AdaptiveGARLoss(strategy)

    fold_dir = output_dir / run["run_id"] / "fold_{}".format(fold)
    fold_dir.mkdir(parents=True, exist_ok=True)
    fold_config = {
        "experiment_id": config["experiment_id"],
        "run": run,
        "fold": fold,
        "seed": seed,
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(val_indices)),
        "batch_size": batch_size,
        "drop_last": True,
        "len_train_loader": loader_length,
        "epochs": epochs,
        "total_optimizer_steps": total_steps,
        "total_steps_formula": "len(train_loader) * epochs",
        "test_features_loaded_or_transformed": False,
        "model_source": str(ORIGINAL_DIR / "models.py"),
        "model_source_sha256": sha256_file(ORIGINAL_DIR / "models.py"),
        "adaptive_loss_source_sha256": sha256_file(SCRIPT_DIR / "adaptive_gar.py"),
        "trainer_source_sha256": sha256_file(SCRIPT_DIR / "train_exp003.py"),
    }
    atomic_json(fold_dir / "run_config.json", fold_config)

    epoch_rows = []
    trace_rows = []
    best = None
    best_state = None
    global_step = 0
    nonfinite = {
        "loss_batches": 0,
        "component_batches": 0,
        "gradient_batches": 0,
        "gradient_elements": 0,
    }
    fold_start = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        batch_scaled = []
        batch_full = []
        batch_alphas = []
        batch_entropies = []
        locations = {"lower": 0, "interior": 0, "upper": 0}
        unreachable = 0
        current_lr = float(optimizer.param_groups[0]["lr"])

        for batch_index, (features, target) in enumerate(train_loader):
            optimizer.zero_grad()
            prediction, _ = model(features)
            try:
                loss, info = criterion(prediction, target, step=global_step, return_info=True)
            except ValueError as error:
                nonfinite["component_batches"] += 1
                raise RuntimeError("invalid GAR components at step {}".format(global_step)) from error
            if not torch.isfinite(loss):
                nonfinite["loss_batches"] += 1
                raise RuntimeError("non-finite loss at step {}".format(global_step))
            loss.backward()
            gradient_nonfinite = 0
            for parameter in model.parameters():
                if parameter.grad is not None:
                    gradient_nonfinite += int((~torch.isfinite(parameter.grad)).sum().item())
            if gradient_nonfinite:
                nonfinite["gradient_batches"] += 1
                nonfinite["gradient_elements"] += gradient_nonfinite
                raise RuntimeError("non-finite gradient at step {}".format(global_step))
            optimizer.step()

            alpha = finite_float(info["alpha"], "alpha")
            entropy = finite_float(info["entropy"], "weight entropy")
            scaled = finite_float(info["original_scaled_loss"], "scaled loss")
            full = finite_float(info["full_kl_loss"], "full KL loss")
            location = info["alpha_location"]
            batch_scaled.append(scaled)
            batch_full.append(full)
            batch_alphas.append(alpha)
            batch_entropies.append(entropy)
            if location in locations:
                locations[location] += 1
                if (
                    run["family"] == "entropy"
                    and location in ("lower", "upper")
                    and abs(entropy - run["target_entropy"]) > 1e-6
                ):
                    unreachable += 1
            trace_rows.append({
                "run_id": run["run_id"],
                "fold": fold,
                "epoch": epoch,
                "batch": batch_index,
                "optimizer_step": global_step,
                "learning_rate": current_lr,
                "alpha": alpha,
                "weight_entropy": entropy,
                "alpha_location": location,
                "target_unreachable": int(
                    run["family"] == "entropy"
                    and location in ("lower", "upper")
                    and abs(entropy - run["target_entropy"]) > 1e-6
                ),
                "original_scaled_loss": scaled,
                "full_kl_loss": full,
                "component_standardized": info["components"][0],
                "component_mae": info["components"][1],
                "component_centered": info["components"][2],
            })
            global_step += 1

        scheduler.step()
        train_metrics = evaluate(model, train_eval_loader, run, total_steps, global_step - 1)
        val_metrics = evaluate(model, val_loader, run, total_steps, global_step - 1)
        denominator = float(loader_length)
        dynamic = run["family"] == "entropy"
        row = {
            "run_id": run["run_id"],
            "fold": fold,
            "epoch": epoch,
            "learning_rate": current_lr,
            "optimizer_steps_completed": global_step,
            "train_batch_original_scaled_loss": np.mean(batch_scaled),
            "train_batch_full_kl_loss": np.mean(batch_full),
            "train_mae": train_metrics["mae"],
            "train_rmse": train_metrics["rmse"],
            "train_pearson": train_metrics["pearson"],
            "train_spearman": train_metrics["spearman"],
            "train_eval_original_scaled_loss": train_metrics["original_scaled_loss"],
            "train_eval_full_kl_loss": train_metrics["full_kl_loss"],
            "validation_mae": val_metrics["mae"],
            "validation_rmse": val_metrics["rmse"],
            "validation_pearson": val_metrics["pearson"],
            "validation_spearman": val_metrics["spearman"],
            "validation_original_scaled_loss": val_metrics["original_scaled_loss"],
            "validation_full_kl_loss": val_metrics["full_kl_loss"],
            "alpha_mean": np.mean(batch_alphas),
            "alpha_min": np.min(batch_alphas),
            "alpha_max": np.max(batch_alphas),
            "alpha_first": batch_alphas[0],
            "alpha_last": batch_alphas[-1],
            "weight_entropy_mean": np.mean(batch_entropies),
            "weight_entropy_min": np.min(batch_entropies),
            "weight_entropy_max": np.max(batch_entropies),
            "lower_rate": locations["lower"] / denominator if dynamic else "",
            "interior_rate": locations["interior"] / denominator if dynamic else "",
            "upper_rate": locations["upper"] / denominator if dynamic else "",
            "target_unreachable_rate": unreachable / denominator if dynamic else "",
            "nonfinite_loss_batches_cumulative": nonfinite["loss_batches"],
            "nonfinite_component_batches_cumulative": nonfinite["component_batches"],
            "nonfinite_gradient_batches_cumulative": nonfinite["gradient_batches"],
            "nonfinite_gradient_elements_cumulative": nonfinite["gradient_elements"],
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        row = {
            key: finite_float(value, key)
            if isinstance(value, (float, np.floating)) and value != ""
            else value
            for key, value in row.items()
        }
        epoch_rows.append(row)
        if best is None or row["validation_mae"] < best["validation_mae"]:
            best = copy.deepcopy(row)
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "model_state_dict": best_state,
                    "epoch": epoch,
                    "validation_metrics": val_metrics,
                    "run": run,
                    "fold": fold,
                    "seed": seed,
                },
                str(fold_dir / "best_checkpoint.pt"),
            )
        write_csv(fold_dir / "epoch_metrics.csv", epoch_rows)
        write_csv(fold_dir / "alpha_trace.csv", trace_rows)
        if epoch in (0, 24, 49, 74, 99):
            print(
                "{} fold={} epoch={:03d} val_mae={:.6f} alpha_mean={:.4f}".format(
                    run["run_id"], fold, epoch + 1, row["validation_mae"], row["alpha_mean"]
                ),
                flush=True,
            )

    if global_step != total_steps:
        raise RuntimeError("optimizer step count mismatch: {} != {}".format(global_step, total_steps))
    total_seconds = time.perf_counter() - fold_start
    all_alphas = [row["alpha"] for row in trace_rows]
    all_entropies = [row["weight_entropy"] for row in trace_rows]
    total_locations = {
        name: sum(1 for row in trace_rows if row["alpha_location"] == name)
        for name in ("lower", "interior", "upper")
    }
    dynamic = run["family"] == "entropy"
    fold_summary = {
        "run_id": run["run_id"],
        "family": run["family"],
        "fold": fold,
        "seed": seed,
        "best_epoch": int(best["epoch"]),
        "best_validation_mae": best["validation_mae"],
        "best_epoch_metrics": best,
        "len_train_loader": loader_length,
        "epochs": epochs,
        "total_optimizer_steps": total_steps,
        "total_steps_formula": "len(train_loader) * epochs",
        "alpha": {
            "mean": finite_float(np.mean(all_alphas), "alpha mean"),
            "min": finite_float(np.min(all_alphas), "alpha min"),
            "max": finite_float(np.max(all_alphas), "alpha max"),
            "first": all_alphas[0],
            "last": all_alphas[-1],
        },
        "weight_entropy": {
            "mean": finite_float(np.mean(all_entropies), "entropy mean"),
            "min": finite_float(np.min(all_entropies), "entropy min"),
            "max": finite_float(np.max(all_entropies), "entropy max"),
        },
        "boundary_usage": {
            "counts": total_locations if dynamic else None,
            "rates": {
                key: value / float(total_steps) for key, value in total_locations.items()
            } if dynamic else None,
            "unreachable_count": sum(row["target_unreachable"] for row in trace_rows)
            if dynamic else None,
            "unreachable_rate": sum(row["target_unreachable"] for row in trace_rows)
            / float(total_steps) if dynamic else None,
        },
        "nonfinite": nonfinite,
        "training_seconds": finite_float(total_seconds, "training seconds"),
        "checkpoint_rule": "minimum validation MAE within this fold",
        "checkpoint_path": str(fold_dir / "best_checkpoint.pt"),
        "test_metrics": None,
    }
    atomic_json(fold_dir / "fold_summary.json", fold_summary)
    return fold_summary
