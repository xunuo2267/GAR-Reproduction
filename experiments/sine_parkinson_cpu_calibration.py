"""Isolated train/dev preparation and approved CPU resource calibration only."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

from ccs_cpu_p2d_calibration import MemoryWatch, ResourceStop, available_bytes, write_json, sha256_array, GIB, STOP_AVAILABLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "original" / "GAR" / "data"
OUTPUT = ROOT / "results" / "calibration" / "cpu_p2d"
SEEDS = (123, 124)
WARMUP = 3
TIMED = 10


def prepare_one(name, run):
    source = SOURCE / ("sine.npz" if name == "sine" else "parkinson.npz")
    with np.load(str(source), allow_pickle=False) as archive:
        # Full y is decompressed only here, for mechanical train/test partitioning.
        x_full = archive["X"]
        y_full = archive["y"]
        ids = archive["ids"]
        if x_full.ndim != 2 or len(x_full) != len(y_full):
            raise ValueError("Invalid source array dimensions for " + name)
        n = len(x_full)
        if ids.dtype.kind not in "iu":
            raise ValueError("ids is not integer for " + name)
        ids = np.asarray(ids, dtype=np.int64)
        if ids.shape != (n,) or not np.array_equal(np.sort(ids), np.arange(n)):
            raise ValueError("ids is not a complete fixed permutation for " + name)
        test_count = int((0.5 if name == "sine" else 0.2) * n)
        test_ids = ids[:test_count].copy()
        outer_train_ids = ids[test_count:].copy()
        # Match the author's unshuffled KFold first fold on outer training order.
        fold_sizes = np.full(5, len(outer_train_ids) // 5, dtype=np.int64)
        fold_sizes[:len(outer_train_ids) % 5] += 1
        dev_pos = np.arange(fold_sizes[0], dtype=np.int64)
        train_pos = np.arange(fold_sizes[0], len(outer_train_ids), dtype=np.int64)
        train_ids = outer_train_ids[train_pos]
        dev_ids = outer_train_ids[dev_pos]
        train_x = np.asarray(x_full[train_ids], dtype=np.float32)
        dev_x = np.asarray(x_full[dev_ids], dtype=np.float32)
        if name == "sine":
            train_y = np.asarray(y_full[train_ids], dtype=np.float32)
            dev_y = np.asarray(y_full[dev_ids], dtype=np.float32)
        else:
            if y_full.ndim != 2 or y_full.shape[1] < 2:
                raise ValueError("Parkinson target columns missing")
            train_y = np.asarray(y_full[train_ids, 1], dtype=np.float32)
            dev_y = np.asarray(y_full[dev_ids, 1], dtype=np.float32)
        # No test target selection, statistics, hashing, saving, or evaluation.
        del y_full
    if train_y.ndim == 1:
        train_y = train_y[:, None]
    if dev_y.ndim == 1:
        dev_y = dev_y[:, None]
    if train_y.shape[1] != 1 or dev_y.shape[1] != 1:
        raise ValueError("Expected a single regression target")
    if not all(np.isfinite(a).all() for a in (train_x, train_y, dev_x, dev_y)):
        raise ValueError("Nonfinite train/dev data")
    preprocessing = "none"
    if name == "parkinson":
        mean = train_x.mean(axis=0)
        std = train_x.std(axis=0)
        if not np.isfinite(std).all() or np.any(std == 0):
            raise ValueError("Zero or invalid Parkinson training feature std")
        train_x = (train_x - mean) / std
        dev_x = (dev_x - mean) / std
        np.savez_compressed(str(run / "parkinson_train_only_scaler.npz"), mean=mean, std=std)
        preprocessing = "feature standardization fitted on inner training part only; target raw"
    np.savez_compressed(str(run / (name + "_split_indices.npz")),
                        test_ids=test_ids, outer_train_ids=outer_train_ids,
                        train_ids=train_ids, dev_ids=dev_ids)
    data_path = run / (name + "_train_dev.npz")
    np.savez_compressed(str(data_path), train_x=train_x, train_y=train_y,
                        dev_x=dev_x, dev_y=dev_y)
    write_json(run / (name + "_split.json"), {
        "source": str(source), "source_bytes": source.stat().st_size,
        "source_mtime_ns": source.stat().st_mtime_ns,
        "source_keys_accessed_for_preparation": ["X", "y", "ids"],
        "full_y_handling": "decompressed solely to index outer training labels; no test label selection, stats, hash, persistence or evaluation",
        "outer_split": "ids[:int(frac*n)] test; ids[int(frac*n):] training, frac=0.5 Sine/0.2 Parkinson",
        "inner_split": "KFold(n_splits=5, shuffle=False) first fold on outer training order",
        "author_difference": ("Sine author synthetic_batch.py does not use a development fold; created here only for calibration"
                              if name == "sine" else
                              "Parkinson author utils.py standardizes on all X before split; this calibration fits scaler on inner training only"),
        "ids_sha256": sha256_array(ids),
        "test_indices_sha256": sha256_array(test_ids), "test_count": len(test_ids),
        "outer_train_indices_sha256": sha256_array(outer_train_ids),
        "train_indices_sha256": sha256_array(train_ids),
        "dev_indices_sha256": sha256_array(dev_ids),
        "train_count": len(train_ids), "dev_count": len(dev_ids),
        "train_x_shape": list(train_x.shape), "train_y_shape": list(train_y.shape),
        "train_x_sha256": sha256_array(train_x), "train_y_sha256": sha256_array(train_y),
        "dev_x_sha256": sha256_array(dev_x), "dev_y_sha256": sha256_array(dev_y),
        "preprocessing": preprocessing, "derived_data": str(data_path),
    })


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run = OUTPUT / ("sine_parkinson_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    run.mkdir(exist_ok=False)
    try:
        prepare_one("sine", run)
        prepare_one("parkinson", run)
        print("PREPARED_DIR=" + str(run), flush=True)
    except BaseException as error:
        write_json(run / "PREPARATION_INCIDENT.json", {
            "type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
        raise


def load_prepared(path):
    with np.load(str(path), allow_pickle=False) as archive:
        if set(archive.files) != {"train_x", "train_y", "dev_x", "dev_y"}:
            raise ValueError("Calibration input contains unexpected keys")
        return [archive[key] for key in ("train_x", "train_y", "dev_x", "dev_y")]


def state_hash(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode("utf-8"))
        digest.update(state[key].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def calibrate(run):
    process = psutil.Process(os.getpid())
    stage = "torch_import"
    started = time.perf_counter_ns()
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        after_import = available_bytes()
        if after_import < 3.0 * GIB:
            raise ResourceStop("Available memory after PyTorch import below 3.0 GiB")
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        sys.path.insert(0, str(ROOT / "original" / "GAR"))
        from models import MLP
        from loss import GAR, RnCLoss
        random.seed(SEEDS[0])
        np.random.seed(SEEDS[0])
        torch.manual_seed(SEEDS[0])
        write_json(run / "calibration_manifest.json", {
            "purpose": "resource calibration only, excluded from formal reproduction",
            "script": str(Path(__file__).resolve()), "python": sys.executable,
            "torch": torch.__version__, "methods": ["sine_gar", "parkinson_gar", "parkinson_rnc_pretrain"],
            "method_configs": {
                "sine_gar": {"hidden_sizes": [100, 100, 100, 100, 100], "activation": "ELU",
                             "optimizer": "Adam", "batch_size": 128, "loss": "GAR alpha=0.5"},
                "parkinson_gar": {"hidden_sizes": [128, 256, 128, 64], "activation": "ELU",
                                   "optimizer": "SGD momentum=0.9", "batch_size": 256, "loss": "GAR alpha=1"},
                "parkinson_rnc_pretrain": {"hidden_sizes": [128, 256, 128, 64], "activation": "ELU",
                                            "optimizer": "SGD momentum=0.9", "batch_size": 256,
                                            "loss": "RnCLoss temperature=2 on MLP features; contrastive phase only"}},
            "seeds": list(SEEDS), "warmup_steps": WARMUP, "timed_steps": TIMED,
            "data_inputs": ["sine_train_dev.npz", "parkinson_train_dev.npz"],
            "no_source_or_test_data_access_in_calibration": True,
            "lr": 0.01, "weight_decay": 0.0001, "sgd_momentum": 0.9,
            "cpu_threads": 4, "interop_threads": 1, "dataloader_workers": 0,
            "train_shuffle": True, "train_drop_last": True,
            "development_metric": "MAE only for finite forward validation; no selection",
            "checkpoint": "state_dict after 13 optimizer steps, not a formal model",
            "available_after_torch_import_bytes": after_import,
            "memory_stop_bytes": int(STOP_AVAILABLE),
        })
        startup_ms = (time.perf_counter_ns() - started) / 1e6
        stage = "calibration"
        summaries = []
        for method in ("sine_gar", "parkinson_gar", "parkinson_rnc_pretrain"):
            name = "sine" if method == "sine_gar" else "parkinson"
            x, y, dx, dy = load_prepared(run / (name + "_train_dev.npz"))
            if not all(np.isfinite(a).all() for a in (x, y, dx, dy)):
                raise ValueError("Nonfinite prepared input")
            train_data = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
            dev_data = TensorDataset(torch.from_numpy(dx), torch.from_numpy(dy))
            batch = 128 if name == "sine" else 256
            if len(train_data) < batch:
                raise ValueError("Training split shorter than batch")
            for repetition, seed in enumerate(SEEDS, start=1):
                if available_bytes() < STOP_AVAILABLE:
                    raise ResourceStop("Available memory below 2.0 GiB before repetition")
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                model = MLP(input_dim=x.shape[1],
                            hidden_sizes=(100, 100, 100, 100, 100) if name == "sine" else (128, 256, 128, 64),
                            num_classes=1)
                initial_hash = state_hash(model.state_dict())
                loss_fn = RnCLoss(temperature=2) if method == "parkinson_rnc_pretrain" else GAR(
                    alpha=0.5 if name == "sine" else 1.0, device=torch.device("cpu"))
                optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4) if name == "sine" else torch.optim.SGD(
                    model.parameters(), lr=0.01, weight_decay=1e-4, momentum=0.9)
                generator = torch.Generator().manual_seed(seed)
                loader = DataLoader(train_data, batch_size=batch, shuffle=True, drop_last=True,
                                    num_workers=0, generator=generator)
                dev_loader = DataLoader(dev_data, batch_size=batch, shuffle=False, drop_last=False, num_workers=0)
                iterator = iter(loader)
                rep_dir = run / method / ("rep" + str(repetition))
                rep_dir.mkdir(parents=True, exist_ok=False)
                steps = []
                restarts = 0
                with MemoryWatch(process) as monitor:
                    for step in range(WARMUP + TIMED):
                        monitor.check()
                        start = time.perf_counter_ns()
                        try:
                            bx, by = next(iterator)
                        except StopIteration:
                            iterator = iter(loader)
                            restarts += 1
                            bx, by = next(iterator)
                        batch_ms = (time.perf_counter_ns() - start) / 1e6
                        monitor.check()
                        start = time.perf_counter_ns()
                        pred, features = model(bx)
                        loss = loss_fn(features, by) if method == "parkinson_rnc_pretrain" else loss_fn(pred, by)
                        finite = bool(torch.isfinite(loss).item())
                        forward_ms = (time.perf_counter_ns() - start) / 1e6
                        monitor.check()
                        if not finite:
                            raise FloatingPointError("Nonfinite training loss")
                        start = time.perf_counter_ns()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        backward_ms = (time.perf_counter_ns() - start) / 1e6
                        monitor.check()
                        row = {"step": step + 1, "phase": "warmup" if step < WARMUP else "timed",
                               "batch_ms": batch_ms, "forward_loss_ms": forward_ms,
                               "backward_optimizer_ms": backward_ms, "loss_finite": finite,
                               "process_rss_bytes": process.memory_info().rss,
                               "system_available_bytes": available_bytes()}
                        with (rep_dir / "steps.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row) + "\n")
                        steps.append(row)
                    model.eval()
                    start = time.perf_counter_ns()
                    dev_batches = 0
                    with torch.no_grad():
                        for bx, by in dev_loader:
                            monitor.check()
                            prediction, _ = model(bx)
                            valid_loss = torch.nn.functional.l1_loss(prediction, by)
                            if not bool(torch.isfinite(valid_loss).item()):
                                raise FloatingPointError("Nonfinite development MAE")
                            dev_batches += 1
                            monitor.check()
                    dev_ms = (time.perf_counter_ns() - start) / 1e6
                    checkpoint = rep_dir / "checkpoint.pt"
                    start = time.perf_counter_ns()
                    torch.save(model.state_dict(), str(checkpoint))
                    checkpoint_ms = (time.perf_counter_ns() - start) / 1e6
                    monitor.check()
                timed = steps[WARMUP:]
                summary = {"method": method, "repetition": repetition, "seed": seed,
                           "initial_state_sha256": initial_hash,
                           "optimizer_steps": len(steps), "warmup_steps": WARMUP, "timed_steps": len(timed),
                           "iterator_restarts": restarts, "batch_size": batch,
                           "train_samples": len(train_data), "dev_samples": len(dev_data),
                           "batch_ms_total": sum(row["batch_ms"] for row in timed),
                           "forward_loss_ms_total": sum(row["forward_loss_ms"] for row in timed),
                           "backward_optimizer_ms_total": sum(row["backward_optimizer_ms"] for row in timed),
                           "development_batches": dev_batches, "development_ms": dev_ms,
                           "checkpoint_write_ms": checkpoint_ms,
                           "checkpoint_bytes": checkpoint.stat().st_size,
                           "peak_process_rss_bytes": monitor.peak_rss,
                           "min_system_available_bytes": monitor.min_available,
                           "all_losses_finite": all(row["loss_finite"] for row in steps)}
                write_json(rep_dir / "summary.json", summary)
                summaries.append(summary)
                print("{} rep{} timed={:.3f}ms dev={:.3f}ms peak={:.1f}MiB".format(
                    method, repetition,
                    summary["batch_ms_total"] + summary["forward_loss_ms_total"] + summary["backward_optimizer_ms_total"],
                    dev_ms, monitor.peak_rss / 1048576), flush=True)
        write_json(run / "calibration_summary.json", {"status": "completed", "repetitions": summaries,
                                                     "startup_ms": startup_ms,
                                                     "wall_ms": (time.perf_counter_ns() - started) / 1e6})
        print("CALIBRATION_OUTPUT=" + str(run), flush=True)
    except BaseException as error:
        try:
            write_json(run / "CALIBRATION_INCIDENT.json", {
                "stage": stage, "type": type(error).__name__, "message": str(error),
                "traceback": traceback.format_exc(), "available_bytes": available_bytes(),
                "process_rss_bytes": process.memory_info().rss})
        except OSError as write_error:
            print("INCIDENT_WRITE_FAILED=" + repr(write_error), file=sys.stderr, flush=True)
        print("CALIBRATION_ABORTED=" + str(run), file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "calibrate"))
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.run_dir is None:
        parser.error("--run-dir is required for calibration")
    else:
        calibrate(args.run_dir.resolve())
