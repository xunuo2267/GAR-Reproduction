"""Approved five-epoch CCS fold-1 CPU calibration, excluded from paper results."""

import copy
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
DATA = ROOT / "original" / "GAR" / "data" / "CCS.npz"
OUT = ROOT / "results" / "calibration" / "cpu_p2d"
SEED = 123


def state_hash(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode("utf-8"))
        digest.update(state[name].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def check_memory(watch):
    watch.check()


def main():
    process_start = time.perf_counter_ns()
    OUT.mkdir(parents=True, exist_ok=True)
    run = OUT / ("ccs_fold1_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    run.mkdir(exist_ok=False)
    proc = psutil.Process(os.getpid())
    stage = "torch_import"
    try:
        import torch
        from sklearn.model_selection import KFold
        from torch.utils.data import DataLoader, TensorDataset, Subset
        imported_available = available_bytes()
        if imported_available < 3.0 * GIB:
            raise ResourceStop("Available memory after imports below 3.0 GiB")
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        sys.path.insert(0, str(ROOT / "original" / "GAR"))
        from models import MLP
        from loss import GAR

        stage = "train_only_data_read"
        with np.load(str(DATA), allow_pickle=False) as archive:
            x = archive["trX"]
            y = archive["trY"]
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("Invalid CCS training arrays")
        if y.ndim == 1:
            y = y[:, None]
        if y.ndim != 2 or y.shape[1] != 1 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid or nonfinite CCS training values")
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.ascontiguousarray(y, dtype=np.float32)
        train_idx, valid_idx = next(KFold(n_splits=5).split(np.arange(len(x))))
        if len(set(train_idx) & set(valid_idx)) or len(train_idx) + len(valid_idx) != len(x):
            raise ValueError("First fold indices overlap or are incomplete")
        data = TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.arange(len(x)))
        train_set = Subset(data, train_idx.tolist())
        valid_set = Subset(data, valid_idx.tolist())

        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        base = MLP(input_dim=x.shape[1], hidden_sizes=(16, 32, 16, 8), num_classes=1)
        initial_state = copy.deepcopy(base.state_dict())
        initial_hash = state_hash(initial_state)
        startup_ms = (time.perf_counter_ns() - process_start) / 1e6
        manifest = {
            "purpose": "CCS fold-1 CPU calibration only; excluded from formal reproduction",
            "started_at": datetime.now().astimezone().isoformat(),
            "script": str(Path(__file__).resolve()),
            "python": sys.executable,
            "torch": torch.__version__,
            "source": str(DATA), "keys_accessed": ["trX", "trY"],
            "x_shape": list(x.shape), "y_shape": list(y.shape),
            "x_sha256": sha256_array(x), "y_sha256": sha256_array(y),
            "fold": "KFold(n_splits=5, shuffle=False), first fold",
            "train_indices_sha256": sha256_array(train_idx.astype(np.int64)),
            "valid_indices_sha256": sha256_array(valid_idx.astype(np.int64)),
            "train_count": len(train_idx), "valid_count": len(valid_idx),
            "preprocessing": "none; train arrays converted to float32",
            "model": "author MLP, 16-32-16-8, default ELU, output=1",
            "initial_state_sha256": initial_hash,
            "seed": SEED, "epochs": 5, "batch_size": 256,
            "train_sampling": "DataLoader shuffle=True, drop_last=True, generator seed 123, reset per method",
            "valid_sampling": "DataLoader shuffle=False, drop_last=False",
            "optimizer": {"name": "SGD", "lr": 0.01, "weight_decay": 0.0001, "momentum": 0.9},
            "cpu_threads": 4, "interop_threads": 1, "workers": 0,
            "startup_ms": startup_ms, "available_after_import_bytes": imported_available,
            "stop_available_bytes": int(STOP_AVAILABLE),
        }
        write_json(run / "manifest.json", manifest)
        stage = "calibration"
        all_rows = []
        with MemoryWatch(proc) as watch:
            for method in ("MAE", "GAR"):
                check_memory(watch)
                random.seed(SEED)
                np.random.seed(SEED)
                torch.manual_seed(SEED)
                model = MLP(input_dim=x.shape[1], hidden_sizes=(16, 32, 16, 8), num_classes=1)
                model.load_state_dict(copy.deepcopy(initial_state))
                if state_hash(model.state_dict()) != initial_hash:
                    raise ValueError("Initial model weights differ")
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4, momentum=0.9)
                criterion = torch.nn.L1Loss() if method == "MAE" else GAR(alpha=1.0, device=torch.device("cpu"))
                generator = torch.Generator().manual_seed(SEED)
                train_loader = DataLoader(train_set, batch_size=256, shuffle=True, drop_last=True,
                                          num_workers=0, generator=generator)
                valid_loader = DataLoader(valid_set, batch_size=256, shuffle=False, drop_last=False, num_workers=0)
                method_dir = run / method.lower()
                method_dir.mkdir(exist_ok=False)
                order_hashes = []
                for epoch in range(1, 6):
                    model.train()
                    observed = []
                    steps = 0
                    train_start = time.perf_counter_ns()
                    for bx, by, indices in train_loader:
                        check_memory(watch)
                        observed.extend(indices.tolist())
                        optimizer.zero_grad()
                        pred, _ = model(bx)
                        loss = criterion(pred, by)
                        if not bool(torch.isfinite(loss).item()):
                            raise FloatingPointError("Nonfinite training loss")
                        loss.backward()
                        optimizer.step()
                        steps += 1
                        check_memory(watch)
                    train_ms = (time.perf_counter_ns() - train_start) / 1e6
                    if steps != len(train_idx) // 256:
                        raise ValueError("Unexpected optimizer step count")
                    order_hash = sha256_array(np.asarray(observed, dtype=np.int64))
                    order_hashes.append(order_hash)

                    model.eval()
                    valid_start = time.perf_counter_ns()
                    valid_batches = 0
                    with torch.no_grad():
                        for bx, by, _ in valid_loader:
                            check_memory(watch)
                            pred, _ = model(bx)
                            valid_loss = torch.nn.functional.l1_loss(pred, by)
                            if not bool(torch.isfinite(valid_loss).item()):
                                raise FloatingPointError("Nonfinite validation loss")
                            valid_batches += 1
                            check_memory(watch)
                    valid_ms = (time.perf_counter_ns() - valid_start) / 1e6
                    row = {"method": method, "epoch": epoch, "train_ms": train_ms,
                           "validation_ms": valid_ms, "optimizer_steps": steps,
                           "validation_batches": valid_batches, "train_order_sha256": order_hash,
                           "system_available_bytes": available_bytes(),
                           "process_rss_bytes": proc.memory_info().rss}
                    with (method_dir / "epochs.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row) + "\n")
                        stream.flush()
                    all_rows.append(row)
                    print("{} epoch {} train={:.3f}ms valid={:.3f}ms steps={}".format(
                        method, epoch, train_ms, valid_ms, steps), flush=True)

                checkpoint = method_dir / "checkpoint.pt"
                check_memory(watch)
                save_start = time.perf_counter_ns()
                torch.save(model.state_dict(), str(checkpoint))
                checkpoint_ms = (time.perf_counter_ns() - save_start) / 1e6
                check_memory(watch)
                write_json(method_dir / "summary.json", {
                    "method": method, "initial_state_sha256": initial_hash,
                    "train_order_sha256_by_epoch": order_hashes,
                    "checkpoint_write_ms": checkpoint_ms,
                    "checkpoint_bytes": checkpoint.stat().st_size,
                    "checkpoint_path": str(checkpoint),
                })
            for epoch in range(5):
                if all_rows[epoch]["train_order_sha256"] != all_rows[epoch + 5]["train_order_sha256"]:
                    raise ValueError("MAE and GAR training sample order differs")
            check_memory(watch)
        write_json(run / "summary.json", {
            "status": "completed", "startup_ms": startup_ms,
            "peak_process_rss_bytes": watch.peak_rss,
            "min_system_available_bytes": watch.min_available,
            "rows": all_rows,
        })
        print("CALIBRATION_OUTPUT=" + str(run), flush=True)
    except BaseException as error:
        incident = {"stage": stage, "type": type(error).__name__, "message": str(error),
                    "traceback": traceback.format_exc(),
                    "available_bytes": available_bytes(), "process_rss_bytes": proc.memory_info().rss}
        try:
            write_json(run / "INCIDENT.json", incident)
        except OSError as write_error:
            print("INCIDENT_WRITE_FAILED=" + repr(write_error), file=sys.stderr, flush=True)
        print("CALIBRATION_ABORTED=" + str(run), file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
