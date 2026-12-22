"""Approved CCS-only CPU resource calibration; never used for paper results."""

import csv
import hashlib
import json
import os
import random
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "original" / "GAR" / "data" / "CCS.npz"
OUTPUT_ROOT = ROOT / "results" / "calibration" / "cpu_p2d"
GIB = 1024 ** 3
POST_IMPORT_MIN = 3.0 * GIB
STOP_AVAILABLE = 2.0 * GIB
SEEDS = (123, 124)
WARMUP_STEPS = 3
TIMED_STEPS = 10


class ResourceStop(RuntimeError):
    pass


def available_bytes():
    return psutil.virtual_memory().available


def write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def sha256_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class MemoryWatch:
    def __init__(self, process):
        self.process = process
        self.stop = threading.Event()
        self.low = threading.Event()
        self.min_available = available_bytes()
        self.peak_rss = process.memory_info().rss
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        while not self.stop.is_set():
            self.min_available = min(self.min_available, available_bytes())
            self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
            if self.min_available < STOP_AVAILABLE:
                self.low.set()
                return
            self.stop.wait(0.05)

    def check(self):
        current = available_bytes()
        self.min_available = min(self.min_available, current)
        self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
        if current < STOP_AVAILABLE or self.low.is_set():
            raise ResourceStop("System available memory fell below 2.0 GiB")

    def __enter__(self):
        self.check()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=1.0)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = OUTPUT_ROOT / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    run_dir.mkdir(exist_ok=False)
    process = psutil.Process(os.getpid())
    stage = "torch_import"
    started_at = datetime.now().astimezone().isoformat()
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        after_import_available = available_bytes()
        if after_import_available < POST_IMPORT_MIN:
            raise ResourceStop("Available memory after PyTorch import below 3.0 GiB")

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        sys.path.insert(0, str(ROOT / "original" / "GAR"))
        from models import MLP
        from loss import GAR

        stage = "train_only_data_read"
        if not DATA.is_file():
            raise FileNotFoundError(str(DATA))
        with np.load(str(DATA), allow_pickle=False) as archive:
            # No archive iteration and no access to teX or teY.
            train_x = archive["trX"]
            train_y = archive["trY"]
        if train_x.ndim != 2:
            raise ValueError("Expected two-dimensional trX")
        if train_y.ndim == 1:
            train_y = train_y.reshape(-1, 1)
        if train_y.ndim != 2 or train_y.shape[1] != 1 or len(train_x) != len(train_y):
            raise ValueError("Unexpected trY shape")
        if len(train_x) < 256 or not np.isfinite(train_x).all() or not np.isfinite(train_y).all():
            raise ValueError("Insufficient or nonfinite training data")
        train_x = np.ascontiguousarray(train_x, dtype=np.float32)
        train_y = np.ascontiguousarray(train_y, dtype=np.float32)
        if available_bytes() < STOP_AVAILABLE:
            raise ResourceStop("System available memory fell below 2.0 GiB after data loading")

        write_json(run_dir / "manifest.json", {
            "purpose": "P2d CCS CPU calibration only; excluded from formal reproduction",
            "started_at": started_at,
            "data_path": str(DATA),
            "data_keys_accessed": ["trX", "trY"],
            "train_sample_range": [0, int(len(train_x) - 1)],
            "train_x_shape": list(train_x.shape),
            "train_y_shape": list(train_y.shape),
            "train_x_sha256": sha256_array(train_x),
            "train_y_sha256": sha256_array(train_y),
            "preprocessing": "none; arrays converted to float32 only",
            "sampling": "DataLoader shuffle=True, drop_last=True, generator seeded per repetition; iterator restarted when exhausted",
            "seeds": list(SEEDS),
            "methods": ["MAE", "GAR-alpha-1"],
            "model": "author MLP, hidden_sizes=(16,32,16,8), default ELU, output=1",
            "optimizer": {"name": "SGD", "lr": 0.01, "weight_decay": 0.0001, "momentum": 0.9},
            "batch_size": 256,
            "warmup_steps": WARMUP_STEPS,
            "timed_steps": TIMED_STEPS,
            "cpu_threads": 4,
            "interop_threads": 1,
            "dataloader_workers": 0,
            "torch_version": torch.__version__,
            "python_version": sys.version,
            "available_after_torch_import_bytes": after_import_available,
            "memory_stop_available_bytes": int(STOP_AVAILABLE),
        })

        stage = "calibration"
        dataset = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
        summaries = []
        for method in ("MAE", "GAR"):
            for repetition, seed in enumerate(SEEDS, start=1):
                if available_bytes() < STOP_AVAILABLE:
                    raise ResourceStop("System available memory fell below 2.0 GiB before repetition")
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                generator = torch.Generator().manual_seed(seed)
                loader = DataLoader(dataset, batch_size=256, shuffle=True,
                                    drop_last=True, num_workers=0, generator=generator)
                iterator = iter(loader)
                model = MLP(input_dim=train_x.shape[1], hidden_sizes=(16, 32, 16, 8), num_classes=1)
                criterion = torch.nn.L1Loss() if method == "MAE" else GAR(alpha=1.0, device=torch.device("cpu"))
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4, momentum=0.9)
                rows = []
                cycles = 0
                with MemoryWatch(process) as monitor:
                    for step in range(WARMUP_STEPS + TIMED_STEPS):
                        monitor.check()
                        batch_start = time.perf_counter_ns()
                        try:
                            batch_x, batch_y = next(iterator)
                        except StopIteration:
                            iterator = iter(loader)
                            cycles += 1
                            batch_x, batch_y = next(iterator)
                        batch_ms = (time.perf_counter_ns() - batch_start) / 1e6
                        monitor.check()

                        forward_start = time.perf_counter_ns()
                        prediction, _ = model(batch_x)
                        loss = criterion(prediction, batch_y)
                        finite = bool(torch.isfinite(loss).item())
                        forward_ms = (time.perf_counter_ns() - forward_start) / 1e6
                        monitor.check()
                        if not finite:
                            raise FloatingPointError("Nonfinite loss at {} repetition {} step {}".format(method, repetition, step))

                        backward_start = time.perf_counter_ns()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        backward_ms = (time.perf_counter_ns() - backward_start) / 1e6
                        monitor.check()
                        rows.append({
                            "method": method, "repetition": repetition, "seed": seed,
                            "phase": "warmup" if step < WARMUP_STEPS else "timed",
                            "step": step + 1, "batch_ms": batch_ms,
                            "forward_loss_ms": forward_ms, "backward_optimizer_ms": backward_ms,
                            "loss": float(loss.detach().item()), "loss_finite": finite,
                            "available_memory_bytes": available_bytes(),
                            "process_rss_bytes": process.memory_info().rss,
                        })
                rep_dir = run_dir / (method.lower() + "_rep" + str(repetition))
                rep_dir.mkdir(exist_ok=False)
                with (rep_dir / "steps.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                checkpoint = rep_dir / "checkpoint.pt"
                if available_bytes() < STOP_AVAILABLE:
                    raise ResourceStop("System available memory fell below 2.0 GiB before checkpoint")
                with MemoryWatch(process) as save_monitor:
                    torch.save(model.state_dict(), str(checkpoint))
                    save_monitor.check()
                timed = rows[WARMUP_STEPS:]
                summary = {
                    "method": method, "repetition": repetition, "seed": seed,
                    "timed_steps": len(timed), "warmup_steps": WARMUP_STEPS,
                    "iterator_restarts": cycles,
                    "batch_ms_total": sum(row["batch_ms"] for row in timed),
                    "forward_loss_ms_total": sum(row["forward_loss_ms"] for row in timed),
                    "backward_optimizer_ms_total": sum(row["backward_optimizer_ms"] for row in timed),
                    "all_losses_finite": all(row["loss_finite"] for row in rows),
                    "peak_process_rss_bytes": max(monitor.peak_rss, save_monitor.peak_rss),
                    "min_system_available_bytes": min(monitor.min_available, save_monitor.min_available),
                    "checkpoint_bytes": checkpoint.stat().st_size,
                    "checkpoint_path": str(checkpoint),
                }
                write_json(rep_dir / "summary.json", summary)
                summaries.append(summary)
                print("completed {} repetition {}: {:.3f} ms timed".format(
                    method, repetition, sum(summary[key] for key in
                    ("batch_ms_total", "forward_loss_ms_total", "backward_optimizer_ms_total"))), flush=True)

        write_json(run_dir / "summary.json", {"status": "completed", "repetitions": summaries})
        print("CALIBRATION_OUTPUT=" + str(run_dir), flush=True)
    except BaseException as error:
        incident = {
            "status": "aborted", "stage": stage, "exception_type": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc(),
            "system_available_bytes": available_bytes(),
            "process_rss_bytes": process.memory_info().rss,
            "timestamp": datetime.now().astimezone().isoformat(),
        }
        try:
            write_json(run_dir / "INCIDENT.json", incident)
        except OSError as write_error:
            print("INCIDENT_WRITE_FAILED=" + repr(write_error), file=sys.stderr, flush=True)
        print("CALIBRATION_ABORTED=" + str(run_dir), file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
