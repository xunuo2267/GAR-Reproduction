"""October core routines. Use source/replay.py as the public entry point."""
from __future__ import annotations
import hashlib
import importlib.util
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from experiments.robust_gar.robust_gar import rdiff_loss
HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[2]


def gamma_from_batches(batch_records):
    """Weighted pre-epsilon Huber/quadratic ratio with declared zero rules."""
    records = list(batch_records)
    if not records:
        raise ValueError("at least one calibration batch required")
    for n, original, huber in records:
        if not isinstance(n, int) or n < 1:
            raise ValueError("positive integer batch size required")
        if not math.isfinite(original) or not math.isfinite(huber) or original < 0 or huber < 0:
            raise ValueError("finite nonnegative pre-epsilon losses required")
    denominator = math.fsum(n * original for n, original, _ in records)
    numerator = math.fsum(n * huber for n, _, huber in records)
    fallback = False
    if denominator == 0.0:
        if numerator != 0.0:
            raise ValueError("zero quadratic denominator with positive Huber numerator")
        gamma = 1.0
        fallback = True
    else:
        if numerator == 0.0:
            raise ValueError("positive quadratic denominator with zero Huber numerator")
        gamma = numerator / denominator
    if not math.isfinite(gamma) or gamma <= 0 or gamma > 1.0 + 1e-6:
        raise ValueError("invalid Huber/quadratic scale ratio")
    return {
        "gamma": gamma,
        "weighted_original_sum": denominator,
        "weighted_huber_sum": numerator,
        "calibration_sample_count": sum(n for n, _, _ in records),
        "zero_zero_fallback_triggered": fallback,
        "weighted_match_absolute_error": abs(gamma * denominator - numerator),
        "weighted_match_relative_error": (
            abs(gamma * denominator - numerator) / max(abs(numerator), 1e-30)
            if numerator else 0.0
        ),
    }


def model_from_seed(seed=11):
    if seed != 11:
        raise ValueError("Phase 2B freezes model seed 11")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    spec = importlib.util.spec_from_file_location("scale_gar_frozen_model", str(ROOT.parents[2] / "original/GAR/models.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.MLP(input_dim=11, hidden_sizes=(16, 32, 16, 8),
                       activation="elu", num_classes=1).cpu()
    model.train()
    digest = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest().upper()
    return model, digest


def fixed_training_batches(train_size, seed=11, batch_size=256):
    """First-epoch shuffle/drop_last order, shared across all pollution rates."""
    if train_size < batch_size or seed != 11 or batch_size != 256:
        raise ValueError("frozen loader protocol mismatch")
    dataset = TensorDataset(torch.arange(train_size, dtype=torch.int64))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True,
                        num_workers=0, generator=torch.Generator().manual_seed(seed))
    batches = [item[0].numpy().astype(np.int64) for item in loader]
    if len(batches) != train_size // batch_size or any(len(b) != batch_size for b in batches):
        raise RuntimeError("frozen batch order length mismatch")
    return np.stack(batches)


def calibrate_on_training_arrays(train_x, corrupted_labels, batch_positions, model, delta):
    """Compute both losses from identical initial predictions and train labels."""
    features = np.asarray(train_x, dtype=np.float32)
    labels = np.asarray(corrupted_labels, dtype=np.float32).reshape(-1, 1)
    positions = np.asarray(batch_positions, dtype=np.int64)
    if features.ndim != 2 or features.shape[0] != labels.shape[0] or positions.ndim != 2:
        raise ValueError("training arrays and fixed batch positions must align")
    if positions.size and (positions.min() < 0 or positions.max() >= len(labels)):
        raise ValueError("batch positions outside training fold")
    if not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise ValueError("non-finite calibration inputs")
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("positive finite Huber delta required")
    rows = []
    torch.set_num_threads(1)
    with torch.no_grad():
        for index, batch in enumerate(positions):
            prediction, _ = model(torch.from_numpy(features[batch]))
            target = torch.from_numpy(labels[batch])
            residual = prediction - target
            original, _ = rdiff_loss(residual, "GAR")
            huber, _ = rdiff_loss(residual, "H-GAR", delta)
            rows.append({"batch": index, "n": int(len(batch)),
                         "original_rdiff_pre_epsilon": float(original),
                         "huber_rdiff_pre_epsilon": float(huber)})
    result = gamma_from_batches((r["n"], r["original_rdiff_pre_epsilon"],
                                 r["huber_rdiff_pre_epsilon"]) for r in rows)
    weighted_scaled_float32 = math.fsum(
        r["n"] * float(torch.tensor(r["original_rdiff_pre_epsilon"], dtype=torch.float32)
                       * result["gamma"]) for r in rows
    )
    match_abs = abs(weighted_scaled_float32 - result["weighted_huber_sum"])
    match_rel = match_abs / max(abs(result["weighted_huber_sum"]), 1e-30) if result["weighted_huber_sum"] else 0.0
    result.update({"float32_weighted_match_absolute_error": match_abs,
                   "float32_weighted_match_relative_error": match_rel,
                   "batch_records": rows})
    return result
