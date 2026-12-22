"""October core routines. Use source/replay.py as the public entry point."""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
import numpy as np


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def clean_fold_label_scale(clean_training_labels):
    """Predeclared IQR scale, then clean-fold SD, then one label unit."""
    values = np.asarray(clean_training_labels, dtype=np.float64).reshape(-1)
    if values.size < 2 or not np.isfinite(values).all():
        raise ValueError("at least two finite clean training labels required")
    q25, q75 = np.quantile(values, [0.25, 0.75])
    iqr_scale = float((q75 - q25) / 1.349)
    if math.isfinite(iqr_scale) and iqr_scale > 0:
        return iqr_scale, "IQR/1.349", False
    standard_deviation = float(np.std(values, ddof=0))
    if math.isfinite(standard_deviation) and standard_deviation > 0:
        return standard_deviation, "clean_fold_population_std", True
    return 1.0, "one_label_unit", True


def generate_pollution(clean_train_labels, raw_train_indices, rate, scale, seed):
    """Return deterministic positions, signs, offsets and corrupted labels."""
    labels = np.asarray(clean_train_labels, dtype=np.float64).reshape(-1)
    raw_indices = np.asarray(raw_train_indices, dtype=np.int64).reshape(-1)
    if labels.size != raw_indices.size or len(set(raw_indices.tolist())) != labels.size:
        raise ValueError("train labels and unique raw indices must align")
    if not np.isfinite(labels).all() or not math.isfinite(scale) or scale <= 0:
        raise ValueError("finite labels and positive finite scale required")
    if not 0 <= rate <= 1:
        raise ValueError("pollution rate must be in [0,1]")
    count = int(math.floor(float(rate) * labels.size))
    random_state = np.random.RandomState(int(seed))
    positions = random_state.choice(labels.size, size=count, replace=False).astype(np.int64)
    signs = random_state.choice(np.asarray([-1, 1], dtype=np.int8), size=count).astype(np.int8)
    offsets = signs.astype(np.float64) * (5.0 * scale)
    corrupted = labels.copy()
    corrupted[positions] += offsets
    return {
        "selected_train_positions": positions,
        "selected_raw_indices": raw_indices[positions],
        "signs": signs,
        "offsets": offsets,
        "clean_train_labels": labels,
        "corrupted_train_labels": corrupted,
    }
