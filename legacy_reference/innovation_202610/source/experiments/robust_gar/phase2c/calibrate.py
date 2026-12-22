"""October core routines. Use source/replay.py as the public entry point."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
HERE = Path(__file__).resolve().parent
ROBUST = HERE.parent
ROOT = HERE.parents[2]


def fixed_batches(n, seed):
    loader = DataLoader(TensorDataset(torch.arange(n)), batch_size=256, shuffle=True,
                        drop_last=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    batches = np.stack([x[0].numpy().astype(np.int64) for x in loader])
    if batches.shape != (n // 256, 256) or batches.shape[0] != 12:
        raise RuntimeError("frozen DataLoader batch count changed")
    return batches
