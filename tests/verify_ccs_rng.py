"""Synthetic-only audit of sealed-test RNG compensation; performs no fitting."""
import hashlib
import json
import platform
import sys
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ccs_batch import build_model, consume_sealed_test_rng, model_hash, seed_call


def digest(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def check_memory():
    if psutil.virtual_memory().available < 2 * 1024 ** 3:
        raise RuntimeError('Available memory below 2 GiB during synthetic audit')


def trace(workers, mode):
    seed_call(123)
    # Integers stand in for development and evaluation rows. No dataset file read.
    train = DataLoader(TensorDataset(torch.arange(659)), batch_size=256,
                       shuffle=True, drop_last=True, num_workers=workers)
    valid = DataLoader(TensorDataset(torch.arange(165)), batch_size=256,
                       shuffle=False, num_workers=workers)
    dummy_test = DataLoader(TensorDataset(torch.arange(206)), batch_size=256,
                            shuffle=False, num_workers=workers)
    rows = []
    for trajectory in range(2):
        model = build_model()
        initial = model_hash(model.state_dict())
        for epoch in range(3):
            check_memory()
            order = torch.cat([batch[0] for batch in train])
            list(valid)
            if mode == 'author_synthetic':
                list(dummy_test)
            elif mode == 'sealed_compensated':
                consume_sealed_test_rng()
            elif mode != 'sealed_naive':
                raise ValueError(mode)
            rows.append(dict(trajectory=trajectory, epoch=epoch + 1,
                             initial_model_sha256=initial,
                             batch_order_sha256=digest(order),
                             rng_after_sha256=digest(torch.get_rng_state())))
    return rows


def main():
    if psutil.virtual_memory().available < 3 * 1024 ** 3:
        raise RuntimeError('Available memory below 3 GiB at synthetic audit startup')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    author = trace(1, 'author_synthetic')
    compensated = trace(0, 'sealed_compensated')
    naive = trace(0, 'sealed_naive')
    checks = {
        'worker1_author_equals_worker0_compensated_all_rows': author == compensated,
        'naive_first_epoch_batch_equal': author[0]['batch_order_sha256'] == naive[0]['batch_order_sha256'],
        'naive_second_epoch_batch_diverges': author[1]['batch_order_sha256'] != naive[1]['batch_order_sha256'],
        'naive_second_initialization_diverges': author[3]['initial_model_sha256'] != naive[3]['initial_model_sha256'],
    }
    stamp = datetime.now(timezone(timedelta(hours=8)))
    run = ROOT / 'results' / 'a0' / ('ccs_rng_' + stamp.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    report = dict(status='passed' if all(checks.values()) else 'failed',
                  recorded_at=stamp.isoformat(), python=sys.version, executable=sys.executable,
                  platform=platform.platform(), torch=torch.__version__, numpy=np.__version__,
                  command=[sys.executable] + sys.argv,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  runner_sha256=hashlib.sha256((ROOT / 'src' / 'ccs_batch.py').read_bytes()).hexdigest(),
                  synthetic_only=True, dataset_files_read=[], optimizer_steps=0, fit_count=0,
                  seed=123, trajectories=2, epochs_per_trajectory=3,
                  checks=checks, author_worker1=author, compensated_worker0=compensated,
                  naive_worker0=naive,
                  limitation='Tests parent Torch RNG and initialization/order, not numerical training or historical author environment.')
    (run / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'report': str(run / 'report.json'), 'checks': checks}), flush=True)
    if not all(checks.values()):
        raise AssertionError('RNG equivalence checks failed')


if __name__ == '__main__':
    main()
