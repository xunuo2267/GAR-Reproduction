"""Synthetic failure RNG equivalence; no fitting, no real dataset or test access."""
import hashlib
import json
import platform
import random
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
from src.ccs_batch import build_model, model_hash, seed_call, consume_sealed_test_rng
from src.ccs_rng_failure import advance_failed_candidate, capture_rng, rng_hashes


def check_memory():
    if psutil.virtual_memory().available < 2 * 1024 ** 3:
        raise RuntimeError('Available memory below 2 GiB in RNG selfcheck')


def loaders(workers, n=659):
    # Three tensors mirror production (X, y, ids); every value is synthetic.
    data = TensorDataset(torch.zeros(n, 8), torch.zeros(n, 1), torch.arange(n))
    valid = TensorDataset(torch.zeros(824 - n, 8), torch.zeros(824 - n, 1), torch.arange(824 - n))
    return (DataLoader(data, batch_size=256, shuffle=True, drop_last=True, num_workers=workers),
            DataLoader(valid, batch_size=256, shuffle=False, num_workers=workers))


def order_hash(loader):
    order = torch.cat([b[-1] for b in loader]).numpy().astype(np.int64, copy=False)
    return hashlib.sha256(order.tobytes()).hexdigest()


def full_epoch(train, valid, author_test=None):
    order = order_hash(train)
    list(valid)
    if author_test is None:
        consume_sealed_test_rng()
    else:
        list(author_test)
    return {'train_order_sha256': order, 'rng_after': rng_hashes()}


def initialize():
    # Author only seeds NumPy/Torch. Python is set here solely so tests can
    # compare its unchanged state across separate synthetic scenarios.
    random.seed(8371)
    seed_call(123)
    return model_hash(build_model().state_dict())


def following_candidate(n):
    initialized = model_hash(build_model().state_dict())
    train, valid = loaders(0, n)
    first = full_epoch(train, valid)
    return {'initial_model_sha256': initialized, 'first_epoch': first}


def baseline(workers, next_n):
    initial = initialize()
    train, valid = loaders(workers)
    fake_test = (DataLoader(TensorDataset(torch.arange(206)), batch_size=256,
                           shuffle=False, num_workers=workers) if workers else None)
    rows = [full_epoch(train, valid, fake_test) for _ in range(4)]
    end = rng_hashes()
    follow = following_candidate(next_n)
    seed_call(123)
    reset = model_hash(build_model().state_dict())
    return {'initial_model_sha256': initial, 'epochs': rows, 'end_rng': end,
            'following_candidate': follow, 'next_call_reset_model_sha256': reset}


def failed_scenario(stage, next_n):
    initial = initialize()
    train, valid = loaders(0)
    first = full_epoch(train, valid)
    epoch_rng = capture_rng()
    # Simulate a failure in epoch 2. There is no actual model computation.
    if stage == 'before_training':
        pass
    elif stage == 'after_first_batch':
        iterator = iter(train)
        next(iterator)
        del iterator
    elif stage == 'after_training':
        list(train)
    elif stage == 'after_validation':
        full_epoch(train, valid)
    else:
        raise ValueError(stage)
    correction = advance_failed_candidate(train, valid, epoch_rng, 2, 4, check_memory)
    end = rng_hashes()
    follow = following_candidate(next_n)
    seed_call(123)
    reset = model_hash(build_model().state_dict())
    return {'initial_model_sha256': initial, 'first_epoch': first, 'correction': correction,
            'end_rng': end, 'following_candidate': follow,
            'next_call_reset_model_sha256': reset}


def main():
    check_memory()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    author = baseline(1, 659)
    compensated = baseline(0, 659)
    next_fold = baseline(0, 660)
    scenarios, checks = {}, {'author_worker1_equals_compensated_worker0': author == compensated}
    for next_n in (659, 660):
        expected = compensated if next_n == 659 else next_fold
        for stage in ('before_training', 'after_first_batch', 'after_training', 'after_validation'):
            key = '{}_next{}'.format(stage, next_n)
            observed = failed_scenario(stage, next_n)
            scenarios[key] = observed
            trace = observed['correction']['epochs']
            checks[key + '_initial_and_prefix'] = (observed['initial_model_sha256'] == expected['initial_model_sha256']
                                                    and observed['first_epoch'] == expected['epochs'][0])
            checks[key + '_remaining_epoch_rng_and_batches'] = all(
                r['train_order_sha256'] == expected['epochs'][i + 1]['train_order_sha256']
                and r['rng_after'] == expected['epochs'][i + 1]['rng_after']
                for i, r in enumerate(trace))
            checks[key + '_end_rng'] = observed['end_rng'] == expected['end_rng']
            checks[key + '_next_initialization_and_batch'] = observed['following_candidate'] == expected['following_candidate']
            checks[key + '_call_seed_reset'] = observed['next_call_reset_model_sha256'] == expected['next_call_reset_model_sha256']
    # Validate guards before accepting the pipeline; these consume no RNG.
    train, valid = loaders(0)
    original = rng_hashes()
    try:
        advance_failed_candidate(train, valid, capture_rng(), 0, 4)
        checks['reject_invalid_epoch_range'] = False
    except ValueError:
        checks['reject_invalid_epoch_range'] = original == rng_hashes()
    train1, valid1 = loaders(1)
    try:
        advance_failed_candidate(train1, valid1, capture_rng(), 2, 4)
        checks['reject_unverified_worker_path'] = False
    except ValueError:
        checks['reject_unverified_worker_path'] = original == rng_hashes()
    stamp = datetime.now(timezone(timedelta(hours=8)))
    out = ROOT / 'results/a0' / ('ccs_failure_rng_' + stamp.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'passed' if all(checks.values()) else 'failed', 'recorded_at': stamp.isoformat(),
              'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
              'torch': torch.__version__, 'numpy': np.__version__, 'command': [sys.executable] + sys.argv,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'rng_module_sha256': hashlib.sha256((ROOT / 'src/ccs_rng_failure.py').read_bytes()).hexdigest(),
              'synthetic_only': True, 'dataset_files_read': [], 'optimizer_steps': 0, 'fit_count': 0,
              'epochs_per_candidate': 4, 'failure_epoch': 2, 'checks': checks,
              'author_worker1': author, 'compensated_worker0': compensated,
              'next_fold_660': next_fold, 'failed_scenarios': scenarios,
              'limitation': 'Proves current deterministic loader/MLP RNG itinerary, not numerical results of failed training.'}
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'checks_passed': sum(checks.values()),
                      'checks_total': len(checks), 'report': str(out / 'report.json')}), flush=True)
    if not all(checks.values()):
        raise AssertionError('Failure RNG advancement did not match complete candidate itinerary')


if __name__ == '__main__':
    main()
