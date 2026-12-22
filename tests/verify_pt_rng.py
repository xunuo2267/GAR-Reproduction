"""D-009 synthetic PT-a loader, sealed iterator and failed-candidate RNG checks.

No real data, forwards, optimization, or training checkpoints are involved.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ccs_batch as batch
from src.ccs_rng_failure import advance_failed_candidate, capture_rng, restore_rng, rng_hashes


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def loaders(fold, workers):
    # Synthetic development positions, never row IDs from the author's cache.
    data = TensorDataset(torch.zeros(4700, 19), torch.zeros(4700, 1), torch.arange(4700))
    tr, va = batch.make_splits(4700)[fold]
    check(np.array_equal(va, np.arange(940 * fold, 940 * (fold + 1))), 'validation fold')
    check(np.array_equal(tr, np.setdiff1d(np.arange(4700), va)), 'training fold')
    return (DataLoader(Subset(data, tr.tolist()), batch_size=256, num_workers=workers,
                       shuffle=True, drop_last=True),
            DataLoader(Subset(data, va.tolist()), batch_size=256, num_workers=workers,
                       shuffle=False, drop_last=False))


def order(loader, sizes):
    chunks = [values[-1] for values in loader]
    check([len(x) for x in chunks] == sizes, 'batch count or sizes')
    return torch.cat(chunks).numpy()


def initialize(author=False):
    if author:
        net = batch.MLP(input_dim=19, hidden_sizes=(128, 256, 128, 64), num_classes=1)
    else:
        net = batch.build_model({'dataset': 'parkinson-total'})
    return batch.model_hash(net.state_dict())


def epoch(train, valid, number, synthetic_test=None):
    state = capture_rng()
    # Independent reconstruction of PyTorch 2.0.0's sampler including the tail.
    parent = torch.Generator()
    parent.set_state(state['torch'])

    def draw():
        return torch.empty((), dtype=torch.int64).random_(generator=parent).item()

    draw()  # train iterator base seed
    local = torch.Generator().manual_seed(draw())
    positions = np.asarray(train.dataset.indices, dtype=np.int64)
    full = positions[torch.randperm(3760, generator=local).numpy()]
    draw()  # validation
    draw()  # synthetic test or its compensation
    selected = order(train, [256] * 14)
    check(np.array_equal(selected, full[:3584]), 'shuffled training order')
    omitted = np.setdiff1d(positions, selected)
    check(len(omitted) == 176 and np.array_equal(omitted, np.sort(full[3584:])),
          'incorrect discarded positions')
    check(np.array_equal(order(valid, [256, 256, 256, 172]), valid.dataset.indices),
          'validation order')
    if synthetic_test is None:
        batch.consume_sealed_test_rng()
    else:
        check(np.array_equal(order(synthetic_test, [256] * 4 + [151]), np.arange(1175)),
              'synthetic test order')
    check(rng_hashes() == rng_hashes(dict(state, torch=parent.get_state())), 'iterator RNG')
    return dict(epoch=number, train_order_sha256=batch.array_hash(selected),
                train_samples=3584, train_batches=14, validation_samples=940,
                validation_batches=4, rng_before=rng_hashes(state), rng_after=rng_hashes())


def signature(fold):
    return dict(initial_model=initialize(), first_epoch=epoch(*loaders(fold, 0), 1))


def run():
    def reset():
        random.seed(987)  # solely to compare the otherwise untouched Python stream
        batch.seed_call(123)

    reset()
    tr1, va1 = loaders(0, 1)
    dummy = DataLoader(TensorDataset(torch.arange(1175)), batch_size=256,
                       num_workers=1, shuffle=False)
    initial = initialize(author=True)
    reference = [epoch(tr1, va1, i, dummy) for i in (1, 2)]
    after_two = initialize(author=True)
    reset()
    tr, va = loaders(0, 0)
    check(initialize() == initial, 'initial author MLP')
    starts, rows = [], []
    for number in range(1, 101):
        starts.append(capture_rng())
        rows.append(epoch(tr, va, number))
    final = capture_rng()
    check(reference == rows[:2], 'worker=1 vs compensated worker=0')
    restore_rng(starts[2])
    check(initialize() == after_two, 'worker=1 vs worker=0 next initialization')
    restore_rng(starts[0])
    for index in range(2):
        naive = batch.array_hash(order(tr, [256] * 14))
        order(va, [256, 256, 256, 172])
        check((naive == rows[index]['train_order_sha256']) == (index == 0),
              'omitting compensation must change the second permutation')
    check(initialize() != after_two, 'missing compensation must change next initialization')

    expected = {}
    for fold in (0, 1):
        restore_rng(final)
        expected[fold] = signature(fold)
    failures = []
    for number, phase in [(1, 'before'), (2, 'first_batch'), (50, 'last_batch'),
                          (75, 'validation'), (100, 'after_compensation')]:
        start = starts[number - 1]
        restore_rng(start)
        if phase == 'first_batch':
            next(iter(tr))
        elif phase != 'before':
            order(tr, [256] * 14)
            if phase in ('validation', 'after_compensation'):
                order(va, [256] * 3 + [172])
            if phase == 'after_compensation':
                batch.consume_sealed_test_rng()
        partial = rng_hashes()
        correction = advance_failed_candidate(tr, va, start, number, 100)
        check(correction['discarded_failure_rng'] == partial, 'partial RNG')
        check(correction['restored_epoch_rng'] == rng_hashes(start), 'rewind')
        check(correction['epochs'] == rows[number - 1:], 'replayed orders and RNG')
        check(correction['epochs_advanced'] == 101 - number, 'replay length')
        check(correction['model_forwards'] == correction['optimizer_steps'] == 0
              and not correction['test_arrays_accessed'], 'RNG replay isolation')
        check(correction['final_rng'] == rng_hashes() == rng_hashes(final), 'end RNG')
        end = capture_rng()
        for fold in (0, 1):
            restore_rng(end)
            check(signature(fold) == expected[fold], 'next initialization/order')
        batch.seed_call(123)
        check(initialize() == initial, 'next call seed reset')
        failures.append(dict(epoch=number, phase=phase, replayed=101-number,
                             next_candidate_and_next_fold_verified=True))
    for candidate_loaders, first in [((tr, va), 0), ((tr1, va1), 2)]:
        prior = rng_hashes()
        try:
            advance_failed_candidate(*candidate_loaders, capture_rng(), first, 100)
        except ValueError:
            check(prior == rng_hashes(), 'guard mutated RNG')
        else:
            raise AssertionError('invalid replay accepted')

    return dict(status='passed', seed=123, synthetic_only=True, dataset_files_read=[],
                optimizer_steps=0, fit_count=0, initial_model=initial,
                worker1_synthetic_test_equals_compensated_worker0=reference,
                next_initialization_after_two=after_two, missing_compensation_diverges=True,
                compensated_epochs=len(rows), used_per_epoch=3584, dropped_per_epoch=176,
                valid_batch_sizes=[256, 256, 256, 172], bad_epoch_and_worker_rejected=True,
                full_trace_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                failures=failures, next_signatures=expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    report = run()
    report.update(recorded_at=batch.now(), seconds=time.monotonic()-start,
                  command=[sys.executable] + sys.argv, python=sys.version,
                  torch=torch.__version__, numpy=np.__version__,
                  sha256={name: batch.sha(ROOT / name) for name in
                          ['tests/verify_pt_rng.py', 'src/ccs_batch.py',
                           'src/ccs_rng_failure.py', 'original/GAR/models.py']})
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
