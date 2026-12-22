"""Advance a failed CCS candidate's RNG itinerary without model computation.

Only the pinned deterministic TensorDataset/Subset data path is supported.  The
MLP's forward/optimizer do not consume randomness.  A failure can leave the train
iterator partly consumed, so resuming from its *current* RNG is not sufficient:
rewind to the start of that epoch and reproduce every remaining full iterator.
"""
import hashlib
import pickle
import random

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler, Subset, TensorDataset


def capture_rng():
    return {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(), 'python': random.getstate()}


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def rng_hashes(state=None):
    state = capture_rng() if state is None else state
    return {'torch': hashlib.sha256(state['torch'].numpy().tobytes()).hexdigest(),
            'numpy': hashlib.sha256(pickle.dumps(state['numpy'], protocol=4)).hexdigest(),
            'python': hashlib.sha256(pickle.dumps(state['python'], protocol=4)).hexdigest()}


def _deterministic_dataset(dataset):
    if isinstance(dataset, TensorDataset):
        return True
    if isinstance(dataset, Subset):
        return _deterministic_dataset(dataset.dataset)
    return False


def _check_loaders(train_loader, valid_loader):
    for loader in (train_loader, valid_loader):
        if (loader.num_workers != 0 or loader.generator is not None
                or not _deterministic_dataset(loader.dataset)):
            raise ValueError('RNG advancement requires deterministic TensorDataset/Subset, workers=0, global generator')
    if (not isinstance(train_loader.sampler, RandomSampler)
            or train_loader.sampler.replacement
            or train_loader.sampler.generator is not None
            or not isinstance(valid_loader.sampler, SequentialSampler)):
        raise ValueError('RNG advancement requires the pinned random-train/sequential-valid sampler path')


def replay_ranksim_choices(targets):
    """Mirror loss.py:79-87, including singleton groups if any label repeats."""
    unique = torch.unique(targets)
    if len(unique) == len(targets):
        return 0
    for label in unique:
        random.choice((targets == label).nonzero()[:, 0])
    return len(unique)


def advance_failed_candidate(train_loader, valid_loader, epoch_rng,
                             failed_epoch, total_epochs, check=None, ranksim=False):
    """Restore epoch_rng and consume failed_epoch..total_epochs (inclusive).

    Returns JSON-safe evidence only.  No network forward, loss, backward,
    optimizer, scheduler step, or sealed test data access is performed.  The
    caller persists capture_rng() afterwards as the next candidate's RNG state.
    check() may raise the caller's resource/system stop before or during replay.
    """
    if not (isinstance(failed_epoch, int) and isinstance(total_epochs, int)
            and 1 <= failed_epoch <= total_epochs):
        raise ValueError('Invalid failed/total epoch range')
    _check_loaders(train_loader, valid_loader)
    if check is not None:
        check()
    discarded_state = rng_hashes()
    restore_rng(epoch_rng)
    initial = rng_hashes()
    rows = []
    for epoch in range(failed_epoch, total_epochs + 1):
        if check is not None:
            check()
        before = rng_hashes()
        order = hashlib.sha256()
        train_samples = train_batches = valid_samples = valid_batches = rank_draws = 0
        for values in train_loader:
            if check is not None:
                check()
            ids = values[-1].detach().cpu().numpy().astype(np.int64, copy=False)
            if ranksim:
                rank_draws += replay_ranksim_choices(values[1])
            order.update(np.ascontiguousarray(ids).tobytes())
            train_samples += len(ids)
            train_batches += 1
        for values in valid_loader:
            if check is not None:
                check()
            valid_samples += len(values[0])
            valid_batches += 1
        # Equivalent to the omitted sequential test DataLoader's base seed;
        # this does not create a test loader or read a test input/label.
        torch.empty((), dtype=torch.int64).random_()
        after = rng_hashes()
        rows.append({'epoch': epoch, 'train_order_sha256': order.hexdigest(),
                     'train_samples': train_samples, 'train_batches': train_batches,
                     'validation_samples': valid_samples, 'validation_batches': valid_batches,
                     'rng_before': before, 'rng_after': after})
        if ranksim:
            rows[-1]['rank_choice_calls'] = rank_draws
    return {'policy': 'rewind_failed_epoch_then_exhaust_remaining_loader_rng_itinerary',
            'failed_epoch': failed_epoch, 'total_epochs': total_epochs,
            'epochs_advanced': total_epochs - failed_epoch + 1,
            'discarded_failure_rng': discarded_state, 'restored_epoch_rng': initial,
            'final_rng': rng_hashes(), 'epochs': rows,
            'model_forwards': 0, 'optimizer_steps': 0, 'test_arrays_accessed': False}
