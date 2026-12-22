"""Read-only D-010 RankSim and checkpoint count check. No training or test data."""
import csv
import hashlib
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.audit_pt_b import check, inputs, inspect
from src import ccs_batch as b, pt_b_batch as pb
from src.ccs_rng_failure import rng_hashes
from src.pt_b_objectives import Objective, author
from src.pt_locations import locate
from test_ccs_six_losses import example, rank_reference


AUDIT = pb.BASE / 'pt_b_audit'
ACCEPTED = '75f476ec5f7e269297678605fa8b099fe8817ac2ece975246c2ded3d2377d2cb'


def synthetic(initial):
    g = torch.Generator().manual_seed(419)
    labels = torch.randperm(256, generator=g).float()[:, None]
    cases = [labels, labels.remainder(241), example(torch.float64)[2]]
    for y in cases:
        pred = torch.randn(len(y), 1, generator=g, dtype=y.dtype, requires_grad=True)
        x = torch.randn(len(y), 64, generator=g, dtype=y.dtype, requires_grad=True)
        expected = random.Random(0)
        expected.setstate(initial)
        values = y.flatten().tolist()
        if len(set(values)) != len(values):
            for label in sorted(set(values)):
                expected.choice([i for i, v in enumerate(values) if v == label])
        for p in (.5, 1, 2):
            random.setstate(initial)
            start = rng_hashes()
            loss = Objective('RankSim', p)(pred, x, y, 1)
            actual = (loss, *torch.autograd.grad(loss, (pred, x)))
            expected_rng = rng_hashes(dict(b.get_rng(), python=expected.getstate()))
            check(rng_hashes() == expected_rng and all(start[k] == expected_rng[k] for k in ('torch', 'numpy')),
                  'Unexpected Python, Torch or NumPy consumption')
            random.setstate(initial)
            ref = torch.nn.L1Loss()(pred, y) + 100 * author.batchwise_ranking_regularizer(x, y, p)
            original = (ref, *torch.autograd.grad(ref, (pred, x)))
            check(rng_hashes() == expected_rng and all(torch.isfinite(a).all() and torch.equal(a, r)
                  for a, r in zip(actual, original)), 'Author loss or gradients differ')
            if len(y) == 8:  # Independent ranks and surrogate gradient on a tie-free reduced matrix.
                random.setstate(initial)
                eq = abs(pred - y).mean() + rank_reference(x, y, p)
                formula = (eq, *torch.autograd.grad(eq, (pred, x)))
                for a, r in zip(actual, formula):
                    torch.testing.assert_close(a, r, rtol=2e-5, atol=2e-5)
    print('RankSim synthetic: 9 author comparisons and 3 independent gradient checks passed')


def rows(name):
    with (AUDIT / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def count(run, origins, fits, audit):
    """Read each logical fit once. Distinguish streamed writes from physical slot files."""
    total = Counter()
    slots, selected = set(), set()
    for key, fit in fits.items():
        d = locate(run, origins, key)
        raw = (d / 'epochs.jsonl').read_bytes()
        n = raw.count(b'\n')
        writes = raw.count(b'"retained":{')
        check(hashlib.sha256(raw).hexdigest() == fit['journal_sha256'] and
              (n, writes) == (int(fit['valid_epochs']), int(fit['strict_improvements'])), key)
        failed = fit['status'] == 'failed'
        check(n < 100 if failed else n == 100, key)
        here = {(key, p.name) for p in d.glob('slot_*.pt')}
        winners = b.load_json(d / 'selection.json')
        check(len(here) == int(fit['checkpoints']) and len(winners) == int(fit['selected_positions']), key)
        slots.update(here)
        selected.update((key, v['checkpoint']) for v in winners.values())
        total.update(valid_epochs=n, rng_only_epochs=100-n, completed=int(not failed),
                     failed=int(failed), prefix_epochs=n if failed else 0,
                     prefix_fits=int(failed and n > 0), strict_improvements=writes,
                     selected_positions=len(winners), checkpoints=len(here),
                     improved_metrics=int(fit['improved_metrics']))
    for name in total.keys() & audit.keys():
        check(total[name] == audit[name], name)
    check(slots == {(r['task_id'], r['checkpoint']) for r in rows('checkpoints.csv')}, 'Slot inventory')
    final = rows('selection.csv')
    chosen = {(r['task_id'], r['checkpoint']) for r in final}
    check(chosen <= selected <= slots, 'Invalid selection reference')
    physical = sum(1 for _ in pb.BASE.glob(pb.RUN.name + '*/fits/*/slot_*.pt'))
    print('PT-b:', dict(total), 'local winner files', len(selected), 'other slots', len(slots-selected),
          'final positions/files', len(final), len(chosen), 'physical slots', physical)


def main():
    start = time.monotonic()
    path = AUDIT / 'RUN_AUDIT.json'
    check(b.sha(path) == ACCEPTED, 'Unexpected PT-b audit')
    audit = b.load_json(path)
    run = pb.BASE / Path(audit['directory']).name
    for base, key in [(b.ROOT, 'code_sha256'), (run, 'input_sha256'), (AUDIT, 'output_sha256')]:
        for name, digest in audit[key].items():
            check(b.sha(base / name) == digest, name)
    cfg, origins = pb.config_frozen(), pb.origins(run)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_num_interop_threads(cfg['interop_threads'])
    x, y, splits, tasks, hashes, calls = inputs(run, cfg, origins)
    check(len(set(calls.values())) == 15, 'Repeated call state')
    synthetic(next(iter(calls.values())))
    fits = {f['task_id']: f for f in rows('fits.csv')}
    check(len(tasks) == len(fits) == 1350, 'Incomplete task inventory')
    count(run, origins, fits, audit)
    rank = [t for t in tasks if t['method'] == 'RankSim']
    check(len(rank) == 225, 'Incomplete RankSim inventory')
    fields = ('valid_epochs', 'rng_only_epochs', 'rank_choice_calls', 'replayed_rank_choice_calls',
              'rank_tied_batches', 'checkpoints', 'selected_positions')
    state, total = None, Counter()
    for index, t in enumerate(rank, 1):
        key = t['task_id']
        saved = fits[key]
        directory = locate(run, origins, key)
        # inspect is the read-only D-010 auditor. Its per-slot CSV is discarded in memory.
        state, fit, local, actual = inspect(directory, t, cfg, hashes, x, y, splits[t['fold']],
                                            state, csv.writer(Discard()), calls)
        check(all(str(fit[k]) == saved[k] for k in (*fields, 'status', 'initial_sha256',
              'terminal_sha256', 'predictions_sha256', 'journal_sha256')), key)
        total.update({k: fit[k] for k in fields})
        total[fit['status']] += 1
        if index % 45 == 0:
            print('RankSim trajectories', index, 'elapsed', round(time.monotonic()-start, 2))
    print('RankSim:', dict(total), 'unique call states', len(calls))


class Discard:
    def write(self, _):
        pass


if __name__ == '__main__':
    main()
