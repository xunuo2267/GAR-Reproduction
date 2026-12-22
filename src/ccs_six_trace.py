"""Independent D-007 RNG audit. No optimization, no test access.

DataLoader 2.0.0 draws one global base seed and RandomSampler draws another
global seed for a LOCAL randperm; valid and sealed sequential paths use one each.
Check all transitions, including Python choices on label ties in skipped batches.
"""
import random
from collections import Counter

import numpy as np
import torch
from src import ccs_batch as b
from src.ccs_rng_failure import rng_hashes


def load_states(run):
    meta = b.load_json(run / 'manifest.json')
    if b.sha(run / 'rank_call_states.pt') != meta['rank_call_states_sha256']:
        raise ValueError('RankSim call states changed')
    return torch.load(str(run / 'rank_call_states.pt'), map_location='cpu')


def trace_epoch(state, ids, y, rank):
    generator = torch.Generator()
    generator.set_state(state['torch'])
    def draw():
        return int(torch.empty((), dtype=torch.int64).random_(generator=generator).item())
    draw()
    local = torch.Generator().manual_seed(draw())
    chosen = ids[torch.randperm(len(ids), generator=local)[:512].numpy()]
    draw()
    draw()
    nxt = dict(state, torch=generator.get_state())
    calls = 0
    if rank:
        py = random.Random(0)
        py.setstate(state['python'])
        for group in chosen.reshape(2,256):
            counts = Counter(y[group,0].tolist())
            if len(counts) < 256:
                for label in sorted(counts):
                    py.choice(range(counts[label]))
                calls += len(counts)
        nxt['python'] = py.getstate()
    return nxt, chosen, calls


class Trace:
    def __init__(self, run, cfg, y):
        self.run, self.cfg, self.y = run, cfg, y
        self.rank_calls = load_states(run)
        self.next_state = None
        self.totals = Counter()

    def verify(self, task, directory, initial, rows, failed, ids):
        name = task['task_id']
        def require(test, what):
            if not test:
                raise ValueError('D-007 trace {} mismatch {}'.format(what,name))
        rank = task['method'] == 'RankSim'
        expected = self.next_state or initial['rng_before_initialization']
        if task['call_start']:
            seed = self.cfg['seed']
            expected = dict(expected, torch=torch.Generator().manual_seed(seed).get_state(),
                            numpy=np.random.RandomState(seed).get_state())
            if rank:
                expected['python'] = self.rank_calls[task['call_id']]
        require(rng_hashes(initial['rng_before_initialization']) == rng_hashes(expected), 'initialization input')
        b.set_rng(expected)
        model = b.build_model()
        state = b.get_rng()
        require(rng_hashes(initial['rng']) == rng_hashes(state), 'initialization output')
        require(b.model_hash(model.state_dict()) == b.model_hash(initial['model']) ==
                b.load_json(directory / 'task.json')['initial_state_sha256'], 'initial model')
        self.totals['initializations'] += 1
        remaining = failed['rng_correction']['epochs'] if failed else []
        require(len(rows)+len(remaining) == self.cfg['epochs'], 'itinerary length')
        for e, row in enumerate(rows + remaining, 1):
            simulated = e > len(rows)
            require(e == row['epoch'], 'epoch')
            require(rng_hashes(state) == row['rng_before' if simulated else 'rng_start'], 'epoch start')
            if simulated and e == len(rows)+1:
                scene = torch.load(str(directory / 'failure_state.pt'),map_location='cpu')
                require(scene['task'] == task and scene['attempted_epoch'] == e and
                        rng_hashes(scene['rng_at_epoch_start']) == rng_hashes(state),'failure snapshot')
                require(failed['rng_correction']['restored_epoch_rng'] == rng_hashes(state) and
                        failed['rng_correction']['discarded_failure_rng'] == rng_hashes(scene['rng_at_failure']),
                        'failed rewind')
            state, chosen, calls = trace_epoch(state,ids,self.y,rank)
            require(rng_hashes(state) == row['rng_after' if simulated else 'rng_end'], 'epoch end')
            if simulated:
                require(b.array_hash(chosen.astype(np.int64)) == row['train_order_sha256'], 'RNG-only order')
                require(row.get('rank_choice_calls',0) == calls,'replayed RankSim draw count')
            else:
                require(chosen.reshape(2,256).tolist() == row['batches'],'training order')
                if task['method'] == 'RNC':
                    self.totals[row['objective'] + '_epochs'] += 1
                    self.totals['unused_rnc_terms_nonfinite'] += sum(
                        not check['unused_term_finite'] for check in row['numerical_checks'])
            self.totals['replayed_epochs' if simulated else 'committed_epochs'] += 1
            self.totals['replayed_rank_draws' if simulated else 'committed_rank_draws'] += calls
        expected_end = (torch.load(str(directory/'rng_after_failure.pt'),map_location='cpu')
                        if failed else torch.load(str(directory/'resume.pt'),map_location='cpu')['rng'])
        require(rng_hashes(state) == rng_hashes(expected_end),'end state')
        self.next_state = state
