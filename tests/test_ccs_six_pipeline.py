"""Synthetic D-007 itinerary and resumption checks. No CCS training."""
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b
from src.ccs_rng_failure import advance_failed_candidate, replay_ranksim_choices, rng_hashes
from src.ccs_six_trace import trace_epoch
from experiments.run_ccs_six import config_frozen
import loss as author


def loaders(n=40, batch=16):
    x = torch.arange(n * 8).reshape(n, 8).float().remainder(17) / 16.
    # Duplicated, but not constant. The test compares against actual author calls.
    data = TensorDataset(x, (torch.arange(n) % 9).float()[:, None], torch.arange(n))
    return (DataLoader(data, batch_size=batch, shuffle=True, drop_last=True),
            DataLoader(data, batch_size=n, shuffle=False))


def initialize():
    m = b.build_model()
    opt = torch.optim.SGD(m.parameters(), lr=.001, momentum=.9, weight_decay=.001)
    return m, opt, torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[50, 75], gamma=.1)


class SixPipeline(unittest.TestCase):
    def setUp(self):
        self.addCleanup(b.set_rng, b.get_rng())
        b.seed_call(123)
        b.random.seed(1842)  # Synthetic test comparator only.

    @unittest.skipUnless((b.ROOT/b.load_json(b.ROOT/'configs/ccs_six.json')['reference_run']/'GRID_REPORT.json.sha256').exists(), "Three-method CCS audit required")
    def test_grid_and_pin(self):
        c = config_frozen()
        matrix = b.tasks(c)
        self.assertEqual(len(set(t['task_id'] for t in matrix)), 1350)
        for i, m in enumerate(b.SIX):
            group = matrix[i*225:(i+1)*225]
            self.assertEqual([(t['method'],t['weight_decay'],t['lr'],t['fold'],t['parameter']) for t in group],
                             [(m,wd,lr,k,p) for wd in [.001,.0001,.00001]
                              for lr in [.1,.01,.001,.0001,.00001] for k in range(5)
                              for p in c['parameters'][m]])
            self.assertEqual([t['call_start'] for t in group], [True] + ([False]*14 + [True])*14 + [False]*14)
        self.assertEqual(c['max_training_seconds'], 28800)
        self.assertEqual(c['max_artifact_bytes'], 4294967296)

    def test_ranksim_draws_match_author(self):
        for labels in ([0,1,2,3,4], [2,3,3,2,1], [1]*8, list(range(12)) + [5]):
            y = torch.tensor(labels, dtype=torch.float32).view(-1,1)
            x = torch.randn(len(y),8)
            before = b.get_rng()
            author.batchwise_ranking_regularizer(x,y,1.)
            expected = rng_hashes()
            b.set_rng(before)
            draws = replay_ranksim_choices(y)
            self.assertEqual(draws, len(set(labels)) if len(set(labels)) < len(labels) else 0)
            self.assertEqual(rng_hashes(),expected)

    def test_failure_rng_against_uninterrupted_author_for_all_six(self):
        # Actual objective forwards on synthetic batches, including ties.
        for method, p in zip(b.SIX,[1,1,1,.5,2,.2]):
            with self.subTest(method=method):
                train, valid = loaders()
                obj = b.Objective(method,p)
                model = b.build_model()
                start = b.get_rng()
                expected = []
                with torch.no_grad():
                    for e in (49,50,51,52):
                        order = []
                        for x,y,ids in train:
                            pred,feat = model(x)
                            obj(pred,feat,y,e)
                            order.extend(ids.tolist())
                        list(valid)
                        b.consume_sealed_test_rng()
                        expected.append((b.array_hash(b.np.array(order,dtype=b.np.int64)),rng_hashes()))
                following = b.model_hash(b.build_model().state_dict())
                next_ids = next(iter(train))[-1].tolist()
                b.set_rng(start)
                x,y,_ = next(iter(train))
                pred,feat = model(x)
                obj(pred,feat,y,49)
                replay = advance_failed_candidate(train,valid,start,49,52,ranksim=method=='RankSim')
                self.assertEqual([(r['train_order_sha256'],r['rng_after']) for r in replay['epochs']],expected)
                self.assertEqual(b.model_hash(b.build_model().state_dict()), following)
                self.assertEqual(next(iter(train))[-1].tolist(), next_ids)
                self.assertEqual(replay['model_forwards'],0)
                self.assertEqual(replay['optimizer_steps'],0)

    def test_rank_failure_long_path_and_next_fold(self):
        for n in (659,660):
            train,valid = loaders(n,256)
            # Use Python's independent label-group lengths to count draws.
            start = b.get_rng()
            for _ in range(100):
                for _,y,_ in train:
                    for label in sorted(set(y[:,0].tolist())):
                        b.random.choice(range(int((y==label).sum())))
                list(valid)
                b.consume_sealed_test_rng()
            expected = rng_hashes()
            nxt = b.model_hash(b.build_model().state_dict())
            replay = advance_failed_candidate(train,valid,start,1,100,ranksim=True)
            self.assertEqual(replay['final_rng'], expected)
            self.assertEqual(sum(r['rank_choice_calls'] for r in replay['epochs']),1800)
            self.assertEqual(b.model_hash(b.build_model().state_dict()),nxt)

    def test_auditor_reconstructs_full_loader_and_python_draws(self):
        for n in (659,660):
            for rank in (False,True):
                train,valid = loaders(n,256)
                state = b.get_rng()
                expected_order = []
                draws = 0
                for x,y,ids in train:
                    if rank:
                        draws += replay_ranksim_choices(y)
                    expected_order.extend(ids.tolist())
                list(valid)
                b.consume_sealed_test_rng()
                simulated, order, calls = trace_epoch(state,b.np.arange(n),train.dataset.tensors[1].numpy(),rank)
                self.assertEqual(draws,calls)
                self.assertEqual(order.tolist(), expected_order)
                self.assertEqual(rng_hashes(simulated),rng_hashes())

    def test_resume_epoch50_all_six(self):
        for m in b.SIX:
            with self.subTest(m=m):
                train,valid = loaders()
                obj = b.Objective(m,1)
                model, opt, sched = initialize()
                # Move schedule through 1..49, then take actual synthetic steps.
                for _ in range(49):
                    opt.step()
                    sched.step()
                head = b.model_hash(model.fc.state_dict())
                r = b.epoch_step(model,opt,sched,obj,train,valid,epoch=50)
                self.assertEqual(r['lr_next'],.0001)
                if m == 'RNC':
                    self.assertEqual(r['objective'],'representation')
                    self.assertEqual(head,b.model_hash(model.fc.state_dict()))
                    self.assertNotIn(model.fc.weight,opt.state)
                buf = io.BytesIO()
                torch.save([model.state_dict(),opt.state_dict(),sched.state_dict(),b.get_rng()],buf)
                rows = [b.epoch_step(model,opt,sched,obj,train,valid,epoch=e) for e in (51,52)]
                if m == 'RNC':
                    self.assertEqual(rows[0]['objective'],'mae_finetuning')
                    self.assertNotEqual(head,b.model_hash(model.fc.state_dict()))
                end = rng_hashes()
                buf.seek(0)
                ms,os,ss,state = torch.load(buf,map_location='cpu')
                mm,oo,sc = initialize()
                mm.load_state_dict(ms)
                oo.load_state_dict(os)
                sc.load_state_dict(ss)
                b.set_rng(state)
                restored = b.Objective(m,1)
                self.assertEqual([b.epoch_step(mm,oo,sc,restored,train,valid,epoch=e) for e in (51,52)],rows)
                self.assertEqual(rng_hashes(),end)
                self.assertEqual(b.model_hash(mm.state_dict()),b.model_hash(model.state_dict()))
                self.assertEqual(sc.state_dict(),sched.state_dict())
                for a,d in zip(opt.state.values(),oo.state.values()):
                    self.assertTrue(torch.equal(a['momentum_buffer'],d['momentum_buffer']))

    def test_rnc_unexpected_missing_grad_stops(self):
        model,opt,sc = initialize()
        model.layers[0].bias.requires_grad_(False)
        with self.assertRaisesRegex(RuntimeError,'disconnected'):
            b.epoch_step(model,opt,sc,b.Objective('RNC',2),*loaders(),epoch=1)

    def test_low_memory_blocks_before_loading_data(self):
        with patch.object(b.psutil,'virtual_memory') as memory, patch.object(b,'load_development') as read, \
                patch.object(torch,'set_num_interop_threads'), patch.object(torch,'set_num_threads'):
            memory.return_value.available = int(2.999*b.GIB)
            with self.assertRaises(b.ResourceStop):
                b.run_batch(None,b.load_json(b.ROOT/'configs/ccs_six.json'))
            read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
