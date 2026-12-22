"""Synthetic Motor audit fixtures. No real input, optimizer or training step."""
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import audit_pm as audit
from experiments.audit_pt_b import trace_epoch
from src import ccs_batch as b, pm_batch as pm, pt_b_batch as pb
from src.ccs_rng_failure import rng_hashes


def synthetic_config(batch):
    methods = audit.METHODS[batch]
    return dict(batch=batch, methods=methods, approval_id='D-011', target_index=0,
                accepted_total_sha256='fixture', dataset='parkinson-motor', model=[19, 128, 256, 128, 64, 1],
                seed=123, epochs=100, steps_per_epoch=14, checkpoint_slots=5, milestones=[50, 75],
                weight_decays=[.001, .0001, .00001], learning_rates=[.1, .01, .001, .0001, .00001],
                parameters={m: [.1, .5, .9] for m in methods})


class MotorAudit(unittest.TestCase):
    def setUp(self):
        self.addCleanup(b.set_rng, b.get_rng())
        temp = tempfile.TemporaryDirectory(dir=str(b.ROOT / 'tests'), prefix='pm_audit_fixture_')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.x = np.random.RandomState(1234).normal(size=(4700, 19)).astype('f')
        self.y = (np.arange(4700, dtype='f') % 31).reshape(-1, 1)
        self.splits = b.make_splits(len(self.x))
        self.hashes = {'data_manifest.json': 'fixture-data', 'split_manifest.json': 'fixture-split'}

    def test_batch_inputs_coverage_and_tampering(self):
        for batch, n, calls in [('PM-a', 675, 0), ('PM-b', 1350, 15)]:
            cfg = synthetic_config(batch)
            run = self.root / batch
            (run / 'fits').mkdir(parents=True)
            tasks = b.tasks(cfg)
            keys = [t['call_id'] for t in tasks if t['method'] == 'RankSim' and t['call_start']]
            rank = {key: random.Random(i).getstate() for i, key in enumerate(keys)}
            b.save_torch(run / 'rank_call_states.pt', rank)
            b.write_json(run / 'config.json', cfg)
            b.write_json(run / 'tasks.json', tasks)
            b.write_json(run / 'data_manifest.json', {'duplicate_development_feature_rows': 0})
            splits = {}
            for f, (tr, va) in enumerate(self.splits):
                splits[str(f)] = dict(train=tr.tolist(), validation=va.tolist(),
                                      train_sha256=b.array_hash(tr.astype(np.int64)),
                                      validation_sha256=b.array_hash(va.astype(np.int64)))
            b.write_json(run / 'split_manifest.json', splits)
            meta = dict(run_id=run.name, approval_id='D-011', device='cpu', torch=torch.__version__,
                        numpy=np.__version__, scipy=b.scipy.__version__, source_sha256={},
                        accepted_total_sha256='fixture', predecessor_sha256='fixture',
                        input_sha256={k: b.sha(run / k) for k in audit.pt.INPUTS},
                        rank_call_states_sha256=b.sha(run / 'rank_call_states.pt'))
            b.write_json(run / 'manifest.json', meta)
            owners = {t['task_id']: 'fixture' for t in tasks}
            with patch.object(pm, 'predecessor', return_value='fixture'), \
                 patch.object(pm, 'source_manifest', return_value={}), patch.object(audit.pt, 'check_environment'), \
                 patch.object(audit.pm_data, 'load_development', return_value=(self.x, self.y, {})):
                result = audit.inputs(run, cfg, owners)
                self.assertEqual((len(result[3]), len(result[5])), (n, calls))
                with self.assertRaisesRegex(ValueError, 'task list'):
                    audit.inputs(run, cfg, dict(list(owners.items())[1:]))
                b.save_torch(run / 'rank_call_states.pt', {} if rank else {'extra': random.getstate()})
                meta['rank_call_states_sha256'] = b.sha(run / 'rank_call_states.pt')
                b.write_json(run / 'manifest.json', meta)
                with self.assertRaisesRegex(ValueError, 'state coverage'):
                    audit.inputs(run, cfg, owners)
                cfg['target_index'] = 1
                b.write_json(run / 'config.json', cfg)
                with self.assertRaisesRegex(ValueError, 'configuration'):
                    audit.inputs(run, cfg, owners)

    def initial(self, method):
        cfg = synthetic_config('PM-a' if method in audit.METHODS['PM-a'] else 'PM-b')
        task = next(t for t in b.tasks(cfg) if t['method'] == method)
        folder = self.root / method
        folder.mkdir()
        b.seed_call(123)
        before = b.get_rng()
        model = pm.build_model(cfg).eval()
        state = b.get_rng()
        b.save_torch(folder / 'initial.pt', dict(model=model.state_dict(), rng=state,
                                                rng_before_initialization=before))
        b.write_json(folder / 'task.json', dict(task, initial_state_sha256=b.model_hash(model.state_dict()),
                                               data_sha256='fixture-data', split_sha256='fixture-split'))
        return cfg, task, folder, model, state

    def test_single_epoch_slots_and_rank_rng(self):
        train, valid = self.splits[0]
        for method in ('MAE', 'MSE', 'GAR', 'RankSim'):
            cfg, task, folder, model, start = self.initial(method)
            cfg['epochs'] = 1
            rank = method == 'RankSim'
            calls = {task['call_id']: start['python']} if rank else {}
            end, order, _, _, draws, _ = trace_epoch(start, train, self.y, rank)
            with torch.no_grad():
                pred = torch.cat([model(x)[0] for x in torch.from_numpy(self.x[valid]).split(256)]).numpy()
            scores = b.metrics(pred, self.y[valid])
            check = dict(loss=1., disconnected=[], prediction_finite=True, parameter_finite=True, gradient_finite=True)
            row = dict(epoch=1, objective=method, train_metrics=scores, train_loss=1., validation=scores,
                       train_metric_reasons={}, train_metric_fallbacks={}, validation_metric_reasons={},
                       validation_metric_fallbacks={}, rng_start=rng_hashes(start), rng_end=rng_hashes(end),
                       rng_before=rng_hashes(start)['torch'], rng_after=rng_hashes(end)['torch'],
                       batches=order[:3584].reshape(14, 256).tolist(), dropped_sha256=b.array_hash(np.sort(order[3584:])),
                       validation_batches=[256, 256, 256, 172], validation_order_sha256=b.array_hash(valid.astype(np.int64)),
                       optimizer_steps=14, numerical_checks=[check] * 14, lr_next=task['lr'])
            opt, sched = Mock(), Mock()
            group = dict(lr=task['lr'], weight_decay=task['weight_decay'], momentum=.9, params=list(range(10)))
            buffers = {i: {'momentum_buffer': torch.zeros_like(v)} for i, v in enumerate(model.parameters())}
            opt.state_dict.return_value = dict(param_groups=[group], state=buffers)
            sched.state_dict.return_value = dict(last_epoch=1, milestones=Counter([50, 75]), gamma=.1)
            b.set_rng(end)
            selected = pb.commit(folder, task, row, pred.tobytes(), {}, model, opt, sched)
            b.write_json(folder / 'COMPLETE.json', pb.audit_fit(folder, task, cfg, train))
            args = (folder, task, cfg, self.hashes, self.x, self.y, self.splits[0], None, Mock(), calls)
            state, fit, local, actual = audit.inspect(*args)
            self.assertEqual((rng_hashes(state), local, actual), (rng_hashes(end), selected, scores))
            self.assertEqual((fit['checkpoints'], fit['selected_positions'], fit['prediction_rechecks']), (1, 4, 1))
            self.assertEqual(fit['rank_choice_calls'], draws)
            if rank:
                self.assertGreater(draws, 0)
                with self.assertRaisesRegex(ValueError, 'Initial RNG'):
                    audit.inspect(*args[:-1], {task['call_id']: random.Random(9).getstate()})
            (folder / 'predictions.f32').write_bytes(bytes(pred.nbytes))
            with self.assertRaisesRegex(ValueError, 'Prediction fingerprint'):
                audit.inspect(*args)

    def test_motor_failure_without_a_committed_epoch(self):
        cfg, task, folder, model, start = self.initial('MSE')
        train, _ = self.splits[0]
        rows, current = [], start
        for i in range(1, 101):
            nxt, order, train_rng, _, _, _ = trace_epoch(current, train, self.y, False)
            if i == 1:
                partial = dict(current, torch=train_rng)
                diag = dict(stage='training_loss', objective='MSE', last_batch_ids=order[:256].tolist(),
                            last_prediction=torch.zeros(256, 1), last_truth=torch.from_numpy(self.y[order[:256]]),
                            last_loss=torch.tensor(float('inf')))
            rows.append(dict(epoch=i, rng_before=rng_hashes(current), rng_after=rng_hashes(nxt),
                             train_order_sha256=b.array_hash(order[:3584]), train_batches=14,
                             train_samples=3584, validation_batches=4, validation_samples=940))
            current = nxt
        correction = dict(restored_epoch_rng=rng_hashes(start), discarded_failure_rng=rng_hashes(partial),
                          failed_epoch=1, total_epochs=100, model_forwards=0, optimizer_steps=0,
                          test_arrays_accessed=False, epochs_advanced=100, epochs=rows, final_rng=rng_hashes(current))
        b.save_torch(folder / 'failure_state.pt', dict(task=task, attempted_epoch=1, diagnostics=diag,
                     rng_at_epoch_start=start, rng_at_failure=partial, gradients={}, model=model.state_dict()))
        b.save_torch(folder / 'rng_after_failure.pt', current)
        b.write_json(folder / 'selection.json', {})
        (folder / 'epochs.jsonl').touch()
        (folder / 'predictions.f32').touch()
        pending = dict(type='NumericalFailure', message='Synthetic nonfinite loss', at='fixture', traceback='fixture')
        b.write_json(folder / 'PENDING.json', pending)
        failure = dict(task=task, **pending, status='failed', stage='training_loss',
                       policy='D-011', attempted_epoch=1, valid_epochs=0,
                       rng_correction=correction, selection={}, journal_sha256=b.sha(folder / 'epochs.jsonl'),
                       predictions_sha256=b.sha(folder / 'predictions.f32'),
                       failure_state_sha256=b.sha(folder / 'failure_state.pt'),
                       rng_after_failure_sha256=b.sha(folder / 'rng_after_failure.pt'))
        b.write_json(folder / 'FAILED.json', failure)
        args = (folder, task, cfg, self.hashes, self.x, self.y, self.splits[0], None, Mock(), {})
        end, fit, local, actual = audit.inspect(*args)
        self.assertEqual((rng_hashes(end), local, actual), (rng_hashes(current), {}, {}))
        self.assertEqual((fit['checkpoints'], fit['valid_epochs'], fit['rng_only_epochs']), (0, 0, 100))
        rows[-1]['train_order_sha256'] = 'altered'
        b.write_json(folder / 'FAILED.json', failure)
        with self.assertRaisesRegex(ValueError, 'Replay order'):
            audit.inspect(*args)


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
