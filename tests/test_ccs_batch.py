"""Independent CCS pipeline checks; only synthetic arrays are fitted here.

No test opens the author's CCS cache or a sealed test-data field.  The resume
check compares an uninterrupted synthetic trajectory with a serialized restart.
"""

import copy
import json
import random
import sys
import tempfile
import unittest
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ccs_batch as batch


class GuardedArchive:
    """Fails immediately if a reader touches anything except development data."""

    def __init__(self, x, y):
        self.values = {"trX": x, "trY": y}
        self.accessed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __getitem__(self, key):
        self.accessed.append(key)
        if key not in self.values:
            raise AssertionError("Sealed archive field accessed: " + str(key))
        return self.values[key]


class SelectionTests(unittest.TestCase):
    def test_four_metric_directions_and_first_tie(self):
        for metric in ("MAE", "RMSE"):
            self.assertTrue(batch.better(metric, 1.0, 2.0))
            self.assertFalse(batch.better(metric, 3.0, 2.0))
            self.assertFalse(batch.better(metric, 2.0, 2.0))
        for metric in ("Pearson", "Spearman"):
            self.assertTrue(batch.better(metric, 0.8, 0.5))
            self.assertFalse(batch.better(metric, 0.2, 0.5))
            self.assertFalse(batch.better(metric, 0.5, 0.5))

    def test_metrics_have_independent_winners(self):
        # Different winners prevent an implementation from selecting everything
        # using MAE, or maximizing both error and correlation metrics.
        candidates = [
            {"MAE": 1.0, "RMSE": 4.0, "Pearson": 0.1, "Spearman": 0.2},
            {"MAE": 2.0, "RMSE": 3.0, "Pearson": 0.3, "Spearman": 0.4},
            {"MAE": 3.0, "RMSE": 5.0, "Pearson": 0.9, "Spearman": 0.5},
            {"MAE": 4.0, "RMSE": 6.0, "Pearson": 0.7, "Spearman": 0.8},
        ]
        winners = {}
        for metric in candidates[0]:
            best = 0
            for index in range(1, len(candidates)):
                if batch.better(metric, candidates[index][metric], candidates[best][metric]):
                    best = index
            winners[metric] = best
        self.assertEqual(winners, {"MAE": 0, "RMSE": 1, "Pearson": 2, "Spearman": 3})

    def test_saved_grid_summary_selects_each_metric_per_method_and_fold(self):
        values = [(1.0, 4.0, 0.1, 0.2), (2.0, 3.0, 0.3, 0.4),
                  (3.0, 5.0, 0.9, 0.5), (4.0, 6.0, 0.7, 0.8)]
        names = ("MAE", "RMSE", "Pearson", "Spearman")
        matrix = []
        with tempfile.TemporaryDirectory(dir=None) as directory:
            run = Path(directory)
            for method in ("MAE", "MSE", "GAR"):
                for fold in range(5):
                    for candidate, row in enumerate(values):
                        task = {"task_id": "%s_%d_%d" % (method, fold, candidate),
                                "method": method, "fold": fold, "candidate": candidate}
                        matrix.append(task)
                        target = run / "fits" / task["task_id"]
                        target.mkdir(parents=True)
                        (target / "epochs.jsonl").write_text("synthetic evidence fixture\n", encoding="utf-8")
                        selection = {metric: {"value": value, "epoch": candidate + 1,
                                               "checkpoint": "candidate.pt"}
                                     for metric, value in zip(names, row)}
                        batch.write_json(target / "COMPLETE.json", {"selection": selection,
                                         "journal_sha256": batch.sha(target / "epochs.jsonl")})
            summary = batch.summarize(run, {"methods": ["MAE", "MSE", "GAR"]}, matrix)
            selection = json.loads((run / "selection_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["completed_fits"], 60)
            self.assertFalse(summary["test_evaluated"])
            for method in ("MAE", "MSE", "GAR"):
                for fold in range(5):
                    for candidate, metric in enumerate(names):
                        self.assertEqual(selection[method][str(fold)][metric]["task"]["candidate"], candidate)
                for metric, expected in zip(names, (1.0, 3.0, 0.9, 0.8)):
                    self.assertAlmostEqual(summary["validation"][method][metric]["mean"], expected)
                    self.assertAlmostEqual(summary["validation"][method][metric]["std_ddof1"], 0.0)

    def test_metrics_against_independent_formulas_with_ties(self):
        pred = np.array([1, 1, 3, 4, 7], dtype=np.float32)[:, None]
        truth = np.array([0, 2, 2, 6, 8], dtype=np.float32)[:, None]
        result = batch.metrics(pred, truth)
        p = pred.ravel().astype(np.float64)
        y = truth.ravel().astype(np.float64)
        pearson = lambda a, b: float(np.dot(a - a.mean(), b - b.mean()) /
                                     np.sqrt(np.dot(a - a.mean(), a - a.mean()) *
                                             np.dot(b - b.mean(), b - b.mean())))
        expected = {"MAE": np.mean(abs(p - y)), "RMSE": np.sqrt(np.mean((p - y) ** 2)),
                    "Pearson": pearson(p, y), "Spearman": pearson(rankdata(p), rankdata(y))}
        self.assertEqual(set(result), set(expected))
        for metric, value in expected.items():
            self.assertAlmostEqual(result[metric], value, places=6)

    def test_nonfinite_metrics_rejected_but_constant_predictions_marked_missing(self):
        truth = np.arange(5, dtype=np.float32)[:, None]
        for invalid in (np.nan, np.inf, -np.inf):
            pred = truth.copy()
            pred[2] = invalid
            with warnings.catch_warnings(), self.assertRaises((ValueError, FloatingPointError)):
                warnings.simplefilter("ignore")
                batch.metrics(pred, truth)
        reasons = {}
        result = batch.metrics(np.ones_like(truth), truth, reasons)
        self.assertIsNone(result['Pearson'])
        self.assertIsNone(result['Spearman'])
        self.assertEqual(reasons['Pearson']['reason'], 'constant_prediction')
        self.assertTrue(np.isfinite(result['MAE']))
        self.assertTrue(np.isfinite(result['RMSE']))


class DataBoundaryTests(unittest.TestCase):
    def test_reader_accesses_only_development_keys_and_preserves_values(self):
        x = np.arange(824 * 8, dtype=np.float64).reshape(824, 8) / 1000.0
        y = np.arange(824, dtype=np.float64)[:, None]
        archive = GuardedArchive(x, y)
        with tempfile.TemporaryDirectory(dir=None) as directory:
            path = Path(directory) / "synthetic.npz"
            path.write_bytes(b"synthetic container; np.load is intercepted")
            with patch.object(batch.np, "load", return_value=archive):
                actual_x, actual_y, manifest = batch.load_development(path)
        self.assertEqual(archive.accessed, ["trX", "trY"])
        np.testing.assert_array_equal(actual_x, x.astype(np.float32))
        np.testing.assert_array_equal(actual_y, y.astype(np.float32))
        self.assertEqual(actual_x.dtype, np.float32)
        self.assertEqual(actual_y.dtype, np.float32)
        self.assertIsInstance(manifest, dict)

    def test_five_folds_are_disjoint_complete_and_in_original_order(self):
        splits = batch.make_splits(824)
        self.assertEqual(len(splits), 5)
        all_validation = []
        start = 0
        for fold, (train, valid) in enumerate(splits):
            train, valid = np.asarray(train), np.asarray(valid)
            size = 165 if fold < 4 else 164
            np.testing.assert_array_equal(valid, np.arange(start, start + size))
            self.assertEqual(len(set(train) & set(valid)), 0)
            np.testing.assert_array_equal(np.sort(np.r_[train, valid]), np.arange(824))
            self.assertEqual(len(train) // 256, 2)
            all_validation.extend(valid.tolist())
            start += size
        self.assertEqual(all_validation, list(range(824)))

    def test_675_matrix_has_45_seed_boundaries_and_three_real_trajectories(self):
        config = json.loads((ROOT / "configs" / "ccs_paper5.json").read_text(encoding="utf-8"))
        matrix = batch.tasks(config)
        self.assertEqual(len(matrix), 675)
        self.assertEqual(len({task["task_id"] for task in matrix}), 675)
        self.assertEqual(Counter(task["method"] for task in matrix),
                         {"MAE": 225, "MSE": 225, "GAR": 225})
        calls = defaultdict(list)
        for task in matrix:
            calls[task["call_id"]].append(task)
        self.assertEqual(len(calls), 45)
        self.assertEqual([(call[0]["method"], call[0]["weight_decay"], call[0]["lr"])
                          for call in calls.values()],
                         [(method, wd, lr) for method in config["methods"]
                          for wd in config["weight_decays"] for lr in config["learning_rates"]])
        for call in calls.values():
            self.assertEqual(len(call), 15)
            self.assertEqual([t["call_start"] for t in call], [True] + [False] * 14)
            self.assertEqual([(t["fold"], t["trajectory"]) for t in call],
                             [(fold, trajectory) for fold in range(5) for trajectory in range(3)])
            expected_parameters = [0.1, 1.0, 10.0] if call[0]["method"] == "GAR" else [0.1, 0.5, 0.9]
            self.assertEqual([t["parameter"] for t in call], expected_parameters * 5)
        self.assertEqual({t["lr"] for t in matrix}, {0.1, 0.01, 0.001, 0.0001, 0.00001})
        self.assertEqual({t["weight_decay"] for t in matrix}, {0.001, 0.0001, 0.00001})
        self.assertEqual(config["epochs"], 100)
        self.assertEqual(config["seed"], 123)


class RandomStateTests(unittest.TestCase):
    def test_rng_snapshot_roundtrip_covers_python_numpy_and_torch(self):
        random.seed(871)
        np.random.seed(872)
        torch.manual_seed(873)
        state = copy.deepcopy(batch.get_rng())
        expected = (random.random(), np.random.rand(5), torch.rand(5))
        batch.set_rng(state)
        actual = (random.random(), np.random.rand(5), torch.rand(5))
        self.assertEqual(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertTrue(torch.equal(expected[2], actual[2]))

    def test_test_loader_rng_placeholder_matches_real_sequential_iteration(self):
        # Synthetic stand-in, never a read of CCS test data. DataLoader consumes
        # a base seed even with shuffle=False; model evaluation itself has no
        # random layers in the CCS MLP.
        torch.manual_seed(123)
        initial = torch.get_rng_state().clone()
        loader = DataLoader(TensorDataset(torch.arange(17)), batch_size=8,
                            num_workers=0, shuffle=False, drop_last=False)
        for _ in loader:
            pass
        expected = torch.get_rng_state().clone()
        torch.set_rng_state(initial)
        batch.consume_sealed_test_rng()
        self.assertTrue(torch.equal(expected, torch.get_rng_state()))
        self.assertFalse(torch.equal(initial, expected))


def synthetic_loaders():
    rng = np.random.RandomState(191)
    x = rng.normal(size=(824, 8)).astype(np.float32)
    y = (x[:, 0] * 2.0 - x[:, 1] * 0.5 + x[:, 2] ** 2 + 4).astype(np.float32)[:, None]
    train = TensorDataset(torch.from_numpy(x[:659]), torch.from_numpy(y[:659]), torch.arange(659))
    valid = TensorDataset(torch.from_numpy(x[659:]), torch.from_numpy(y[659:]), torch.arange(659, 824))
    return (DataLoader(train, batch_size=256, shuffle=True, drop_last=True, num_workers=0),
            DataLoader(valid, batch_size=256, shuffle=False, drop_last=False, num_workers=0))


def model_optimizer_scheduler():
    model = batch.build_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[2], gamma=0.1)
    return model, optimizer, scheduler


class ResumeAndJournalTests(unittest.TestCase):
    def test_serialized_resume_exactly_matches_uninterrupted_all_losses(self):
        cases = [("MAE", torch.nn.L1Loss()), ("MSE", torch.nn.MSELoss())]
        cases += [("GAR_" + str(alpha), batch.GAR(alpha=alpha, device="cpu")) for alpha in (0.1, 1.0, 10.0)]
        with tempfile.TemporaryDirectory(dir=None) as directory:
            for label, criterion in cases:
                with self.subTest(method=label):
                    random.seed(123)
                    batch.seed_call(123)
                    model, optimizer, scheduler = model_optimizer_scheduler()
                    train, valid = synthetic_loaders()
                    first = batch.epoch_step(model, optimizer, scheduler, criterion, train, valid)
                    path = Path(directory) / (label + ".pt")
                    batch.save_torch(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                           "scheduler": scheduler.state_dict(), "rng": batch.get_rng()})
                    expected_rows = [batch.epoch_step(model, optimizer, scheduler, criterion, train, valid)
                                     for _ in range(2)]
                    expected_model = copy.deepcopy(model.state_dict())
                    expected_optimizer = copy.deepcopy(optimizer.state_dict())
                    expected_scheduler = copy.deepcopy(scheduler.state_dict())
                    expected_rng = batch.get_rng()
                    restored_model, restored_optimizer, restored_scheduler = model_optimizer_scheduler()
                    saved = torch.load(str(path), map_location="cpu")
                    restored_model.load_state_dict(saved["model"])
                    restored_optimizer.load_state_dict(saved["optimizer"])
                    restored_scheduler.load_state_dict(saved["scheduler"])
                    train, valid = synthetic_loaders()
                    batch.set_rng(saved["rng"])
                    actual_rows = [batch.epoch_step(restored_model, restored_optimizer, restored_scheduler,
                                                   criterion, train, valid) for _ in range(2)]
                    self.assertEqual(expected_rows, actual_rows)
                    self.assertEqual(first["rng_after"], actual_rows[0]["rng_before"])
                    for key, value in expected_model.items():
                        self.assertTrue(torch.equal(value, restored_model.state_dict()[key]), key)
                    self.assertEqual(batch.model_hash(expected_model), batch.model_hash(restored_model.state_dict()))
                    self.assertEqual(expected_scheduler, restored_scheduler.state_dict())
                    actual_optimizer = restored_optimizer.state_dict()
                    self.assertEqual(expected_optimizer["param_groups"], actual_optimizer["param_groups"])
                    for param, state in expected_optimizer["state"].items():
                        self.assertTrue(torch.equal(state["momentum_buffer"],
                                                    actual_optimizer["state"][param]["momentum_buffer"]))
                    actual_rng = batch.get_rng()
                    self.assertTrue(torch.equal(expected_rng["torch"], actual_rng["torch"]))
                    self.assertEqual(expected_rng["python"], actual_rng["python"])
                    np.testing.assert_array_equal(expected_rng["numpy"][1], actual_rng["numpy"][1])

    def test_audit_rejects_missing_epoch_wrong_checkpoint_and_validation_membership(self):
        batch.seed_call(123)
        model, optimizer, scheduler = model_optimizer_scheduler()
        train, valid = synthetic_loaders()
        config = {"epochs": 3}
        task = {"task_id": "synthetic_integrity", "method": "MAE"}
        with tempfile.TemporaryDirectory(dir=None) as directory:
            directory = Path(directory)
            rows, states, selected = [], [], {}
            for epoch in range(1, 4):
                row = batch.epoch_step(model, optimizer, scheduler, torch.nn.L1Loss(), train, valid)
                row["epoch"] = epoch
                rows.append(row)
                state = copy.deepcopy(model.state_dict())
                states.append(state)
                checkpoint = directory / ("epoch_%03d.pt" % epoch)
                batch.save_torch(checkpoint, {"model": state, "epoch": epoch, "task": task,
                                              "validation": row["validation"]})
            for metric in ("MAE", "RMSE", "Pearson", "Spearman"):
                key = lambda i: rows[i]["validation"][metric]
                index = min(range(3), key=key) if metric in ("MAE", "RMSE") else max(range(3), key=key)
                checkpoint = directory / ("epoch_%03d.pt" % (index + 1))
                selected[metric] = {"value": rows[index]["validation"][metric], "epoch": index + 1,
                                    "checkpoint": checkpoint.name, "sha256": batch.sha(checkpoint),
                                    "model_sha256": batch.model_hash(states[index])}
            journal = directory / "epochs.jsonl"
            good_journal = "".join(json.dumps(row) + "\n" for row in rows)
            journal.write_text(good_journal, encoding="utf-8")
            batch.write_json(directory / "selection.json", selected)
            batch.save_torch(directory / "resume.pt", {"epoch": 3, "journal_sha256": batch.sha(journal),
                             "task": task, "best": selected, "rng": batch.get_rng(),
                             "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "scheduler": scheduler.state_dict()})
            self.assertEqual(batch.audit_fit(directory, task, config, np.arange(659))["epochs"], 3)
            journal.write_text("".join(json.dumps(row) + "\n" for row in rows[:2]), encoding="utf-8")
            with self.assertRaises(ValueError):
                batch.audit_fit(directory, task, config, np.arange(659))
            journal.write_text(good_journal, encoding="utf-8")
            leaked = copy.deepcopy(rows)
            leaked[0]["batches"][0][0] = 823
            journal.write_text("".join(json.dumps(row) + "\n" for row in leaked), encoding="utf-8")
            with self.assertRaises(ValueError):
                batch.audit_fit(directory, task, config, np.arange(659))
            journal.write_text(good_journal, encoding="utf-8")
            selected_checkpoint = directory / selected["MAE"]["checkpoint"]
            with selected_checkpoint.open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaises(ValueError):
                batch.audit_fit(directory, task, config, np.arange(659))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
