"""Motor export and loader checks using synthetic inputs and a temporary PT-a reference."""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from experiments import prepare_pm as prep
from experiments import prepare_pt_a as pt
from src import pm_data as pm
from test_pt_data import Guard


class MotorDataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.reference, self.out = root / "pt", root / "pm"
        self.reference.mkdir()
        author = root / "original/GAR"
        author.mkdir(parents=True)
        for script in ("main.py", "utils.py"):
            (author / script).write_bytes(b"synthetic")
        source = root / "cache.npz"
        rng = np.random.RandomState(124)
        ids = rng.permutation(pt.N).astype(np.int64)
        self.dev = ids[pt.SEALED:]
        val = [pt.digest(part) for part in np.split(self.dev, 5)]
        raw = np.asfortranarray(rng.normal(size=(pt.N, 19)))
        raw[ids[:pt.SEALED]] += 20  # Detect accidental development-only standardization.
        y = np.full((pt.N, 2), np.nan, order="F")
        y[self.dev, 0] = rng.normal(size=len(self.dev))
        self.y = y[self.dev, 0, None].astype(np.float32)
        np.savez(str(source), X=raw, y=y, ids=ids)
        self.x, stats = pt.author_features(raw, self.dev)
        self.override(pt, ROOT=root, SOURCE=source, SOURCE_SHA=pt.sha(source),
                      OUTPUT=self.reference, VAL_SHA=val)
        self.override(prep, MAIN_SHA=pt.sha(author / "main.py"))
        data = dict(author_commit="synthetic", author_utils_sha256=pt.sha(author / "utils.py"),
                    preparation_script_sha256=pt.sha(Path(pt.__file__)), source_sha256=pt.SOURCE_SHA,
                    acquisition_date=None, dictionary="", license="", limitation="",
                    test_duplicate_check="sealed")
        for name, record in (("data", data), ("split", pt.split_records(ids, self.dev)),
                             ("preprocessing", stats)):
            pt.write_json(self.reference / (name + "_manifest.json"),
                          dict(record, approval_id="D-009", batch="PT-a"))
        for name, a in (("x.npy", self.x), ("ids.npy", self.dev)):
            np.save(str(self.reference / name), a, allow_pickle=False)
        # The PT-a y file deliberately does not exist.
        hashes = {p.name: pt.sha(p) for p in self.reference.iterdir()}
        index = self.reference / "SHA256.json"
        pt.write_json(index, hashes)
        self.override(pm, DEVELOPMENT=self.out, PT_INDEX_SHA=pt.sha(index),
                      PT_X_SHA=pt.digest(self.x), PT_IDS_SHA=pt.digest(self.dev))
        self.cfg = dict(dataset="parkinson-motor", target_index=0, unit="Motor UPDRS points",
                        validation_ids_sha256=val, preprocessing="global", comparison_level="T")

    def override(self, module, **values):
        change = patch.multiple(module, **values)
        change.start()
        self.addCleanup(change.stop)

    def test_only_development_motor_and_shared_export(self):
        source = pt.SOURCE.read_bytes()
        with zipfile.ZipFile(str(pt.SOURCE)) as archive:
            member = archive.getinfo("y.npy")
            start = source.index(archive.read(member)) + member.file_size - 16 * pt.N
        guard = Guard(source, start, set(self.dev.tolist()))
        reader = pt.read_column

        def guarded(file, member, n, rows, column):
            self.assertEqual(Path(file.name), pt.SOURCE)
            return reader(guard, member, n, rows, column)

        with patch.object(pt, "read_column", guarded):
            prep.main()
        self.assertEqual(guard.cells, self.dev.tolist())
        self.assertEqual({p.name for p in self.out.iterdir()}, set(pm.FILES) | {"SHA256.json"})
        index = self.out / "SHA256.json"
        cfg = dict(self.cfg, development_sha256=pt.sha(index))
        for batch in ("PM-a", "PM-b"):
            x, y, info = pm.load_development(dict(cfg, batch=batch))
            np.testing.assert_array_equal(x, self.x)
            np.testing.assert_array_equal(y, self.y)
            self.assertFalse(info["test_evaluated"])
            self.assertEqual(info["ids_sha256"], pt.digest(self.dev))
            self.assertEqual(info["validation_ids_sha256"], cfg["validation_ids_sha256"])
            self.assertEqual(info["target"], "Motor UPDRS (column 0)")
        with self.assertRaisesRegex(ValueError, "Existing output"):
            prep.main()
        self.assertEqual(pt.sha(index), cfg["development_sha256"])

    def test_loader_rejects_other_task_changed_folds_and_tampering(self):
        prep.main()
        index = self.out / "SHA256.json"
        cfg = dict(self.cfg, development_sha256=pt.sha(index))
        for change in (dict(target_index=1), dict(dataset="parkinson-total"),
                       dict(development_sha256="wrong"), dict(validation_ids_sha256=[])):
            with self.assertRaises(ValueError):
                pm.load_development(dict(cfg, **change))
        meta = self.out / "data_manifest.json"
        record = json.loads(meta.read_text(encoding="utf-8"))
        meta.write_text(json.dumps(dict(record, column=1)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "altered"):
            pm.load_development(cfg)
        hashes = json.loads(index.read_text(encoding="utf-8"))
        hashes[meta.name] = pt.sha(meta)
        index.write_text(json.dumps(hashes), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "target"):
            pm.load_development(dict(cfg, development_sha256=pt.sha(index)))

    def test_preparation_stops_before_labels_on_reference_or_source_change(self):
        with patch.object(pt, "read_column", side_effect=AssertionError("early target read")):
            with patch.object(pm, "PT_X_SHA", "wrong"), self.assertRaisesRegex(ValueError, "X"):
                prep.main()
            with patch.object(prep, "MAIN_SHA", "wrong"), self.assertRaisesRegex(ValueError, "mapping"):
                prep.main()
            with patch.object(pm, "PT_INDEX_SHA", "wrong"), self.assertRaisesRegex(ValueError, "index"):
                prep.main()
            with patch.object(pt, "SOURCE_SHA", "wrong"), self.assertRaisesRegex(ValueError, "cache"):
                prep.main()
            (self.reference / "split_manifest.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "split"):
                prep.main()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
