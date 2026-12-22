"""Synthetic checks of release-only provenance. No data or optimizer access."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import release_pins as pins


class ReleasePins(unittest.TestCase):
    def test_exclusive_write_and_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "audit.json"
            target.write_text("{}", encoding="utf-8")
            pins.freeze(target)
            self.assertEqual(pins.pinned(target), pins.digest(target))
            with self.assertRaises(FileExistsError):
                pins.freeze(target)
            target.write_text('{"changed": true}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                pins.pinned(target)

    def test_export_binds_stable_arrays_but_accepts_fresh_metadata(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pins, "ROOT", Path(tmp)):
            folder = Path(tmp) / "results/A/PT-a/paper5/development"
            folder.mkdir(parents=True)
            index = folder / "SHA256.json"
            for name in ("ids.npy", "data_manifest.json"):
                (folder / name).write_bytes(name.encode("ascii"))
            reference = {"ids.npy": pins.digest(folder / "ids.npy")}
            with patch.dict(pins.STABLE, PT=reference):
                for value in (b"wrong ids", b"ids.npy"):
                    (folder / "ids.npy").write_bytes(value)
                    hashes = {key: pins.digest(folder / key) for key in ("ids.npy", "data_manifest.json")}
                    index.write_text(json.dumps(hashes), encoding="utf-8")
                    if value == b"wrong ids":
                        with self.assertRaisesRegex(ValueError, "Export mismatch"):
                            pins.freeze_export(folder, "PT")
                    else:
                        pins.freeze_export(folder, "PT")
                        self.assertEqual(pins.export_pin("PT"), pins.digest(index))


if __name__ == "__main__":
    unittest.main()
