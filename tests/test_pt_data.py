"""Synthetic checks of the Parkinson development boundary. No source cache access."""
import io
import sys
import unittest
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import prepare_pt_a as pt


class Guard(io.BytesIO):
    """Forbid even a single read of a different cell of the synthetic target."""
    def __init__(self, source, start, allowed):
        super().__init__(source)
        self.start, self.allowed, self.cells = start, allowed, []

    def read(self, size=-1):
        pos = self.tell()
        if pos >= self.start:
            offset, remainder = divmod(pos - self.start, 8)
            if remainder or size != 8 or offset not in self.allowed:
                raise AssertionError("Read outside selected rows and column")
            self.cells.append(offset)
        elif size < 0 or pos + size > self.start:
            raise AssertionError("Read extends beyond header")
        return super().read(size)


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.random.RandomState(123).permutation(25).astype(np.int64)
        self.dev = pt.development_ids(self.ids, 25, 5)

    def test_both_columns_and_exact_reads(self):
        y = np.asfortranarray(np.arange(50, dtype=np.float64).reshape(25, 2))
        y[self.ids[:5]] = np.nan
        archive = io.BytesIO()
        np.savez(archive, aux=self.ids, y=y)
        with zipfile.ZipFile(archive) as z:
            member = z.getinfo("y.npy")
            start = archive.getvalue().index(z.read(member)) + member.file_size - y.nbytes
            for column in (0, 1):
                allowed = (column * 25 + self.dev).tolist()
                guard = Guard(archive.getvalue(), start, allowed)
                actual = pt.read_column(guard, member, 25, self.dev, column)
                self.assertEqual(guard.cells, allowed)
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, y[self.dev, column, None])

    def test_invalid_permutation_and_fingerprint(self):
        for bad in (self.ids[:-1], self.ids.astype(float), self.ids + 1,
                    np.zeros_like(self.ids)):
            with self.assertRaises(ValueError):
                pt.development_ids(bad, 25, 5)
        with self.assertRaises(ValueError):
            pt.split_records(np.arange(pt.N), np.arange(pt.SEALED, pt.N))

    def test_unexpected_target_layout_and_nonfinite(self):
        for y in (np.ones((25, 2)), np.ones((25, 1)), np.full((25, 2), np.nan, order="F")):
            archive = io.BytesIO()
            np.savez(archive, y=y)
            with zipfile.ZipFile(archive) as z, self.assertRaises(ValueError):
                pt.read_column(archive, z.getinfo("y.npy"), 25, self.dev, 1)

    def test_author_precision_and_scope(self):
        x = np.asfortranarray(np.random.RandomState(9).normal(size=(25, 19)) + 1e5)
        dev, stats = pt.author_features(x, self.dev)
        expected = ((x - x.mean(axis=0)) / x.std(axis=0))[self.dev]
        np.testing.assert_array_equal(dev, expected.astype(np.float32))
        self.assertEqual(stats["mean_sha256"], pt.digest(np.asarray(stats["mean"])))
        self.assertEqual(stats["std_sha256"], pt.digest(np.asarray(stats["std"])))
        x[self.ids[:5]] += 100
        self.assertFalse(np.array_equal(dev, pt.author_features(x, self.dev)[0]))
        for value in (0., np.inf):
            x[:, 0] = value
            with self.assertRaises(ValueError):
                pt.author_features(x, self.dev)


if __name__ == "__main__":
    unittest.main()
