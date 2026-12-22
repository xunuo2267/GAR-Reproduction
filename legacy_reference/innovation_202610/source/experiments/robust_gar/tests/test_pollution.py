"""Synthetic fold and contamination checks. No fit, real data, model or optimizer."""
import unittest
import numpy as np
from experiments.robust_gar.pollution import clean_fold_label_scale, generate_pollution


class PollutionTests(unittest.TestCase):
    def test_fold_only_shared_corruption(self):
        ids = np.arange(50, 709)
        y = np.linspace(2, 70, 800)
        scale, _, fallback = clean_fold_label_scale(y[ids])
        self.assertFalse(fallback)
        for pct, expected in ((0, 0), (10, 65), (20, 131)):
            def pollute(values):
                return generate_pollution(values[ids], ids, pct / 100, scale, 51000 + pct)
            first = pollute(y)
            changed = y.copy()
            changed[np.setdiff1d(np.arange(len(y)), ids)] = np.nan
            second = pollute(changed)
            self.assertEqual(len(np.unique(first["selected_raw_indices"])), expected)
            np.testing.assert_array_equal(first["selected_raw_indices"],
                                          ids[first["selected_train_positions"]])
            np.testing.assert_array_equal(first["corrupted_train_labels"],
                                          second["corrupted_train_labels"])
            np.testing.assert_allclose(np.abs(first["offsets"]), 5 * scale)
            self.assertEqual(np.count_nonzero(first["clean_train_labels"] !=
                                               first["corrupted_train_labels"]), expected)

    def test_zero_iqr_fallback(self):
        self.assertEqual(clean_fold_label_scale([4, 4, 4])[0], 1.0)
        scale, _, fallback = clean_fold_label_scale([1, 1, 1, 1, 1, 4])
        self.assertTrue(fallback)
        self.assertAlmostEqual(scale, np.std([1, 1, 1, 1, 1, 4]))

