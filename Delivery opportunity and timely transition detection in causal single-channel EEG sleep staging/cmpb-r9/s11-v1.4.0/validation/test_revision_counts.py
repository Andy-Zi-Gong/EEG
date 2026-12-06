"""Independent checks of the algorithms introduced with the revision (synthetic only)."""
from types import SimpleNamespace
import unittest
import numpy as np

from clinical_sensitivity import interpolated, weights, weighted_mean
from r3_boundaries import dice, episodes_agreement


class MathematicalChecks(unittest.TestCase):
    def test_interpolation_not_best_recall_at_ties(self):
        x = [8., 6., 6., 2.]
        y = [30., 18., 19., 8.]
        for t, v in ((6., 18.), (4., 13.), (8., 30.), (2., 8.)):
            self.assertAlmostEqual(interpolated(x, y, t)[0], v)

    def test_no_extrapolation_paired(self):
        r = interpolated([[9., 7.], [7., 4.]], [[45., 35.], [35., 20.]], 6.)
        self.assertTrue(np.isnan(r[0]))
        self.assertAlmostEqual(r[1], 30.)

    def test_cluster_weights_preserve_draw_multiplicity(self):
        a = np.array([[10., 50.], [12., 55.], [np.nan, np.nan], [20., 60.]])
        d = np.array([[0, 1, 0, 1], [3, 2, 2, 3], [0, 1, 2, 3]])
        np.testing.assert_allclose(weighted_mean(weights(d, len(a)), a), np.nanmean(a[d], axis=1))

    def test_agreed_censored_entry_not_a_complete_episode(self):
        a = SimpleNamespace(start=np.array([0, 90, 150]), end=np.array([30, 120, 180]), exit_observed=np.array([1, 1, 0], dtype=bool))
        b = SimpleNamespace(start=np.array([0, 60, 150]), end=np.array([30, 120, 180]), exit_observed=np.array([1, 1, 0], dtype=bool))
        counts, (_, _, exact) = episodes_agreement(a, b)
        self.assertEqual(counts, (3, 3, 2, 2, 2, 2, 1, 1))
        self.assertEqual(exact.tolist(), [True, False])
        self.assertAlmostEqual(dice(3, 3, 2), 2. / 3.)
        self.assertIsNone(dice(0, 0, 0))


if __name__ == '__main__':
    unittest.main()
