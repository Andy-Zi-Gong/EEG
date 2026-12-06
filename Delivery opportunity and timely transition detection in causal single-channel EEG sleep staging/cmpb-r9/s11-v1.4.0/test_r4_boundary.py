"""Check paired rater-choice bounds without access to PSGs."""
from itertools import product
import unittest

import numpy as np

from r4_boundary import endpoints


class PairedBounds(unittest.TestCase):
    def test_identical_annotations_collapse_to_the_same_score(self):
        coarse = np.array([[1, 1, 0], [1, 1, 0]], dtype=bool)
        fine = np.array([[1, 0, 1], [1, 0, 1]], dtype=bool)
        low, high = endpoints(coarse, fine)
        np.testing.assert_array_equal(low, [0, -1, 1])
        np.testing.assert_array_equal(high, low)

    def test_choice_is_paired_between_policies(self):
        hits = np.array([[0, 1], [1, 0]], dtype=bool)
        low, high = endpoints(hits, hits)
        np.testing.assert_array_equal(low, [0, 0])
        np.testing.assert_array_equal(high, low)

    def test_bound_attains_extrema_over_exhaustive_choices(self):
        rng = np.random.default_rng(7)
        for _ in range(75):
            coarse, fine = (rng.integers(0, 2, size=(2, 5)).astype(bool) for _ in range(2))
            low, high = endpoints(coarse, fine)
            observed = fine.astype(int)-coarse.astype(int)
            choices = [sum(observed[r, i] for i, r in enumerate(assignment))
                       for assignment in product(range(2), repeat=5)]
            self.assertEqual(int(low.sum()), min(choices))
            self.assertEqual(int(high.sum()), max(choices))

    def test_empty_and_incompatible_inputs(self):
        empty = np.empty((2, 0), dtype=bool)
        low, high = endpoints(empty, empty)
        self.assertEqual(low.size, 0)
        self.assertEqual(high.size, 0)
        with self.assertRaises(ValueError):
            endpoints(np.ones((2, 1)), empty)


if __name__ == '__main__':
    unittest.main()
