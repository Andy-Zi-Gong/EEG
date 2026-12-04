"""Check the batched symmetric matcher, equal constraints and example endpoints."""
import unittest

import numpy as np

from scripts import sit_bspc_notification_example as demo
from scripts import sit_bspc_review_recount as recount
from scripts import sit_bspc_review_selection as selection


class RecheckTests(unittest.TestCase):
    def test_matching_oracle_across_physical_gaps_and_ties(self):
        rng = np.random.default_rng(109)
        for _ in range(120):
            axis = rng.choice(33, size=30, replace=False)
            axis.sort()
            ref = rng.integers(-1, 3, size=len(axis))
            calls = rng.integers(0, 3, size=(3, 4, len(axis)))
            expected = np.zeros(calls.shape[:-1], dtype=int)
            for i, j in np.ndindex(expected.shape):
                event = recount.scorer.events(axis, ref, calls[i, j])
                groups = recount.scorer.candidate_groups(event)
                expected[i, j] = len(recount.scorer.symmetric_matches(groups, 60000))
            np.testing.assert_array_equal(recount.symmetric_counts(axis, ref, calls), expected)

    def test_shared_budget_and_tie_breaking(self):
        f1 = np.array([[11., 12., 12., 12., 12., 20., 20.], [3., 4., 4., 4., 4., 3., 3.]])
        total = np.array([[20., 22., 21., 21., 21., 23., 22.], [23.]*7])
        ba = np.array([[67., 68., 66., 67., 67., 70., 64.], [70.]*7])
        np.testing.assert_array_equal(selection.choose(f1, total, ba, 22, 65), [3, -1])
        values = np.zeros((1, 1, 5, len(selection.METRICS)))
        values[0, 0, :, selection.M['total_per_hour']] = [22, 25, 19, 24, 19]
        values[0, 0, :, selection.M['balanced_accuracy']] = [65, 66, 55, 55, 55]
        actual = selection.attain(values, np.array([[0, 0, 0, 0, -1]]), 22, 65)
        np.testing.assert_array_equal(actual, [[[0, 2, 3, 4, 1]]])

    def test_synthetic_endpoints(self):
        self.assertEqual(len(demo.examples()), 5)


if __name__ == '__main__':
    unittest.main()
