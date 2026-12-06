"""Synthetic conformance cases for the portable sleep transition scorer."""
import itertools
import unittest

import numpy as np

from scripts import score_ordered_transitions as scorer


class ScoringTests(unittest.TestCase):
    def scoring(self, true, calls, **kwargs):
        event = scorer.events(range(len(true)), true, calls, **kwargs)
        return event.counts, scorer.candidate_groups(event)

    def test_endpoint_for_exact_and_late_matches(self):
        counts, exact = self.scoring([0, 1, 1, 1], [0, 1, 1, 1])
        self.assertEqual((counts.destination_correct, counts.exact_cut, counts.exact_pair), (1, 1, 1))
        np.testing.assert_array_equal(scorer.deadline_matches(exact, 30000), [30000])
        self.assertFalse(len(scorer.deadline_matches(exact, 30000, 1)))
        np.testing.assert_array_equal(scorer.deadline_matches(exact, 60000, 30000), [60000])
        self.assertFalse(len(scorer.deadline_matches(exact, 60000, 30001)))
        _, late = self.scoring([0, 1, 1, 1], [0, 0, 1, 1])
        np.testing.assert_array_equal(scorer.deadline_matches(late, 60000), [60000])
        self.assertFalse(len(scorer.deadline_matches(late, 60000, 1)))

    def test_buffered_pre_boundary_call(self):
        _, groups = self.scoring([0, 0, 1, 1], [0, 1, 1, 1])
        np.testing.assert_array_equal(scorer.symmetric_matches(groups, 60000), [-30000])
        self.assertFalse(len(scorer.deadline_matches(groups, 60000, 1)))
        self.assertFalse(len(scorer.deadline_matches(groups, 60000, post_input=False)))
        np.testing.assert_array_equal(scorer.deadline_matches(groups, 60000, 1, post_input=False), [1])
        np.testing.assert_array_equal(scorer.deadline_matches(groups, 60000, post_input=False, include_zero=True), [0])

    def test_two_endpoint_delivery_and_earlier_input_cutoff(self):
        _, groups = self.scoring([0, 1, 1], [0, 1, 1], delivered_ms=[70000, 60000, 90000])
        np.testing.assert_array_equal(scorer.deadline_matches(groups, 60000), [40000])
        self.assertFalse(len(scorer.deadline_matches(groups, 30000)))
        _, groups = self.scoring([0, 1, 1], [0, 1, 1], input_end_ms=[30000, 30000, 90000])
        self.assertFalse(len(scorer.deadline_matches(groups, 60000)))
        np.testing.assert_array_equal(scorer.deadline_matches(groups, 60000, post_input=False), [30000])

    def test_rematch_after_symmetric_prefers_ineligible_early_cut(self):
        _, groups = self.scoring([0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 0, 1, 1, 1])
        signed = scorer.symmetric_matches(groups, 60000)
        self.assertIn(tuple(signed), [(-30000,), (30000,)])
        np.testing.assert_array_equal(scorer.deadline_matches(groups, 60000), [60000])
        # Two reference events compete for the only direction-matched prediction.
        _, groups = self.scoring([0, 1, 0, 1, 1], [0, 0, 1, 1, 1])
        self.assertEqual(len(scorer.symmetric_matches(groups, 60000)), 1)

    def test_input_types_support_and_gaps(self):
        event = scorer.events([0, 1, 3, 4], [0, 1, 0, 0], [0, 0, 0, 1])
        self.assertEqual((event.counts.edges, event.counts.changes, event.counts.predicted), (2, 1, 1))
        self.assertFalse(len(scorer.symmetric_matches(scorer.candidate_groups(event), 120000)))
        counts, _ = self.scoring([0, 0, -1, 0, 1], [0, 0, 1, 1, -1])
        self.assertEqual((counts.edges, counts.changes, counts.predicted), (1, 0, 0))
        event = scorer.events(range(4), [0, 1, 1, 1], [2, 1, 1, 1])
        self.assertEqual((event.counts.destination_correct, event.counts.exact_cut, event.counts.exact_pair), (1, 1, 0))
        self.assertEqual(len(scorer.symmetric_matches(scorer.candidate_groups(event, False), 0)), 1)
        self.assertEqual(len(scorer.symmetric_matches(scorer.candidate_groups(event), 0)), 0)
        with self.assertRaises(ValueError):
            scorer.events([0, 1], [0, 1], [0, 1], input_end_ms=[30000, 60001])
        with self.assertRaises(ValueError):
            scorer.events([0, 1], [0, 1], [0, 1], delivered_ms=[30000, 59999])

    def test_assignment_objective_against_exhaustive_search(self):
        rng = np.random.default_rng(98263)
        for r, p in itertools.product(range(1, 5), repeat=2):
            for _ in range(8):
                clock = rng.integers(-5, 9, size=(r, p))
                allowed = (abs(clock) <= 4) & (rng.random(size=(r, p)) < .8)
                actual = scorer.match_group(clock, allowed, 4)
                objectives = []
                for size in range(min(r, p)+1):
                    for rows in itertools.combinations(range(r), size):
                        for cols in itertools.permutations(range(p), size):
                            if all(allowed[i, j] for i, j in zip(rows, cols)):
                                objectives.append((size, -sum(abs(clock[i, j]) for i, j in zip(rows, cols))))
                self.assertEqual((len(actual), -abs(actual).sum()), max(objectives))

    def test_defined_denominators(self):
        counts, _ = self.scoring([0, 0], [0, 1])
        result = scorer.metrics(counts, 0, 30000)
        self.assertIsNone(result['recall'])
        self.assertIsNone(result['precision'])
        self.assertIsNone(result['f1'])
        self.assertEqual(result['unmatched_per_hour'], 120)
        counts, _ = self.scoring([0, 1], [0, 0])
        self.assertEqual(scorer.metrics(counts, 0, 30000)['f1'], 0)


if __name__ == '__main__':
    unittest.main()
