import unittest

import numpy as np

from scripts import sit_bspc_destination_counts as counts
from scripts import sit_bspc_destination_workload as workload
from scripts import sit_bspc_stage_at_delivery as delivery
from scripts import score_ordered_transitions as scoring


class DestinationNotifications(unittest.TestCase):
    def test_same_calls_clock_and_different_source(self):
        axis = np.arange(6)
        reference = [0, 0, 2, 2, 2, 0]
        calls = [[1, 1, 2, 2, 2, 2], [0, 0, 0, 2, 2, 2], [2]*6]
        support, matches = counts.confirmed_counts(axis, reference, calls)
        np.testing.assert_array_equal(support[:, 2], [1, 1])
        np.testing.assert_array_equal(support[:, 0], [1, 0])
        np.testing.assert_array_equal(matches[..., 2], [[[0, 1], [0, 1]], [[1, 1], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(matches[..., 0].sum(), 0)

    def test_gap_and_exclusive_exit(self):
        axis = [0, 1, 2, 3, 4, 6, 7]
        reference = [0, 2, 0, 2, 2, 2, 0]
        calls = [0, 2, 0, 0, 2, 2, 0]
        support, matches = counts.confirmed_counts(axis, reference, calls)
        np.testing.assert_array_equal(support[:, 2], [2, 1])
        self.assertEqual(matches.sum(), 0)

    def test_random_fast_path_against_matching(self):
        rng = np.random.default_rng(719)
        for _ in range(100):
            axis = np.cumsum(rng.choice([1, 2], p=[.96, .04], size=85))
            reference = np.repeat(rng.integers(-1, 5, size=17), 5)
            calls = rng.integers(0, 5, size=85)
            support, matches = counts.confirmed_counts(axis, reference, calls)
            counts.verify_ordered(axis, reference, calls, support, matches)
            event = scoring.events(axis, reference, calls)
            end, _, _ = delivery.followup(axis, reference, calls, event.reference, delivery.EPOCH)
            anchor = event.reference[:, None]
            same_target = event.reference_kind[:, None, 1] == event.predicted_kind[None, :, 1]
            same_block = event.reference_block[:, None] == event.predicted_block
            cutoff = event.input_end > anchor
            for i, (deadline, extra) in enumerate(counts.CONDITIONS):
                receipt = event.delivered + extra
                delay = receipt - anchor
                eligible = cutoff & (delay > 0) & (delay <= deadline) & (receipt < end[:, None])
                rows = delivery.assign(delay, eligible & same_block & same_target, deadline)
                np.testing.assert_array_equal(matches[i, 1], np.bincount(event.reference_kind[rows, 1], minlength=5))


class TotalWorkload(unittest.TestCase):
    def test_select_total_and_reject_infeasible(self):
        curve = np.array([[[99, 99, 99, 0, 22.1, 68], [3, 4, 1, 20, 21, 65],
                           [3, 4, 1, 20, 21, 66], [3, 4, 1, 20, 21, 66], [5, 6, 1, 19, 20, 64]],
                          [[1, 2, 3, 4, 20, 60]]*5])
        np.testing.assert_array_equal(workload.choose(curve, 22, 65), [2, -1])
        result = workload.evaluate_selection(curve[None, None].repeat(2, axis=0), np.array([[2, -1], [1, 0]]), 22, 65)
        self.assertEqual(result['attainment'], [[True, False]])
        self.assertEqual(result['joint_attainment'], [False])
        self.assertEqual(result['joint_attainment_draws'][0], 0)

    def test_no_overlap_at_floor(self):
        curve = np.array([[[1, 1, 1, 19, 20, 70], [1, 1, 1, 9, 10, 50]],
                          [[1, 1, 1, 20, 21, 70], [1, 1, 1, 19, 20, 50]]])
        result = workload.workload_support(curve, 65)
        self.assertIsNone(result['overlap'])
        self.assertEqual(result['total_ranges'], [(20, 20), (21, 21)])
        self.assertEqual(result['nearby_pairs'], [])


if __name__ == '__main__':
    unittest.main()
