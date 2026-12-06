import unittest

import numpy as np

from scripts import sit_bspc_stage_at_delivery as check


class StageAtDeliveryTests(unittest.TestCase):
    def score(self, reference, prediction, axis=None, step=30000, deadline=60000, times=None):
        if axis is None:
            axis = np.arange(len(reference))
        return check.evaluate(axis, reference, prediction, [(deadline, 0)], epoch_ms=step, delivered_ms=times)

    def test_delivery_at_observed_stage_exit(self):
        counts, support, matches = self.score([0,1,0,0], [0,1,0,0])
        np.testing.assert_array_equal(counts, (3,2,2,2))
        np.testing.assert_array_equal(support, (1,1,0))
        np.testing.assert_array_equal(matches[0].sum(axis=1), (2,1,1))
        self.assertEqual(matches[0,1,0], 0)

    def test_return_to_same_stage_does_not_rescue_an_episode(self):
        _, _, matches = self.score([0,1,0,1,1], [0,0,1,1,1])
        np.testing.assert_array_equal(matches[0].sum(axis=1), (1,0,0))

    def test_recording_end_gap_and_unknown_label_are_censoring(self):
        cases = (([0,1], [0,1], [0,1]), ([0,1,1], [0,1,4], [0,1,1]),
                 ([0,1,-1], [0,1,2], [0,1,1]), ([0,1,1], [0,1,2], [0,1,-1]))
        for labels, axis, predictions in cases:
            with self.subTest(labels=labels, axis=axis, predictions=predictions):
                _, support, matches = self.score(labels, predictions, axis)
                np.testing.assert_array_equal(support, (0,0,1))
                np.testing.assert_array_equal(matches[0].sum(axis=1), (1,0,1))

    def test_actual_availability_uses_both_endpoints(self):
        _, _, matches = self.score([0,1,1,0,0], [0,1,1,1,1], times=[90000,60000,90000,120000,150000])
        np.testing.assert_array_equal(matches[0].sum(axis=1), (1,0,0))

    def test_half_epoch_update_can_cover_one_epoch_stage(self):
        _, support, matches = self.score([0,0,1,1,0,0], [0,0,1,1,1,1], step=15000, deadline=30000)
        self.assertEqual(support[0], 1)
        np.testing.assert_array_equal(matches[0,:,0], (1,1,1))

    def test_agreement_tie_break_preserves_minimum_displacement(self):
        clock = np.array([[1,9],[3,1],[3,1]])
        mask = np.ones(clock.shape, dtype=bool)
        agree = np.array([0,1,0])
        np.testing.assert_array_equal(check.assign(clock, mask, 9, preferred=-agree), (0,1))
        np.testing.assert_array_equal(check.assign(clock, mask, 9, preferred=agree), (0,2))
        # A higher-priority cardinality objective wins even if the other choice has zero cost.
        np.testing.assert_array_equal(check.assign(np.array([[0,9],[9,9]]),
                                                   np.array([[True,True],[True,False]]), 9), (0,1))

    def test_empty_exposure_has_undefined_rates(self):
        counts, support, matches = self.score([], [])
        self.assertEqual(support.sum(), 0)
        self.assertTrue(np.isnan(check.rates(counts, matches.sum(axis=-1), 30000)).all())


if __name__ == '__main__':
    unittest.main()
