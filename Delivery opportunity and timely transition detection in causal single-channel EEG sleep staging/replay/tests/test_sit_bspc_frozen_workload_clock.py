"""Checks for fixed-rule clock sensitivity and endpoint denominators."""
import unittest

import numpy as np

from scripts import sit_bspc_frozen_workload_clock as followup


class FrozenClockTests(unittest.TestCase):
    def test_endpoint_denominators(self):
        counts = np.array([[40, 10, 8], [90, 5, 12], [70, 0, 6], [60, 8, 0]])[:, None, None, :]
        eligible = np.array([5, 0, 0, 2])
        matches = np.array([[[2, 4], [1, 3]], [[0, 0], [0, 0]], [[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        values = followup.endpoint_values(counts, eligible, matches[:, None, None])[:, 0, 0]
        np.testing.assert_allclose(values[0, 0], [[20, 25, 40], [40, 50, 80]])
        np.testing.assert_array_equal(values[1, ..., :2], np.zeros((2, 2, 2)))
        self.assertTrue(np.isnan(values[1, ..., 2]).all())
        self.assertTrue(np.isnan(values[2]).all())
        self.assertTrue(np.isnan(values[3, ..., 1]).all())
        np.testing.assert_array_equal(values[3, ..., 2], np.zeros((2, 2)))

    def test_fixed_clock_and_missing_draw(self):
        curve = np.zeros((3, 1, 2, 2, 2, 6))  # draw, reference, layout, offset, clock, metric
        curve[..., 4] = 21
        curve[..., 5] = 70
        curve[:, 0, 0, 1, :, 0] = [19, 15]
        curve[:, 0, 1, 0, :, 0] = [10, 9]
        curve[:, 0, 0, 0, :, 0] = [4, 3]
        choices = np.array([[1, 0], [1, -1], [1, 0]])
        result = followup.evaluate(curve, choices, 22, 65)
        self.assertEqual(result['joint_attainment_draws'][0], 1)
        np.testing.assert_array_equal(result['A_minus_D']['defined_draws'][0, :, 0], [1, 1])
        np.testing.assert_array_equal(result['A_minus_D']['interval'][0, :, 0, 0], [9, 6])
        np.testing.assert_array_equal(result['contrast_change']['interval'][0, 0], [-3, -3, -3])


if __name__ == '__main__':
    unittest.main()
