"""Check the integer receipt margins against exhaustive rescoring of a synthetic ledger."""
import unittest

import numpy as np

from timing_sensitivity import confirmation_slack_ms


class ConfirmationSlack(unittest.TestCase):
    def test_receipt_at_deadline_and_just_before_exit(self):
        b = np.array([0, 100_000, 200_000])
        d = np.array([90_000, 130_000, 260_000])
        slack = confirmation_slack_ms(b, d, 60_000, np.array([0, 1, 2]), np.array([60_000, 129_999, 259_998]))
        np.testing.assert_array_equal(slack, [0, 0, 1])

    def test_episode_uses_largest_slack_from_admitted_edges(self):
        b = np.array([100, 200, 300])
        d = np.array([130, 260, 330])
        ep = np.array([0, 0, 1])
        a = np.array([115, 125, 250])
        result = confirmation_slack_ms(b, d, 50, ep, a)
        np.testing.assert_array_equal(result, [14, 0, -1])
        for offset in range(60):
            qualifying = (a + offset <= b[ep] + 50) & (a + offset < d[ep])
            np.testing.assert_array_equal(np.isin(np.arange(len(b)), ep[qualifying]), result >= offset)

    def test_empty_match_ledger(self):
        b, d = (np.array([0, 45]), np.array([23, 500]))
        empty = np.array([], dtype=np.int64)
        np.testing.assert_array_equal(confirmation_slack_ms(b, d, 60, empty, empty), [-1, -1])


if __name__ == '__main__':
    unittest.main()
