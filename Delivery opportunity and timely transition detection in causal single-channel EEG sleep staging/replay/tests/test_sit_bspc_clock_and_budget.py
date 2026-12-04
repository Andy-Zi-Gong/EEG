import unittest

import numpy as np

from scripts import score_ordered_transitions as scoring
from scripts import sit_bspc_clock_components as clock
from scripts import sit_bspc_event_budget as budget


class ClockComponentsTest(unittest.TestCase):
    def test_permitted_full_epoch_offsets(self):
        possible = np.arange(-3, 4)*clock.STEP
        allowed = []
        for window in clock.WINDOWS:
            offsets = []
            for step in possible:
                delivery = np.array([[step]])
                group = scoring.CandidateGroup(delivery-clock.STEP, delivery, delivery > 0)
                if len(clock.match_window(group, window)):
                    offsets.append(step//clock.STEP)
            allowed.append(offsets)
        self.assertEqual(allowed, [[-1, 0, 1, 2, 3], [-2, -1, 0, 1, 2], [0, 1], [1, 2], [1, 2],
                                   [0, 1], [1], [-1, 0], [0, 1], [-1, 0, 1], [0, 1, 2]])

    def test_equal_offset_tie_changes_attribution(self):
        event = scoring.events(np.arange(5), [0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
        counts, tie = clock.tally(event)
        # One W->N1 reference has symmetric candidates at -30 and +30 s.
        np.testing.assert_array_equal(counts[[3, 7, 9]], [1, 1, 0])
        np.testing.assert_array_equal(tie, [[0, 0, 0, 0], [1, 0, 1, 0]])

    def test_early_priority_does_not_override_offset_distance(self):
        group = scoring.CandidateGroup(np.array([[-30000, 0]]), np.array([[0, 30000]]),
                                       np.array([[False, True]]))
        np.testing.assert_array_equal(clock.tie_assignments(group), [[0], [0]])


class EventBudgetTest(unittest.TestCase):
    def test_feasibility_and_tie_breaking(self):
        # Metric order is recall, unmatched / h, precision, F1, BA.
        rules = np.array([[50., 18.1, 0., 0., 80.], [60., 18., 0., 0., 64.],
                          [30., 18., 0., 0., 68.], [30., 17., 0., 0., 65.],
                          [30., 17., 0., 0., 68.], [30., 17., 0., 0., 68.]])
        np.testing.assert_array_equal(budget.select(rules[None], 18), [4])
        np.testing.assert_array_equal(budget.select(rules[None], 16), [-1])

    def test_undefined_rule_cannot_attain_budget(self):
        shape = (2, 1, 2, 3, 2, len(budget.METRICS))
        values = np.broadcast_to(np.array([29., 15., 23., 26., 70.]), shape)
        selected = budget.selected(values, np.array([[0, -1], [0, 2]]))
        result = budget.outcomes(selected, 18, 65)
        self.assertEqual(result['joint_attainment'], [[False, False]])
        np.testing.assert_array_equal(result['joint_attainment_draws'], [[1, 1]])
        self.assertTrue(np.isnan(result['A_minus_D']['interval'][0, 0, 0, 0]))


if __name__ == '__main__':
    unittest.main()
