from itertools import combinations, permutations

import numpy as np

from scripts import sit_bspc_review_followup as followup
from scripts.sit_bspc_review_clock import match_panel


def test_layout_change_differences_use_the_same_draw_and_drop_missing_pairs():
    default = np.zeros((5, 2, 1, 1))
    default[:, 0, 0, 0] = (8, 11, 6, 10, 8)
    calibrated = default.copy()
    calibrated[:, 0, 0, 0] += (-4, -2, -6, 3, np.nan)
    summary = followup.layout_change(default, calibrated)
    np.testing.assert_allclose(summary['estimates'], [[[-4, -5.8, 2.75]]])
    assert summary['defined_draws'] == [[3]]


def test_deadline_matching_equals_exhaustive_maximal_assignments():
    sets = [x for k in range(4) for x in combinations(range(5), k)]
    for r in sets:
        for p in sets:
            for lag in (0, 1):
                expected = max(k for k in range(min(len(r), len(p))+1)
                               if any(all(0 <= j-t <= lag for t, j in zip(ref, pred))
                                      for ref in combinations(r, k) for pred in permutations(p, k)))
                assert followup.one_to_one(np.array(r), np.array(p), lag) == expected


def test_excluding_zero_seconds_can_reassign_to_an_unused_later_prediction():
    axis = np.arange(5)
    first = np.array([0, 0, 1, 1, 1])
    second = np.array([1, 0, 1, 2, 2])
    calls = np.array([[0, 1, 0, 1, 1]])
    support, old_bins = match_panel(axis, first, calls, second)
    assert support == 1 and old_bins[0, 1].tolist() == [1, 0, 0]
    support, predicted, matches = followup.post_boundary_counts(axis, first, calls, second)
    assert support == 1
    np.testing.assert_array_equal(predicted, [3])
    np.testing.assert_array_equal(matches, [[0, 1]])


def test_typed_recovery_respects_order_and_physical_time():
    support, _, matches = followup.post_boundary_counts(np.arange(3), np.array([0, 1, 1]),
                                                        np.array([[1, 0, 0], [0, 1, 1]]))
    assert support == 1
    np.testing.assert_array_equal(matches, [[0, 0], [1, 1]])
    support, _, matches = followup.post_boundary_counts(np.array([0, 1, 3, 4]), np.array([0, 1, -1, 0, 0]),
                                                        np.array([[0, 0, 0, 1]]))
    assert support == 1 and not matches.any()
