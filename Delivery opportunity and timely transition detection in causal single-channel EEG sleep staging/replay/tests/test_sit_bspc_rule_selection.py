"""Exercise feasibility, deterministic ties and within-draw joint statements."""
import numpy as np

from scripts import sit_bspc_rule_selection as r


def test_f1_choice_keeps_default_resolves_ties_and_marks_absent_fit():
    curves = np.zeros((3, 2, 4, len(r.METRICS)))
    curves[..., r.METRIC['fc']] = [[17, 18, 19, 16], [16, 17, 17, 17]]
    curves[..., r.METRIC['ba']] = [[66, 66, 70, 64], [65, 66, 64, 64]]
    curves[..., r.METRIC['f1_60']] = [[31, 31, 99, 98], [31, 27, 80, np.nan]]
    curves[1, 0, :, r.METRIC['f1_60']] = np.nan
    curves[2, :, :, r.METRIC['ba']] = 64
    indices, winners, feasible = r.select_f1(curves)
    np.testing.assert_array_equal(indices, [[0, 0], [-1, 0], [-1, -1]])
    np.testing.assert_array_equal(winners, [0, 1, -1])
    np.testing.assert_array_equal(feasible, [[2, 2], [0, 2], [0, 0]])


def test_joint_is_an_intersection_with_all_draws_in_denominator():
    rates = np.zeros((6, 1, 2, len(r.METRICS)))
    rates[..., r.METRIC['fc']] = [16., 17.]
    rates[..., r.METRIC['ba']] = [67., 66.]
    rates[..., r.METRIC['recall60']] = [30., 20.]
    rates[..., r.METRIC['precision60']] = [25., 15.]
    rates[1, ..., r.METRIC['precision60']] = [15., 15.]
    rates[2, ..., r.METRIC['fc']] = [16., 18.]
    rates[3, ..., r.METRIC['recall60']] = [np.nan, 20.]
    rates[4] = np.nan
    stats = r.joint_stability(rates, 18., 65.)
    assert stats['matched']['draws'].tolist() == [3]
    assert stats['both_higher']['draws'].tolist() == [2]
    assert stats['matched_and_both_higher']['draws'].tolist() == [1]
    assert stats['matched_and_both_higher']['observed'] == [True]
