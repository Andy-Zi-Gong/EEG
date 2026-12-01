from functools import lru_cache
from itertools import combinations

import numpy as np
import pytest

from scripts import sit_bspc_round2_counts as data
from scripts import sit_bspc_round2_score as score


def test_ordered_matching_is_optimal_and_has_unit_capacity():
    @lru_cache(maxsize=None)
    def exhaustive(a, b, tol):
        if not a or not b:
            return 0
        options = [exhaustive(a[1:], b, tol), exhaustive(a, b[1:], tol)]
        if abs(a[0]-b[0]) <= tol:
            options.append(1+exhaustive(a[1:], b[1:], tol))
        return max(options)

    subsets = [x for i in range(5) for x in combinations(range(6), i)]
    for a in subsets:
        for b in subsets:
            for tol in (0, 1):
                assert data.match(a, b, tol) == exhaustive(a, b, tol)


def test_sequence_does_not_join_missing_decisions_or_unknown_labels():
    # True W->N1 at positions 2 and 8, plus an N1->N2 at 3. No edge is scored at 4 or 7.
    axis = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9])
    y = np.array([0, 0, 1, 2, 2, -1, 0, 1, 1])
    picks = np.array([[0, 1, 1, 0, 0, 1, 0, 0, 2],
                      [0, 0, 1, 2, 4, 3, 0, 1, 1]])[:, None]
    a, b = data.sequence(y, axis, picks)[:, 0]
    np.testing.assert_array_equal(a, [2, 3, 3, 2, 1, 0, 3, 1])
    np.testing.assert_array_equal(b, [2, 3, 3, 0, 3, 3, 3, 3])


def test_grid_projection_is_read_only_and_preserves_indices():
    x = np.arange(6, 13)
    p = np.arange(28).reshape(2, 2, 7)
    j, match = data.project((x, p), np.array([7, 9, 12]))
    np.testing.assert_array_equal(j, [7, 9, 12])
    np.testing.assert_array_equal(match, p[:, :, [1, 3, 6]])
    with pytest.raises(ValueError, match='exact subset'):
        data.project((x, p), np.array([9, 13]))


def test_equal_direction_weights_remove_direction_mix_only():
    # Different baseline contrasts by direction and different short/long mixes.
    # Within either direction the contrast is the same at both durations.
    t = np.zeros((1, len(data.GROUPS), 25, 2, 2, 3), dtype=int)
    for group, n1, n2 in [(1, 1, 8), (3, 8, 1)]:
        t[0, group, 1, 0, :, 1] = n1
        t[0, group, 1, 1, :, 2] = n1
        t[0, group, 7, 0, :, 2] = n2
        t[0, group, 7, 1, :, 1] = n2
    x = score.moderation(t, [1, -1])
    assert x['within_record']['record'][1, 0] == pytest.approx(1400/9)
    assert x['matched_direction']['pairs'] == 2
    np.testing.assert_array_equal(x['matched_direction']['crossed'][1], [0, 0, 0])


def test_two_arm_switch_partition_with_censorship_and_sleep_interior():
    # First switch falls within the sleep interval; only two contiguous old epochs.
    labels = np.array([0, 0, 0, 0, 0, 3, -1, 1, 1, 2, 2, 2], dtype=np.int8)
    axis = np.arange(6, 12)
    pred = np.tile(labels[axis].clip(0), (2, 4, 1)).astype(np.uint8)
    pred[1, :, 3] = 1
    result = data.count(labels, axis, pred, 'mgh_hmc_source')['groups']
    row = lambda group: result[data.GROUPS.index(group), 7, :, 0]
    np.testing.assert_array_equal(row('all'), [[1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(row('censored'), row('all'))
    np.testing.assert_array_equal(row('within_sleep'), row('all'))
    np.testing.assert_array_equal(row('n1n2_far_known_not_new'), row('all'))
    assert row('run2_3').sum() == 0


def test_sequence_fractions_pair_record_support_not_counts():
    # Second recording has no predicted edges for one arm; miss/F1 remain defined.
    raw = np.array([[[[8, 2, 4, 3, 1, 0, 2, 1]], [[8, 2, 3, 1, 2, 1, 2, 1]]],
                    [[[9, 1, 0, 0, 0, 0, 0, 0]], [[9, 1, 1, 1, 0, 0, 1, 0]]]])
    a = score.sequence_summary(raw, {'paired': (1, -1)})['metrics']
    assert a['false_cut']['levels'][0] == pytest.approx((100*3/8)/2)
    assert a['exact_miss']['levels'][0] == pytest.approx((50+100)/2)
    assert a['missed_tol_typed']['levels'][0] == pytest.approx((50+100)/2)
    assert a['unmatched_tol_typed']['records'] == 1
    assert a['unmatched_tol_typed']['levels'][0] == pytest.approx(75)
    assert a['f1_tol_typed']['records'] == 2
    assert a['f1_tol_typed']['levels'][0] == pytest.approx((200/6)/2)


def test_crossed_keeps_paired_seed_and_record_axes():
    arr = np.array([[[0.], [6.]], [[0.], [6.]]])
    x = score.effects(arr)
    np.testing.assert_array_equal(x['record'], [[3., 3., 3.]])
    np.testing.assert_array_equal(x['crossed'], [[3., 0., 6.]])
    np.testing.assert_array_equal(x['loo'], [[6.], [0.]])
    b = score.independent(arr, arr)
    np.testing.assert_array_equal(b['record'], [[0., 0., 0.]])
    np.testing.assert_array_equal(b['crossed'], [[0., -6., 6.]])
