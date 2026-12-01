import numpy as np

from scripts import sit_bspc_round8_core as c
from scripts import sit_bspc_round8_counts as counts
from scripts import sit_bspc_round8_score as score
from scripts import sit_bspc_round7_frontier as frontier


def test_agreed_anchor_matches_prediction_at_disputed_edge():
    axis = np.arange(8, dtype=np.uint32)
    first = np.array([0, 0, 1, 1, 1, 2, 2, 2])
    second = np.array([3, 0, 1, 0, 1, 1, 2, 2])
    calls = np.array([[0, 1, 1, 1, 1, 2, 2, 2], [0, 0, 0, 1, 1, 2, 2, 2]])
    support, offsets = c.timing_counts(axis, first, calls, agree=second)
    assert support == 1
    assert not offsets[:, :, 0].any()
    np.testing.assert_array_equal(offsets[0, :, 1, 1], [1, 1])
    np.testing.assert_array_equal(offsets[1, :, 1, 3], [1, 1])
    assert offsets.sum() == 8


def test_timing_does_not_cross_physical_or_scoring_gaps():
    args = [np.array([0, 1, 3, 4]), np.array([0, 1, 0, 1, 1]), np.array([[0, 0, 0, 1]])]
    support, offsets = c.timing_counts(*args)
    assert support == 1 and not offsets.any()
    support, offsets = c.timing_counts(np.arange(5), np.array([0, 1, -1, 1, 1]),
                                      np.array([[0, 0, 0, 0, 1]]))
    assert support == 1 and not offsets.any()


def test_matching_prefers_cardinality_before_absolute_offset():
    offsets = c.r4.signed_offsets(np.array([1, 3]), np.array([3, 5]), 2, min_offset=True)
    np.testing.assert_array_equal(offsets, [2, 2])


def test_intercepts_modify_only_the_selected_class_and_keep_default():
    assert c.INTERCEPTS.shape == (121, 5)
    np.testing.assert_array_equal((c.INTERCEPTS > 0).sum(axis=-1), [0, *([1] * 120)])
    logits = np.zeros((4, 2, 5), np.float32)
    logits[:, 1, 1] = .125
    calls = c.intercept_calls(logits)
    np.testing.assert_array_equal(calls[0], np.tile([0, 1], (4, 1)))
    np.testing.assert_array_equal(calls[25], np.ones((4, 2)))
    np.testing.assert_array_equal(calls[49], np.full((4, 2), 2))
    measured = counts.measure(np.arange(2), np.array([0, 1]), np.broadcast_to(logits, (4, *logits.shape)))
    assert measured['frontier'].shape == (4, 121, 4, 6)


def test_current_and_history_mixtures_are_optimized_separately():
    cuts = np.linspace(14, 28, len(c.INTERCEPTS))
    curve = np.stack([np.stack((cuts, 70-i-cuts, 14+i+.5*cuts, cuts), axis=-1) for i in range(4)])
    selection = score.select(curve)
    levels = frontier.apply(curve, *selection)
    np.testing.assert_allclose(levels[0, :, :, :, 0], np.broadcast_to(c.r7.CAPS, (2, 4, 3)))
    boot = np.stack([curve, curve])
    result = score.evaluate(curve, boot, selection, score.select(boot))
    delta = result['paired']['adjacent_minus_current']['delta']
    np.testing.assert_allclose(delta[0, :, 1], -1)
    np.testing.assert_allclose(delta[1, :, 2], 1)
