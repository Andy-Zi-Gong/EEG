"""Check the new physical-clock and operating-point estimands."""
import numpy as np
import pytest

from scripts import sit_bspc_round6_core as c
from scripts import sit_bspc_round6_counts as counts
from scripts import sit_bspc_round6_score as score


def test_reference_alignment_never_shifts_labels():
    ref, n = counts.decode(b'0\n1\n3\n5\n4\n', 4, 200)
    assert n == 5 and ref.tolist() == [0, 1, 3, 4]
    ref, n = counts.decode(b'0\n6\n5\n', 3, 0)
    assert n == 3 and ref.tolist() == [0, -1, 4]
    with pytest.raises(counts.ReferenceClockError):
        counts.decode(b'0\n1\n3\n5\n4\n', 4, 0)
    with pytest.raises(counts.ReferenceClockError):
        counts.decode(b'0\n\n1\n3\n', 4, 0)


def test_exact_error_partition_preserves_direction_and_breaks_at_gaps():
    labels = np.array([0, 1, 2, 2, 3, -1, 2, 3])
    axis = np.array([0, 1, 2, 4, 5, 6, 7])
    pred = np.array([[0, 1, 4, 0, 1, 2, 2]], dtype=np.uint8)
    output = c.exact_summary(axis, labels, pred, True)
    result = output['types'][0]
    assert result[c.DIRECTIONS == 1][0].tolist() == [0, 0, 1]
    assert result[c.DIRECTIONS == 7][0].tolist() == [0, 1, 0]
    assert result[c.DIRECTIONS == 13][0].tolist() == [1, 0, 0]
    assert result.sum() == 3
    np.testing.assert_allclose(c.metrics(output)[0,1:4], [100/3]*3)


def test_only_explicit_cells_enter_shared_head():
    rng = np.random.default_rng(13)
    ids, axis = np.arange(20), np.array([10])
    probability = rng.dirichlet(np.ones(5), size=(4, len(ids))).astype(np.float32)
    model = {k:rng.normal(0,.1,s).astype(np.float32) for k,s in c.r5.WEIGHTS.items()}
    heads = dict.fromkeys(c.r5.SEEDS, model)
    baseline, history = c.score_grid(ids, axis, probability, heads)
    selected = np.unique(axis[:, None]-np.array(c.grids.COMMON_LAGS))
    changed = probability.copy()
    changed[:, ~np.isin(ids,selected)] = .20
    out, h = c.score_grid(ids, axis, changed, heads)
    np.testing.assert_array_equal(baseline, out)
    np.testing.assert_array_equal(history, h)


def test_signed_match_and_transport_blend_metrics_with_common_selection():
    gammas = c.r5.GAMMA
    fake = np.stack([np.stack([18.+gammas+shift, 50.-gammas], -1) for shift in (.10,-.10)])
    values, indices, mixes = score.false_cut_match(fake, 18.)
    np.testing.assert_allclose(values[:,0], 18.)
    np.testing.assert_allclose(score.chosen(fake, indices, mixes), values)
    # Test and calibration draws have independent input curves. Shift the test rates
    # and confirm that transporting, unlike rematching, keeps the mismatch.
    calibration = np.broadcast_to(fake, (3,*fake.shape)).copy()
    samples = calibration.copy()
    samples[...,0] += np.array([2.,1.])[None,:,None]
    transported = score.transport(samples[0], samples, calibration, score.selection(indices, mixes), 18.)
    np.testing.assert_allclose(transported['rates'][:,0,0], [20.,19.])
    np.testing.assert_allclose(transported['delta'][0], [1.,1.,1.])
    assert score.within(fake, calibration, 100.)['both_supported'] == 0.
