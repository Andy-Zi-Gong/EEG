import numpy as np

from scripts import sit_bspc_round5_core as c
from scripts import sit_bspc_round5_predict as p
from scripts import sit_bspc_round5_score as s


def test_score_fusion_only_reads_explicit_causal_epochs():
    rng = np.random.default_rng(815)
    models = {f'fusion_{a}_{seed}': {k: rng.normal(0., .1, shape).astype('f4') for k, shape in c.WEIGHTS.items()}
              for a in range(2) for seed in c.SEEDS}
    ids = np.arange(19)
    axis = np.array([9])
    q = rng.dirichlet(np.ones(5), (4, len(ids))).astype('f4')
    original = p.record_scores(ids, axis, q, models)
    modified = q.copy()
    modified[:, np.setdiff1d(ids, [9, 8, 7, 4, 3])] = [.1, .2, .3, .15, .25]
    updated = p.record_scores(ids, axis, modified, models)
    for key in original:
        np.testing.assert_array_equal(original[key], updated[key])
    modified[:, 7] = [.1, .2, .3, .15, .25]
    updated = p.record_scores(ids, axis, modified, models)
    assert np.any(original['readouts'][0] != updated['readouts'][0])
    np.testing.assert_array_equal(original['readouts'][1], updated['readouts'][1])


def test_centering_and_gamma_zero_reproduce_nominal_calls():
    rng = np.random.default_rng(15)
    q = rng.dirichlet(np.ones(5), (11, 3)).astype('f4')
    np.testing.assert_allclose(c.slot_scores(q).reshape(-1, 3, 5).sum(axis=-1), 0., atol=3e-6)
    z = rng.normal(size=(4, 7, 5)).astype('f4')
    h = rng.dirichlet(np.ones(5), (4, 7)).astype('f4')
    np.testing.assert_array_equal(c.policy_calls(z, h)[c.ZERO], z.argmax(axis=-1))
    assert len(c.GAMMA) == 97 and c.GAMMA[0] == -8 and c.GAMMA[-1] == 16


def test_cardinality_matches_minimum_offset_assignment_with_gaps():
    rng = np.random.default_rng(17)
    for _ in range(18):
        axis = np.flatnonzero(rng.random(64) > .09)
        y = rng.integers(-1, 5, size=64)
        p = rng.integers(0, 5, size=(2, 4, len(axis)), dtype=np.uint8)
        edges, m = c.matching_counts(axis, y, p)
        e, r = c.r4.boundaries(axis, y, p)
        np.testing.assert_array_equal(edges, e)
        np.testing.assert_array_equal(m, r[..., 1, :].sum(axis=-1))
    for axis, labels in ((np.array([], dtype=int), np.zeros(3, dtype=int)), (np.arange(3), np.zeros(3, dtype=int))):
        e, m = c.matching_counts(axis, labels, np.zeros((2, 4, len(axis)), dtype=np.uint8))
        assert not m.any() and not e[..., 2].any()


def test_closest_crossing_prefers_positive_and_blends_metrics():
    curve = np.column_stack((np.abs(c.GAMMA), c.GAMMA**2))
    goal = np.array((.375, np.nan))
    out, i, q = c.match(curve, goal, 0)
    assert c.GAMMA[i] == .25 and q == .5
    np.testing.assert_allclose(out, (goal[0], (.25**2+.50**2)/2))
    np.testing.assert_allclose(out, s.mixture(curve, i, q))
    result, ii, _ = c.match(np.stack([curve, curve]), np.stack([goal, (17., 2.)]), 0)
    assert ii.tolist() == [i, -1] and np.isnan(result[1]).all()
    exact, i0, q0 = c.match(curve, np.zeros(2), 0)
    np.testing.assert_array_equal(exact, np.zeros(2))
    assert i0 == c.ZERO and q0 == 0.


def test_record_policy_f1_with_no_reference_change_is_undefined():
    axis = np.arange(5)
    target = np.array([3,3,3,3,3])
    models = np.array([[[3,3,1,1,2], [3,3,3,3,3]]], dtype=np.uint8)
    t = {f'test_{k}': v for k,v in c.tally(axis, target, models).items()}
    xs = s.values(t, 'test')
    assert np.isnan(xs[..., 1:8]).all()
    np.testing.assert_allclose(xs[..., 0], [[50., 0.]])
