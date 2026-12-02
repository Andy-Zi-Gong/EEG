import itertools

import numpy as np
import pytest

from scripts import sit_bspc_round10_core as c
from scripts import sit_bspc_round10_score as s


def test_normalized_policy_affine_invariant_and_matched_counts():
    z = np.random.default_rng(454).normal(size=(4, 10, 5))
    scale = np.linspace(.25, 4., 10)[None, :, None]
    shift = np.arange(10)[None, :, None] - 3.
    np.testing.assert_array_equal(c.intercepts(c.normalize(z)), c.intercepts(c.normalize(scale*z+shift)))
    assert np.all(c.normalize(np.ones((4, 2, 5), dtype=np.float32)) == 0.)
    assert len(c.WEIGHTS) == 16
    assert len(c.ranges('smooth_a', 'normalized')) == 656
    assert len(c.ranges('adjacent', 'normalized')) == 41
    assert len(c.ranges('adjacent', 'legacy')) == 121
    assert sum(np.isclose(c.WEIGHTS, [1/3,1/3,1/3]).all(axis=1)) == 1


def test_stateful_candidates_reset_at_physical_gaps():
    ids = np.array([0, 1, 3, 4])
    p = np.array([[[.9,.1,0,0,0], [.1,.9,0,0,0], [.1,.9,0,0,0], [.9,.1,0,0,0]]])
    result = c.ema(p, ids, .25)
    np.testing.assert_allclose(result, [[[.9,.1,0,0,0], [.7,.3,0,0,0], [.1,.9,0,0,0], [.3,.7,0,0,0]]])
    outputs = c.hysteresis(c.normalize(p), ids)
    np.testing.assert_array_equal(outputs[0,0], [0,1,1,0])
    np.testing.assert_array_equal(outputs[-1,0], [0,0,1,1])


def test_rates_match_partition_and_missing_stage_rules():
    axis = np.array([0,1,2,4,5,6,7])
    reference = np.array([0,0,1,0,3,3,1,-1])
    model = np.array([[[0,1,1,3,3,0,0]], [[0,0,1,3,3,1,1]]])
    context = c.count_context(axis, reference)
    counted = c.counts(context, model)
    assert counted[:,0,:6].tolist() == [[2,1,2,1,2,0], [2,0,2,0,2,2]]
    got = c.rates(counted, context[-1])
    np.testing.assert_allclose(got[:,0], [[50,50,0,200/3.], [0,0,100,100]])


def test_joint_simplex_can_require_three_or_be_infeasible():
    candidates = np.array([[0.,50.,10.,25.], [10.,75.,20.,85.], [40.,0.,50.,35.]])
    indices = np.arange(3)
    constrained = s.select(candidates,indices,18.,50.,'min_miss','mix')
    assert len(constrained[0]) == 3
    achieved = s.apply(candidates, constrained)
    assert achieved[0] == pytest.approx(18.)
    assert achieved[-1] == pytest.approx(50.)
    assert achieved[1] == pytest.approx(40.8695652173913)
    assert s.apply(candidates, s.select(candidates,indices,18.,50.,'min_miss','rule'))[1] == 75.
    assert s.select(candidates,indices,6.,75.,'min_miss','mix') is None


def explicit_vertices(curve, cap, floor):
    """Enumerate all vertices for small LPs without using a hull or simplex solver."""
    columns = np.stack((np.ones(len(curve)),curve[:,0],curve[:,3]))
    rhs = np.array([1.,cap,floor])
    for entries in range(1,4):
        for active in itertools.combinations(range(len(curve)), entries):
            for boundaries in itertools.combinations((1,2),entries-1):
                rows = [0,*boundaries]
                matrix = columns[np.ix_(rows, active)]
                if np.linalg.matrix_rank(matrix) != entries:
                    continue
                weight = np.linalg.solve(matrix,rhs[rows])
                location = weight @ curve[list(active)]
                if np.all(weight>=-1e-9) and location[0] <= cap+1e-9 and location[3]>=floor-1e-9:
                    yield location


@pytest.mark.parametrize('objective', ('min_miss', 'max_correct', 'max_ba'))
def test_joint_solver_agrees_with_explicit_vertices(objective):
    random = np.random.default_rng(101)
    for _ in range(12):
        group = random.integers(0, 101, size=(6,4)).astype(float)
        group = np.concatenate((group, group[:1]))  # Duplicate policy metrics can cause degeneracy.
        cap, floor = random.integers(10, 91, size=2)
        vertices = list(explicit_vertices(group, cap, floor))
        got = s.select(group, np.arange(len(group)), cap, floor, objective, 'mix')
        assert (got is None) == (not vertices)
        if got is not None:
            col, sign = s.OBJECTIVES[objective]
            point = s.apply(group, got)
            assert point[0] <= cap+1e-7 and point[3] >= floor-1e-7
            assert point[col]*sign == pytest.approx(min(v[col]*sign for v in vertices))
