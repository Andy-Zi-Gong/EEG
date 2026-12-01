"""Regression checks for finite-policy optimality and paired reference counts."""
import itertools

import numpy as np

from scripts import sit_bspc_round7_core as c
from scripts import sit_bspc_round7_frontier as frontier


def exhaustive(curve, cap, col, sign):
    points = curve[curve[:,0] <= cap, col].tolist()
    for a,b in itertools.combinations(curve,2):
        lo,hi = (a,b) if a[0] < b[0] else (b,a)
        if lo[0] < cap < hi[0]:
            weight = (cap-lo[0])/(hi[0]-lo[0])
            points.append(lo[col]+(hi[col]-lo[col])*weight)
    return max(sign*p for p in points)


def test_optimized_mixes_equal_exhaustive_linear_optimization():
    rng = np.random.default_rng(31)
    for _ in range(12):
        curve = rng.integers(1,28,size=(20,4)).astype(float)
        for name,(col,sign) in frontier.OBJECTIVES.items():
            indices,weights = frontier.choose(curve,np.arange(len(curve)),name,caps=(0.,10.,18.,24.))
            assert indices[0].tolist() == [-1,-1] and np.isnan(weights[0])
            for j,cap in enumerate((10.,18.,24.),1):
                lo,hi = curve[indices[j]]
                value = lo + (hi-lo)*weights[j]
                assert value[0] <= cap+1e-10
                np.testing.assert_allclose(sign*value[col], exhaustive(curve,cap,col,sign))


def test_mixes_transport_frozen_choices_without_rematching():
    rates = np.concatenate([np.linspace(13,25,len(indices)) for name, indices in c.FAMILIES.items()
                            if name != 'union'])
    curve = np.stack((rates,70.-rates,rates+.4,rates+.8), axis=-1)
    curve = np.stack((curve,curve+[1.,.5,1.,1.]))
    selected = frontier.select(curve)
    original = frontier.apply(curve,*selected)
    np.testing.assert_allclose(original[...,0],np.broadcast_to(np.array(c.CAPS),original[...,0].shape))
    target = np.broadcast_to(curve+[2.,1.,-1.,-.5], (2,*curve.shape))
    np.testing.assert_allclose(frontier.apply(target,*selected), np.broadcast_to(original+[2.,1.,-1.,-.5],(2,*original.shape)))


def test_scorer_agreement_strata_are_disjoint_and_use_both_times():
    # Each block contributes one physical edge and exemplifies a different group.
    axis = np.array([0,1,3,4,6,7,9,10,12,13,15,16])
    ref = np.full((2,17), -1, dtype=np.int8)
    ref[:,axis] = [[0,0, 0,1, 0,0, 0,1, 0,0, 0,1],
                   [0,0, 0,1, 1,1, 0,0, 0,1, 1,0]]
    calls = ref[:,axis]
    grouped, directions = c.rater_counts(axis,ref,calls)
    np.testing.assert_array_equal(grouped[:,0,...,0]+grouped[:,0,...,2],np.ones((2,6)))
    np.testing.assert_array_equal(grouped[:,0,...,2], [[0,1,0,1,0,1],[0,1,0,0,1,1]])
    assert grouped[0,0,1,5] == 1 and grouped[1,0,5,4] == 1
    assert directions[..., 2].sum() == 2
