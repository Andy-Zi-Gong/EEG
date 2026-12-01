import itertools

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts import sit_bspc_round4_core as core
from scripts import sit_bspc_round4_counts as counts
from scripts import sit_bspc_round4_score as score


def test_matching_preserves_cardinality_and_minimizes_distance():
    reference = np.array([3,7])
    predicted = np.array([1,3,8])
    assert_array_equal(core.signed_offsets(reference,predicted,2,False),[-2,1])
    assert_array_equal(core.signed_offsets(reference,predicted,2,True),[0,1])
    for reference in itertools.combinations(range(5),3):
        for predicted in itertools.combinations(range(5),3):
            for tolerance in (1,2):
                want = (0,0)
                for ordering in itertools.permutations(predicted):
                    d = [abs(p-r) for p,r in zip(ordering,reference) if abs(p-r)<=tolerance]
                    want = max(want,(len(d),-sum(d)))
                offsets = core.signed_offsets(np.array(reference),np.array(predicted),tolerance,True)
                assert (len(offsets),-np.abs(offsets).sum())==want


def test_boundary_gaps_and_type():
    labels = np.array([0,1,-1,0,0,0,1,2])
    axis = np.array([0,1,3,4,6,7])
    calls = np.array([[[0,0,0,1,1,4]]],dtype=np.uint8)
    edges,hist = core.boundaries(axis,labels,calls)
    assert_array_equal(edges[0,0],[1,1,2,1,2])
    assert hist[0,0,0,2,1].sum()==1
    assert hist[0,0,1].sum()==0


def test_exact_lengths_and_structural_support():
    labels = np.array([2]*7+[1]+[0]*2+[2]*2+[0]*2+[1]+[0]*4+[1]+[0]*5+[1]+[0]*6+[1]+[0]*7+[1])
    axis = np.arange(len(labels))
    t,a,_,run,_,composition = core.first_switches(axis,labels)
    assert run[0]==6  # A long observed run starts at the recording boundary.
    assert_array_equal(run[(a==0)&(run>=2)], [2,3,4,5])
    assert_array_equal(composition[(a==0)&(run>=2)]==0,[False,False,True,True])
    assert ((composition==0)&(run==0)).any()


def test_persistence_requires_previous_calls_from_both_arms():
    labels = np.array([4,1,1,2,2,-1,1,1,2,2])
    p = np.array([[[4,1,1,1,2,0,1,0,1,2]],[[4,1,1,2,2,0,1,1,2,2]]])
    axis = np.arange(len(labels))
    q = core.persistence(axis,labels,p,(0,1),core.first_switches(axis,labels))
    assert_array_equal(q[0],[[1,1,0,2],[1,0,1,2]])


def test_sustained_wait_and_trajectory():
    labels = np.array([0,1,1,2,2,2,2])
    axis = np.arange(len(labels))
    p = np.array([[[0,1,1,1,1,2,2]],[[0,1,1,2,2,2,2]]])
    trajectory, wait = counts.timing(axis,labels,p,core.first_switches(axis,labels))
    assert_array_equal(wait[:,0],[[0,0,1,0],[1,0,0,0]])
    assert_array_equal(trajectory[:,0,2],[[0,1,0],[1,0,0]])


def test_weight_mixture_uses_first_bracket_without_extrapolation():
    curve = np.array([[9.,2.,70.],[3.,8.,72.],[6.,9.,73.]])
    target = np.array([5.,7.,75.])
    matched,index,fraction = score.interpolated(curve,target)
    assert index==0
    assert_allclose(fraction,2./3.)
    assert_allclose(matched,[5,6,70+4./3.])
    matched,index,fraction = score.interpolated(curve,np.array([2,7,75]))
    assert index==-1 and np.isnan(fraction) and np.isnan(matched).all()


def test_fixed_direction_keeps_all_composition_weights():
    x = np.zeros((1,2,1,7,25,5,3),int)
    for arm in (0,1):
        x[0,arm,0,0,1,0,arm] = 1
        x[0,arm,0,0,1,1,1-arm] = 3
        x[0,arm,0,5,1,0,0] = 4
        x[0,arm,0,0,2,1,arm] = 3  # No old-old short support.
        x[0,arm,0,5,2,0,arm] = 7
    summary = score.exact_run(x,(0,1),np.ones((2,1)))['fixed_weights']
    assert summary['pairs']==summary['records']==1 and summary['weight']==4
    assert summary['unrestricted']['short']==4 and summary['old_old']['short']==1
    assert_allclose(summary['unrestricted']['contrast'],-50)
    assert_allclose(summary['old_old']['contrast'],100)
