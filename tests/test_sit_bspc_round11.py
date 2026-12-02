import numpy as np
from scipy.optimize import check_grad

from scripts import sit_bspc_round11_core as c
from scripts import sit_bspc_round11_fit as fit
from scripts import sit_bspc_round11_score as s


def test_markov_counts_exclude_gaps_and_night_boundaries():
    labels = np.array([0,1,2,4,3,3])
    epochs = np.array([3,4,6,7,8,9])
    prior, transition, stage_count, counts = c.markov_fit(labels, epochs, [3,3])
    assert counts.sum() == 3
    assert counts[0,1] == counts[4,3] == counts[3,3] == 1
    np.testing.assert_array_equal(stage_count,[1,1,1,2,1])
    np.testing.assert_allclose(transition.sum(axis=-1),1.)
    np.testing.assert_allclose(prior.sum(),1.)


def test_three_slot_filter_against_path_enumeration():
    prior = np.array([.1,.2,.3,.25,.15])
    transition = np.diag(np.arange(1,6))+np.ones((5,5))
    transition /= transition.sum(axis=1,keepdims=True)
    p = np.array([[.1,.2,.3,.25,.15],[.7,.05,.05,.1,.1],[.2,.3,.2,.15,.15]])
    likelihood = p/np.sqrt(prior)
    output = list(c.markov_scores(p[None,None],(6,5,0),prior,transition))
    distant = np.linalg.matrix_power(transition,5)
    for power,scores in zip(c.POWERS,output):
        expected = np.zeros(5)
        for a,b,k in np.ndindex((5,5,5)):
            expected[k] += (prior[a] * transition[a,b] * distant[b,k] *
                            (likelihood[0,a]*likelihood[1,b]*likelihood[2,k])**power)
        np.testing.assert_allclose(np.exp(scores[0,0]),expected/expected.sum())


def test_affine_objective_gradient_and_exact_score_order():
    rng = np.random.default_rng(812)
    x = rng.normal(0,.5,(80,15))
    labels = rng.integers(5,size=80)
    weights = 1/np.sqrt(np.bincount(labels)[labels])
    weights /= weights.sum()
    theta = rng.normal(0,.1,80)
    assert check_grad(lambda p:fit.objective(p,x,labels,weights)[0],
                      lambda p:fit.objective(p,x,labels,weights)[1],theta) < 1e-6
    assert len(np.unique(c.OFFSETS,axis=0)) == 81
    offsets = c.OFFSETS[c.subset_indices('smooth_a') % c.N_RULES]
    np.testing.assert_array_equal(offsets,np.tile(c.r10.INTERCEPTS,(16,1)))
    assert c.n_candidates('markov_a') == 243


def test_typed_partition_occupancy_and_unknown_gaps():
    axis = np.array([0,1,2,3,5,6,7,8])
    ref = np.array([0,1,1,-1,4,2,3,4,4])
    calls = np.array([[[0,1,2,3,1,2,2,4]]])
    context, = c.contexts(axis,[ref])
    counts = c.count(context,calls)
    np.testing.assert_array_equal(counts[0,0,:6],[2,2,3,1,4,1])
    values = c.rates(counts,context[-1])
    assert np.isclose(values[0,0,[1,2,4]].sum(),100.)
    assert np.isclose(values[0,0,12:17].sum(),100.)
    assert values[0,0,17] == 100.
    assert values[0,0,18] == 0.


def test_rule_order_and_infeasibility():
    curve = np.array([[[17.,51.,12.,55.],[17.,51.,13.,55.],[16.,51.,11.,55.],[16.,48.,15.,54.]]])
    np.testing.assert_array_equal(s.select(curve,18.,55.),[2])
    np.testing.assert_array_equal(s.select(curve,18.,55.,objective='max_correct'),[1])
    np.testing.assert_array_equal(s.select(curve,15.,55.),[-1])


def test_crossfit_reselects_and_never_uses_held_out_labels():
    # Fold 0 trains on subjects 2 and 3, and fold 1 trains on subjects 0 and 1.
    folds = np.array([0,0,1,1])
    assert (s.stratified(folds,np.random.default_rng(9),4)[:,:2].sum(axis=1) == 2).all()
    bank = np.zeros((4,2,2,4))
    bank[...,0] = 10.
    bank[...,3] = 60.
    bank[:,0,:,1] = [[60,70],[60,70],[60,70],[90,30]]
    bank[:,1,:,1] = [[0,11],[12,13],[14,15],[16,17]]
    samples = np.array([[1.,1.,1.,1.],[2.,0.,2.,0.]])
    out = s.crossfit(bank,folds,samples,((16.,'common'),))[(16.,'common')]
    np.testing.assert_array_equal(out['ids'],[[1,0],[0,0]])
    np.testing.assert_allclose(out['values'][:,1,1],[13.5,7.])
    np.testing.assert_allclose(out['fixed'][:,1,1],[13.5,12.5])
    changed = bank.copy()
    changed[:,1,:,1] = 99.
    check = s.crossfit(changed,folds,samples,((16.,'common'),))[(16.,'common')]
    np.testing.assert_array_equal(check['ids'],out['ids'])
    bank[3,0,:,0] = 50.
    failed = s.crossfit(bank,folds,samples,((16.,'common'),))[(16.,'common')]
    assert np.isnan(failed['values'][0]).all()
    assert np.isfinite(failed['values'][1]).all()
