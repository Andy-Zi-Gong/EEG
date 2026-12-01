"""Summarize equal-reuse contrasts, scorer agreement and constrained policy frontiers."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_score as r3
from scripts import sit_bspc_round4_score as s
from scripts import sit_bspc_round7_core as c
from scripts import sit_bspc_round7_frontier as f

io = c.io
ROLES = (*c.r5.ROLES, 'isruc')


def load(root, role, pin):
    receipt = io.json_checked(root/f'{role}.json', pin)
    c.verify(receipt)
    path = root/f'{role}.npz'
    io.require(receipt['role'] == role and io.file_sha(path) == receipt['counts_sha256'], 'Verified count bank')
    with np.load(path, allow_pickle=False) as payload:
        arrays = dict(payload)
    io.require(all(len(v) == len(receipt['scored']) for v in arrays.values()), 'Identical PSG order')
    return receipt, arrays


def as_doc(choice):
    return dict(indices=choice[0], upper_probability=choice[1])


def from_doc(choice):
    return np.array(choice['indices'], dtype=np.int16), np.array(choice['upper_probability'], dtype=float)


def curves(data, ref):
    return c.frontier_metrics(data['frontier'][:, ref]).mean(axis=-2)


def save(outfile, payload):
    io.require(not outfile.exists(), 'Preserve earlier results')
    outfile.parent.mkdir(parents=True, exist_ok=True)
    return io.json_atomic(outfile, r3.finite(dict(c.protocol(), **payload, code_sha256=io.file_sha(Path(__file__)),
        frontier_code_sha256=io.file_sha(Path(f.__file__)))))


def calibrate(args):
    stamp, arrays = load(args.counts, 'discovery', args.discovery_sha256)
    curve = s.draws(curves(arrays, 0), np.ones((1,len(stamp['scored']))))[0]
    pick = f.select(curve)
    result = save(args.out, dict(role='discovery', fit_sha256=stamp['fit_sha256'], discovery_counts_sha256=args.discovery_sha256,
        policies=c.N_POLICIES, families=list(c.FAMILIES), objectives=list(f.OBJECTIVES), caps=c.CAPS, selected=as_doc(pick),
        rates=f.apply(curve, *pick)))
    print('CALIBRATION_SHA256='+result, flush=True)


def high_confidence(center, samples):
    percentile = 100*.05/(2*6)
    lower, upper = np.nanpercentile(samples, [percentile,100-percentile], axis=0)
    return np.stack((center,lower,upper), axis=-1)


def summarize_nominal(data, ref, weights):
    values = c.r6.metrics({key: data[key][:,ref] for key in ('edges','types','classes','matches')})
    center, boot = s.draws(values.mean(axis=2), weights)
    prev, distant = c.PAIR
    near, _ = c.EQUAL_REUSE
    contrasts = {}
    for key, a, b in (('adjacent_minus_displaced', prev, distant), ('equal_reuse', near, distant),
                      ('adjacent_minus_gapped_near', prev, near)):
        point = center[a]-center[b]
        draws = boot[:,a]-boot[:,b]
        contrasts[key] = dict(marginal=s.summarize(point,draws), stricter=high_confidence(point,draws),
                              seeds=s.draws(values[:,a]-values[:,b], np.ones((1, len(values))))[0])
    e = data['edges'][:,ref,0,0]
    return dict(levels=s.summarize(center,boot), contrasts=contrasts, support=dict(recordings=len(e),
        cells=int(data['classes'][:,ref,0,0].sum()), stable=int(e[:,0].sum()), changing=int(e[:,2].sum())))


def valid_and_cap(levels):
    finite = np.isfinite(levels[...,0])
    achieved = levels[...,0] <= np.asarray(c.CAPS)+1e-9
    return finite, achieved


def eval_choice(curve, draws, point_choice, sample_choice):
    point = f.apply(curve, *point_choice)
    sample = f.apply(draws, *sample_choice)
    fixed = f.apply(draws, *point_choice)
    # Layout is second last among the non-metric axes.
    delta_point = point[...,0,:,:]-point[...,1,:,:]
    delta_sample = sample[...,0,:,:]-sample[...,1,:,:]
    delta_fixed = fixed[...,0,:,:]-fixed[...,1,:,:]
    available, achieved = valid_and_cap(sample)
    both = available.all(axis=-2)
    at_cap = achieved.all(axis=-2)
    return dict(levels=s.summarize(point,sample), delta=s.summarize(delta_point,delta_sample),
        fixed_calibration_levels=s.summarize(point,fixed), fixed_calibration_delta=s.summarize(delta_point,delta_fixed),
        point_cap_satisfied=valid_and_cap(point)[1].tolist(), available_fraction=available.mean(axis=0),
        joint_available_fraction=both.mean(axis=0), joint_cap_fraction=c.r4.divide((both & at_cap).sum(axis=0), both.sum(axis=0)),
        selected=as_doc(point_choice))


def agreement(data, weights):
    summary = data['agreement']  # record, reference, layout, seed, group, statistic
    stable, false, changes, miss, wrong, correct = np.moveaxis(summary, -1, 0)
    value = 100*np.stack((c.r4.divide(false,stable),c.r4.divide(miss,changes),c.r4.divide(wrong,changes),
                          c.r4.divide(correct,changes)), axis=-1).mean(axis=3)
    center, boot = s.draws(value,weights)
    d = data['directions'].mean(axis=2)  # record, arm, direction, outcome
    totals = d.sum(axis=-1)
    base = 100*c.r4.divide(d.sum(axis=0), totals.sum(axis=0)[...,None])
    n = len(d)
    ndraw = len(weights)
    numerator = (weights @ d.reshape(n,-1)).reshape(ndraw, *d.shape[1:])
    denominator = (weights @ totals.reshape(n,-1)).reshape(ndraw, *totals.shape[1:])
    draws = 100*c.r4.divide(numerator, denominator[...,None])
    return dict(levels=s.summarize(center,boot), delta=s.summarize(center[:,0]-center[:,1],boot[:,:,0]-boot[:,:,1]),
        support=summary[:,:,0,0][..., [0,2]].sum(axis=0), recordings=(summary[:,:,0,0][..., [0,2]]>0).sum(axis=0),
        directed=dict(levels=s.summarize(base,draws), delta=s.summarize(base[0]-base[1],draws[:,0]-draws[:,1]),
                      support=totals[:,0].sum(axis=0).astype(int), recordings=(totals[:,0]>0).sum(axis=0)))


def run(args):
    calibration = io.json_checked(args.calibration,args.calibration_sha256)
    c.verify(calibration)
    io.require(calibration['role'] == 'discovery' and calibration['discovery_counts_sha256'] == args.discovery_sha256 and
        calibration['families'] == list(c.FAMILIES) and calibration['objectives'] == list(f.OBJECTIVES) and
        calibration['caps'] == list(c.CAPS), 'Matched frozen discovery choices')
    choices = from_doc(calibration['selected'])
    rng = np.random.default_rng(c.BOOT_SEED)
    calibration_samples = None
    cohorts = {}
    for role in ROLES:
        pin = getattr(args,f'{role}_sha256')
        stamp, arrays = load(args.counts,role,pin)
        io.require(stamp['fit_sha256'] == calibration['fit_sha256'],'Same fits for calibration and test')
        n = len(stamp['scored'])
        weights = rng.multinomial(n,np.full(n,1/n),size=c.BOOTSTRAP).astype(float)
        panels = []
        for ref in range(arrays['edges'].shape[1]):
            nominal = summarize_nominal(arrays,ref,weights)
            curve, boot = s.draws(curves(arrays,ref),weights)
            selections = f.select(curve)
            sampled = f.select(boot)
            within = eval_choice(curve,boot,selections,sampled)
            data = dict(nominal=nominal, within=within, policies=curve)
            if role == 'discovery':
                np.testing.assert_array_equal(selections[0],choices[0])
                np.testing.assert_allclose(selections[1],choices[1],rtol=1e-10,atol=1e-10)
                calibration_samples = sampled
            else:
                data['transport'] = eval_choice(curve,boot,choices,calibration_samples)
            panels.append(data)
            print(f'{role} reference {ref+1}: {n} PSGs, finite-family optimization done', flush=True)
        cohorts[role] = dict(references=panels, counts_receipt_sha256=pin)
        if role == 'isruc':
            cohorts[role]['expert_agreement'] = agreement(arrays,weights)
    evidence = [panel['nominal']['contrasts']['equal_reuse']['stricter'] for role in ('holdout','isruc')
                for panel in cohorts[role]['references']]
    supported = all(table[0,2] < 0 < table[1,1] for table in evidence)
    sha = save(args.out, dict(cohorts=cohorts, concordant_equal_reuse=bool(supported), roles=ROLES, caps=c.CAPS,
        calibration_sha256=args.calibration_sha256, n_draws=c.BOOTSTRAP, bootstrap_seed=c.BOOT_SEED,
        layout_pair=c.PAIR, nominal_metrics=c.r6.METRICS, policy_metrics=c.FRONTIER_METRICS,
        policies=dict(gamma=c.r5.GAMMA,tau=c.TAU), families=list(c.FAMILIES), objectives=list(f.OBJECTIVES),
        groups=c.GROUPS,directions=[c.r6.STAGES[j//5]+'->'+c.r6.STAGES[j%5] for j in c.r6.DIRECTIONS]))
    print('SCORE_SHA256='+sha, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for mode in ('calibrate','score'):
        cmd = sub.add_parser(mode)
        cmd.add_argument('--counts',type=Path,required=True)
        cmd.add_argument('--discovery-sha256',required=True)
        cmd.add_argument('--out',type=Path,required=True)
        if mode == 'score':
            cmd.add_argument('--holdout-sha256',required=True)
            cmd.add_argument('--isruc-sha256',required=True)
            cmd.add_argument('--calibration',type=Path,required=True)
            cmd.add_argument('--calibration-sha256',required=True)
    args = parser.parse_args()
    (calibrate if args.action == 'calibrate' else run)(args)
