"""Fit operating choices and summarize paired current-only and timing contrasts."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_score as r3
from scripts import sit_bspc_round4_score as s
from scripts import sit_bspc_round7_frontier as frontier
from scripts import sit_bspc_round7_score as r7score
from scripts import sit_bspc_round8_core as c

io = c.io
NOMINAL_METRICS = c.r6.METRICS[:8]
TIMING_METRICS = ('early', 'exact', 'late', 'unmatched', 'recall')
PANEL_NAMES = {'discovery': ('MGH initial',), 'holdout': ('MGH verification',),
               'isruc': ('ISRUC-I R1', 'ISRUC-I R2')}


def load(root, role, pin):
    stamp = io.json_checked(root/f'{role}.json', pin)
    c.verify(stamp)
    data_path = root/f'{role}.npz'
    io.require(stamp['role'] == role and io.file_sha(data_path) == stamp['counts_sha256'], 'Verified Round 8 bank')
    with np.load(data_path, allow_pickle=False) as data:
        arrays = dict(data)
    n = len(stamp['scored'])
    refs = len(PANEL_NAMES[role])
    timing_refs = refs + (role == 'isruc')
    io.require(all(len(v) == n for v in arrays.values()) and
        arrays['frontier'].shape == (n, refs, len(c.ARMS), len(c.INTERCEPTS), 4, 6) and
        arrays['timing'].shape == (n, timing_refs, 2, 4, 2, 3, 5) and
        arrays['timing_support'].shape == (n, timing_refs), 'Reference and policy axes')
    return stamp, arrays


def draw_weights(n, rng):
    return rng.multinomial(n, np.full(n,1/n), size=c.r7.BOOTSTRAP).astype(float)


def values(arrays, reference):
    return c.r7.frontier_metrics(arrays['frontier'][:,reference]).mean(axis=-2)


def select(curves):
    # Keep a singleton family axis for the established mixture evaluator.
    shape = (*curves.shape[:-3], 1, len(frontier.OBJECTIVES), len(c.ARMS), len(c.r7.CAPS))
    index = np.empty((*shape, 2), dtype=np.int16)
    weight = np.empty(shape, dtype=float)
    policies = np.arange(len(c.INTERCEPTS))
    for sample in np.ndindex(curves.shape[:-3]):
        for arm, curve in enumerate(curves[sample]):
            for task, objective in enumerate(frontier.OBJECTIVES):
                key = sample + (0, task, arm)
                index[key], weight[key] = frontier.choose(curve, policies, objective)
    return index, weight


def save(output, payload):
    io.require(not output.exists(), 'Preserve earlier score files')
    output.parent.mkdir(parents=True, exist_ok=True)
    return io.json_atomic(output, r3.finite(dict(c.context(), **payload, code_sha256=io.file_sha(Path(__file__)))))


def calibrate(args):
    receipt, counts = load(args.counts, 'discovery', args.discovery_sha256)
    curve = s.draws(values(counts, 0), np.ones((1, len(receipt['scored']))))[0]
    choice = select(curve)
    pin = save(args.out, dict(role='discovery', count_receipt_sha256=args.discovery_sha256,
        fit_sha256=receipt['fit_sha256'], chosen=r7score.as_doc(choice), expected=frontier.apply(curve,*choice),
        caps=c.r7.CAPS, objectives=list(frontier.OBJECTIVES), intercepts=c.INTERCEPTS))
    print('CALIBRATION_SHA256='+pin, flush=True)


def evaluate(curve, boot, selected, sample_selection):
    point = frontier.apply(curve, *selected)[0]
    samples = frontier.apply(boot, *sample_selection)[:,0]
    fixed = frontier.apply(boot, *selected)[:,0]
    finite = np.isfinite(samples[...,0])
    pass_cap = samples[...,0] <= np.array(c.r7.CAPS) + 1e-9
    pairwise = {}
    for key, (a, b) in c.CONTRASTS.items():
        delta = point[:,a]-point[:,b]
        pair_valid = finite[:, :, a] & finite[:, :, b]
        pair_success = pair_valid & pass_cap[:, :, a] & pass_cap[:, :, b]
        pairwise[key] = dict(delta=s.summarize(delta, samples[:,:,a]-samples[:,:,b]),
            fixed_mixture_delta=s.summarize(delta, fixed[:,:,a]-fixed[:,:,b]),
            joint_feasibility=pair_valid.mean(axis=0), joint_cap_fraction=c.r4.divide(pair_success.sum(axis=0), pair_valid.sum(axis=0)))
    return dict(levels=s.summarize(point, samples), fixed_mixture_levels=s.summarize(point, fixed),
        feasibility=finite.mean(axis=0), point_cap_satisfied=(point[...,0] <= np.array(c.r7.CAPS)+1e-9).tolist(),
        cap_fraction=c.r4.divide((finite & pass_cap).sum(axis=0), finite.sum(axis=0)),
        paired=pairwise, chosen=r7score.as_doc((selected[0][0], selected[1][0])))


def nominal(counts, reference, weights):
    numeric = {key:counts[key][:,reference] for key in ('edges','types','classes','matches')}
    metrics = c.r6.metrics(numeric).mean(axis=2)
    point, boot = s.draws(metrics, weights)
    edge_counts = numeric['edges'][:,0,0]
    return dict(levels=s.summarize(point,boot), cells=int(numeric['classes'][:,0,0].sum()),
        stable=int(edge_counts[:,0].sum()), changes=int(edge_counts[:,2].sum()),
        contrasts={name:s.summarize(point[a]-point[b],boot[:,a]-boot[:,b]) for name,(a,b) in c.CONTRASTS.items()})


def timing(counts, weights):
    raw = counts['timing'].mean(axis=3)  # PSG, panel, arm, type, tolerance, offset
    total = counts['timing_support']
    parts = np.stack((raw[..., :2].sum(axis=-1), raw[...,2], raw[...,3:].sum(axis=-1)), axis=-1)
    matched = parts.sum(axis=-1, keepdims=True)
    support = total[..., None, None, None, None]
    field = np.concatenate((parts, support-matched, matched), axis=-1)
    rates = 100*c.r4.divide(field, support)
    point, boot = s.draws(rates, weights)
    recall_gain = rates[...,2,4]-rates[...,0,4]
    gain_point, gain_draws = s.draws(recall_gain, weights)
    return dict(levels=s.summarize(point,boot), delta=s.summarize(point[:,0]-point[:,1],boot[:,:,0]-boot[:,:,1]),
        support=total.sum(axis=0), recordings=(total>0).sum(axis=0),
        exact_to_60_gain=s.summarize(gain_point,gain_draws),
        gain_delta=s.summarize(gain_point[:,0]-gain_point[:,1],gain_draws[:,:,0]-gain_draws[:,:,1]))


def score(args):
    calibration = io.json_checked(args.calibration,args.calibration_sha256)
    c.verify(calibration)
    io.require(calibration['role'] == 'discovery' and calibration['count_receipt_sha256'] == args.discovery_sha256 and
        np.array_equal(calibration['intercepts'], c.INTERCEPTS) and tuple(calibration['caps']) == c.r7.CAPS and
        calibration['objectives'] == list(frontier.OBJECTIVES), 'Choice fixed using initial MGH only')
    frozen = r7score.from_doc(calibration['chosen'])
    rng = np.random.default_rng(c.BOOT_SEED)
    calibration_draws = None
    experiment = {}
    for role in c.ROLES:
        pin = getattr(args,role+'_sha256')
        receipt, counts = load(args.counts,role,pin)
        io.require(receipt['fit_sha256'] == calibration['fit_sha256'], 'Fixed control weights')
        weights = draw_weights(len(receipt['scored']), rng)
        panels = []
        for i, name in enumerate(PANEL_NAMES[role]):
            curve, boot = s.draws(values(counts,i),weights)
            chosen = select(curve)
            chosen_draws = select(boot)
            result = dict(name=name, nominal=nominal(counts,i,weights), policy_curve=curve,
                          within=evaluate(curve,boot,chosen,chosen_draws))
            if role == 'discovery':
                np.testing.assert_array_equal(chosen[0],frozen[0])
                np.testing.assert_allclose(chosen[1],frozen[1],rtol=1e-10,atol=1e-10,equal_nan=True)
                calibration_draws = chosen_draws
            else:
                result['transport'] = evaluate(curve,boot,frozen,calibration_draws)
            panels.append(result)
            print(f'{name}: completed {len(weights):,} policy bootstrap draws', flush=True)
        experiment[role] = dict(panels=panels, timing=timing(counts,weights), count_receipt_sha256=pin)
    pin = save(args.out, dict(cohorts=experiment, fit_sha256=calibration['fit_sha256'], calibration_sha256=args.calibration_sha256,
        bootstrap=c.r7.BOOTSTRAP, bootstrap_seed=c.BOOT_SEED, intercepts=c.INTERCEPTS, caps=c.r7.CAPS,
        nominal_metrics=NOMINAL_METRICS, policy_metrics=c.r7.FRONTIER_METRICS, objectives=list(frontier.OBJECTIVES),
        timing_metrics=TIMING_METRICS, timing_types=('untyped','typed'), tolerances_s=(0,30,60)))
    print('SCORE_SHA256='+pin, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='action',required=True)
    for sub in ('calibrate','score'):
        options = command.add_parser(sub)
        options.add_argument('--counts',type=Path,required=True)
        options.add_argument('--discovery-sha256',required=True)
        options.add_argument('--out',type=Path,required=True)
        if sub == 'score':
            options.add_argument('--holdout-sha256',required=True)
            options.add_argument('--isruc-sha256',required=True)
            options.add_argument('--calibration',type=Path,required=True)
            options.add_argument('--calibration-sha256',required=True)
    args = parser.parse_args()
    (calibrate if args.action == 'calibrate' else score)(args)
