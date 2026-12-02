"""Evaluate constrained causal policies, resampling selection and local calibration."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from scripts import sit_bspc_round4_score as stats
from scripts import sit_bspc_round7_frontier as c_frontier
from scripts import sit_bspc_round10_core as c

io = c.io
CAPS = (18., 21., 24.)
GUARDS = (18., 16., 14.)
BOUNDS = ('none', 'rel1', 'rel2', 'rel5', 'abs50', 'abs55', 'abs60', 'abs65', 'abs70')
OBJECTIVES = {'min_miss': (1, 1), 'max_correct': (2, -1), 'max_ba': (3, -1)}
MODES = ('rule', 'mix')
MAIN_CONTRASTS = (('adjacent', 'fitted_current'), ('adjacent', 'smooth_a'),
                  ('displaced', 'smooth_d'), ('adjacent', 'displaced'))
PANELS = {'discovery': ('MGH initial',), 'holdout': ('MGH verification',), 'isruc': ('ISRUC-I R1', 'ISRUC-I R2')}
GRID = np.arange(5., 40.5, .5)
BOOT_MAIN, BOOT_DEFAULT = 1000, 10000
TOL = 2e-7


def average(values, axis):
    return c.r4.divide(np.nansum(values, axis=axis), np.isfinite(values).sum(axis=axis))


def pack(values):
    return np.where(np.isfinite(values), values, None).tolist()


def ba_threshold(curve, arm, bound):
    if bound == 'none':
        return None
    if bound.startswith('abs'):
        return float(bound[3:])
    return float(curve[c.default(arm), 3] - float(bound[3:]))


def select(curve, indices, cap, ba_floor, objective, mode):
    """A whole-record policy, or a sparse convex combination of policy metrics."""
    column, sign = OBJECTIVES[objective]
    columns = (0, column) if ba_floor is None else (0, column, 3)
    indices = indices[np.isfinite(curve[indices][:, columns]).all(axis=1)]
    if not len(indices):
        return None
    candidates = curve[indices]
    cuts, utility = candidates[:, 0], candidates[:, column]*sign
    feasible = cuts <= cap+TOL
    if ba_floor is not None:
        feasible &= candidates[:, 3] >= ba_floor-TOL
    if mode == 'rule':
        legal = np.flatnonzero(feasible)
        if not len(legal):
            return None
        order = np.lexsort((indices[legal], cuts[legal], utility[legal]))
        return np.array([indices[legal[order[0]]]]), np.array([1.])
    if np.min(cuts) > cap+TOL:
        return None
    if ba_floor is not None:
        best_ba = single_constraint(curve, indices, cap, 'max_ba')
        if best_ba is None or apply(curve, best_ba)[3] < ba_floor-1e-8:
            return None
        if objective == 'max_ba':
            return best_ba
    optimum = single_constraint(curve, indices, cap, objective)
    if ba_floor is None or (optimum is not None and apply(curve, optimum)[3] >= ba_floor-1e-8):
        return optimum
    constrained = np.stack((cuts-cap, ba_floor-candidates[:,3]))
    options = {'primal_feasibility_tolerance': 1e-8, 'dual_feasibility_tolerance': 1e-8}
    for method, presolve in (('highs-ds', True), ('highs-ds', False), ('highs-ipm', False)):
        fit = linprog(utility-utility.min(), A_ub=constrained, b_ub=[0., 0.],
                      A_eq=np.ones((1,len(indices))), b_eq=[1.], method=method,
                      options=dict(options, presolve=presolve))
        if fit.success:
            active = np.flatnonzero(fit.x > 1e-10)
            weights = fit.x[active]/fit.x[active].sum()
            if len(active) <= 3 and np.all(constrained[:, active] @ weights <= TOL):
                return indices[active], weights
    raise ValueError(f'LP solver failed for {objective} at FC={cap}, BA={ba_floor}: {fit.message}')


def single_constraint(curve, indices, cap, objective):
    if objective == 'max_ba':
        hull, upper = hull_ba(curve, indices, cap)
    else:
        hull, upper = c_frontier.choose(curve, indices, objective, (cap,))
    first, second = hull[0]
    weight = upper[0]
    if first < 0:
        return None
    if first == second or weight <= 1e-10:
        return np.array([first]), np.array([1.])
    return np.array([first, second]), np.array([1-weight, weight])


def hull_ba(curve, indices, cap):
    # The hull utility enters through the correct-pair column.
    surrogate = curve.copy()
    surrogate[:, 2] = curve[:, 3]
    return c_frontier.choose(surrogate, indices, 'max_correct', (cap,))


def apply(values, selection):
    if selection is None:
        return np.full((*values.shape[:-2], values.shape[-1]), np.nan)
    indices, weights = selection
    return np.sum(values[..., indices, :] * weights[:,None], axis=-2)


def entry(arm, selected, evaluation, reference, floor):
    value = apply(evaluation, selected)
    return dict(available=selected is not None, metrics=pack(value), ba_change=pack(value[3]-reference),
                fitting_ba_floor=floor, evaluation_default_ba=float(reference),
                policies=[] if selected is None else [dict(index=int(i), probability=float(w), rule=c.describe(arm, i))
                                                      for i, w in zip(*selected)])


def table(curve, arm, family):
    indices = c.ranges(arm, family)
    rows = []
    for cap in CAPS:
        for bound in BOUNDS:
            floor = ba_threshold(curve, arm, bound)
            for objective in OBJECTIVES:
                for mode in MODES:
                    selected = select(curve, indices, cap, floor, objective, mode)
                    rows.append(dict(cap=cap, bound=bound, objective=objective, mode=mode,
                                     **entry(arm, selected, curve, curve[c.default(arm),3], floor)))
    return rows


def envelopes(curve, arm):
    indices = c.ranges(arm, 'normalized')
    fits = {}
    for bound in ('none', 'rel2', 'abs50', 'abs55', 'abs65', 'abs70'):
        floor = ba_threshold(curve, arm, bound)
        for objective in ('min_miss', 'max_correct', 'max_ba'):
            if objective == 'max_ba' and bound != 'none':
                continue
            for mode in MODES:
                fits[f'{bound}/{objective}/{mode}'] = [pack(apply(curve, select(curve, indices, cap, floor, objective, mode)))
                                                        for cap in GRID]
    return fits


def bootstrap_weights(size, repeats, seed):
    return np.random.default_rng(seed).multinomial(size, np.full(size, 1/size), size=repeats).astype(float)


def reselect(arm, values, weights):
    ids = c.ranges(arm, 'normalized')
    arm_curve, boot = stats.draws(values, weights)
    results = np.full((len(weights), 2, len(c.METRICS)), np.nan)
    for i, curve in enumerate(boot):
        floor = ba_threshold(curve, arm, 'rel2')
        for mode, decision in enumerate(MODES):
            selected = select(curve, ids, 18., floor, 'min_miss', decision)
            results[i, mode] = apply(curve, selected)
    point = np.stack([apply(arm_curve, select(arm_curve, ids, 18., ba_threshold(arm_curve, arm, 'rel2'), 'min_miss', mode))
                      for mode in MODES])
    return point, results


def report_joint(point, boot):
    count = np.isfinite(boot[..., 1]).sum(axis=0)
    return dict(intervals=pack(stats.summarize(point, boot)), feasible_draws=count.tolist(),
                feasible_fraction=(count/len(boot)).tolist())


def report_bootstrap(values, seeded):
    size = len(next(iter(values.values())))
    w_def = bootstrap_weights(size, BOOT_DEFAULT, 20261228)
    w_joint = bootstrap_weights(size, BOOT_MAIN, 20261227)
    required = tuple(dict.fromkeys(a for pair in MAIN_CONTRASTS for a in pair))
    defaults = {arm: val[:, c.default(arm)] for arm, val in values.items()}
    output = dict(defaults={arm: pack(stats.summarize_record(val, w_def)) for arm, val in defaults.items()},
                  default_contrasts={f'{a}-{b}': pack(stats.summarize_record(defaults[a]-defaults[b], w_def))
                                     for a, b in MAIN_CONTRASTS}, joint={}, joint_contrasts={}, seed={})
    draws = {a: reselect(a, values[a], w_joint) for a in required}
    for arm, (point, boot) in draws.items():
        output['joint'][arm] = report_joint(point, boot)
        per_seed = average(seeded[arm], 0).transpose(1, 0, 2)
        output['seed'][arm] = dict(default=pack(per_seed[:, c.default(arm), :]),
                                  joint=[pack(apply(curve, select(curve, c.ranges(arm,'normalized'),18.,
                                      ba_threshold(curve, arm, 'rel2'), 'min_miss', 'mix'))) for curve in per_seed])
    for a, b in MAIN_CONTRASTS:
        p0, s0 = draws[a]
        p1, s1 = draws[b]
        output['joint_contrasts'][f'{a}-{b}'] = report_joint(p0-p1, s0-s1)
    return output


def transport(calibration, evaluation, arm):
    baseline = evaluation[c.default(arm), 3]
    floor = ba_threshold(calibration, arm, 'rel2')
    indices = c.ranges(arm, 'normalized')
    return [dict(calibration_cap=cap, mode=mode,
                 **entry(arm, select(calibration, indices, cap, floor, 'min_miss', mode), evaluation, baseline, floor))
            for cap in GUARDS for mode in MODES]


def folds(subjects):
    order = sorted(range(len(subjects)), key=lambda i:hashlib.sha256(('BSPC-R10-fold:'+str(int(subjects[i]))).encode('ascii')).digest())
    assign = np.empty(len(subjects), dtype=np.int8)
    assign[order] = np.arange(len(subjects)) % 5
    return assign


def crossfit(values, subjects):
    assignment = folds(subjects)
    out = dict(folds=dict(zip(subjects, assignment.astype(int).tolist())), arms={})
    defaults = {arm: values[arm][:, :, c.default(arm), 3] for arm in c.ARMS}
    w = bootstrap_weights(len(subjects), BOOT_DEFAULT, 20261228)
    for arm, val in values.items():
        indices = c.ranges(arm, 'normalized')
        results = []
        for cap in GUARDS:
            for mode in MODES:
                fitted = np.full((len(subjects), val.shape[1], len(c.METRICS)), np.nan)
                chosen = []
                covered = 0
                for fold in range(5):
                    test = assignment == fold
                    calibration = average(val[~test, 0], 0)
                    floor = ba_threshold(calibration, arm, 'rel2')
                    choice = select(calibration, indices, cap, floor, 'min_miss', mode)
                    held_out = average(val[test], 0)
                    chosen.append(dict(fold=fold, train=int((~test).sum()), test=int(test.sum()),
                                       calibration=entry(arm, choice, calibration, calibration[c.default(arm), 3], floor),
                                       held_out=[entry(arm, choice, curve, curve[c.default(arm),3], floor) for curve in held_out]))
                    if choice is not None:
                        fitted[test] = apply(val[test], choice)
                        covered += int(test.sum())
                has_all = covered == len(subjects)
                if not has_all:
                    fitted[:] = np.nan
                change = fitted[..., 3]-defaults[arm]
                results.append(dict(calibration_cap=cap, mode=mode, covered=covered, fold_choices=chosen,
                                    metrics=pack(stats.summarize_record(fitted,w)), ba_change=pack(stats.summarize_record(change,w))))
        out['arms'][arm] = results
    return out


def load(root, role):
    path, record = root/f'{role}.npz', root/f'{role}.json'
    receipt = io.json_checked(record)
    io.require(receipt['protocol_sha256'] == c.PIN and receipt['role'] == role and
               receipt['code_sha256'] == c.binding()['code_sha256'] and
               io.file_sha(path) == receipt['bank_sha256'], 'Verified policy counts')
    with np.load(path, allow_pickle=False) as archive:
        support = archive['stage_support']
        return receipt, {arm:c.rates(archive[arm],support) for arm in c.ARMS}, io.file_sha(record)


def run(args):
    io.require(not args.out.exists(), 'Preserve previous score')
    output = dict(c.binding(), metrics=list(c.METRICS), policy_modes=list(MODES), envelope_caps=GRID.tolist(),
                  panels={}, input_counts={}, score_code_sha256=io.file_sha(Path(__file__)), boot_main=BOOT_MAIN,
                  boot_default=BOOT_DEFAULT, candidate_counts={arm:len(c.ranges(arm, 'normalized')) for arm in c.ARMS})
    total = {}
    reference_names = None
    for role in c.ROLES:
        receipt, bank, pin = load(args.counts, role)
        output['input_counts'][role] = pin
        if role == 'isruc':
            reference_names = receipt['scored']
        total[role] = {arm:average(v, -2) for arm, v in bank.items()}
        for ref, label in enumerate(PANELS[role]):
            seeded = {arm:v[:, ref] for arm, v in bank.items()}
            vals = {arm:v[:, ref] for arm, v in total[role].items()}
            rates = {arm:average(v, 0) for arm, v in vals.items()}
            rows = {arm:dict(default=pack(curve[c.default(arm)]), curve=pack(curve),
                             normalized=table(curve, arm, 'normalized'), frontier=envelopes(curve, arm))
                    for arm,curve in rates.items()}
            for arm in c.previous.ARMS:
                rows[arm]['legacy'] = table(rates[arm], arm, 'legacy')
            if role != 'discovery':
                for arm in c.ARMS:
                    rows[arm]['transport'] = transport(average(total['discovery'][arm][:,0],0), rates[arm], arm)
            output['panels'][label] = dict(psgs=len(receipt['scored']), arms=rows)
            if role != 'discovery':
                output['panels'][label]['bootstrap'] = report_bootstrap(vals, seeded)
            print(f'{label}: {len(receipt["scored"])} PSGs, policy optimizations complete', flush=True)
    output['isruc_crossfit'] = crossfit(total['isruc'], reference_names)
    print('ROUND10_POLICY_SCORE_SHA256='+io.json_atomic(args.out, output), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
