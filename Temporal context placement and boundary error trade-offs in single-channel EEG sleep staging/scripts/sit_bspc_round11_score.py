"""Evaluate joint constraints, repeated rule selection and held-out stage outcomes."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round10_score as r10
from scripts import sit_bspc_round11_core as c

io, stats = c.io, r10.stats
REPLICATES = 1000
CAPS = (16., 18.)
FLOORS = {'discovery':65., 'holdout':65., 'isruc':55.}
LOCAL_SETTINGS = ((16., 'common'), (18., 'common'), (16., 'relative'), (18., 'relative'))


def weights(n, rng, repeats=REPLICATES):
    return np.vstack((np.ones(n), rng.multinomial(n, np.full(n,1/n), size=repeats))).astype(np.float64)


def stratified(folds, rng, repeats=REPLICATES):
    result = np.empty((repeats+1, len(folds)), dtype=np.float64)
    for fold in np.unique(folds):
        mask = folds == fold
        result[:, mask] = weights(mask.sum(), rng, repeats)
    return result


def curves(values, samples):
    """Average PSG-level rates for every candidate in each resampled cohort."""
    flat = np.ascontiguousarray(values[..., :4]).reshape(len(values), -1)
    finite = np.isfinite(flat)
    if finite.all():
        output = (samples @ flat)/samples.sum(axis=1, keepdims=True)
    else:
        output = c.r10.r4.divide(samples @ np.where(finite, flat, 0.), samples @ finite.astype(float))
    return output.reshape(len(samples), -1, 4)


def select(curve, cap, floor, subset=None, objective='min_miss'):
    """Choose among deterministic rules, retaining -1 for an infeasible draw."""
    idx = np.arange(curve.shape[1]) if subset is None else subset
    fc, miss, pair, ba = np.moveaxis(curve[:,idx], -1, 0)
    util = miss if objective == 'min_miss' else -pair
    lower = np.asarray(floor)[..., None]
    feasible = np.isfinite(util) & (fc <= cap+r10.TOL) & (ba >= lower-r10.TOL)
    best = np.min(np.where(feasible, util, np.inf), axis=1, keepdims=True)
    tied = feasible & (util == best)
    best_fc = np.min(np.where(tied, fc, np.inf), axis=1, keepdims=True)
    chosen = idx[np.argmax(tied & (fc == best_fc), axis=1)]
    return np.where(feasible.any(axis=1), chosen, -1)


def weighted_selected(values, choices, samples):
    """Weighted numerators and supports, so fold aggregates retain PSG weights."""
    candidates = np.transpose(values, (2,0,1,3))
    shape = (len(samples), values.shape[1], values.shape[-1])
    numerator, denominator = np.empty(shape), np.empty(shape)
    for start in range(0, len(samples), 32):
        end = min(start+32, len(samples))
        matched = candidates[choices[start:end].clip(min=0)]
        mask = np.isfinite(matched) & (choices[start:end,None,None,None] >= 0)
        count = samples[start:end,:,None,None]
        numerator[start:end] = np.sum(count*np.where(mask, matched, 0.), axis=1)
        denominator[start:end] = np.sum(count*mask, axis=1)
    return numerator, denominator


def evaluate(values, choices, samples):
    return c.r10.r4.divide(*weighted_selected(values, choices, samples))


def crossfit(values, assignment, samples, settings=LOCAL_SETTINGS):
    """R1 selects each fold's rule using weights only from its complement."""
    result = {}
    n_ref, n_metrics = values.shape[1], values.shape[-1]
    shape = (len(samples), n_ref, n_metrics)
    for cap,bound in settings:
        result[(cap,bound)] = dict(total=np.zeros(shape), support=np.zeros(shape), valid=np.ones(len(samples), dtype=bool),
                                    fixed_total=np.zeros(shape), fixed_support=np.zeros(shape),
                                    ids=[], calibration=[], held=[], size=[])
    for fold in np.unique(assignment):
        test = assignment == fold
        train = ~test
        summary = curves(values[train,0], samples[:,train])
        for (cap,bound), out in result.items():
            floor = 55. if bound == 'common' else summary[:,0,3]-2.
            choice = select(summary, cap, floor)
            numerator, denominator = weighted_selected(values[test], choice, samples[:,test])
            fixed_num, fixed_den = weighted_selected(values[test], np.full_like(choice,choice[0]), samples[:,test])
            out['total'] += numerator
            out['support'] += denominator
            out['fixed_total'] += fixed_num
            out['fixed_support'] += fixed_den
            out['valid'] &= choice >= 0
            out['ids'].append(choice)
            out['calibration'].append(summary[0, choice[0]].copy() if choice[0] >= 0 else np.full(4,np.nan))
            out['held'].append(c.r10.r4.divide(numerator[0], denominator[0]))
            out['size'].append(int(test.sum()))
    for out in result.values():
        out['values'] = c.r10.r4.divide(out.pop('total'), out.pop('support'))
        out['fixed'] = c.r10.r4.divide(out.pop('fixed_total'), out.pop('fixed_support'))
        out['values'][~out['valid']] = np.nan
        if not out['valid'][0]:
            out['fixed'][:] = np.nan
    return result


def interval(values):
    return r10.pack(stats.summarize(values[0],values[1:]))


def compliant(values, floor):
    return (values[...,0] <= 18.+r10.TOL) & (values[...,3] >= floor-r10.TOL)


def summarize(values, floor, fixed=None):
    defined = np.isfinite(values[1:,...,:4]).all(axis=-1)
    met = compliant(values, floor)
    result = dict(estimates=interval(values), qualifying_draws=defined.sum(axis=0).tolist(),
                  compliant_draws=met[1:].sum(axis=0).tolist(), compliant_observed=met[0].tolist())
    if fixed is not None:
        result['fixed_intervals'] = interval(fixed)
        result['fixed_compliant_draws'] = compliant(fixed, floor)[1:].sum(axis=0).tolist()
    return result


def paired(a, b):
    change = a-b
    result = dict(contrasts=interval(change), qualifying_draws=np.isfinite(change[1:,...,:4]).all(axis=-1).sum(axis=0).tolist())
    return result


def sensitivity(curve, arm):
    out = []
    for cap in (16.,18.,21.):
        for floor in (50.,55.,60.,65.,70.,'relative'):
            lower = curve[0,3]-2 if floor == 'relative' else floor
            modes = (('expanded_miss',None,'min_miss'), ('expanded_pair',None,'max_correct'),
                     ('single_class',c.subset_indices(arm),'min_miss'))
            for family, subset, objective in modes:
                idx = select(curve[None],cap,lower,subset,objective)[0]
                out.append(dict(cap=cap, floor=floor, absolute_floor=float(lower), mode=family, id=int(idx),
                                rates=r10.pack(curve[idx] if idx>=0 else np.full(4,np.nan))))
    return out


def local_summary(arm, results):
    out = {}
    for (cap,bound), values in results.items():
        folds = []
        for i, ids in enumerate(values['ids']):
            rule = None if ids[0] < 0 else c.describe(arm,ids[0])
            choices, frequencies = np.unique(ids[1:], return_counts=True)
            folds.append(dict(fold=i, test=values['size'][i], rule=rule, calibration=r10.pack(values['calibration'][i]),
                              held=r10.pack(values['held'][i]), selected=list(zip(choices.tolist(),frequencies.tolist()))))
        app = summarize(values['values'], 55., values['fixed'])
        out[f'{cap:g}/{bound}'] = dict(app, folds=folds, coverage=sum(x['test'] for x in folds if x['rule'] is not None))
    return out


def load_receipts(root, fit_sha):
    receipts, digests = {}, {}
    for role in c.r10.ROLES:
        slip = root/f'{role}.json'
        receipt = io.json_checked(slip)
        io.require(receipt['core_sha256'] == c.binding()['core_sha256'] and receipt['protocol_sha256'] == c.PIN and
                   receipt['role'] == role and receipt['fit_sha256'] == fit_sha and
                   io.file_sha(slip.with_suffix('.npz')) == receipt['bank_sha256'], f'Verified count bank for {role}')
        receipts[role], digests[role] = receipt, io.file_sha(slip)
    return receipts,digests


def analysis(args):
    io.require(not args.out.exists(), 'New score output required')
    receipts, digests = load_receipts(args.counts, args.fit_sha256)
    assignment = r10.folds(receipts['isruc']['scored'])
    local_draws = stratified(assignment, np.random.default_rng(20261229))
    rng = np.random.default_rng(20261230)
    cohorts = {role:weights(len(receipts[role]['scored']),rng) for role in c.r10.ROLES}
    within = {role:{ref:{} for ref in r10.PANELS[role]} for role in cohorts}
    transport = {role:{f'{cap:g}':{} for cap in CAPS} for role in ('holdout','isruc')}
    local = {f'{cap:g}/{bound}':{} for cap,bound in LOCAL_SETTINGS}
    result = dict(c.binding(), input_counts=digests, fit_sha256=args.fit_sha256, metrics=c.PANELS,
                  score_sha256=io.file_sha(Path(__file__)), replicates=REPLICATES,
                  fold_assignments=dict(zip(receipts['isruc']['scored'],assignment.tolist())), arms={})
    for arm in c.ARMS:
        panel_bank, seed_summary = {}, {}
        for role, samples in cohorts.items():
            with np.load(args.counts/f'{role}.npz', allow_pickle=False) as bank:
                seeds = c.rates(bank[arm], bank['support'])
            panel_bank[role] = r10.average(seeds, -2)
            local_seed = []
            within_seed = []
            for seed in range(len(c.r10.r5.SEEDS)):
                val = seeds[:,:,:,seed]
                obtained = []
                for j in range(val.shape[1]):
                    curve = curves(val[:,j],samples[:1])
                    idx = select(curve,18.,FLOORS[role])
                    got = evaluate(val[:,j:j+1],idx,samples[:1])[0,0,:4]
                    obtained.append(dict(id=int(idx[0]), rates=r10.pack(got)))
                within_seed.append(obtained)
                if role == 'isruc':
                    refit = crossfit(val, assignment, local_draws[:1], ((16.,'common'),))[(16.,'common')]
                    local_seed.append(dict(rates=r10.pack(refit['values'][0,:,:4]),
                                           fold_ids=[int(x[0]) for x in refit['ids']]))
            seed_summary[role] = dict(within=within_seed, local=local_seed)
        del seeds
        details = dict(within={}, transport={}, seed=seed_summary)
        for role, values in panel_bank.items():
            samples = cohorts[role]
            for j,ref in enumerate(r10.PANELS[role]):
                curve = curves(values[:,j], samples)
                selected = select(curve,18.,FLOORS[role])
                obtained = evaluate(values[:,j:j+1], selected, samples)[:,0]
                within[role][ref][arm] = obtained
                rule = None if selected[0] < 0 else c.describe(arm, selected[0])
                choices,freq = np.unique(selected[1:],return_counts=True)
                default = evaluate(values[:,j:j+1], np.zeros(len(samples),dtype=int), samples)[:,0]
                details['within'][ref] = dict(summarize(obtained,FLOORS[role]), rule=rule, default=interval(default),
                                              selection_counts=list(zip(choices.tolist(),freq.tolist())),
                                              sensitivity=sensitivity(curve[0],arm))
        choices0 = curves(panel_bank['discovery'][:,0],cohorts['discovery'])
        for cap in CAPS:
            selected = select(choices0,cap,65.)
            rule = None if selected[0] < 0 else c.describe(arm,selected[0])
            for role in ('holdout','isruc'):
                obtained = evaluate(panel_bank[role],selected,cohorts[role])
                fixed = evaluate(panel_bank[role],np.full_like(selected,selected[0]),cohorts[role])
                transport[role][f'{cap:g}'][arm] = obtained
                details['transport'][f'{role}/{cap:g}'] = dict(summarize(obtained,FLOORS[role],fixed), rule=rule)
        fitted = crossfit(panel_bank['isruc'], assignment, local_draws)
        details['local'] = local_summary(arm, fitted)
        for (cap,bound), values in fitted.items():
            local[f'{cap:g}/{bound}'][arm] = values['values']
        result['arms'][arm] = details
        print(f'{arm} complete across {sum(len(x) for x in cohorts.values())-3} resampled cohorts and {REPLICATES} repeated fold sets', flush=True)
    def compare(values):
        return {f'{a}-{b}':paired(values[a],values[b]) for a,b in c.CONTRASTS}
    result['contrasts'] = dict(within={ref:compare(arms) for item in within.values() for ref,arms in item.items()},
                               transport={f'{role}/{cap}':compare(arms) for role,x in transport.items() for cap,arms in x.items()},
                               local={key:compare(arms) for key,arms in local.items()})
    print('ROUND11_SCORE_SHA256='+io.json_atomic(args.out, result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('counts','out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--fit-sha256', required=True)
    analysis(parser.parse_args())
