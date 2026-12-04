"""Select on MGH initial only; replay overlap and deadline sensitivity on held-out PSGs."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_deadline_cost_counts as c

io, r10, prior = c.io, c.r10, c.prior
scoring = prior.scoring
EPS = prior.wave.controls.EPS
BASELINE = 'b802bc25e8d44a6de98810b354d213437fb6c0f8f2309ed26de7b2afe85053d8'
METRICS = ('fc', 'ba', 'miss', 'recall30', 'precision30', 'f1_30', 'recall60', 'precision60', 'f1_60',
           'false_cut_h', 'late_h', 'overlap_h', 'other_false_cut_h', 'unmatched_h',
           'overlap_share_of_false_cuts', 'overlap_share_of_late')
METRIC = {m: i for i, m in enumerate(METRICS)}
FC_SETTINGS = ((16., 17.), (17., 18.), (18., 19.))


def values(count, support):
    divide = r10.r4.divide
    stable, fc, ref, miss, pred, exact = np.moveaxis(count[..., :6], -1, 0)
    early = r10.rates(count[..., :11], support[..., None, :])
    late, overlap = np.moveaxis(count[..., -2:], -1, 0)
    exposure, recovered = stable+ref, exact+late

    def recovery(matches):
        return [100*np.where(ref > 0, rate, np.nan) for rate in
                (divide(matches, ref), divide(matches, pred), divide(2*matches, ref+pred))]

    all_rates = np.stack((early[..., 0], early[..., 3], 100*divide(miss, ref),
                          *recovery(exact), *recovery(recovered), 120*divide(fc, exposure),
                          120*divide(late, exposure), 120*divide(overlap, exposure),
                          120*divide(fc-overlap, exposure), 120*divide(pred-recovered, exposure),
                          100*divide(overlap, fc), 100*divide(overlap, late)), axis=-1)
    return divide(np.nansum(all_rates, axis=-2), np.isfinite(all_rates).sum(axis=-2))


def select(first, second, target, cap):
    """Curves use columns cost, unused, exact-correct recall and BA."""
    n = len(first)
    targets, caps = np.broadcast_to(target, (n,)), np.broadcast_to(cap, (n,))
    chosen = np.full((n, 2), -1, dtype=int)
    feasible = np.zeros(n, dtype=int)
    for k, (a, b) in enumerate(zip(first, second)):
        i, j = [np.flatnonzero(np.isfinite(v[:, (0, 2, 3)]).all(axis=1) &
                              (v[:, 0] <= caps[k]+EPS) & (v[:, 3] >= 65.-EPS)) for v in (a, b)]
        cost_gap, ba_gap = (np.abs(a[i, z, None]-b[j, z]) for z in (0, 3))
        x, y = np.nonzero((cost_gap <= 1.+EPS) & (ba_gap <= 1.+EPS))
        feasible[k] = len(x)
        if not len(x):
            continue
        i, j = i[x], j[y]
        distance = np.maximum(np.abs(a[i, 0]-targets[k]), np.abs(b[j, 0]-targets[k]))
        correct = (a[i, 2]+b[j, 2])/2.
        best = np.lexsort((j, i, -correct, ba_gap[x, y], distance))[0]
        chosen[k] = i[best], j[best]
    return chosen, feasible


def interval(x):
    return dict(estimates=scoring.interval(x), draws=np.isfinite(x[1:]).sum(axis=0))


def evaluate(rates, indices, choices, w):
    return np.stack([scoring.evaluate(rates[:, :, arm], choices[:, j], w)
                     for j, arm in enumerate(indices)], axis=2)


def attainment(draws, metric, cap, floor):
    costs, ba = draws[..., metric], draws[..., METRIC['ba']]
    both = (costs <= np.broadcast_to(cap, (len(draws),))[:, None, None]+EPS).all(axis=2)
    both &= (ba >= floor-EPS).all(axis=2)
    matched = both & (np.abs(costs[..., 0]-costs[..., 1]) <= 1.+EPS) & (np.abs(ba[..., 0]-ba[..., 1]) <= 1.+EPS)
    return dict(both_observed=both[0].tolist(), matched_observed=matched[0].tolist(),
                both_draws=both[1:].sum(axis=0), matched_draws=matched[1:].sum(axis=0))


def event_totals(count, arms, rule):
    """Audit numerators and denominators pooled across PSGs and seeds, not macro rates."""
    packed = []
    for a, k in zip(arms, rule):
        if k < 0:
            packed.append(None)
            continue
        total = count[:, :, a, k].sum(axis=(0, 2))
        stable, fc, ref, _, pred, exact = total[:, :6].T
        late, overlap = total[:, -2:].T
        packed.append(dict(eligible_edges=stable+ref, false_cuts=fc, reference_changes=ref,
                           predicted_changes=pred, matches30=exact, matches60=exact+late,
                           late_matches=late, overlap=overlap, unmatched=pred-exact-late))
    return packed


def select_initial(rates, bank, weights):
    """All inputs here are MGH initial quantities; evaluation never enters selection."""
    waves = [scoring.curves(x[:, 0], weights) for x in rates]
    markov = scoring.curves(bank[:, 0, 2][..., [0, 2, 3, 1]], weights)
    u_metrics = (METRIC['unmatched_h'], 2, 3, 1)
    u_curves = [scoring.curves(np.take(bank[:, 0, a], u_metrics, axis=-1), weights) for a in (0, 1)]
    settings = {f'fc{int(target)}': ((0, 1), 'fc', target, cap, *select(*waves, target, cap))
                for target, cap in FC_SETTINGS}
    baseline = settings['fc17'][4]
    pos = np.arange(len(weights))
    cap_u = np.where((baseline >= 0).all(axis=1),
                     np.maximum(u_curves[0][pos, baseline[:, 0], 0], u_curves[1][pos, baseline[:, 1], 0]), np.nan)
    settings['unmatched'] = ((0, 1), 'unmatched_h', cap_u, cap_u, *select(*u_curves, cap_u, cap_u))
    settings['markov'] = ((0, 2), 'fc', 17., 18., *select(waves[0], markov, 17., 18.))
    return settings


def summarize(args):
    io.require(not args.out.exists(), 'Choose a new summary path')
    issued, original_rates, weights, original_rules, _ = prior.issued_design(args)
    previous = io.json_checked(args.baseline_report, BASELINE)
    pins, banks, raw_support, raw = {}, {}, {}, {}
    for role in c.inputs.ROLES:
        source = args.cost_counts/f'{role}.npz'
        receipt = io.json_checked(source.with_suffix('.json'))
        io.require(receipt['role'] == role and receipt['bank_sha256'] == io.file_sha(source) and
                   receipt['code_sha256'] == io.file_sha(Path(c.__file__)) and
                   receipt['protocol_sha256'] == io.file_sha(c.PLAN) and
                   receipt['original_waveform_bank_receipt'] == issued['inputs'][role] and
                   receipt['original_timing_receipt'] == previous['timing_count_receipts'].get(role) and
                   receipt['markov_fit'] == c.MARKOV_FIT and receipt['arms'] == list(c.ARMS) and
                   receipt['columns'] == list(c.COLUMNS), 'Authenticated new deadline bank')
        with np.load(source, allow_pickle=False) as data:
            count, support = data['counts'], data['support']
        n_ref = len(c.inputs.PANELS[role])
        io.require(count.shape == (len(weights[role][0]), n_ref, 3, 81, 4, len(c.COLUMNS)) and
                   support.shape == (len(count), n_ref, 5), 'Cohort shape')
        banks[role] = values(count, support)
        raw[role] = count
        stable = count[:, :, 0, 0, 0, 0]
        changes = count[:, :, 0, 0, 0, 2]
        raw_support[role] = dict(psgs=len(count), reference_changes=changes.sum(axis=0),
                                 eligible_edges=(stable+changes).sum(axis=0))
        for a in range(2):
            np.testing.assert_allclose(np.take(banks[role][:, :, a], [0, 2, 3, 1], axis=-1),
                                       original_rates[role][a][..., :4], atol=1e-10, rtol=0)
        pins[role] = io.file_sha(source.with_suffix('.json'))
    w_cal = weights['discovery']
    settings = select_initial(original_rates['discovery'], banks['discovery'], w_cal)
    np.testing.assert_array_equal(settings['fc17'][4], original_rules)

    result = {}
    timing_keys = [METRIC[m] for m in ('recall30', 'precision30', 'f1_30', 'recall60', 'precision60', 'f1_60')]
    for label, (arms, cost, target, cap, rule, feasible) in settings.items():
        cost_ix = METRIC[cost]
        w_draws = len(w_cal)-1
        calibrated = evaluate(banks['discovery'], arms, rule, w_cal)
        fit_draws = int((rule[1:] >= 0).all(axis=1).sum())
        fixed_cap = float(np.asarray(cap).flat[0])
        calibration = dict(indices=rule[0], fitted_draws=fit_draws, feasible_pairs=feasible[0],
                           target=float(np.asarray(target).flat[0]), cap=fixed_cap, cost=cost,
                           absolute=interval(calibrated),
                           rule_counts=[np.bincount(rule[1:, j]+1, minlength=82) for j in range(2)])
        print(f'{label}: selected={rule[0].tolist()}, fitted={fit_draws}/{w_draws}, cap={fixed_cap:.3f}', flush=True)
        evaluation = {}
        for role in prior.ROLES:
            w = weights[role]
            default = evaluate(banks[role], arms, np.zeros_like(rule), w)
            fixed = evaluate(banks[role], arms, np.broadcast_to(rule[0], rule.shape), w)
            reselected = evaluate(banks[role], arms, rule, w)
            floor = scoring.FLOORS[role]
            sequences = dict(default=default, fixed=fixed, reselected=reselected)
            estimates = {k: dict(arms=interval(x), difference=interval(x[:, :, 0]-x[:, :, 1]))
                         for k, x in sequences.items()}
            changes = {k: dict(arms=interval(x-default), difference=interval((x-default)[:, :, 0]-(x-default)[:, :, 1]))
                       for k, x in sequences.items() if k != 'default'}
            achieved = dict(fixed=attainment(fixed, cost_ix, fixed_cap, floor),
                            reselected=attainment(reselected, cost_ix, cap, floor))
            if label == 'fc17':
                reference = previous['results'][role]
                n_ref = len(c.inputs.PANELS[role])
                for name, x in sequences.items():
                    compact = x[..., timing_keys].reshape(len(x), n_ref, 2, 2, 3)
                    old = reference['timing'][name]
                    np.testing.assert_allclose(scoring.interval(compact), old['absolute']['estimates'][:n_ref], atol=1e-10, rtol=0)
                    np.testing.assert_allclose(scoring.interval(compact[:, :, 0]-compact[:, :, 1]),
                                               old['A_minus_D']['estimates'][:n_ref], atol=1e-10, rtol=0)
                reference = reference['operating_points']['calibrated']['attainment']
                np.testing.assert_array_equal(achieved['reselected']['both_draws'], reference['both_compliant'])
                np.testing.assert_array_equal(achieved['reselected']['matched_draws'], reference['both_compliant_matched'])
            totals = dict(default=event_totals(raw[role], arms, (0, 0)), fixed=event_totals(raw[role], arms, rule[0]))
            evaluation[role] = dict(estimates=estimates, changes=changes, attainment=achieved, event_totals=totals)
        result[label] = dict(arms=[c.ARMS[a] for a in arms], calibration=calibration, evaluation=evaluation)
    payload = dict(protocol_sha256=io.file_sha(c.PLAN), code_sha256=io.file_sha(Path(__file__)),
                   baseline_sha256=BASELINE, count_receipts=pins, seed=prior.wave.BOOT_SEED,
                   repeats=scoring.REPLICATES, panels=c.inputs.PANELS, support=raw_support,
                   metrics=METRICS, settings=result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('OPERATING_SENSITIVITY_SHA256='+io.json_atomic(args.out, prior.prior.clock.timing_score.r3.finite(payload)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('evidence', 'counts', 'waveform-report', 'cost-counts', 'baseline-report', 'out'):
        parser.add_argument('--'+arg, required=True, type=Path)
    summarize(parser.parse_args())
