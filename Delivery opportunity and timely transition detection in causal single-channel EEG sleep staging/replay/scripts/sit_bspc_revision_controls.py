"""Audit phase-balanced EEG boundaries and transport calibration-matched policies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PLAN = Path('decisions/SIT_BSPC_revision_controls_20261203.md')
PLAN_SHA = '0ea00a4752fe2e016b4609fd3f38386e7666afd12a105c9ede8ccb81a7345046'
SCHEDULE_SCORE = '2a357138e74d4c9807c2d30efd466db8a8cde756ede905d5848ccfdc041beab7'
EVENTS = ('false_cut', 'miss', 'wrong_pair', 'correct_pair')
METRICS = (*EVENTS, 'typed_f1', 'ba', 'recall_N1')
CAP, TARGET, GAP = 18., 17., 1.
EPS = 1e-10


def edge_partition(g, d, right, before, after):
    """Return double disagreements, rates' event counts, and phase counts."""
    left = right - 1
    different = g != d
    both = different[..., left] & different[..., right]
    change = before != after
    pairs = ((g, g), (d, d), (g, d), (d, g))
    phase = []
    for first, second in pairs:
        prediction_left, prediction_right = first[..., left], second[..., right]
        cut = prediction_left != prediction_right
        correct = change & (prediction_left == before) & (prediction_right == after)
        phase.append(np.stack((cut & ~change, ~cut & change, cut & change & ~correct, correct), axis=-1))
    phase = np.stack(phase)
    fixed = phase[0].astype(np.int32) + phase[1]
    alternating = phase[2].astype(np.int32) + phase[3]
    np.testing.assert_array_equal(fixed[~both], alternating[~both])
    support = np.stack(((both & ~change).sum(axis=-1), (both & change).sum(axis=-1)), axis=-1)
    inside = np.stack([np.sum(v * both[..., None], axis=-2) for v in (fixed, alternating)])
    return support, inside, phase.sum(axis=-2)


def verified_inputs(schedules, evidence, run, role, issued):
    """Authenticate the schedule bank and its original layout and policy inputs."""
    io = schedules.io
    _, policy, names, layout_pin, policy_pin = schedules.count_inputs(evidence, role)
    stem = run/'schedule_counts'/role
    receipt = io.json_checked(stem.with_suffix('.json'), issued['input_counts'][role])
    io.require(receipt['scored'] == names and receipt['role'] == role and
               receipt['original_layout_counts_sha256'] == layout_pin and
               receipt['original_policy_counts_sha256'] == policy_pin and
               io.file_sha(stem.with_suffix('.npz')) == receipt['bank_sha256'], 'Issued schedule bank provenance')
    return names, policy, stem.with_suffix('.npz')


def event_counts(raw):
    return np.stack((raw[..., 1], raw[..., 3], raw[..., 2]-raw[..., 3]-raw[..., 5], raw[..., 5]), axis=-1)


def measure_row(schedules, cohort, name, heads, expected, support):
    refs, ids, axis, posterior, _ = cohort.one(name)
    r10, r11 = schedules.r10, schedules.r11
    calls = {layout: r10.intercepts(r10.normalize(schedules.frozen_logits(ids, axis, posterior, heads, layout)),
                                    r11.OFFSETS[:1])[0] for layout in 'GD'}
    row = []
    for j, ctx in enumerate(r11.contexts(axis, refs)):
        np.testing.assert_array_equal(ctx[-1], support[j])
        right, before, after, *_ = ctx[0]
        double, inside, edge_phases = edge_partition(calls['G'], calls['D'], right, before, after)
        orders = schedules.ORDERS['fixed'] + schedules.ORDERS['alternating']
        count = np.stack([r11.count(ctx, schedules.scheduled(axis, calls, order)) for order in orders])
        np.testing.assert_array_equal(count[:2].sum(axis=0), expected[0][j])
        np.testing.assert_array_equal(count[2:].sum(axis=0), expected[1][j])
        np.testing.assert_array_equal(edge_phases[:2], event_counts(count[:2]))
        np.testing.assert_array_equal(edge_phases[2:].sum(axis=0), event_counts(count[2:].sum(axis=0)))
        np.testing.assert_array_equal(inside[0]-inside[1], event_counts(expected[0][j])-event_counts(expected[1][j]))
        stable_change = count[0][:, [0, 2]]
        divide = r10.r4.divide
        support_by_event = np.concatenate((double[..., :1], np.repeat(double[..., 1:], 3, axis=-1)), axis=-1)
        inside_rates = 100*divide(inside, 2*support_by_event)
        phases = [r11.rates(phase[None, None, ...], support[j:j+1])[0, 0] for phase in count]
        row.append((100*divide(double, stable_change), inside_rates, phases))
    return tuple(np.stack(x) for x in zip(*row))


def verify_edges(args):
    from scripts import sit_bspc_round13_schedules as schedules

    io, r11 = schedules.io, schedules.r11
    io.require(io.file_sha(PLAN) == PLAN_SHA, 'Revision control protocol')
    io.require(not args.out.exists(), 'New analysis output path required')
    issued = io.json_checked(args.run/'schedules.json', SCHEDULE_SCORE)
    names, _, path = verified_inputs(schedules, args.evidence, args.run, args.role, issued)
    cohort = schedules.open_cohort(args)
    io.require(names == cohort.names, 'Issued PSG order')
    heads = schedules.layouts.fit_heads(args.evidence/'round10/layout_fit', schedules.FIT_PIN)
    with np.load(path, allow_pickle=False) as bank:
        support = bank['support']
        expected = np.stack((bank['fixed'][:, :, 0], bank['alternating'][:, :, 0]), axis=1).astype(np.int32)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = []
        def worker(i):
            return measure_row(schedules, cohort, names[i], heads, expected[i], support[i])
        for k, row in enumerate(pool.map(worker, range(len(names))), 1):
            records.append(row)
            if k % 64 == 0 or k == len(names):
                print(f'{args.role}: {k}/{len(names)} verified phase-balanced rows', flush=True)
    support, inside, phases = [np.stack(x) for x in zip(*records)]
    stats = schedules.scoring.r10

    def mean(values):
        return stats.pack(stats.average(stats.average(values, -2), 0))

    result = dict(role=args.role, n_psgs=len(names), event_metrics=EVENTS, phase_metrics=r11.PANELS,
                  phase_order=schedules.ORDERS['fixed']+schedules.ORDERS['alternating'],
                  double_disagreement_percent=mean(support),
                  within_double_disagreement_rates=mean(inside), phase_rates=mean(phases),
                  n_psgs_with_disagreement_support=np.isfinite(inside[:, :, 0, :, :2]).any(axis=2).sum(axis=0).tolist(),
                  schedule_score_sha256=SCHEDULE_SCORE, schedule_bank_sha256=io.file_sha(path),
                  plan_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('Endpoint audit SHA-256', io.json_atomic(args.out, result), flush=True)


def select_pair(first, second):
    """Rank feasible pairs on calibration curves only. Return -1 for no fit."""
    n_draws = len(first)
    chosen = np.full((n_draws, 2), -1, dtype=int)
    for k, (a, b) in enumerate(zip(first, second)):
        i, j = [np.flatnonzero(np.isfinite(v[:, (0, 2, 3)]).all(axis=1) &
                              (v[:, 0] <= CAP+EPS) & (v[:, 3] >= 65.-EPS)) for v in (a, b)]
        gap_fc = np.abs(a[i, 0, None]-b[j, 0])
        gap_ba = np.abs(a[i, 3, None]-b[j, 3])
        ra, rb = np.nonzero((gap_fc <= GAP+EPS) & (gap_ba <= GAP+EPS))
        if not len(ra):
            continue
        idx_a, idx_b = i[ra], j[rb]
        target_error = np.maximum(np.abs(a[idx_a, 0]-TARGET), np.abs(b[idx_b, 0]-TARGET))
        correct = (a[idx_a, 2]+b[idx_b, 2])/2.
        order = np.lexsort((idx_b, idx_a, -correct, gap_ba[ra, rb], target_error))
        chosen[k] = idx_a[order[0]], idx_b[order[0]]
    return chosen


def evaluation_summary(scoring, first, second, fixed_a, fixed_b, floor):
    select = [scoring.METRICS.index(k) for k in METRICS]
    r11_score = scoring.r11_score
    compliant = r11_score.compliant(first, floor) & r11_score.compliant(second, floor)
    complete = np.isfinite(first[..., :4]).all(axis=-1) & np.isfinite(second[..., :4]).all(axis=-1)
    delta = first-second
    close = (np.abs(delta[..., 0]) <= GAP+EPS) & (np.abs(delta[..., 3]) <= GAP+EPS)
    subset = lambda a: {key: a[key] for key in METRICS}
    return dict(first=subset(scoring.summarize(first, floor, fixed_a)['estimates']),
                second=subset(scoring.summarize(second, floor, fixed_b)['estimates']),
                difference=subset(scoring.interval_dict(delta)),
                difference_fixed=subset(scoring.interval_dict(fixed_a-fixed_b)),
                complete_draws=complete[1:].sum(axis=0).tolist(),
                compliant_draws=compliant[1:].sum(axis=0).tolist(),
                compliant_close_draws=(compliant & close)[1:].sum(axis=0).tolist(),
                compliant_observed=compliant[0].tolist(),
                close_observed=close[0].tolist(),
                point_metric_columns=select)


def compare_operating(args):
    from scripts import sit_bspc_round13_schedules as schedules

    io, scoring = schedules.io, schedules.scoring
    io.require(io.file_sha(PLAN) == PLAN_SHA, 'Revision control protocol')
    io.require(not args.out.exists(), 'New analysis output path required')
    issued = io.json_checked(args.run/'schedules.json', SCHEDULE_SCORE)
    rng = np.random.default_rng(20261230)
    weights, values, pins = {}, {}, {}
    for role in schedules.r10.ROLES:
        names, policy, path = verified_inputs(schedules, args.evidence, args.run, role, issued)
        with np.load(path, allow_pickle=False) as bank:
            values[role] = {name: schedules.schedule_rates(bank[name], bank['support'], 2)
                            for name in ('fixed', 'alternating')}
        with np.load(policy, allow_pickle=False) as bank:
            for name in ('adjacent', 'markov_a'):
                values[role][name] = scoring.r10.average(scoring.rate_bank(bank[name], bank['support']), -2)
        weights[role] = scoring.r11_score.weights(len(names), rng)
        pins[role] = {'schedule': io.file_sha(path), 'readout': io.file_sha(policy)}
        for arm in ('fixed', 'alternating'):
            default = scoring.adjustment_rates(values[role][arm], np.zeros(len(weights[role]), dtype=int), weights[role])
            old = issued['comparisons']['default'][role][arm]['estimates']
            for metric in METRICS:
                np.testing.assert_allclose(scoring.interval_dict(default)[metric], old[metric], atol=1e-10, rtol=0.)
    output = dict(plan_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)),
                  inputs=pins, schedule_score_sha256=SCHEDULE_SCORE, repeats=len(weights['discovery'])-1,
                  settings=dict(cap=CAP, target_fc=TARGET, gap=GAP, ba_floors=scoring.FLOORS),
                  calibration_rate_order=('false_cut', 'miss', 'correct_pair', 'ba'), comparisons={})
    for key, arms in (('schedules', ('fixed', 'alternating')), ('readouts', ('adjacent', 'markov_a'))):
        initial = [scoring.r11_score.curves(values['discovery'][arm][:, 0], weights['discovery']) for arm in arms]
        choices = select_pair(*initial)
        calibration = [scoring.describe(arm, i) for arm, i in zip(arms, choices[0])]
        calibration_rates = [curve[0, index].tolist() if index >= 0 else None for curve, index in zip(initial, choices[0])]
        output['comparisons'][key] = dict(arms=arms, calibration=calibration, calibration_rates=calibration_rates,
                                          calibration_fits=int((choices[1:] >= 0).all(axis=-1).sum()), evaluation={})
        for role in ('holdout', 'isruc'):
            values_by_arm = [values[role][arm] for arm in arms]
            selected = [scoring.adjustment_rates(v, choices[:, j], weights[role]) for j, v in enumerate(values_by_arm)]
            fixed = [scoring.adjustment_rates(v, np.full(len(choices), choices[0, j]), weights[role])
                     for j, v in enumerate(values_by_arm)]
            output['comparisons'][key]['evaluation'][role] = evaluation_summary(scoring, *selected, *fixed, scoring.FLOORS[role])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('Matched transport SHA-256', io.json_atomic(args.out, output), flush=True)


def self_test():
    # The first eligible edge changes stage and only its left position disagrees.
    # The second is stable and both endpoints disagree. Parallel calls stay put.
    g, d = np.array([[1, 0, 0, 0]]), np.array([[2, 0, 1, 1]])
    support, inside, _ = edge_partition(g, d, np.array([1, 3]), np.array([1, 0]), np.array([0, 0]))
    np.testing.assert_array_equal(support, [[1, 0]])
    np.testing.assert_array_equal(inside[:, 0, 0], [0, 2])
    # An exactly duplicated calibration candidate must resolve by index.
    a = np.array([[[16.9, 51., 20., 66.], [17., 52., 21., 68.], [17., 52., 21., 68.]]])
    b = np.array([[[17., 56., 25., 68.], [17., 56., 25., 70.]]])
    np.testing.assert_array_equal(select_pair(a, b), [[1, 0]])
    b[..., 3] += 10
    np.testing.assert_array_equal(select_pair(a, b), [[-1, -1]])
    print('Synthetic edge and calibration tests passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('demo')
    edge = commands.add_parser('edges')
    edge.add_argument('--raw', required=True, type=Path)
    edge.add_argument('--role', required=True, choices=('holdout', 'isruc'))
    edge.add_argument('--workers', type=int, default=4)
    op = commands.add_parser('transport')
    for command in (edge, op):
        for option in ('evidence', 'run', 'out'):
            command.add_argument('--'+option, required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'demo':
        self_test()
    elif args.command == 'edges':
        verify_edges(args)
    else:
        compare_operating(args)


if __name__ == '__main__':
    main()
