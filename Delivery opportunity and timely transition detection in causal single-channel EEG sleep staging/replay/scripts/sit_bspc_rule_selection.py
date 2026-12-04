"""Replay constrained 60-s F1 selection and joint attainment on issued full-grid counts."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_operating_sensitivity as sensitivity

io, scoring = sensitivity.io, sensitivity.scoring
METRICS, METRIC = sensitivity.METRICS, sensitivity.METRIC
COUNT_NAMES = sensitivity.c.COLUMNS
PANELS = sensitivity.c.inputs.PANELS
BASELINE = 'a17feb9256c4e3d08a20deb576da087bea80bc1228aaaf06cc4e7811bcdde310'
PLAN = Path(__file__).resolve().parents[1]/'decisions/SIT_BSPC_rule_selection_20261203.md'
CAP = 18.
FLOOR = 65.
EPS = sensitivity.EPS


def compliant(rates, cap, floor):
    return ((rates[..., METRIC['fc']] <= cap + EPS) &
            (rates[..., METRIC['ba']] >= floor - EPS))


def select_f1(curves):
    """Input axes are draw, waveform layout, candidate and metric."""
    f1 = curves[..., METRIC['f1_60']]
    feasible = compliant(curves, CAP, FLOOR) & np.isfinite(f1)
    objective = np.where(feasible, f1, -np.inf)
    indices = np.where(feasible.any(axis=-1), objective.argmax(axis=-1), -1)
    arm_scores = objective.max(axis=-1)
    winner = np.where(feasible.any(axis=(-1, -2)), arm_scores.argmax(axis=-1), -1)
    return indices, winner, feasible.sum(axis=-1)


def candidate_means(bank, weights):
    """Average finite PSG-level rates for all initial-sample candidates."""
    flat = bank.reshape(len(bank), -1)
    finite = np.isfinite(flat)
    return sensitivity.r10.r4.divide(
        weights @ np.where(finite, flat, 0.), weights @ finite.astype(float)
    ).reshape(len(weights), *bank.shape[1:])


def joint_stability(values, cap, floor):
    costs = values[..., METRIC['fc']]
    ba = values[..., METRIC['ba']]
    rates = values[..., [METRIC['recall60'], METRIC['precision60']]]
    matched = (compliant(values, cap, floor).all(axis=-1) &
               (np.abs(costs[..., 0]-costs[..., 1]) <= 1. + EPS) &
               (np.abs(ba[..., 0]-ba[..., 1]) <= 1. + EPS))
    both_higher = (np.isfinite(rates).all(axis=(-1, -2)) &
                   (rates[..., 0, :] > rates[..., 1, :]).all(axis=-1))
    return {name: dict(observed=x[0].tolist(), draws=x[1:].sum(axis=0))
            for name, x in [('matched', matched), ('both_higher', both_higher),
                            ('matched_and_both_higher', matched & both_higher)]}


def load_counts(path, role, previous):
    count_bank = path/f'{role}.npz'
    receipt_path = count_bank.with_suffix('.json')
    receipt = io.json_checked(receipt_path, previous['count_receipts'][role])
    io.require(receipt['bank_sha256'] == io.file_sha(count_bank) and receipt['role'] == role and
               receipt['arms'] == list(sensitivity.c.ARMS) and receipt['columns'] == list(COUNT_NAMES),
               'Issued full-grid count bank')
    with np.load(count_bank, allow_pickle=False) as bank:
        counts, support = bank['counts'], bank['support']
    n = previous['support'][role]['psgs']
    panels = len(PANELS[role])
    io.require(counts.shape == (n, panels, 3, 81, 4, len(COUNT_NAMES)) and
               support.shape == (n, panels, 5), 'Count and stage-support axes')
    return counts, sensitivity.values(counts, support)


def score_policy(bank, choices, winner, weights, floor):
    def score(rules):
        arms = sensitivity.evaluate(bank, (0, 1), rules, weights)
        all_draws = np.arange(len(arms))
        chosen = arms[all_draws, :, winner.clip(min=0), :]
        chosen[winner < 0] = np.nan
        return np.concatenate([arms, chosen[:, :, None, :]], axis=2)

    default = scoring.evaluate(bank[:, :, 0], np.zeros(len(weights), dtype=int), weights)
    fixed = sensitivity.evaluate(bank, (0, 1), np.broadcast_to(choices[0], choices.shape), weights)
    winner_fixed = fixed[:, :, winner[0], :] if winner[0] >= 0 else np.full_like(default, np.nan)
    fixed = np.concatenate([fixed, winner_fixed[:, :, None, :]], axis=2)
    reselected = score(choices)
    np.testing.assert_allclose(fixed[0], reselected[0], rtol=0, atol=1e-12, equal_nan=True)
    estimates = {}
    for label, values in [('fixed', fixed), ('reselected', reselected)]:
        attained = compliant(values, CAP, floor)
        estimates[label] = dict(arms=sensitivity.interval(values),
                                difference_from_default_A=sensitivity.interval(values-default[:, :, None, :]),
                                A_minus_D=sensitivity.interval(values[:, :, 0]-values[:, :, 1]),
                                attained_observed=attained[0].tolist(), attained_draws=attained[1:].sum(axis=0))
    met = compliant(default, CAP, floor)
    estimates['default_A'] = dict(absolute=sensitivity.interval(default), attained_observed=met[0].tolist(),
                                  attained_draws=met[1:].sum(axis=0))
    return estimates


def run(args):
    io.require(not args.out.exists(), 'Choose a fresh result path')
    previous = io.json_checked(args.sensitivity_report, BASELINE)
    rng = np.random.default_rng(previous['seed'])
    roles = ('discovery', 'holdout', 'isruc')
    io.require(tuple(PANELS) == roles and previous['seed'] == sensitivity.prior.wave.BOOT_SEED and
               previous['repeats'] == scoring.REPLICATES, 'Issued resampling design')
    weights = {r: scoring.weights(previous['support'][r]['psgs'], rng) for r in roles}
    _, initial = load_counts(args.cost_counts, 'discovery', previous)
    means = candidate_means(initial[:, 0, :2], weights['discovery'])
    rule, winner, feasible = select_f1(means)
    io.require(winner[0] >= 0 and (rule[0] >= 0).all(), 'Observed feasible policies in both layouts')
    calibration = dict(selected_indices=rule[0], selected_layout=int(winner[0]),
                       feasible_rules=feasible[0], fits=(rule[1:] >= 0).sum(axis=0),
                       selected_layout_counts=np.bincount(winner[1:]+1, minlength=3),
                       rule_counts=[np.bincount(rule[1:, a]+1, minlength=82) for a in (0, 1)],
                       selected_metrics=means[0, np.arange(2), rule[0]])
    print('Initial-set F1 choices', rule[0], 'winner', sensitivity.c.ARMS[winner[0]], flush=True)

    # Use the original curve averaging and matching objective for the prior comparisons.
    columns = [METRIC[k] for k in ('fc', 'miss', 'recall30', 'ba')]
    curves = [scoring.curves(initial[:, 0, a][..., columns], weights['discovery']) for a in (0, 1)]
    pairs = {}
    for target, cap in sensitivity.FC_SETTINGS:
        key = f'fc{int(target)}'
        choices, pair_count = sensitivity.select(*curves, target, cap)
        old = previous['settings'][key]['calibration']
        np.testing.assert_array_equal(choices[0], old['indices'])
        np.testing.assert_array_equal((choices[1:] >= 0).all(axis=1).sum(), old['fitted_draws'])
        np.testing.assert_array_equal(pair_count[0], old['feasible_pairs'])
        for arm in range(2):
            np.testing.assert_array_equal(np.bincount(choices[1:, arm]+1, minlength=82), old['rule_counts'][arm])
        pairs[key] = (choices, cap)

    joint, selection = {}, {}
    for role in ('holdout', 'isruc'):
        counts, bank = load_counts(args.cost_counts, role, previous)
        floor, w = scoring.FLOORS[role], weights[role]
        for name, (choices, cap) in pairs.items():
            evaluated = sensitivity.evaluate(bank, (0, 1), choices, w)
            old = previous['settings'][name]['evaluation'][role]
            np.testing.assert_allclose(scoring.interval(evaluated), old['estimates']['reselected']['arms']['estimates'],
                                       rtol=0, atol=1e-10)
            np.testing.assert_allclose(scoring.interval(evaluated[:, :, 0]-evaluated[:, :, 1]),
                                       old['estimates']['reselected']['difference']['estimates'], rtol=0, atol=1e-10)
            joint.setdefault(name, {})[role] = joint_stability(evaluated, cap, floor)
            actual = joint[name][role]['matched']
            np.testing.assert_array_equal(actual['draws'], old['attainment']['reselected']['matched_draws'])
            np.testing.assert_array_equal(actual['observed'], old['attainment']['reselected']['matched_observed'])
        selection[role] = score_policy(bank, rule, winner, w, floor)
        selection[role]['event_totals'] = dict(default_A=sensitivity.event_totals(counts, (0,), (0,))[0],
                                               selected=sensitivity.event_totals(counts, (0, 1), rule[0]))
        print(role, {k: v[role]['matched_and_both_higher']['draws'].tolist() for k, v in joint.items()}, flush=True)
    payload = dict(protocol_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)),
                   sensitivity_report_sha256=BASELINE, count_receipts=previous['count_receipts'],
                   repeats=previous['repeats'], seed=previous['seed'], panels=PANELS, metrics=METRICS,
                   arm_order=['A', 'D', 'initial_selected_layout'], cap=CAP, calibration_floor=FLOOR,
                   calibration=calibration, evaluation=selection, joint_target_comparison=joint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('RULE_SELECTION_SHA256=' + io.json_atomic(args.out, sensitivity.prior.prior.clock.timing_score.r3.finite(payload)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('cost-counts', 'sensitivity-report', 'out'):
        parser.add_argument('--'+arg, required=True, type=Path)
    run(parser.parse_args())
