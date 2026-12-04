"""Replay like-for-like constrained F1 selection for waveform and Markov."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_rule_selection as prior

io, scoring = prior.io, prior.scoring
sensitivity, metrics = prior.sensitivity, prior.METRIC
PLAN = Path(__file__).resolve().parents[1]/'decisions/SIT_BSPC_equal_objective_20261203.md'
ISSUED_SELECTION = '1957a0fd842d0a93b76ff2b9e8310aada60a7941d94a2c505c9ae340342d7b88'
ARMS = sensitivity.c.ARMS
A, D, MARKOV = range(len(ARMS))


def summarize(evaluated, default, floor):
    attained = prior.compliant(evaluated, prior.CAP, floor)
    both = attained[..., A] & attained[..., MARKOV]
    diff = evaluated[..., A, :] - evaluated[..., MARKOV, :]
    f1 = diff[..., metrics['f1_60']]
    better = np.isfinite(f1) & (f1 > prior.EPS)
    return dict(arms=sensitivity.interval(evaluated),
                waveform_A_minus_markov=sensitivity.interval(diff),
                change_from_default=sensitivity.interval(evaluated-default),
                attained_observed=attained[0].tolist(), attained_draws=attained[1:].sum(axis=0),
                both_A_attained_observed=both[0].tolist(), both_A_attained_draws=both[1:].sum(axis=0),
                both_A_attained_and_waveform_higher_f1=(both & better)[1:].sum(axis=0))


def run(args):
    io.require(not args.out.exists(), 'Choose a fresh result path')
    operating = io.json_checked(args.sensitivity_report, prior.BASELINE)
    selection = io.json_checked(args.selection_report, ISSUED_SELECTION)
    roles = tuple(prior.PANELS)
    io.require(roles == ('discovery', 'holdout', 'isruc') and operating['count_receipts'] == selection['count_receipts']
               and operating['repeats'] == selection['repeats'] == scoring.REPLICATES
               and operating['seed'] == selection['seed'] == sensitivity.prior.wave.BOOT_SEED,
               'Use the issued paired resampling design')
    rng = np.random.default_rng(operating['seed'])
    weights = {r: scoring.weights(operating['support'][r]['psgs'], rng) for r in roles}
    _, initial = prior.load_counts(args.cost_counts, 'discovery', operating)
    means = prior.candidate_means(initial[:, 0], weights['discovery'])
    choices, _, feasible = prior.select_f1(means)
    io.require((choices[0] >= 0).all(), 'Observed fit in all arms')
    observed = choices[0]
    fixed = np.broadcast_to(observed, choices.shape)
    histograms = [np.bincount(choices[1:, a]+1, minlength=82) for a in range(len(ARMS))]
    np.testing.assert_array_equal(observed[:2], selection['calibration']['selected_indices'])
    np.testing.assert_array_equal(histograms[:2], selection['calibration']['rule_counts'])
    calibrate = dict(indices=observed, rate_vectors=means[0, np.arange(len(ARMS)), observed],
                     fitted_draws=(choices[1:] >= 0).sum(axis=0), feasible_rules=feasible[0],
                     rule_counts=histograms)
    print('Selected offsets', dict(zip(ARMS, observed)), 'fit draws', calibrate['fitted_draws'], flush=True)
    evaluation = {}
    for role in ('holdout', 'isruc'):
        counts, bank = prior.load_counts(args.cost_counts, role, operating)
        w = weights[role]
        floor = scoring.FLOORS[role]
        default = sensitivity.evaluate(bank, range(len(ARMS)), np.zeros_like(choices), w)
        result = dict(ba_floor=floor, event_totals=dict(
            default=sensitivity.event_totals(counts, range(len(ARMS)), np.zeros_like(observed)),
            selected=sensitivity.event_totals(counts, range(len(ARMS)), observed)),
            default=summarize(default, default, floor))
        for name, rules in [('fixed', fixed), ('reselected', choices)]:
            values = sensitivity.evaluate(bank, range(len(ARMS)), rules, w)
            result[name] = summarize(values, default, floor)
            # Check both CNN rule intervals against the previously issued report.
            np.testing.assert_allclose(np.asarray(result[name]['arms']['estimates'], dtype=float)[:, :2],
                np.asarray(selection['evaluation'][role][name]['arms']['estimates'], dtype=float)[:, :2],
                rtol=0, atol=1e-10)
        evaluation[role] = result
        estimates = np.asarray(result['reselected']['arms']['estimates'], dtype=float)
        print(role, 'F1 by reference and arm:', estimates[:, :, metrics['f1_60'], 0], flush=True)
        print(role, 'A-minus-Markov F1 [estimate, low, high]:',
              np.asarray(result['reselected']['waveform_A_minus_markov']['estimates'])[:, metrics['f1_60']], flush=True)
    payload = dict(protocol_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)),
                   input_reports={'operating_sensitivity': prior.BASELINE, 'rule_selection': ISSUED_SELECTION},
                   count_receipts=operating['count_receipts'], seed=operating['seed'], repeats=operating['repeats'],
                   arms=ARMS, panels=prior.PANELS, metrics=prior.METRICS, cap=prior.CAP,
                   calibration_floor=prior.FLOOR, calibration=calibrate, evaluation=evaluation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('EQUAL_OBJECTIVE_SHA256='+io.json_atomic(args.out, sensitivity.prior.prior.clock.timing_score.r3.finite(payload)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cost-counts', 'sensitivity-report', 'selection-report', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())
