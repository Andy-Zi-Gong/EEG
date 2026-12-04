"""Replay constrained selection and paired inference for the frozen fusion rules."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round11_score as r11_score
from scripts import sit_bspc_round12_fusion as fusion

io, r11, r10 = fusion.io, fusion.r11, r11_score.r10
ROLES, REFERENCES = fusion.r10.ROLES, r10.PANELS
ARMS = fusion.ARMS + r11.ARMS
FLOORS = r11_score.FLOORS
OBJECTIVE = 'max_correct'
TRANSPORT_SETTINGS = ((18., OBJECTIVE), (16., OBJECTIVE), (18., 'min_miss'))
LOCAL_SETTINGS = ((16., OBJECTIVE), (16., 'min_miss'))
METRICS = r11.PANELS + ('pooled_N1_precision',)
# Internal rate-array indices: append raw N1 true positives and predicted totals.
N_RESULTS = len(r11.PANELS)


def rate_bank(counts, support):
    base = r11.rates(counts, support)
    n1_columns = [r11.COLUMNS.index(name) for name in ('hit_N1', 'predicted_N1')]
    return np.concatenate((base, counts[..., n1_columns]), axis=-1)


def finalize(rates):
    precision = 100. * fusion.r10.r4.divide(rates[..., N_RESULTS], rates[..., N_RESULTS+1])
    return np.concatenate((rates[..., :N_RESULTS], precision[..., None]), axis=-1)


def adjustment_rates(values, choice, samples):
    return finalize(r11_score.evaluate(values, np.asarray(choice, dtype=int), samples))


def describe(arm, choice):
    if choice < 0:
        return None
    return r11.describe(arm, choice)


def bins(choices):
    ids, frequency = np.unique(choices[1:], return_counts=True)
    return [[int(i), int(n)] for i, n in zip(ids, frequency)]


def summarize(values, floor, fixed):
    result = r11_score.summarize(values, floor, fixed)
    for key in ('estimates', 'fixed_intervals'):
        if key in result:
            data = np.asarray(result[key], dtype=object)
            result[key] = {metric: data[..., i, :].tolist() for i, metric in enumerate(METRICS)}
    return result


def point(values):
    return {key: r10.pack(np.asarray(values[..., i])) for i, key in enumerate(METRICS)}


def local_fits(arm, values, fold_ids, samples):
    results = {}
    for cap, objective in LOCAL_SETTINGS:
        numerator, denominator = (np.zeros((len(samples), *values.shape[1:2], values.shape[-1])) for _ in range(2))
        fixed_num, fixed_den = np.zeros_like(numerator), np.zeros_like(denominator)
        valid = np.ones(len(samples), dtype=bool)
        fold_results, coverage = [], 0
        for fold in np.unique(fold_ids):
            test = fold_ids == fold
            curve = r11_score.curves(values[~test, 0], samples[:, ~test])
            choice = r11_score.select(curve, cap, FLOORS['isruc'], objective=objective)
            picked_num, picked_den = r11_score.weighted_selected(values[test], choice, samples[:, test])
            num0, den0 = r11_score.weighted_selected(values[test], np.full_like(choice, choice[0]), samples[:, test])
            numerator += picked_num
            denominator += picked_den
            fixed_num += num0
            fixed_den += den0
            valid &= choice >= 0
            if choice[0] >= 0:
                coverage += int(test.sum())
            fold_results.append(dict(fold=int(fold), psgs=int(test.sum()), rule=describe(arm, choice[0]),
                                     calibration=r10.pack(curve[0, choice[0]]) if choice[0] >= 0 else None,
                                     evaluation=point(finalize(fusion.r10.r4.divide(picked_num[0], picked_den[0]))),
                                     selected_in_resamples=bins(choice)))
        paired = finalize(fusion.r10.r4.divide(numerator, denominator))
        fixed = finalize(fusion.r10.r4.divide(fixed_num, fixed_den))
        paired[~valid] = np.nan
        if not valid[0]:
            fixed[:] = np.nan
        data = dict(summarize(paired, FLOORS['isruc'], fixed), folds=fold_results, coverage=coverage)
        results[f'{cap:g}/{objective}'] = (data, paired, fixed)
    return results


def interval_dict(values):
    packaged = r11_score.interval(values)
    array = np.asarray(packaged, dtype=object)
    return {name: array[..., i, :].tolist() for i, name in enumerate(METRICS)}


def differences(a, b, a_fixed, b_fixed, floor):
    delta = a-b
    fixed = a_fixed-b_fixed
    compliant_a = r11_score.compliant(a, floor)
    compliant_b = r11_score.compliant(b, floor)
    point_gate = []
    for ref, row in enumerate(delta[0]):
        count = np.isfinite(delta[1:, ref, 2]).sum()
        ci_low = np.nanpercentile(delta[1:, ref, 2], 2.5) if count else np.nan
        checks = dict(joint_compliance=bool(compliant_a[0, ref] and compliant_b[0, ref]),
                      matched_FC=bool(abs(row[0]) <= 1.), delta_CP=bool(row[2] >= 2.),
                      CP_interval_positive=bool(ci_low > 0.), BA_preserved=bool(row[3] >= -1.),
                      N1_preserved=bool(row[METRICS.index('recall_N1')] >= -1.))
        point_gate.append(dict(checks, pass_all=all(checks.values())))
    return dict(contrasts=interval_dict(delta), fixed_contrasts=interval_dict(fixed), gate=point_gate,
                complete_pair_draws=np.isfinite(delta[1:, :, :4]).all(axis=-1).sum(axis=0).tolist(),
                both_compliant_draws=(compliant_a[1:] & compliant_b[1:]).sum(axis=0).tolist())


def choose_within_grid(values, arm, floor, samples):
    results = []
    for ref in range(values.shape[1]):
        curve = r11_score.curves(values[:, ref], samples[:1])
        rows = []
        for cap in (16., 18., 21.):
            choice = r11_score.select(curve, cap, floor, objective=OBJECTIVE)
            result = adjustment_rates(values[:, ref:ref+1], choice, samples[:1])[0, 0]
            rows.append(dict(cap=cap, rule=describe(arm, choice[0]), metrics=point(result)))
        results.append(rows)
    return results


def read_inputs(evidence, counts, fit):
    _, fit_sha = fusion.load_fit(fit)
    paths, receipts, digests = {}, {}, {}
    for role in ROLES:
        archived, old, old_sha = fusion.original_bank(evidence, role)
        stem = counts/role
        slip = io.json_checked(stem.with_suffix('.json'))
        path = stem.with_suffix('.npz')
        io.require(all(slip[k] == v for k, v in fusion.binding().items()) and
                   slip['fit_sha256'] == fit_sha and slip['r11_count_sha256'] == old_sha and
                   slip['role'] == role and slip['scored'] == old['scored'] and
                   slip['columns'] == old['columns'] and slip['arms'] == list(fusion.ARMS) and
                   io.file_sha(path) == slip['bank_sha256'], 'Same authenticated evaluation support and frozen fit')
        paths[role] = {'fusion': path, 'archived': archived}
        receipts[role] = slip
        digests[role] = io.file_sha(stem.with_suffix('.json'))
    return paths, receipts, digests, fit_sha


def verify_original(arm, r11_result, details):
    archived = r11_result['arms'][arm]
    for role in ('holdout', 'isruc'):
        key = f'{role}/18/min_miss'
        target = details['transport'][key]
        before = archived['transport'][f'{role}/18']
        io.require(target['rule'] == before['rule'] and target['qualifying_draws'] == before['qualifying_draws'] and
                   target['compliant_draws'] == before['compliant_draws'], f'Original R11 {role} selection for {arm}')
        expected = np.asarray(before['estimates'], dtype=float)
        for m, name in enumerate(r11.PANELS):
            np.testing.assert_allclose(np.asarray(target['estimates'][name], dtype=float), expected[..., m, :], rtol=0., atol=1.e-10)
    target = details['local']['16/min_miss']
    before = archived['local']['16/common']
    io.require(target['coverage'] == before['coverage'] and
               target['qualifying_draws'] == before['qualifying_draws'] and
               target['compliant_draws'] == before['compliant_draws'], f'Original R11 local selection for {arm}')
    for actual, expected in zip(target['folds'], before['folds']):
        io.require(actual['rule'] == expected['rule'], f'Original R11 fold rule for {arm}')


def score(evidence, counts, fit, out):
    io.require(not out.exists(), 'New score receipt path required')
    paths, receipts, digests, fit_sha = read_inputs(evidence, counts, fit)
    legacy = io.json_checked(evidence/'round11/score.json', fusion.ORIGINAL_SCORE)
    names = {role: receipts[role]['scored'] for role in ROLES}
    assignment = r10.folds(names['isruc'])
    io.require(dict(zip(names['isruc'], assignment.tolist())) == legacy['fold_assignments'], 'Original five R1 selection folds')
    local_samples = r11_score.stratified(assignment, np.random.default_rng(20261229))
    rng = np.random.default_rng(20261230)
    samples = {role: r11_score.weights(len(names[role]), rng) for role in ROLES}
    inputs = dict(fusion.binding(), score_code_sha256=io.file_sha(Path(__file__)), fit_sha256=fit_sha,
                  counts_sha256=digests, n_psgs={role: len(n) for role, n in names.items()},
                  folds=legacy['fold_assignments'], metrics=METRICS, references=REFERENCES,
                  repeats=r11_score.REPLICATES)
    output = dict(inputs, arms={}, contrasts={})
    outcome = {}
    for arm in ARMS:
        values = {}
        seed_values = {}
        kind = 'fusion' if arm in fusion.ARMS else 'archived'
        for role in ROLES:
            with np.load(paths[role][kind], allow_pickle=False) as bank:
                per_seed = rate_bank(bank[arm], bank['support'])
            values[role] = r10.average(per_seed, -2)
            if arm in ('adaptive_a', 'static_a', 'adjacent') and role != 'discovery':
                seed_values[role] = per_seed
        panel = dict(transport={}, local={}, within={}, default={})
        calibration = r11_score.curves(values['discovery'][:, 0], samples['discovery'])
        for cap, objective in TRANSPORT_SETTINGS:
            choice = r11_score.select(calibration, cap, FLOORS['discovery'], objective=objective)
            picked = describe(arm, choice[0])
            for role in ('holdout', 'isruc'):
                key = f'{role}/{cap:g}/{objective}'
                actual = adjustment_rates(values[role], choice, samples[role])
                fixed = adjustment_rates(values[role], np.full_like(choice, choice[0]), samples[role])
                entry = dict(summarize(actual, FLOORS[role], fixed), rule=picked, selected_in_resamples=bins(choice),
                             calibration=r10.pack(calibration[0, choice[0]]) if choice[0] >= 0 else None)
                if cap == 18. and objective == OBJECTIVE and role in seed_values and choice[0] >= 0:
                    entry['seeds_at_common_rule'] = point(finalize(r10.average(seed_values[role][:, :, choice[0]], 0)))
                panel['transport'][key] = entry
                outcome.setdefault(key, {})[arm] = actual, fixed
        for key, (data, actual, fixed) in local_fits(arm, values['isruc'], assignment, local_samples).items():
            panel['local'][key] = data
            outcome.setdefault(f'local/{key}', {})[arm] = actual, fixed
        for role in ROLES:
            panel['within'][role] = choose_within_grid(values[role], arm, FLOORS[role], samples[role])
            panel['default'][role] = point(adjustment_rates(values[role], [0], samples[role][:1])[0])
        if arm in r11.ARMS:
            verify_original(arm, legacy, panel)
        output['arms'][arm] = panel
        print(f'{arm}: frozen transfer and local comparisons computed', flush=True)
    for key, models in outcome.items():
        floor = FLOORS['holdout' if key.startswith('holdout/') else 'isruc']
        contrasts = {}
        for new, controls in (('adaptive_a', ('static_a', 'adjacent', 'linear_a', 'smooth_a', 'markov_a', 'adaptive_d')),
                              ('adaptive_d', ('static_d', 'displaced', 'linear_d', 'smooth_d', 'markov_d'))):
            a, a_fixed = models[new]
            for control in controls:
                b, b_fixed = models[control]
                contrasts[f'{new}-{control}'] = differences(a, b, a_fixed, b_fixed, floor)
        effects = [models[a][0]-models[b][0] for a, b in (('adaptive_a','static_a'), ('adaptive_d','static_d'))]
        interaction = effects[0]-effects[1]
        contrasts['adaptivity_by_layout'] = dict(contrasts=interval_dict(interaction),
            complete_draws=np.isfinite(interaction[1:, :, :4]).all(axis=-1).sum(axis=0).tolist())
        output['contrasts'][key] = contrasts
    for role in ROLES:
        with np.load(paths[role]['fusion'], allow_pickle=False) as bank:
            output.setdefault('adaptive_current_weight_by_reference_edge', {})[role] = r10.pack(
                r10.average(r10.average(bank['weights_by_edge'], -2), 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    print('Score SHA256', io.json_atomic(out, output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('evidence', 'counts', 'fit', 'out'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    args = parser.parse_args()
    score(args.evidence, args.counts, args.fit, args.out)


if __name__ == '__main__':
    main()
