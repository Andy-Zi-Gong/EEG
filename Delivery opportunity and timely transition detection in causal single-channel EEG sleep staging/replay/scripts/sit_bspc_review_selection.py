"""Compare two F1 objectives on the same candidate calls and workload budget."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import sit_bspc_review_recount as recount

io, inputs, delivery = recount.io, recount.inputs, recount.delivery
budget = recount.frozen_clock.budget
prior_clock = recount.frozen_clock
prior_selector = recount.destination
ARMS = ('Waveform A', 'Waveform D', 'Markov A')
CAPS = prior_selector.CAPS
PRIMARY = 22
OBJECTIVES = ('symmetric_f1', 'confirmed_f1_shifted', 'confirmed_f1_nominal')
METRICS = ('symmetric_f1', 'confirmed_f1_nominal', 'confirmed_f1_shifted',
           'recall_nominal', 'recall_shifted', 'precision_nominal', 'precision_shifted',
           'matched_per_hour_nominal', 'matched_per_hour_shifted',
           'unmatched_per_hour_nominal', 'unmatched_per_hour_shifted', 'total_per_hour', 'balanced_accuracy')
M = {name: index for index, name in enumerate(METRICS)}
STAGES = prior_selector.KINDS
STATUS = ('pass', 'missing_rule', 'over_cap', 'below_BA', 'both_limits', 'undefined_rates')
DRAW_METRICS = tuple(M[k] for k in ('confirmed_f1_shifted', 'recall_shifted', 'precision_shifted',
                                    'matched_per_hour_shifted', 'total_per_hour', 'balanced_accuracy'))
STAGE_METRICS = ('opportunity', 'recall', 'conditional_recall', 'precision')


def mean_defined(values, axis):
    return delivery.divide(np.nansum(values, axis=axis), np.isfinite(values).sum(axis=axis))


def choose(f1, workload, ba, cap, floor):
    indices = np.broadcast_to(np.arange(f1.shape[-1]), f1.shape)
    feasible = np.isfinite(f1) & (workload <= cap) & (ba >= floor)
    winner = np.lexsort((indices, -ba, workload, -f1, ~feasible), axis=-1)[..., 0]
    return np.where(feasible.any(axis=-1), winner, -1)


def take(values, choices):
    # values: draw × reference × arm × offset × metric.
    draws, refs, arms, _, metrics = values.shape
    assert choices.shape == (draws, arms)
    index = np.broadcast_to(choices[:, None, :, None, None].clip(min=0), (draws, refs, arms, 1, metrics))
    values = np.take_along_axis(values, index, axis=3).squeeze(3)
    return np.where(choices[:, None, :, None] >= 0, values, np.nan)


def attain(values, choices, cap, floor):
    total, ba = values[..., M['total_per_hour']], values[..., M['balanced_accuracy']]
    codes = (total > cap).astype(int)*2 + (ba < floor).astype(int)*3
    codes = np.where(codes == 5, 4, codes)
    codes = np.where(np.isfinite(total) & np.isfinite(ba), codes, 5)
    codes = np.where(choices[:, None, :] >= 0, codes, 1)
    return codes


def status_report(codes):
    return dict(point=np.asarray(STATUS)[codes[0]],
                draws={name: (codes[1:] == i).sum(axis=0) for i, name in enumerate(STATUS)})


def workload_by_night(psg, choices, cap):
    result = []
    for arm, offset in enumerate(choices):
        total = psg[:, :, arm, max(offset, 0), M['total_per_hour']]
        result.append([dict(n=int(np.isfinite(night).sum()), median=float(np.nanmedian(night)),
                            p90=float(np.nanpercentile(night, 90)),
                            pct_above_cap=float(100*np.mean(night[np.isfinite(night)] > cap)))
                       if offset >= 0 and np.any(np.isfinite(night)) else None for night in total.T])
    return list(map(list, zip(*result)))


def psg_rates(raw, stage, sym, match):
    stable, _, r, _, p = np.moveaxis(raw[..., :5], -1, 0)
    e = stable + r
    assert np.all(sym <= np.minimum(r, p))
    linked = match[..., 0, :].sum(axis=-1)
    assert np.all(linked[..., 1] <= linked[..., 0])
    assert np.all(linked <= np.minimum(r, p)[..., None])
    rates = delivery.rates(np.stack((e, r, p), axis=-1), linked, delivery.EPOCH)
    ba = mean_defined(100*delivery.divide(raw[..., 6:11], stage[:, :, None, None, None]), axis=-1)
    columns = [np.where(r > 0, 200*delivery.divide(sym, r+p), np.nan)]
    for k in (2, 0, 1):  # F1, recall and precision at nominal/shifted delivery.
        columns.extend((rates[..., 0, k], rates[..., 1, k]))
    columns.extend(120*delivery.divide(linked[..., clock], e) for clock in range(2))
    columns.extend((rates[..., 0, 3], rates[..., 1, 3], rates[..., 0, 4], ba))
    return mean_defined(np.stack(columns, axis=-1), axis=4)


def both_modes(curve, selection, psg, cap, floor):
    results, selected, status = {}, {}, {}
    for mode, choices in (('fixed', np.broadcast_to(selection[0], selection.shape)), ('reselected', selection)):
        values = selected[mode] = take(curve, choices)
        codes = status[mode] = attain(values, choices, cap, floor)
        results[mode] = dict(values=budget.estimate(values), status=status_report(codes),
                             all_pass=(codes[0] == 0).all(axis=-1).tolist(),
                             all_pass_draws=(codes[1:] == 0).all(axis=-1).sum(axis=0))
    return dict(offsets=selection[0], calibration_defined_draws=(selection[1:] >= 0).sum(axis=0),
                selection_histogram=[np.bincount(row+1, minlength=82) for row in selection[1:].T],
                workload_by_night=workload_by_night(psg, selection[0], cap), **results), selected, status


def confirmed_minus_symmetric(confirmed, sym, cstatus, sstatus):
    comparisons = {}
    for mode in ('fixed', 'reselected'):
        difference = confirmed[mode][..., DRAW_METRICS] - sym[mode][..., DRAW_METRICS]
        both = (cstatus[mode] == 0) & (sstatus[mode] == 0)
        comparisons[mode] = dict(all=budget.estimate(difference),
                                 both_pass=budget.estimate(np.where(both[..., None], difference, np.nan)),
                                 both_pass_draws=both[1:].sum(axis=0))
    return comparisons


def legacy_evaluation(curve, selection, psg, old, frozen, cap, floor):
    results, selected, _ = both_modes(curve, selection, psg, cap, floor)
    np.testing.assert_array_equal(selection[0], old['offset'])
    np.testing.assert_array_equal(results['calibration_defined_draws'], old['feasible_draws'])
    assert (selection[1:] >= 0).all(axis=1).sum() == old['jointly_feasible_draws']
    for mode in ('fixed', 'reselected'):
        levels = results[mode]
        expected = frozen[mode]
        np.testing.assert_array_equal(levels['all_pass'], expected['joint_attainment'])
        np.testing.assert_array_equal(levels['all_pass_draws'], expected['joint_attainment_draws'])
        layout = levels['values']['interval']
        cols = [M[key] for key in ('recall_shifted', 'precision_shifted', 'unmatched_per_hour_shifted',
                                   'total_per_hour', 'balanced_accuracy')]
        np.testing.assert_allclose(layout[..., cols, :], np.asarray(expected['layouts']['interval'], float)[..., 1,
                                  [0, 2, 3, 4, 5], :], rtol=0, atol=1e-10, equal_nan=True)
        delta = selected[mode][:, :, 0] - selected[mode][:, :, 1]
        levels['A_minus_D'] = budget.estimate(delta)
    return results


def continuation_counts(histograms, key):
    def summary(counts):
        if not counts:
            return dict(n=0, p25_s=None, median_s=None, p90_s=None, at_most_30s_pct=None)
        times, counts = np.asarray(sorted(counts.items())).T
        # Repeat integer values of a sparse histogram to use the same quantile convention as workload.
        q25, med, q90 = np.quantile(np.repeat(times, counts), [.25, .5, .9]) / 1000
        return dict(n=int(counts.sum()), p25_s=q25, median_s=med, p90_s=q90,
                    at_most_30s_pct=float(100*counts[times <= 30000].sum()/counts.sum()))

    known, censored = Counter(), Counter()
    stages = range(5) if key[-1] == 0 else (key[-1] - 1,)
    for stage in stages:
        known.update(histograms.get((*key[:-1], stage, True), {}))
        censored.update(histograms.get((*key[:-1], stage, False), {}))
    return dict(documented=summary(known+censored), observed_exit=summary(known), right_censored=sum(censored.values()))


def stage_panel(arrays, extra, receipt, weights, legacy, role):
    support = prior_selector.all_stages(arrays['support'])
    histograms = {tuple(entry['key']): dict(entry['counts']) for entry in receipt['histograms']}
    panel = {}
    for ref, name in enumerate(inputs.PANELS[role]):
        r, q = np.moveaxis(support[:, ref], 1, 0)
        opportunity = 100*delivery.divide(q, r)
        summary = panel[name] = dict(reference=r.sum(axis=0), eligible=q.sum(axis=0),
                                     opportunity=budget.estimate(budget.curves(opportunity, weights)), arms={})
        for a, arm in enumerate(ARMS[:2]):
            choices = {}
            for row, offset in enumerate((0, legacy[a])):
                pred = prior_selector.all_stages(extra['stage_predictions'][:, ref, a, row])
                match = prior_selector.all_stages(arrays['matched'][:, ref, a, offset])
                r_b, q_b, p_b = r[:, None, None, None], q[:, None, None, None], pred[:, :, None, None]
                recall = 100*delivery.divide(match, r_b)
                conditional = 100*delivery.divide(match, q_b)
                precision = np.where(r_b > 0, 100*delivery.divide(match, p_b), np.nan)
                values = mean_defined(np.stack((recall, conditional, precision), axis=-1), axis=1)
                rates = budget.estimate(budget.curves(values, weights))
                counts = match.sum(axis=(0, 1))
                remaining = [[[continuation_counts(histograms, (ref, a, row, clock, task, stage))
                               for stage in range(len(STAGES))] for task in range(2)] for clock in range(2)]
                np.testing.assert_array_equal(counts, [[[stage['documented']['n'] for stage in kind]
                                                        for kind in clock] for clock in remaining])
                choices[str(offset)] = dict(predicted_across_seeds=pred.sum(axis=(0, 1)),
                                            matched_across_seeds=counts, rates=rates, continuation=remaining)
            summary['arms'][arm] = choices
    return panel


def write_rates(path, report):
    with path.open('w', newline='', encoding='utf-8') as stream:
        w = csv.writer(stream)
        w.writerow(('cap', 'panel', 'objective', 'arm', 'offset', 'metric', 'resampling', 'estimate', 'ci95_low',
                    'ci95_high', 'defined_draws', 'point_attainment', 'draws_attaining'))
        for cap, cohorts in report['caps'].items():
            for role, results in cohorts.items():
                objectives = results['objectives'] | {'legacy_nominal_recall': results['legacy']}
                for name, result in objectives.items():
                    for mode in ('fixed', 'reselected'):
                        dat = result[mode]
                        for i, panel in enumerate(report['panels'][role]):
                            for a, offset in enumerate(result['offsets']):
                                for m, metric in enumerate(report['metrics']):
                                    w.writerow((cap, panel, name, ARMS[a], offset, metric, mode,
                                                 *dat['values']['interval'][i][a][m],
                                                 dat['values']['defined_draws'][i][a][m],
                                                 dat['status']['point'][i][a], dat['status']['draws']['pass'][i][a]))


def run(args):
    prior = io.json_checked(args.aggregate/'destination_workload.json', prior_clock.PRIOR_PIN)
    frozen = io.json_checked(args.aggregate/'frozen_workload_clock.json',
                             'f7ede019605ee1449666572843234393c125177e68b3f06ef5abc4e77ab49643')
    sens = io.json_checked(args.aggregate/'operating_sensitivity.json', budget.SENSITIVITY_PIN)
    rng = np.random.default_rng(budget.BOOT_SEED)
    caps = {str(cap): {} for cap in CAPS}
    selections, legacy_selections, stages, receipts, minimum = {}, {}, {}, {}, {}
    for role in inputs.ROLES:
        raw, stage_support, arrays = recount.load_banks(args, role, sens, prior)
        n, refs = raw.shape[:2]
        weights = budget.stats.weights(n, rng)
        path = args.recount/f'{role}.npz'
        receipt = io.json_checked(path.with_suffix('.json'))
        assert receipt['role'] == role and receipt['psgs'] == n and io.file_sha(path) == receipt['bank_sha256']
        assert receipt['protocol_sha256'] == io.file_sha(recount.PLAN)
        assert receipt['code_sha256'] == io.file_sha(Path(recount.__file__))
        assert receipt['destination_receipt'] == prior['input_receipts'][role]
        assert receipt['cost_receipt'] == sens['count_receipts'][role]
        receipts[role] = io.file_sha(path.with_suffix('.json'))
        with np.load(path, allow_pickle=False) as bank:
            extra = dict(bank)
        match = np.concatenate((arrays['matched'], extra['markov'][:, :, None]), axis=2)
        assert match.shape == (n, refs, 3, 81, 4, 2, 2, 5)
        psg = psg_rates(raw, stage_support, extra['symmetric'], match)
        curve = budget.curves(psg, weights)
        floor = budget.stats.FLOORS[role]
        workload, ba = curve[..., M['total_per_hour']], curve[..., M['balanced_accuracy']]
        minimum[role] = np.min(np.where(ba[0] >= floor, workload[0], np.inf), axis=-1)
        for cap in CAPS:
            key = str(cap)
            old = prior['caps'][key]
            if role == 'discovery':
                selections[cap] = {name: choose(curve[:, 0, ..., M[name]], workload[:, 0], ba[:, 0], cap, floor)
                                   for name in OBJECTIVES}
                legacy_selections[cap] = choose(curve[:, 0, :2, :, M['recall_nominal']],
                                                workload[:, 0, :2], ba[:, 0, :2], cap, floor)
            results, selected, status = {}, {}, {}
            for name, choices in selections[cap].items():
                results[name], selected[name], status[name] = both_modes(curve, choices, psg, cap, floor)
            delta = confirmed_minus_symmetric(selected[OBJECTIVES[1]], selected[OBJECTIVES[0]],
                                              status[OBJECTIVES[1]], status[OBJECTIVES[0]])
            legacy = legacy_evaluation(curve[:, :, :2], legacy_selections[cap], psg[:, :, :2], old,
                                       frozen['caps'][key]['evaluation'][role], cap, floor)
            choices_c = selections[cap][OBJECTIVES[1]]
            choices_s = selections[cap][OBJECTIVES[0]]
            both_fit = (choices_c[1:] >= 0) & (choices_s[1:] >= 0)
            contrast = {}
            for mode, values in selected[OBJECTIVES[1]].items():
                contrast[mode] = budget.estimate(values[:, :, 0] - values[:, :, 2])
            caps[key][role] = dict(objectives=results, confirmed_minus_symmetric=delta, legacy=legacy,
                                   different_offset_draws=(both_fit & (choices_c[1:] != choices_s[1:])).sum(axis=0),
                                   waveform_A_minus_Markov_A=contrast)
        if role != 'discovery':
            stages[role] = stage_panel(arrays, extra, receipt, weights, prior['caps'][str(PRIMARY)]['offset'], role)
        print(f'{role}: {n} PSGs, objective comparison and historical rule checks completed', flush=True)
    report = dict(protocol_sha256=io.file_sha(recount.PLAN), code_sha256=io.file_sha(Path(__file__)), receipts=receipts,
                  legacy_report_sha256=io.file_sha(args.aggregate/'frozen_workload_clock.json'),
                  arms=ARMS, panels=inputs.PANELS, metrics=METRICS, paired_metrics=[METRICS[m] for m in DRAW_METRICS],
                  bootstrap=dict(seed=budget.BOOT_SEED, draws=budget.stats.REPLICATES),
                  floors=budget.stats.FLOORS, primary_cap=PRIMARY, objectives=OBJECTIVES,
                  conditions=prior['conditions'], stages=STAGES, endpoints=prior['endpoints'],
                  stage_metrics=STAGE_METRICS, minimum_workload_at_floor=minimum, caps=caps, stage=stages)
    clean = budget.base.original.r3_score.finite(report)
    args.out.mkdir(parents=True, exist_ok=False)
    print('Selection report SHA-256 '+io.json_atomic(args.out/'review_selection.json', clean), flush=True)
    write_rates(args.out/'review_selection.csv', clean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aggregate', 'cost-counts', 'counts', 'recount', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
