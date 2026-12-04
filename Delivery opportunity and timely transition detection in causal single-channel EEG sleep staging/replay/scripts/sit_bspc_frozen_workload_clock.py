"""Rescore nominally selected notification rules without changing any predicted labels."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import sit_bspc_destination_workload as previous

budget, base, data, delivery, io = previous.budget, previous.base, previous.data, previous.delivery, previous.io
PLAN = Path('decisions/SIT_BSPC_frozen_workload_clock_20261204.md')
PLAN_PIN = 'e27898dcd4f88a936bd48f4530ce71a771d06b588439efc8b7277916b6e9a65d'
PRIOR_PIN = '1b7bba6a4c385a1fe677b70a7f70f6ac97aae6a53fa1f455b355bf03672e9bd2'
ENDPOINT_METRICS = ('recall', 'precision', 'eligible_recall')


def edge_totals(axis, ref, calls):
    scored = (np.diff(axis) == 1) & (ref[:-1] >= 0) & (ref[1:] >= 0)
    cuts = (calls[..., :-1][..., scored] != calls[..., 1:][..., scored]).sum(axis=-1)
    edges = np.broadcast_to(scored.sum(), cuts.shape)
    changes = np.broadcast_to((ref[:-1][scored] != ref[1:][scored]).sum(), cuts.shape)
    return np.stack((edges, changes, cuts), axis=-1)


def nine_edge_totals(args, role, arrays, receipt):
    # Recheck original labels and calls; no EEG read, prediction, or fit is needed.
    raw = args.mgh_verification if role == 'holdout' else args.isruc
    if role == 'holdout':
        original = io.json_checked(args.evidence/'round6/counts/holdout.json', base.ROUND6_COUNTS[role])
        _, checksums, _, _ = io.catalog(raw, fetch=False)
        for name in original['scored']:
            head, _, stage, wfdb = io.keys(name)
            for path in (head, stage, wfdb):
                assert io.file_sha(raw/path) == checksums[path], 'Use authorized local MGH references'
    cohort = base.archive.Cohort(SimpleNamespace(role=role, raw=raw, evidence=args.evidence,
                                 isruc_prediction=args.evidence/'round10/isruc_prediction',
                                 isruc_sha256=base.PINS['isruc_prediction/sealed.json']))
    assert io.hashlib.sha256('\n'.join(cohort.names).encode()).hexdigest() == receipt['scored_order_sha256']

    def count(item):
        i, name = item
        refs, _, axis, _, _, calls, _, _ = cohort.one(name, architecture=True)
        result = []
        for r, ref in enumerate(refs):
            label = ref[axis]
            support, matched = data.confirmed_counts(axis, label, calls)
            np.testing.assert_array_equal(support, arrays['nine_support'][i, r])
            np.testing.assert_array_equal(matched, arrays['nine_matched'][i, r])
            result.append(edge_totals(axis, label, calls))
        return np.stack(result)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return np.stack(list(pool.map(count, enumerate(cohort.names))))


def endpoint_values(counts, eligible, matches):
    """Retain the PSG and seed denominators, including missing precision support."""
    assert np.all(matches <= eligible[:, None, None, None, None])
    assert np.all(matches <= counts[..., 2, None, None])
    rates = delivery.rates(counts, matches, delivery.EPOCH)
    conditional = 100*delivery.divide(matches, eligible[:, None, None, None, None])
    return np.stack((rates[..., 0], rates[..., 1], conditional), axis=-1)


def endpoint_panel(counts, support, matches, weights, prior, stage):
    refs, eligible = support.sum(axis=-1).T
    np.testing.assert_array_equal(counts[..., 1], np.broadcast_to(refs[:, None, None], counts.shape[:-1]))
    match = matches.sum(axis=-1)
    values = endpoint_values(counts, eligible, match)
    summary = previous.report.summaries(values, weights)
    np.testing.assert_allclose(summary[..., 0, :], np.asarray(prior['recall'])[..., 0, :], rtol=0, atol=1e-10)
    np.testing.assert_allclose(summary[:, :, 0, 1, :], np.asarray(stage['levels'])[:, :2, 1, 1], rtol=0, atol=1e-10)
    assert refs.sum() == stage['changes'] and counts[:, 0, 0, 0].sum() == stage['scored_edges']
    predicted = counts[..., 2].sum(axis=(0, 2))
    unmatched = predicted[:, None, None] - match.sum(axis=(0, 2))
    return dict(reference_events=refs.sum(), eligible_events=eligible.sum(), reference_psgs=(refs > 0).sum(),
                eligible_psgs=(eligible > 0).sum(), opportunity=prior['clock_opportunity'][0],
                predicted_across_seeds=predicted, unmatched_across_seeds=unmatched,
                levels=summary, precision_psgs=np.isfinite(values[:, :, :, 0, 0, 1]).any(axis=2).sum(axis=0),
                destination_minus_ordered=previous.report.summaries(values[..., 1, :] - values[..., 0, :], weights))


def evaluate(curve, choices, cap, floor):
    selected = budget.selected(curve, choices)
    recall, _, _, _, total, ba = np.moveaxis(selected, -1, 0)
    np.testing.assert_array_equal(total[..., 0], total[..., 1])
    np.testing.assert_array_equal(ba[..., 0], ba[..., 1])
    good = np.isfinite(recall) & (total <= cap) & (ba >= floor)
    np.testing.assert_array_equal(good[..., 0], good[..., 1])
    good = good[..., 0]
    delta = selected[:, :, 0] - selected[:, :, 1]
    joint = good.all(axis=2)
    return dict(layouts=budget.estimate(selected), A_minus_D=budget.estimate(delta),
                contrast_change=budget.estimate(delta[:, :, 1] - delta[:, :, 0]),
                attainment=good[0].tolist(), joint_attainment=joint[0].tolist(),
                attainment_draws=good[1:].sum(axis=0), joint_attainment_draws=joint[1:].sum(axis=0))


def check_evaluation(new, old):
    for key in ('attainment', 'joint_attainment', 'attainment_draws', 'joint_attainment_draws'):
        np.testing.assert_array_equal(new[key], old[key])
    for key in ('layouts', 'A_minus_D'):
        np.testing.assert_allclose(new[key]['interval'][..., 0, :, :], np.asarray(old[key]['interval'], float),
                                    rtol=0, atol=1e-10)
        np.testing.assert_array_equal(new[key]['defined_draws'][..., 0, :], old[key]['defined_draws'])


def run(args):
    assert not args.out.exists() and io.file_sha(PLAN) == PLAN_PIN
    prior = io.json_checked(args.destination_report, PRIOR_PIN)
    source = io.json_checked(args.sensitivity_report, budget.SENSITIVITY_PIN)
    stage = io.json_checked(args.stage_report, previous.STAGE_PIN)
    rng_default = np.random.default_rng(base.BOOT_SEED)
    rng_workload = np.random.default_rng(budget.BOOT_SEED)
    panels, caps, selections = {'original': {}, 'nine_lag': {}}, {}, {}
    for role in budget.ROLES:
        raw, stage_support, arrays, receipt = previous.checked_arrays(args, source, role)
        assert receipt == prior['input_receipts'][role]
        n = len(raw)
        w_default = rng_default.multinomial(n, np.full(n, 1/n), size=base.N_BOOT).astype(float)
        w_workload = budget.stats.weights(n, rng_workload)
        values = previous.candidate_rates(raw, stage_support, arrays['matched'])
        psg = delivery.divide(np.nansum(values, axis=4), np.isfinite(values).sum(axis=4))
        curve = budget.curves(psg, w_workload)
        floor = budget.stats.FLOORS[role]
        for cap in previous.CAPS:
            key = str(cap)
            old = prior['caps'][key]
            if role == 'discovery':
                choices = previous.choose(curve[:, 0, :, :, 0], cap, floor)
                selections[key] = choices
                np.testing.assert_array_equal(choices[0], old['offset'])
                np.testing.assert_array_equal((choices[1:] >= 0).sum(axis=0), old['feasible_draws'])
                assert (choices[1:] >= 0).all(axis=1).sum() == old['jointly_feasible_draws']
                np.testing.assert_array_equal([np.bincount(choices[1:, a]+1, minlength=82) for a in range(2)],
                                              old['selection_counts'])
                caps[key] = {k: old[k] for k in ('offset', 'feasible_draws', 'jointly_feasible_draws')}
                caps[key]['evaluation'] = {}
            choices = selections[key]
            result = {}
            for mode, selected in (('fixed', np.broadcast_to(choices[0], choices.shape)), ('reselected', choices)):
                result[mode] = evaluate(curve, selected, cap, floor)
                check_evaluation(result[mode], old['evaluation'][role][mode])
            caps[key]['evaluation'][role] = result
        if role != 'discovery':
            original = raw[:, :, :, 0].astype(np.int32)
            original_counts = np.stack((original[..., 0] + original[..., 2], original[..., 2], original[..., 4]), axis=-1)
            nine_counts = nine_edge_totals(args, role, arrays, receipt)
            for r, ref in enumerate(data.inputs.PANELS[role]):
                for grid, models, counts in (('nine_lag', base.ARCHITECTURES, nine_counts),
                                             ('original', base.ARCHITECTURES[:1], original_counts[:, :, None])):
                    prefix = 'nine_' if grid == 'nine_lag' else ''
                    matches = arrays[prefix + 'matched'] if prefix else arrays['matched'][:, :, None, :, 0]
                    support = arrays[prefix + 'support'][:, r]
                    panels[grid][ref] = {model: endpoint_panel(counts[:, r, a], support, matches[:, r, a], w_default,
                        prior['default'][grid][ref][model], stage['panels'][grid][ref][model])
                        for a, model in enumerate(models)}
        print(f'{role}: {n} PSGs verified', flush=True)
    return dict(protocol_sha256=PLAN_PIN, analysis_code_sha256=io.file_sha(Path(__file__)),
                prior_report_sha256=PRIOR_PIN, stage_report_sha256=previous.STAGE_PIN,
                sensitivity_report_sha256=budget.SENSITIVITY_PIN, input_receipts=prior['input_receipts'],
                bootstrap_default=prior['bootstrap_default'], bootstrap_workload=prior['bootstrap_workload'],
                layouts=prior['layouts'], offsets=prior['offsets'], conditions=prior['conditions'],
                endpoints=prior['endpoints'], endpoint_metrics=ENDPOINT_METRICS, workload_metrics=previous.METRICS,
                reference_panels=data.inputs.PANELS, ba_floors=budget.stats.FLOORS,
                default=panels, caps=caps)


def export(out, result):
    with (out/'frozen_endpoint_rates.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('grid', 'reference', 'model', 'layout', 'added_ms', 'endpoint', 'metric',
                         'reference_events', 'clock_eligible_events', 'estimate', 'ci95_low', 'ci95_high'))
        for grid, refs in result['default'].items():
            for ref, models in refs.items():
                for model, panel in models.items():
                    for a, layout in enumerate(result['layouts']):
                        for k, (_, ms) in enumerate(result['conditions']):
                            for e, endpoint in enumerate(result['endpoints']):
                                for m, metric in enumerate(ENDPOINT_METRICS):
                                    writer.writerow((grid, ref, model, layout, ms, endpoint, metric,
                                        panel['reference_events'], panel['eligible_events'], *panel['levels'][a, k, e, m]))
    with (out/'frozen_workload_attainment.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('cap', 'reference', 'selection', 'offset_A', 'offset_D', 'initial_feasible_A_draws',
                         'initial_feasible_D_draws', 'initial_feasible_both_draws', 'joint_point_attained',
                         'joint_attained_draws', 'all_draws'))
        for cap, item in result['caps'].items():
            for role, panel in item['evaluation'].items():
                for mode, estimates in panel.items():
                    for r, ref in enumerate(result['reference_panels'][role]):
                        writer.writerow((cap, ref, mode, *item['offset'], *item['feasible_draws'],
                            item['jointly_feasible_draws'], int(estimates['joint_attainment'][r]),
                            estimates['joint_attainment_draws'][r], result['bootstrap_workload']['draws']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('counts', 'cost-counts', 'stage-report', 'sensitivity-report', 'destination-report',
                 'evidence', 'mgh-verification', 'isruc', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=2)
    args = parser.parse_args()
    result = run(args)
    args.out.mkdir(parents=True)
    export(args.out, result)
    pin = io.json_atomic(args.out/'frozen_workload_clock.json', base.original.r3_score.finite(result))
    print(f'frozen_workload_clock.json SHA-256 {pin}', flush=True)


if __name__ == '__main__':
    main()
