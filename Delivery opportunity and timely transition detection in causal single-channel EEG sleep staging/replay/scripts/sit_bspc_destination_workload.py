"""Summarize two confirmed notification tasks and select under total workload caps."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts import sit_bspc_destination_counts as data
from scripts import sit_bspc_notification_analysis as report
from scripts import sit_bspc_stage_at_delivery as delivery

budget, base, io = data.budget, data.base, data.io
STAGE_PIN = '149b363c7f35d4082fdcfa8079bcca9f4b85befec3362f66969f9ad342cc0762'
FIXED_PIN = '076c33293c8ffa93f057acb20c8def70308e6c9bda7e920a39f9fbbdcd67aacd'
CAPS = (20, 22, 24, 26, 28, 30, 32)
KINDS = ('all', 'W', 'N1', 'N2', 'N3', 'R')
METRICS = ('ordered_recall', 'destination_recall', 'ordered_precision', 'ordered_unmatched_per_hour',
           'total_per_hour', 'balanced_accuracy')
MATCH_GAP = 0.5


def all_stages(values):
    return np.concatenate((values.sum(axis=-1, keepdims=True), values), axis=-1)


def default_panel(support, matches, weights, previous):
    support, matches = all_stages(support), all_stages(matches)
    reference, eligible = support[:, 0], support[:, 1]
    assert np.all(matches <= eligible[:, None, None, None, None, :])
    rates = 100 * delivery.divide(matches, reference[:, None, None, None, None, :])
    ordered, destination = (rates[..., i, :] for i in range(2))
    estimates = report.summaries(rates, weights)
    expected = np.asarray(previous['levels'])[:, :2, 1, 0]
    np.testing.assert_allclose(estimates[..., 0, 0, :], expected, rtol=0, atol=1e-10)
    return dict(references=reference.sum(axis=0), clock_eligible=eligible.sum(axis=0),
                clock_opportunity=base.stats.summarize_record(100*delivery.divide(eligible, reference), weights),
                recall=estimates, destination_minus_ordered=report.summaries(destination-ordered, weights))


def candidate_rates(raw, stage_support, matches):
    stable, _, changes, _, predicted = np.moveaxis(raw[..., :5].astype(np.int32), -1, 0)
    edges = stable + changes
    counts = np.stack((edges, changes, predicted), axis=-1)
    scores = delivery.rates(counts, matches.sum(axis=-1), delivery.EPOCH)
    ba = 100 * delivery.divide(raw[..., 6:11], stage_support[:, :, None, None, None, :])
    ba = delivery.divide(np.nansum(ba, axis=-1), np.isfinite(ba).sum(axis=-1))
    return np.stack((scores[..., 0, 0], scores[..., 1, 0], scores[..., 0, 1], scores[..., 0, 3],
                     scores[..., 0, 4], np.broadcast_to(ba[..., None], scores[..., 0, 4].shape)), axis=-1)


def verify_prior_budget(values, weights, choice, previous, role):
    for cap, item in choice['caps'].items():
        for a, k in enumerate(item['selection']['offset_indices']):
            if k < 0:
                continue
            for r, ref in enumerate(data.inputs.PANELS[role]):
                old = np.asarray(previous['panels'][ref][cap][choice['layouts'][a]]['levels'])[:, 1]
                levels = report.summaries(values[:, r, a, k][:, None], weights)[0]
                np.testing.assert_allclose(levels[:, [0, 2, 3, 4, 5]], old[:, [0, 1, 3, 4, 5]],
                                           rtol=0, atol=1e-10)


def choose(curve, cap, floor):
    """Choose among equal-workload caps by ordered recall, rate, BA and index."""
    recall, _, _, _, total, ba = np.moveaxis(curve, -1, 0)
    feasible = np.isfinite(recall) & (total <= cap) & (ba >= floor)
    indices = np.broadcast_to(np.arange(curve.shape[-2]), feasible.shape)
    best = np.lexsort((indices, -ba, total, -recall, ~feasible), axis=-1)[..., 0]
    return np.where(feasible.any(axis=-1), best, -1)


def evaluate_selection(curve, choices, cap, floor):
    chosen = curve[np.arange(len(curve))[:, None, None], np.arange(curve.shape[1])[None, :, None],
                   np.arange(curve.shape[2])[None, None, :], choices[:, None, :].clip(min=0)]
    chosen = np.where(choices[:, None, :, None] >= 0, chosen, np.nan)
    good = np.isfinite(chosen[..., 0]) & (chosen[..., 4] <= cap) & (chosen[..., 5] >= floor)
    joint = good.all(axis=-1)
    return dict(layouts=budget.estimate(chosen), A_minus_D=budget.estimate(chosen[:, :, 0]-chosen[:, :, 1]),
                attainment=good[0].tolist(), joint_attainment=joint[0].tolist(), attainment_draws=good[1:].sum(axis=0),
                joint_attainment_draws=joint[1:].sum(axis=0))


def workload_support(curves, floor):
    """Describe evaluated offsets at overlapping realized workloads without interpolation."""
    qualified = (curves[..., 5] >= floor) & np.isfinite(curves[..., 0]) & np.isfinite(curves[..., 4])
    ranges = [(float(arm[ok, 4].min()), float(arm[ok, 4].max())) if ok.any() else None
              for arm, ok in zip(curves, qualified)]
    overlap, envelope, neighboring = None, {}, []
    if all(s is not None for s in ranges):
        lower, upper = max(s[0] for s in ranges), min(s[1] for s in ranges)
        if lower <= upper:
            overlap = (lower, upper)
            for cap in range(int(np.ceil(lower)), int(np.floor(upper))+1):
                ids = choose(curves, cap, floor)
                selected = curves[np.arange(len(curves)), ids]
                assert (ids >= 0).all()
                envelope[str(cap)] = dict(offset=ids, total=selected[:, 4], recall=selected[:, 0],
                                          A_minus_D=selected[0, 0]-selected[1, 0])
            rate = curves[..., 4]
            inside = qualified & (rate >= lower) & (rate <= upper)
            a, d = np.where(inside[0, :, None] & inside[1, None, :] & (np.abs(rate[0, :, None]-rate[1, None, :]) <= MATCH_GAP))
            neighboring = [(int(i), int(j), float(rate[0, i]-rate[1, j]), float(curves[0, i, 0]-curves[1, j, 0]))
                           for i, j in zip(a, d)]
    return dict(BA_qualified=qualified.sum(axis=-1), total_ranges=ranges, overlap=overlap,
                common_cap_envelope=envelope, nearby_pairs=neighboring)


def checked_arrays(args, source, role):
    path = args.counts/f'{role}.npz'
    receipt = io.json_checked(path.with_suffix('.json'))
    assert receipt['protocol_sha256'] == data.PLAN_PIN and receipt['role'] == role
    assert receipt['cost_count_receipt'] == source['count_receipts'][role]
    assert receipt['prediction_sha256'] == data.inputs.timing.R6_PRED[role]
    assert receipt['code_sha256'] == io.file_sha(Path(data.__file__))
    assert io.file_sha(path) == receipt['bank_sha256']
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    raw, stage = data.read_issued(args.cost_counts, source, role)
    assert arrays['matched'].shape == (*raw.shape[:-1], len(data.CONDITIONS), len(data.ENDPOINTS), 5)
    np.testing.assert_array_equal(arrays['support'][:, :, 0].sum(axis=-1), raw[:, :, 0, 0, 0, 2])
    return raw, stage, arrays, receipt


def write_csvs(out, results):
    with (out/'destination_notifications.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('grid', 'reference', 'model', 'destination', 'layout', 'added_ms', 'metric',
                         'reference_events', 'clock_eligible_events', 'estimate', 'ci95_low', 'ci95_high'))
        for grid, rows in results['default'].items():
            for ref, models in rows.items():
                for name, panel in models.items():
                    for s, target in enumerate(KINDS):
                        support = (panel['references'][s], panel['clock_eligible'][s])
                        writer.writerow((grid, ref, name, target, 'both', 0, 'clock_opportunity', *support,
                                         *panel['clock_opportunity'][s]))
                        for a, layout in enumerate(results['layouts']):
                            for k, (_, added) in enumerate(data.CONDITIONS):
                                rows = [panel['recall'][a, k, i, s] for i in range(len(data.ENDPOINTS))]
                                rows.append(panel['destination_minus_ordered'][a, k, s])
                                for metric, value in zip((*data.ENDPOINTS, 'destination_minus_ordered'), rows):
                                    writer.writerow((grid, ref, name, target, layout, added, metric, *support, *value))
    with (out/'workload_candidates.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('reference', 'layout', 'offset_index', 'ba_floor', *METRICS))
        for ref, panel in results['candidates'].items():
            for a, layout in enumerate(results['layouts']):
                for index, values in enumerate(panel['levels'][a]):
                    writer.writerow((ref, layout, index, panel['ba_floor'], *values))
    with (out/'workload_caps.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('cap_per_hour', 'reference', 'selection', 'layout', 'offset_index', 'metric',
                         'estimate', 'ci95_low', 'ci95_high', 'defined_or_attaining_draws'))
        for cap, config in results['caps'].items():
            for role, modes in config['evaluation'].items():
                for mode, value in modes.items():
                    for r, ref in enumerate(data.inputs.PANELS[role]):
                        for a, layout in enumerate(results['layouts']):
                            for m, metric in enumerate(METRICS):
                                estimates = value['layouts']
                                writer.writerow((cap, ref, mode, layout, config['offset'][a], metric,
                                                 *estimates['interval'][r, a, m], estimates['defined_draws'][r, a, m]))
                            writer.writerow((cap, ref, mode, layout, config['offset'][a], 'attainment',
                                             int(value['attainment'][r][a]), '', '', value['attainment_draws'][r, a]))
                        contrast = value['A_minus_D']
                        for m, metric in enumerate(METRICS):
                            writer.writerow((cap, ref, mode, 'A-D', '', metric, *contrast['interval'][r, m],
                                             contrast['defined_draws'][r, m]))
                        writer.writerow((cap, ref, mode, 'both', '', 'attainment',
                                         int(value['joint_attainment'][r]), '', '', value['joint_attainment_draws'][r]))


def run(args):
    assert not args.out.exists() and io.file_sha(data.PLAN) == data.PLAN_PIN
    source = io.json_checked(args.sensitivity_report, budget.SENSITIVITY_PIN)
    stage = io.json_checked(args.stage_report, STAGE_PIN)
    prior = io.json_checked(args.event_budget, data.prior.PRIOR_PIN)
    fixed = io.json_checked(args.notification_budget, FIXED_PIN)
    rng_default = np.random.default_rng(base.BOOT_SEED)
    rng_budget = np.random.default_rng(budget.BOOT_SEED)
    defaults, candidates, receipts = {'original': {}, 'nine_lag': {}}, {}, {}
    comparisons, selection = {str(c): {} for c in CAPS}, {}
    for role in budget.ROLES:
        raw, support, arrays, receipt = checked_arrays(args, source, role)
        receipts[role] = receipt
        n = len(raw)
        w_default = rng_default.multinomial(n, np.full(n, 1/n), size=base.N_BOOT).astype(float)
        w_budget = budget.stats.weights(n, rng_budget)
        values = candidate_rates(raw, support, arrays['matched'])
        if role != 'discovery':
            verify_prior_budget(values, w_budget[1:], prior, fixed, role)
            for r, ref in enumerate(data.inputs.PANELS[role]):
                defaults['original'][ref] = {
                    'waveform_cnn': default_panel(arrays['support'][:, r], arrays['matched'][:, r, :, 0],
                                                  w_default, stage['panels']['original'][ref]['waveform_cnn'])}
                defaults['nine_lag'][ref] = {
                    model: default_panel(arrays['nine_support'][:, r], arrays['nine_matched'][:, r, a], w_default,
                                         stage['panels']['nine_lag'][ref][model])
                    for a, model in enumerate(base.ARCHITECTURES)}
        nominal = values[..., 0, :]
        psg = delivery.divide(np.nansum(nominal, axis=4), np.isfinite(nominal).sum(axis=4))
        curve = budget.curves(psg, w_budget)
        floor = budget.stats.FLOORS[role]
        for r, ref in enumerate(data.inputs.PANELS[role]):
            candidates[ref] = dict(ba_floor=floor, levels=curve[0, r], **workload_support(curve[0, r], floor))
        for cap in CAPS:
            key = str(cap)
            if role == 'discovery':
                choices = choose(curve[:, 0], cap, floor)
                selection[key] = choices
            else:
                choices = selection[key]
            comparisons[key][role] = {
                'fixed': evaluate_selection(curve, np.broadcast_to(choices[0], choices.shape), cap, floor),
                'reselected': evaluate_selection(curve, choices, cap, floor)}
        print(f'{role}: summarized {n} authenticated PSGs', flush=True)
    caps = {key: dict(offset=choices[0], feasible_draws=(choices[1:] >= 0).sum(axis=0),
                      jointly_feasible_draws=int((choices[1:] >= 0).all(axis=1).sum()),
                      selection_counts=[np.bincount(choices[1:, a]+1, minlength=82) for a in range(2)],
                      evaluation=comparisons[key]) for key, choices in selection.items()}
    results = dict(protocol_sha256=data.PLAN_PIN, analysis_code_sha256=io.file_sha(Path(__file__)),
                   count_code_sha256=io.file_sha(Path(data.__file__)), input_receipts=receipts,
                   stage_report_sha256=STAGE_PIN, event_budget_sha256=data.prior.PRIOR_PIN,
                   notification_budget_sha256=FIXED_PIN, sensitivity_report_sha256=budget.SENSITIVITY_PIN,
                   bootstrap_default=dict(seed=base.BOOT_SEED, draws=base.N_BOOT),
                   bootstrap_workload=dict(seed=budget.BOOT_SEED, draws=budget.stats.REPLICATES),
                   layouts=base.ARM_NAMES, conditions=data.CONDITIONS, endpoints=data.ENDPOINTS, stages=KINDS,
                   metrics=METRICS, offsets=budget.stats.c.OFFSETS, close_pair_max_difference=MATCH_GAP,
                   default=defaults, candidates=candidates, caps=caps)
    args.out.mkdir(parents=True)
    write_csvs(args.out, results)
    digest = io.json_atomic(args.out/'destination_workload.json', base.original.r3_score.finite(results))
    print(f'destination_workload.json SHA-256 {digest}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('counts', 'cost-counts', 'stage-report', 'sensitivity-report', 'event-budget', 'notification-budget', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
