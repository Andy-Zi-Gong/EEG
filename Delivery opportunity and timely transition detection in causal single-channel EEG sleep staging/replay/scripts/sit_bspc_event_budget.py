"""Select frozen waveform score offsets under a shared unmatched-event budget."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round11_score as stats
from scripts import sit_bspc_transition_transfer as base

io = base.io
PLAN = Path('decisions/SIT_BSPC_clock_and_budget_20261203.md')
SENSITIVITY_PIN = 'a17feb9256c4e3d08a20deb576da087bea80bc1228aaaf06cc4e7811bcdde310'
BOOT_SEED = 20261230
CAPS = (16, 18, 20, 22, 24)
PRIMARY = 18
METRICS = ('recall', 'unmatched_per_hour', 'precision', 'f1', 'balanced_accuracy')
DELAYS_MS = (0, 1)
ROLES = ('discovery', 'holdout', 'isruc')
COLUMNS = ('stable', 'false_cut', 'change', 'miss', 'predicted_change', 'correct_pair',
           'hit_W', 'hit_N1', 'hit_N2', 'hit_N3', 'hit_R', 'late_pair', 'late_on_stable')


def summarize_rates(raw, stage_support):
    stable, _, anchors, _, predicted, exact = np.moveaxis(raw[..., :6].astype(np.int32), -1, 0)
    late = raw[..., 11].astype(np.int32)
    seeds = raw.shape[-2]
    edges = (stable+anchors)[..., None]
    support = stage_support[:, :, None, None, None, :]
    stage_rates = base.divide(raw[..., 6:11], support)
    ba = 100*base.divide(np.nansum(stage_rates, axis=-1), (support > 0).sum(axis=-1))
    matches = np.stack((exact+late, exact), axis=-1)
    anchors, predicted = anchors[..., None], predicted[..., None]
    assert (matches <= np.minimum(anchors, predicted)).all()
    assert seeds == 4
    recall = 100*base.divide(matches, anchors)
    cost = 120*base.divide(predicted-matches, edges)
    precision = np.where(anchors > 0, 100*base.divide(matches, predicted), np.nan)
    f1 = np.where(anchors > 0, 200*base.divide(matches, anchors+predicted), np.nan)
    ba = np.broadcast_to(ba[..., None], matches.shape)
    metric = np.stack((recall, cost, precision, f1, ba), axis=-1)
    return base.divide(np.nansum(metric, axis=-3), np.isfinite(metric).sum(axis=-3))


def load_counts(root, baseline, role):
    path = root/f'{role}.json'
    receipt = io.json_checked(path, baseline['count_receipts'][role])
    assert receipt['role'] == role and receipt['columns'] == list(COLUMNS)
    assert receipt['arms'] == ['A', 'D', 'Markov A']
    assert receipt['protocol_sha256'] == baseline['protocol_sha256']
    psgs = baseline['support'][role]['psgs']
    refs = len(baseline['panels'][role])
    assert receipt['psgs'] == psgs and io.file_sha(path.with_suffix('.npz')) == receipt['bank_sha256']
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as bank:
        raw, stage_support = bank['counts'], bank['support']
    assert raw.shape == (psgs, refs, 3, len(stats.c.OFFSETS), 4, len(COLUMNS))
    assert stage_support.shape == (psgs, refs, 5)
    stable, changes = raw[:, :, 0, 0, 0, 0], raw[:, :, 0, 0, 0, 2]
    np.testing.assert_array_equal(changes.sum(axis=0), baseline['support'][role]['reference_changes'])
    np.testing.assert_array_equal((stable+changes).sum(axis=0), baseline['support'][role]['eligible_edges'])
    return summarize_rates(raw[:, :, :2], stage_support)


def select(curves, cap, ba_floor=65):
    """Select by recall, unmatched burden, balanced accuracy and offset index."""
    recall, unmatched, _, _, ba = np.moveaxis(curves, -1, 0)
    feasible = np.isfinite(recall) & (unmatched <= cap) & (ba >= ba_floor)
    rule_index = np.broadcast_to(np.arange(curves.shape[-2]), recall.shape)
    selection = np.lexsort((rule_index, -ba, unmatched, -recall, ~feasible), axis=-1)[..., 0]
    return np.where(feasible.any(axis=-1), selection, -1)


def curves(rates, weights):
    flat = np.ascontiguousarray(rates).reshape(len(rates), -1)
    finite = np.isfinite(flat)
    values = base.divide(weights @ np.where(finite, flat, 0.), weights @ finite.astype(float))
    return values.reshape(len(weights), *rates.shape[1:])


def selected(curves, choice):
    n, refs, arms, _, delays, metrics = curves.shape
    assert choice.shape == (n, arms)
    index = np.broadcast_to(choice[:, None, :, None, None, None].clip(min=0), (n, refs, arms, 1, delays, metrics))
    value = np.take_along_axis(curves, index, axis=3).squeeze(axis=3)
    return np.where(choice[:, None, :, None, None] >= 0, value, np.nan)


def estimate(values):
    return dict(interval=stats.stats.summarize(values[0], values[1:]),
                defined_draws=np.isfinite(values[1:]).sum(axis=0))


def outcomes(values, cap, ba_floor):
    recall, unmatched, _, _, ba = np.moveaxis(values, -1, 0)
    qualifies = np.isfinite(recall) & (unmatched <= cap) & (ba >= ba_floor)
    joint = qualifies.all(axis=2)
    return dict(layouts=estimate(values), A_minus_D=estimate(values[:, :, 0]-values[:, :, 1]),
                individual_attainment=qualifies[0].tolist(), joint_attainment=joint[0].tolist(),
                individual_attainment_draws=qualifies[1:].sum(axis=0), joint_attainment_draws=joint[1:].sum(axis=0))


def validate_default(role, values, baseline):
    prev = baseline['settings']['fc17']['evaluation'][role]['estimates']['default']['arms']['estimates']
    prev = np.asarray(prev, dtype=float)
    now = np.asarray(stats.interval(values), dtype=float)
    np.testing.assert_allclose(now[:, :, 0], prev[:, :, [6, 13, 7, 8, 1]], atol=1e-10, rtol=0)
    np.testing.assert_allclose(now[:, :, 1, [0, 2, 3, 4]], prev[:, :, [3, 4, 5, 1]], atol=1e-10, rtol=0)
    np.testing.assert_allclose(now[:, :, 1, 1, 0], prev[:, :, 13, 0]+prev[:, :, 10, 0], atol=1e-10, rtol=0)


def write_csv(report, dest):
    header = ('cap_per_h', 'cohort', 'reference', 'analysis', 'delay_ms', 'layout', 'metric',
              'estimate', 'ci95_low', 'ci95_high', 'defined_draws')
    with (dest/'event_budget.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for cap, result in report['caps'].items():
            for role, p in result['cohorts'].items():
                for fit, rates in p.items():
                    for r, ref in enumerate(report['panels'][role]):
                        for d, delay in enumerate(DELAYS_MS):
                            first = (cap, role, ref, fit, delay)
                            for a, layout in enumerate(base.ARM_NAMES):
                                for m, metric in enumerate(METRICS):
                                    row = rates['layouts']
                                    writer.writerow((*first, layout, metric, *row['interval'][r,a,d,m],
                                                     row['defined_draws'][r,a,d,m]))
                            for m, metric in enumerate(METRICS):
                                row = rates['A_minus_D']
                                writer.writerow((*first, 'A-D', metric, *row['interval'][r,d,m], row['defined_draws'][r,d,m]))
                            writer.writerow((*first, 'both', 'attainment', int(rates['joint_attainment'][r][d]),
                                             '', '', rates['joint_attainment_draws'][r,d]))


def run(args):
    assert not args.out.exists(), 'Choose a fresh output directory'
    baseline = io.json_checked(args.sensitivity_report, SENSITIVITY_PIN)
    assert baseline['seed'] == BOOT_SEED and baseline['repeats'] == stats.REPLICATES
    rng = np.random.default_rng(BOOT_SEED)
    initial_weights = stats.weights(baseline['support']['discovery']['psgs'], rng)
    initial = curves(load_counts(args.cost_counts, baseline, 'discovery'), initial_weights)
    calibration = initial[:, 0, :, :, 0, :]
    choices = {cap: select(calibration, cap) for cap in CAPS}
    for prev, cap in zip(CAPS, CAPS[1:]):
        assert ((choices[prev] < 0) | (choices[cap] >= 0)).all()
    valid_initial = np.isfinite(calibration[0, ..., 0]) & (calibration[0, ..., 4] >= stats.FLOORS['discovery'])
    min_burden = np.min(np.where(valid_initial, calibration[0, ..., 1], np.inf), axis=-1)
    results = {}
    for cap, choice in choices.items():
        print(f'MGH initial {cap}/h: offsets {choice[0].tolist()}, selected in {(choice[1:] >= 0).sum(axis=0).tolist()} draws', flush=True)
        fit = dict(offset_indices=choice[0], feasible_draws=(choice[1:] >= 0).sum(axis=0),
                   jointly_feasible_draws=int((choice[1:] >= 0).all(axis=1).sum()),
                   rule_counts=[np.bincount(choice[1:, a]+1, minlength=len(stats.c.OFFSETS)+1) for a in range(2)])
        results[str(cap)] = dict(selection=fit, cohorts={})
    for role in ROLES:
        if role == 'discovery':
            samples = initial
        else:
            w = stats.weights(baseline['support'][role]['psgs'], rng)
            samples = curves(load_counts(args.cost_counts, baseline, role), w)
            validate_default(role, samples[:, :, :, 0], baseline)
            print(f'{role}: reproduced the issued default event rates and intervals', flush=True)
        for cap, choice in choices.items():
            results[str(cap)]['cohorts'][role] = {
                label: outcomes(selected(samples, rules), cap, stats.FLOORS[role])
                for label, rules in (('reselected', choice), ('fixed', np.broadcast_to(choice[0], choice.shape)))
            }
    report = dict(protocol_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)),
                  operating_sensitivity_sha256=SENSITIVITY_PIN, count_receipts=baseline['count_receipts'],
                  bootstrap_seed=BOOT_SEED, bootstrap_draws=stats.REPLICATES, metrics=METRICS,
                  layouts=base.ARM_NAMES, delays_ms=DELAYS_MS, ba_floors=stats.FLOORS, offsets=stats.c.OFFSETS,
                  primary_cap_per_hour=PRIMARY, initial_min_unmatched_at_ba_floor=min_burden,
                  panels=baseline['panels'], support=baseline['support'], caps=results)
    args.out.mkdir(parents=True, exist_ok=False)
    print('Event budget report SHA-256 '+io.json_atomic(args.out/'event_budget.json',
          base.original.r3_score.finite(report)), flush=True)
    write_csv(report, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cost-counts', 'sensitivity-report', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
