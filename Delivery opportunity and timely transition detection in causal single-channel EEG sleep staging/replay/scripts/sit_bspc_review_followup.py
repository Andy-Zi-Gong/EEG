"""Test changes in the waveform layout contrast and score post-boundary recovery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts import sit_bspc_review_clock as clock
from scripts import sit_bspc_review_inputs as inputs
from scripts import sit_bspc_review_waveform as wave

io = inputs.io
stats = clock.timing_score.s
timing = inputs.timing
scoring = wave.scoring
PLAN = Path('decisions/SIT_BSPC_review_followup_20261203.md')
WAVEFORM_REPORT = 'a6f14641ae585d52f4eb3b6cf19c710efda083cf94472fcbc86cafd014f2341a'
DEADLINES_S = (30, 60)
TIMING_METRICS = ('recall', 'precision', 'f1')


def save(path, **content):
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(protocol_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)))
    digest = io.json_atomic(path, clock.timing_score.r3.finite(dict(metadata, **content)))
    print(f'{path.name} SHA-256 {digest}', flush=True)


def load_waveform_bank(args, issued, role):
    root = args.counts/role
    receipt = io.json_checked(root.with_suffix('.json'), issued['inputs'][role])
    filename = root.with_suffix('.npz')
    issued_counts_pin = inputs.pins.ROUND6_COUNTS[role]
    io.require(receipt['role'] == role and receipt['zero_offset_matches_archive'] and
               receipt['protocol_sha256'] == issued['protocol_sha256'] and
               receipt['original_count_sha256'] == issued_counts_pin and
               receipt['original_call_sha256'] == timing.R6_PRED[role] and
               receipt['counts_sha256'] == io.file_sha(filename), 'Authenticated waveform bank')
    archive_receipt, archived = inputs.original.load(args.evidence/'round6/counts', role, issued_counts_pin)
    n = len(archive_receipt['scored'])
    with np.load(filename, allow_pickle=False) as bank:
        raw = bank['counts']
        support = bank['support']
        np.testing.assert_array_equal(support, archived['wave_classes'][:, :, 0, 0].sum(axis=-1))
        np.testing.assert_array_equal(raw[:, :, :, 0, :, :5], archived['wave_edges'])
        np.testing.assert_array_equal(raw[:, :, :, 0, :, 5], archived['wave_types'][..., 2].sum(axis=-1))
        values = [wave.average_rates(raw[:, :, a], support) for a in range(2)]
    expected = (n, len(inputs.PANELS[role]), len(wave.r11.OFFSETS), len(wave.METRICS))
    io.require(receipt['psgs'] == n and all(v.shape == expected for v in values), 'Issued cohort dimensions')
    return values, n


def layout_change(default, calibrated):
    """Form a signed difference of paired A-minus-D contrasts in each draw."""
    change = (calibrated[:, 0] - calibrated[:, 1]) - (default[:, 0] - default[:, 1])
    return dict(estimates=scoring.interval(change),
                defined_draws=np.isfinite(change[1:]).sum(axis=0).tolist())


def verify_summary(actual, expected):
    for key, value in expected.items():
        if isinstance(value, dict):
            verify_summary(actual[key], value)
        else:
            np.testing.assert_allclose(actual[key], value, rtol=0, atol=1e-10)


def calibration(args):
    issued = io.json_checked(args.waveform_report, WAVEFORM_REPORT)
    io.require(issued['metric_order'] == list(wave.METRICS) and issued['bootstrap_seed'] == wave.BOOT_SEED and
               issued['repeats'] == scoring.REPLICATES, 'Issued metrics and resampling')
    np.testing.assert_array_equal(issued['offsets'], wave.r11.OFFSETS)
    rng = np.random.default_rng(wave.BOOT_SEED)
    values, weights = {}, {}
    for role in inputs.ROLES:
        values[role], n = load_waveform_bank(args, issued, role)
        weights[role] = scoring.weights(n, rng)
    choices = wave.controls.select_pair(*[scoring.curves(x[:, 0], weights['discovery']) for x in values['discovery']])
    fits = int((choices[1:] >= 0).all(axis=-1).sum())
    np.testing.assert_array_equal(choices[0], issued['calibration']['selected'])
    io.require(fits == issued['calibration']['calibration_fits'], 'Reproduced calibration fits')

    results = {}
    for role in clock.ROLES:
        w = weights[role]
        default = [scoring.evaluate(x, np.zeros(len(w), dtype=int), w) for x in values[role]]
        calibrated = [scoring.evaluate(x, choices[:, a], w) for a, x in enumerate(values[role])]
        fixed = [scoring.evaluate(x, np.full(len(w), choices[0, a]), w) for a, x in enumerate(values[role])]
        summary = issued['evaluation'][role]
        verify_summary(wave.evaluation(*default, *default, scoring.FLOORS[role]), summary['default'])
        verify_summary(wave.evaluation(*calibrated, *fixed, scoring.FLOORS[role]), summary['transported'])
        default, reselected, fixed = (np.stack(v, axis=1) for v in (default, calibrated, fixed))
        results[role] = dict(default_A_minus_D=summary['default']['A_minus_D'],
                             calibrated_A_minus_D=summary['transported']['A_minus_D'],
                             change_reselected=layout_change(default, reselected),
                             change_fixed=layout_change(default, fixed),
                             attainment=summary['transported']['attainment'])
        print(f'{role}: matched issued zero-offset and calibrated contrasts, intervals and attainment', flush=True)
    save(args.out, waveform_report_sha256=WAVEFORM_REPORT, count_receipts=issued['inputs'],
         bootstrap_seed=wave.BOOT_SEED, repeats=issued['repeats'], calibration_fits=fits,
         selected=choices[0], panels=inputs.PANELS, metric_order=wave.METRICS,
         contrast='(A_cal - D_cal) - (A_default - D_default)', results=results)


def one_to_one(reference, predicted, max_lag):
    """Match clock indices with 0 <= j-t <= max_lag, minimizing total lag among maxima."""
    if not len(reference) or not len(predicted):
        return 0
    if max_lag == 0:
        return len(np.intersect1d(reference, predicted, assume_unique=True))
    lag = predicted[None, :] - reference[:, None]
    eligible = (lag >= 0) & (lag <= max_lag)
    penalty = min(len(reference), len(predicted))*max_lag + 1
    row, col = linear_sum_assignment(np.where(eligible, lag, penalty))
    return int(eligible[row, col].sum())


def post_boundary_counts(axis, labels, calls, second=None):
    """Return reference support, all predicted cuts and typed matches at each deadline."""
    edges, right, change = timing.r4.edges(axis, labels, calls)
    truth = labels[axis].astype(np.int16)
    if second is not None:
        both = labels[axis] == second[axis]
        change &= both[right-1] & both[right]
    kinds = 5*truth[right-1] + truth[right]
    breaks = np.flatnonzero(np.diff(axis[right]) != 1) + 1
    matches = np.zeros((*calls.shape[:-1], len(DEADLINES_S)), dtype=np.int32)
    for block in np.split(np.arange(len(right)), breaks):
        ref = block[change[block]]
        if not len(ref):
            continue
        ref_kind = kinds[ref]
        ref_clock = axis[right[ref]]
        after = right[block]
        for index in np.ndindex(calls.shape[:-1]):
            prediction = calls[index].astype(np.int16)
            cut = prediction[after-1] != prediction[after]
            pred_kind = (5*prediction[after-1] + prediction[after])[cut]
            pred_clock = axis[after[cut]]
            for kind in np.intersect1d(ref_kind, pred_kind):
                labels_at = ref_clock[ref_kind == kind]
                predictions_at = pred_clock[pred_kind == kind]
                for k, seconds in enumerate(DEADLINES_S):
                    matches[index+(k,)] += one_to_one(labels_at, predictions_at, seconds//30-1)
    return int(change.sum()), edges[..., 4], matches


def timing_row(grid, anchors, index, name):
    axis, calls = grid.calls(name)
    refs = grid.refs(name)
    panels = [(ref, None) for ref in refs]
    if grid.isruc:
        panels.append(tuple(refs))
    rows = []
    for p, (labels, second) in enumerate(panels):
        support, predicted, matches = post_boundary_counts(axis, labels, calls, second)
        typed = anchors['timing'][index, p, ..., 1, :, :].sum(axis=-1)
        np.testing.assert_array_equal(matches[..., 0], typed[..., 0])
        np.testing.assert_array_equal(predicted, grid.counts['wave_edges'][index, p if second is None else 0, ..., 4])
        io.require(support == int(anchors['timing_support'][index, p]), 'Issued reference change support')
        io.require((matches[..., 0] <= matches[..., 1]).all() and (matches[..., 1] <= typed[..., 1]).all() and
                   (matches <= support).all() and (matches <= predicted[..., None]).all(), 'Deadline match bounds')
        rows.append((support, predicted, matches))
    return tuple(np.stack(v) for v in zip(*rows))


def timing_summary(support, predicted, matches, weights):
    reference = support[..., None, None, None]
    predicted = predicted[..., None]
    divide = timing.r4.divide
    raw = 100*np.stack((divide(matches, reference), divide(matches, predicted),
                        divide(2*matches, reference+predicted)), axis=-1)
    raw[~(support > 0)] = np.nan
    values = divide(np.nansum(raw, axis=3), np.isfinite(raw).sum(axis=3))
    # PSGs have the same reference denominator for both layouts. Precision omits zero predictions.
    point, boot = stats.draws(values, weights)
    absolute = stats.summarize(point, boot)
    contrast = stats.summarize(point[:, 0]-point[:, 1], boot[:, :, 0]-boot[:, :, 1])
    return dict(absolute=absolute, A_minus_D=contrast, reference_changes=support.sum(axis=0),
                psgs_with_reference_changes=(support > 0).sum(axis=0),
                psg_support_by_metric=np.isfinite(values).sum(axis=0))


def recovery(args):
    rng = np.random.default_rng(timing.BOOT_SEED)
    initial, _ = inputs.original.load(args.evidence/'round6/counts', 'discovery', inputs.pins.ROUND6_COUNTS['discovery'])
    clock.timing_score.draw_weights(len(initial['scored']), rng)
    results, pins = {}, {}
    for role, raw in (('holdout', args.mgh_verification), ('isruc', args.isruc)):
        grid = inputs.OriginalGrid(args.evidence, role, raw)
        pin = clock.pins.R8_COUNTS[role]
        receipt, anchors = clock.timing_score.load(args.evidence/'round8/counts', role, pin)
        io.require(receipt['scored'] == grid.names and receipt['wave_prediction_sha256'] == timing.R6_PRED[role],
                   'Original timing support and frozen calls')

        def measure(item):
            return timing_row(grid, anchors, *item)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(measure, enumerate(grid.names)))
        support, cuts, matches = (np.stack(v) for v in zip(*rows))
        weights = clock.timing_score.draw_weights(len(grid.names), rng)
        results[role] = timing_summary(support, cuts, matches, weights)
        pins[role] = dict(wave_prediction_sha256=timing.R6_PRED[role],
                          count_receipt_sha256=inputs.pins.ROUND6_COUNTS[role], timing_receipt_sha256=pin)
        print(f'{role}: verified {len(rows)} PSGs against the archived exact counts and eligible predictions', flush=True)
    save(args.out, inputs=pins, panels=dict(holdout=inputs.PANELS['holdout'],
                                           isruc=(*inputs.PANELS['isruc'], 'ISRUC-I expert-agreed')),
         bootstrap_seed=timing.BOOT_SEED, repeats=timing.r7.BOOTSTRAP, deadlines_s=DEADLINES_S,
         min_availability_s=30, layouts=wave.ARMS, metric_order=TIMING_METRICS, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest='mode', required=True)
    cal = mode.add_parser('calibration')
    cal.add_argument('--counts', type=Path, required=True)
    cal.add_argument('--waveform-report', type=Path, required=True)
    clock_parser = mode.add_parser('recovery')
    clock_parser.add_argument('--mgh-verification', type=Path, required=True)
    clock_parser.add_argument('--isruc', type=Path, required=True)
    clock_parser.add_argument('--workers', type=int, default=4, choices=range(1, 7))
    for sub in (cal, clock_parser):
        sub.add_argument('--evidence', type=Path, required=True)
        sub.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    io.require(not args.out.exists(), 'Choose a new report path')
    (calibration if args.mode == 'calibration' else recovery)(args)


if __name__ == '__main__':
    main()
