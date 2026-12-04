"""Score held-out 30/60 s ordered recovery with the issued waveform calibration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_review_followup as prior

wave, inputs, io = prior.wave, prior.inputs, prior.io
scoring, r10 = wave.scoring, wave.r10
ROLES = ('holdout', 'isruc')
PANELS = {**inputs.PANELS, 'isruc': (*inputs.PANELS['isruc'], 'ISRUC-I expert-agreed')}
PLAN = Path('decisions/SIT_BSPC_calibrated_deadline_20261203.md')
DEFAULT_REPORT = '66f2dde07bf9edd9a455006ccb7da5d9456aaa28e0ab56bf770e42ab9ef3b79b'


def ordered_counts(axis, labels, calls, second=None):
    edges, right, change = r10.r4.edges(axis, labels, calls)
    if second is not None:
        agree = labels[axis] == second[axis]
        change &= agree[right - 1] & agree[right]
    truth = labels[axis].astype(np.int16)
    reference = 5 * truth[right - 1] + truth[right]
    predicted = 5 * calls[..., right - 1].astype(np.int16) + calls[..., right]
    exact = (predicted == reference) & change
    # A non-self ordered stage pair cannot recur on two consecutive edges.
    # Within each pair, the eligible t or t+1 matches therefore cannot conflict.
    late = ((predicted[..., 1:] == reference[:-1]) & change[:-1] &
            (np.diff(axis[right]) == 1))
    at_30 = exact.sum(axis=-1, dtype=np.int32)
    matches = np.stack((at_30, at_30 + late.sum(axis=-1, dtype=np.int32)), axis=-1)
    cuts = edges[..., 4]
    support = int(change.sum())
    io.require((matches <= support).all() and (matches <= cuts[..., None]).all(), 'Deadline match bounds')
    return support, cuts, matches


def issued_design(args):
    report = io.json_checked(args.waveform_report, prior.WAVEFORM_REPORT)
    io.require(report['bootstrap_seed'] == wave.BOOT_SEED and report['repeats'] == scoring.REPLICATES and
               report['metric_order'] == list(wave.METRICS), 'Issued bootstrap and score metrics')
    np.testing.assert_array_equal(report['offsets'], wave.r11.OFFSETS)
    rng = np.random.default_rng(wave.BOOT_SEED)
    rates, weights = {}, {}
    for role in inputs.ROLES:
        rates[role], n = prior.load_waveform_bank(args, report, role)
        weights[role] = scoring.weights(n, rng)
    curves = [scoring.curves(x[:, 0], weights['discovery']) for x in rates['discovery']]
    choices = wave.controls.select_pair(*curves)
    fits = int((choices[1:] >= 0).all(axis=-1).sum())
    np.testing.assert_array_equal(choices[0], report['calibration']['selected'])
    io.require(fits == report['calibration']['calibration_fits'], 'Issued joint calibration fit count')
    indices = np.unique(np.r_[0, choices[choices >= 0]])
    return report, rates, weights, choices, indices


def recount(args):
    import torch
    from scripts import sit_bspc_round2_hmc_fit as original_fit
    from scripts import sit_bspc_round3_cohort as cohort
    from scripts import sit_bspc_round3_predict as replay
    from scripts import sit_bspc_window_factorial as gpu

    report, _, _, choices, indices = issued_design(args)
    print(f'Observed rule indices: {choices[0].tolist()}; replayed candidates: {indices.tolist()}', flush=True)
    cnn = replay.cnn
    fit_dir = args.evidence/'round2/fits'
    fit, _ = original_fit.validate(fit_dir, cohort.HMC_FIT)
    io.require(fit['context']['cnn_sha256'] == io.file_sha(Path(cnn.__file__)) and
               original_fit.SEEDS == r10.r5.SEEDS, 'Original waveform code and seeds')
    device = gpu.configure_device()
    models = [[replay.load_model(cnn.CausalCNN, fit_dir/f'{arm}_{seed}.npz', device)
               for seed in original_fit.SEEDS] for arm in original_fit.ARMS]
    args.out.mkdir(parents=True, exist_ok=True)
    for role in args.roles:
        out = args.out/role
        io.require(not any(out.with_suffix(ext).exists() for ext in ('.npz', '.json')), 'Use a fresh count path')
        grid = inputs.open_grid(args, role)
        with np.load(args.counts/f'{role}.npz', allow_pickle=False) as archive:
            issued = np.take(archive['counts'], indices, axis=3)
        pin = prior.clock.pins.R8_COUNTS[role]
        receipt, anchors = prior.clock.timing_score.load(args.evidence/'round8/counts', role, pin)
        io.require(receipt['scored'] == grid.names and receipt['wave_prediction_sha256'] == inputs.timing.R6_PRED[role],
                   'Issued timing support and waveform calls')
        rows = []
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for first in range(0, len(grid.names), args.workers):
                names = grid.names[first:first + args.workers]
                for name, (axis, ids, waves) in zip(names, pool.map(grid.waveforms, names)):
                    i = len(rows)
                    old_axis, old_calls = grid.calls(name)
                    np.testing.assert_array_equal(axis, old_axis)
                    bank = cnn.waveform_bank(waves, fit['context']['rms_uv'], device)
                    policy = []
                    for a, lags in enumerate(original_fit.LAGS):
                        positions = r10.r4.physical_positions(ids, axis, lags)
                        logits = np.stack([wave.logits(model, bank, positions) for model in models[a]])
                        io.require(np.isfinite(logits).all(), 'Finite replayed waveform logits')
                        np.testing.assert_array_equal(logits.argmax(axis=-1), old_calls[a])
                        calls = r10.intercepts(r10.normalize(logits), wave.r11.OFFSETS[indices])
                        np.testing.assert_array_equal(calls[0], old_calls[a])
                        policy.append(calls)
                    del bank
                    policy = np.stack(policy)
                    refs = grid.refs(name)
                    panels = [(ref, None) for ref in refs]
                    if grid.isruc:
                        panels.append(tuple(refs))
                    summaries = []
                    for k, (ref, second) in enumerate(panels):
                        if second is None:
                            exact = r10.counts(r10.count_context(axis, ref), policy)
                            np.testing.assert_array_equal(exact, issued[i, k])
                        support, cuts, matches = ordered_counts(axis, ref, policy, second)
                        np.testing.assert_array_equal(cuts, issued[i, k if second is None else 0, ..., 4])
                        if second is None:
                            np.testing.assert_array_equal(matches[..., 0], issued[i, k, ..., 5])
                        known = anchors['timing'][i, k, ..., 1, :, :].sum(axis=-1)
                        np.testing.assert_array_equal(matches[:, 0, :, 0], known[..., 0])
                        io.require(support == anchors['timing_support'][i, k] and
                                   (matches[:, 0, :, 1] <= known[..., 1]).all(), 'Archived timing bounds')
                        summaries.append((support, cuts, matches))
                    rows.append(tuple(np.stack(v) for v in zip(*summaries)))
                    if len(rows) % 24 == 0 or len(rows) == len(grid.names):
                        print(f'{role}: verified {len(rows)}/{len(grid.names)} ({perf_counter()-start:.1f} s)', flush=True)
        support, cuts, matches = (np.stack(v) for v in zip(*rows))
        digest = io.npz_atomic(out.with_suffix('.npz'), support=support, cuts=cuts, matches=matches, indices=indices)
        pin = io.json_atomic(out.with_suffix('.json'), dict(role=role, psgs=len(rows), count_sha256=digest,
                 original_waveform_bank_receipt=report['inputs'][role], timing_receipt=pin,
                 waveform_report_sha256=prior.WAVEFORM_REPORT, code_sha256=io.file_sha(Path(__file__)),
                 protocol_sha256=io.file_sha(PLAN), torch=str(torch.__version__), cuda=torch.version.cuda,
                 gpu=torch.cuda.get_device_name(device)))
        print(f'{role} timing bank receipt SHA-256 {pin}', flush=True)


def metric_values(support, cuts, matches):
    ref = support[..., None, None, None, None]
    pred = cuts[..., None]
    divide = r10.r4.divide
    metrics = 100 * np.stack((divide(matches, ref), divide(matches, pred), divide(2*matches, ref+pred)), axis=-1)
    metrics[~(support > 0)] = np.nan
    return divide(np.nansum(metrics, axis=4), np.isfinite(metrics).sum(axis=4))


def summarize(args):
    issued, rates, weights, choices, indices = issued_design(args)
    default_report = io.json_checked(args.default_report, DEFAULT_REPORT)
    results, pins = {}, {}
    for role in ROLES:
        root = args.timing_counts/role
        pin = io.json_checked(root.with_suffix('.json'))
        source = root.with_suffix('.npz')
        io.require(pin['role'] == role and pin['psgs'] == weights[role].shape[-1] and
                   pin['count_sha256'] == io.file_sha(source) and pin['protocol_sha256'] == io.file_sha(PLAN) and
                   pin['code_sha256'] == io.file_sha(Path(__file__)) and
                   pin['waveform_report_sha256'] == prior.WAVEFORM_REPORT and
                   pin['original_waveform_bank_receipt'] == issued['inputs'][role] and
                   pin['timing_receipt'] == prior.clock.pins.R8_COUNTS[role], 'Authenticated deadline count bank')
        with np.load(source, allow_pickle=False) as data:
            support, cuts, matches = (data[key] for key in ('support', 'cuts', 'matches'))
            np.testing.assert_array_equal(data['indices'], indices)
        metrics = metric_values(support, cuts, matches)
        n, p, a, k, d, m = metrics.shape
        io.require((n, p, a, k, d, m) == (pin['psgs'], len(PANELS[role]), 2, len(indices), 2, 3), 'Timing bank shape')
        w = weights[role]
        rules = dict(default=np.zeros_like(choices), fixed=np.broadcast_to(choices[0], choices.shape), reselected=choices)
        draws, operating = {}, {}
        for name, rule in rules.items():
            selected = np.where(rule >= 0, np.searchsorted(indices, rule), -1)
            arrays = [scoring.evaluate(metrics[:, :, j].reshape(n, p, k, d*m), selected[:, j], w)
                      for j in range(a)]
            draws[name] = np.stack(arrays, axis=2).reshape(len(w), p, a, d, m)
            operating[name] = [scoring.evaluate(x, rule[:, j], w) for j, x in enumerate(rates[role])]
        np.testing.assert_allclose(draws['default'][0], np.asarray(default_report['results'][role]['absolute'])[..., 0],
                                   atol=1e-10, rtol=0)
        np.testing.assert_array_equal(support.sum(axis=0), default_report['results'][role]['reference_changes'])
        base_op = wave.evaluation(*operating['default'], *operating['default'], scoring.FLOORS[role])
        cal_op = wave.evaluation(*operating['reselected'], *operating['fixed'], scoring.FLOORS[role])
        for data, key in [(base_op, 'default'), (cal_op, 'transported')]:
            prior.verify_summary(data, issued['evaluation'][role][key])
        contrasts = {name: x[:, :, 0] - x[:, :, 1] for name, x in draws.items()}

        def interval(x):
            return dict(estimates=scoring.interval(x), defined_draws=np.isfinite(x[1:]).sum(axis=0).tolist())

        results[role] = dict(reference_changes=support.sum(axis=0), psgs_with_reference_changes=(support > 0).sum(axis=0),
                             timing={name: dict(absolute=interval(draws[name]), A_minus_D=interval(contrasts[name]))
                                     for name in rules},
                             contrast_change={name: interval(contrasts[name] - contrasts['default'])
                                              for name in ('fixed', 'reselected')},
                             operating_points=dict(default=base_op, calibrated=cal_op))
        pins[role] = io.file_sha(root.with_suffix('.json'))
        print(f'{role}: default deadline points and all working rates match issued reports', flush=True)
    payload = dict(protocol_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)),
                   baseline_timing_sha256=DEFAULT_REPORT, waveform_report_sha256=prior.WAVEFORM_REPORT,
                   timing_count_receipts=pins, waveform_count_receipts=issued['inputs'], bootstrap_seed=wave.BOOT_SEED,
                   calibration_fits=issued['calibration']['calibration_fits'], repeats=scoring.REPLICATES,
                   selected=choices[0], evaluated_candidates=indices, panels={k: PANELS[k] for k in ROLES},
                   layouts=wave.ARMS, deadlines_s=prior.DEADLINES_S, min_availability_s=30,
                   metric_order=prior.TIMING_METRICS, results=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('CALIBRATED_DEADLINE_SHA256=' + io.json_atomic(args.out, prior.clock.timing_score.r3.finite(payload)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    count = modes.add_parser('count')
    inputs.configure_args(count)
    count.add_argument('--roles', nargs='+', choices=ROLES, default=ROLES)
    count.add_argument('--workers', type=int, choices=range(1, 7), default=3)
    score = modes.add_parser('summarize')
    for arg in ('evidence', 'timing-counts', 'default-report'):
        score.add_argument('--' + arg, type=Path, required=True)
    for sub in (count, score):
        for arg in ('counts', 'waveform-report', 'out'):
            sub.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'summarize':
        io.require(not args.out.exists(), 'Choose a new summary path')
    (recount if args.mode == 'count' else summarize)(args)


if __name__ == '__main__':
    main()
