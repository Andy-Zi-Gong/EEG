"""Replay original waveform CNN logits and compare calibration-matched A/D rules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_review_inputs as inputs
from scripts import sit_bspc_revision_controls as controls
from scripts import sit_bspc_round11_score as scoring

io, r11 = inputs.io, scoring.c
r10 = r11.r10
PLAN = Path('decisions/SIT_BSPC_review_waveform_20261203.md')
ARMS = ('A', 'D')
METRICS = ('false_cut', 'miss', 'correct_pair', 'ba', 'wrong_pair', 'recall_N1')
BOOT_SEED = 20261230


def logits(model, bank, windows):
    from scripts import sit_bspc_causal_cnn_model as cnn

    blocks = []

    def capture(_head, _inputs, output):
        blocks.append(output.float().cpu().numpy())

    hook = model.temporal.register_forward_hook(capture)
    try:
        calls = cnn.predict_tokens(model, bank, windows)
    finally:
        hook.remove()
    scores = np.concatenate(blocks)
    np.testing.assert_array_equal(scores.argmax(axis=-1), calls)
    return scores


def count(args):
    import torch
    from scripts import sit_bspc_round2_hmc_fit as original_fit
    from scripts import sit_bspc_round3_cohort as cohort
    from scripts import sit_bspc_round3_predict as replay
    from scripts import sit_bspc_window_factorial as gpu

    cnn = replay.cnn
    arm_lags = tuple(zip(original_fit.ARMS, original_fit.LAGS))
    io.require(original_fit.SEEDS == r10.r5.SEEDS and len(r11.OFFSETS) == 81, 'Original seeds and shared offset pool')
    input_root = args.evidence/'round2/fits'
    fit, _ = original_fit.validate(input_root, cohort.HMC_FIT)
    io.require(fit['context']['cnn_sha256'] == io.file_sha(Path(cnn.__file__)), 'Original model code')
    protocol_sha = io.file_sha(PLAN)
    device = gpu.configure_device()
    models = [[replay.load_model(cnn.CausalCNN, input_root/f'{arm}_{seed}.npz', device)
               for seed in original_fit.SEEDS] for arm, _ in arm_lags]
    args.out.mkdir(parents=True, exist_ok=True)
    for role in args.roles:
        target = args.out/role
        io.require(not target.with_suffix('.json').exists() and not target.with_suffix('.npz').exists(),
                   'Preserve earlier scores')
        grid = inputs.open_grid(args, role)
        start = perf_counter()
        rows, supports = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            for first in range(0, len(grid.names), args.workers):
                names = grid.names[first:first+args.workers]
                for name, (axis, ids, waves) in zip(names, workers.map(grid.waveforms, names)):
                    index = len(rows)
                    old_axis, old_calls = grid.calls(name)
                    np.testing.assert_array_equal(axis, old_axis)
                    bank = cnn.waveform_bank(waves, fit['context']['rms_uv'], device)
                    policy = []
                    for a, (_, lags) in enumerate(arm_lags):
                        positions = r10.r4.physical_positions(ids, axis, lags)
                        scores = np.stack([logits(model, bank, positions) for model in models[a]])
                        io.require(np.isfinite(scores).all(), 'Finite original-grid scores')
                        raw_calls = scores.argmax(axis=-1)
                        mismatched = int(np.count_nonzero(raw_calls != old_calls[a]))
                        io.require(mismatched == 0, f'{role}: {mismatched} replayed argmax differences at row {index}, {ARMS[a]}')
                        calls = r10.intercepts(r10.normalize(scores), r11.OFFSETS)
                        np.testing.assert_array_equal(calls[0], old_calls[a])
                        policy.append(calls)
                    del bank
                    policy = np.stack(policy)
                    result, support = [], []
                    for ref, truth in enumerate(grid.refs(name)):
                        context = r10.count_context(axis, truth)
                        candidates = r10.counts(context, policy)
                        issued = grid.counts['wave_classes'][index, ref]
                        np.testing.assert_array_equal(context[-1], issued[0, 0].sum(axis=-1))
                        np.testing.assert_array_equal(candidates[:, 0, :, 6:], np.diagonal(issued, axis1=-2, axis2=-1))
                        np.testing.assert_array_equal(candidates[:, 0, :, :5], grid.counts['wave_edges'][index, ref])
                        correct = grid.counts['wave_types'][index, ref, ..., 2].sum(axis=-1)
                        np.testing.assert_array_equal(candidates[:, 0, :, 5], correct)
                        result.append(candidates)
                        support.append(context[-1])
                    rows.append(np.stack(result))
                    supports.append(np.stack(support))
                    if len(rows) % 24 == 0 or len(rows) == len(grid.names):
                        print(f'{role}: verified {len(rows)}/{len(grid.names)} original-grid logits ({perf_counter()-start:.1f} s)', flush=True)
        digest = io.npz_atomic(target.with_suffix('.npz'), counts=np.stack(rows), support=np.stack(supports))
        pin = io.json_atomic(target.with_suffix('.json'), dict(role=role, psgs=len(rows), counts_sha256=digest,
              zero_offset_matches_archive=True, waveform_fit_sha256=cohort.HMC_FIT, protocol_sha256=protocol_sha,
              original_count_sha256=inputs.pins.ROUND6_COUNTS[role], original_call_sha256=inputs.timing.R6_PRED[role],
              code_sha256=io.file_sha(Path(__file__)), input_code_sha256=io.file_sha(Path(inputs.__file__)),
              torch=str(torch.__version__), cuda=torch.version.cuda, scipy=replay.scipy.__version__,
              gpu=torch.cuda.get_device_name(device)))
        print(f'{role.upper()}_COUNTS_SHA256={pin}', flush=True)


def average_rates(bank, support):
    base = r10.rates(bank, support)
    change, miss, _, correct = np.moveaxis(bank[..., 2:6], -1, 0)
    wrong = 100*r10.r4.divide(change-miss-correct, change)
    n1 = 100*r10.r4.divide(bank[..., 7], support[..., 1, None, None])
    return np.concatenate((base, wrong[..., None], n1[..., None]), axis=-1).mean(axis=-2)


def curve_profile(first, second):
    feasible = [np.flatnonzero(scoring.compliant(v, 65.) & np.isfinite(v[:, :4]).all(axis=1))
                for v in (first, second)]
    a, b = feasible
    fc = np.abs(first[a, 0, None]-second[b, 0])
    ba = np.abs(first[a, 3, None]-second[b, 3])
    closest = None
    if fc.size:
        ra, rb = np.unravel_index(np.lexsort((np.tile(b, len(a)), np.repeat(a, len(b)),
            (fc+ba).ravel(), np.maximum(fc, ba).ravel()))[0], fc.shape)
        ia, ib = int(a[ra]), int(b[rb])
        closest = dict(indices=[ia, ib], rates=[first[ia].tolist(), second[ib].tolist()],
                       abs_fc_gap=float(fc[ra, rb]), abs_ba_gap=float(ba[ra, rb]))
    profiles = []
    for curve, good in zip((first, second), feasible):
        profiles.append(dict(total=len(curve), individually_compliant=len(good),
            ranges=scoring.r10.pack(np.stack((np.nanmin(curve, axis=0), np.nanmax(curve, axis=0)), axis=-1)),
            compliant_ranges=None if not len(good) else scoring.r10.pack(
                np.stack((np.nanmin(curve[good], axis=0), np.nanmax(curve[good], axis=0)), axis=-1))))
    return dict(arms=profiles, feasible_pairs=int(((fc <= controls.GAP+controls.EPS) &
                (ba <= controls.GAP+controls.EPS)).sum()), closest_compliant_pair=closest)


def evaluation(first, second, fixed_a, fixed_b, floor):
    def table(values):
        return dict(zip(METRICS, np.asarray(scoring.interval(values), dtype=object).swapaxes(0, 1).tolist()))

    def attainment(a, b):
        complete = np.isfinite(a[..., :4]).all(axis=-1) & np.isfinite(b[..., :4]).all(axis=-1)
        both = complete & scoring.compliant(a, floor) & scoring.compliant(b, floor)
        gaps = np.abs(a-b)[..., [0, 3]]
        matched = both & (gaps <= controls.GAP+controls.EPS).all(axis=-1)
        return dict(complete=complete[1:].sum(axis=0).tolist(), both_compliant=both[1:].sum(axis=0).tolist(),
                    both_compliant_matched=matched[1:].sum(axis=0).tolist(),
                    observed_compliant=both[0].tolist(), observed_compliant_matched=matched[0].tolist())

    return dict(A=table(first), D=table(second), A_minus_D=table(first-second),
                A_minus_D_fixed=table(fixed_a-fixed_b), A_fixed=table(fixed_a), D_fixed=table(fixed_b),
                attainment=attainment(first, second), attainment_fixed=attainment(fixed_a, fixed_b))


def summarize(args):
    io.require(not args.out.exists(), 'Preserve earlier waveform summary')
    rng = np.random.default_rng(BOOT_SEED)
    samples, data, pins = {}, {}, {}
    plan_sha = io.file_sha(PLAN)
    for role in inputs.ROLES:
        root = args.counts/role
        receipt = io.json_checked(root.with_suffix('.json'))
        filename = root.with_suffix('.npz')
        io.require(receipt['role'] == role and receipt['protocol_sha256'] == plan_sha and
                   receipt['zero_offset_matches_archive'] and receipt['counts_sha256'] == io.file_sha(filename) and
                   receipt['original_count_sha256'] == inputs.pins.ROUND6_COUNTS[role], 'Signed replayed counts')
        with np.load(filename, allow_pickle=False) as bank:
            values = [average_rates(bank['counts'][:, :, a], bank['support']) for a in range(2)]
        n = receipt['psgs']
        io.require(all(v.shape == (n, len(inputs.PANELS[role]), 81, len(METRICS)) for v in values), 'Bank axes')
        samples[role] = scoring.weights(n, rng)
        data[role] = values
        pins[role] = io.file_sha(root.with_suffix('.json'))
        old, archive = inputs.original.load(args.evidence/'round6/counts', role, inputs.pins.ROUND6_COUNTS[role])
        expected = inputs.original.metric_arrays(archive, 'wave').mean(axis=-2)
        np.testing.assert_allclose(np.stack([v[:, :, 0] for v in values], axis=2)[..., :5],
                                   expected[..., [0, 1, 3, 6, 2]], rtol=0., atol=1e-10)
        io.require(len(old['scored']) == n, 'Issued and replayed PSG counts')
    curves = [scoring.curves(x[:, 0], samples['discovery']) for x in data['discovery']]
    choices = controls.select_pair(*curves)
    complete = (choices >= 0).all(axis=-1)
    point = [int(i) for i in choices[0]]
    result = dict(protocol_sha256=plan_sha, code_sha256=io.file_sha(Path(__file__)),
                  inputs=pins, offsets=r11.OFFSETS.tolist(), metric_order=METRICS, roles=inputs.PANELS,
                  bootstrap_seed=BOOT_SEED, repeats=len(choices)-1, zero_offset_verified=True,
                  calibration=dict(profile=curve_profile(curves[0][0], curves[1][0]), selected=point,
                                   default=[x[0, 0].tolist() for x in curves],
                                   selected_rates=[v[0, p].tolist() if p >= 0 else None for v, p in zip(curves, point)],
                                   calibration_fits=int(complete[1:].sum())), evaluation={})
    for role in ('holdout', 'isruc'):
        w = samples[role]
        default = [scoring.evaluate(x, np.zeros(len(w), dtype=int), w) for x in data[role]]
        selected = [scoring.evaluate(x, choices[:, i], w) for i, x in enumerate(data[role])]
        fixed = [scoring.evaluate(x, np.full(len(w), point[i]), w) for i, x in enumerate(data[role])]
        result['evaluation'][role] = dict(default=evaluation(*default, *default, scoring.FLOORS[role]),
                                          transported=evaluation(*selected, *fixed, scoring.FLOORS[role]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('WAVEFORM_MATCHED_SHA256='+io.json_atomic(args.out, result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    count_parser = modes.add_parser('count')
    inputs.configure_args(count_parser)
    count_parser.add_argument('--out', type=Path, required=True)
    count_parser.add_argument('--roles', choices=inputs.ROLES, nargs='+', default=inputs.ROLES)
    count_parser.add_argument('--workers', type=int, choices=range(1, 7), default=3)
    score = modes.add_parser('summarize')
    for flag in ('evidence', 'counts', 'out'):
        score.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    (count if args.mode == 'count' else summarize)(args)


if __name__ == '__main__':
    main()
