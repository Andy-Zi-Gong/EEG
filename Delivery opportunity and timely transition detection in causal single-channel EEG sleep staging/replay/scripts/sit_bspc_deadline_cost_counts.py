"""Recount full-reference deadline overlap for frozen waveforms and a Markov control."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_calibrated_deadline as prior
from scripts import sit_bspc_round10_counts as posterior_io

wave, inputs, io, r10 = prior.wave, prior.inputs, prior.io, prior.r10
r11 = wave.r11
PLAN = Path('decisions/SIT_BSPC_operating_sensitivity_20261203.md')
ISSUED_SCORES = '50e73da3c0551271cd4e7d2c325a8ed89b4baf4d120e58c3a69856d348c9b9e9'
MARKOV_FIT = 'c826456f0d604217118d9aac73e9cd13c1504c90c5d5f0d9e1ccf374173803a7'
ISRUC_POSTERIORS = 'c6d8ea526ab7018c988eb70840d27ec6a827abacfb57d67061cadb621b341661'
ARMS = ('A', 'D', 'Markov A')
COLUMNS = ('stable', 'false_cut', 'change', 'miss', 'predicted_change', 'correct_pair',
           *(f'hit_{stage}' for stage in r11.STAGES), 'late_pair', 'late_on_stable')


def count_panel(axis, ref, calls):
    context = r10.count_context(axis, ref)
    right, before, after, changing, _, support = context
    exact = r10.counts(context, calls)
    # Consecutive edges cannot repeat the same ordered non-self pair. As a result,
    # neither exact nor one-late typed matches compete for references or calls.
    pair = 5 * calls[..., right-1].astype(np.int16) + calls[..., right]
    late = ((pair[..., 1:] == (5*before + after)[:-1]) & changing[:-1] &
            (np.diff(axis[right]) == 1))
    overlap = late & ~changing[1:]
    count_late = late.sum(axis=-1, dtype=np.int32)
    count_overlap = overlap.sum(axis=-1, dtype=np.int32)
    matches = exact[..., 5] + count_late
    io.require((matches <= exact[..., 2]).all() and (matches <= exact[..., 4]).all() and
               (count_overlap <= exact[..., 1]).all(), 'Match and overlap bounds')
    return np.concatenate((exact, np.stack((count_late, count_overlap), axis=-1)), axis=-1), support


def markov_inputs(args, issued, grid):
    fit = io.json_checked(args.markov_fit/'fit.json', MARKOV_FIT)
    path = args.markov_fit/'parameters.npz'
    io.require(fit['target_reads'] == 0 and fit['protocol_sha256'] == r11.PIN and
               fit['core_sha256'] == io.file_sha(Path(r11.__file__)) and
               fit['parameter_sha256'] == io.file_sha(path), 'Same HMC-only Markov parameters')
    with np.load(path, allow_pickle=False) as archive:
        params = archive['prior'], archive['transition']
    role = grid.role
    receipt_path = args.evidence/'round11/counts'/f'{role}.json'
    receipt_pin = issued['input_counts'][role]
    receipt = io.json_checked(receipt_path, receipt_pin)
    io.require(receipt['scored'] == grid.names and receipt['fit_sha256'] == MARKOV_FIT and
               receipt['role'] == role and receipt['bank_sha256'] == io.file_sha(receipt_path.with_suffix('.npz')) and
               receipt['core_sha256'] == fit['core_sha256'], 'Same issued Markov count bank')
    with np.load(receipt_path.with_suffix('.npz'), allow_pickle=False) as archive:
        expected = archive['markov_a'][:, :, :r11.N_RULES]
        support = archive['support']
    if grid.isruc:
        path = args.evidence/'round10/isruc_prediction'
        seal = io.json_checked(path/'sealed.json', ISRUC_POSTERIORS)
        io.require(seal['original_sha256'] == inputs.timing.R6_PRED[role] and
                   seal['protocol_sha256'] == r10.PIN and seal['target_reference_reads'] == 0,
                   'Issued ISRUC-I Current posteriors')
        posterior_pin = ISRUC_POSTERIORS
    else:
        path, seal = args.evidence/'round3'/role, grid.release
        posterior_pin = inputs.R3[role]
    return path, seal, params, expected, support, receipt_pin, posterior_pin


def prior_timing(args, role, indices):
    if role == 'discovery':
        return None, None
    path = args.timing_counts/f'{role}.npz'
    receipt_path = path.with_suffix('.json')
    slip = io.json_checked(receipt_path)
    io.require(slip['role'] == role and slip['count_sha256'] == io.file_sha(path) and
               slip['code_sha256'] == io.file_sha(Path(prior.__file__)) and
               slip['protocol_sha256'] == io.file_sha(prior.PLAN) and
               slip['waveform_report_sha256'] == prior.prior.WAVEFORM_REPORT, 'Previously verified timing bank')
    with np.load(path, allow_pickle=False) as source:
        np.testing.assert_array_equal(source['indices'], indices)
        return {key: source[key] for key in ('support', 'cuts', 'matches')}, io.file_sha(receipt_path)


def recount(args):
    import torch
    from scripts import sit_bspc_round2_hmc_fit as original_fit
    from scripts import sit_bspc_round3_cohort as cohort
    from scripts import sit_bspc_round3_predict as replay
    from scripts import sit_bspc_window_factorial as gpu

    cnn = replay.cnn
    fit_dir = args.evidence/'round2/fits'
    fit, _ = original_fit.validate(fit_dir, cohort.HMC_FIT)
    io.require(fit['context']['cnn_sha256'] == io.file_sha(Path(cnn.__file__)) and
               original_fit.SEEDS == r10.r5.SEEDS and len(r11.OFFSETS) == 81 and
               r11.POWERS[0] == 1., 'Issued model code, seeds and offsets')
    report, _, _, _, indices = prior.issued_design(args)
    issued = io.json_checked(args.evidence/'round11/score.json', ISSUED_SCORES)
    io.require(issued['fit_sha256'] == MARKOV_FIT, 'Issued Markov evaluation')
    device = gpu.configure_device()
    models = [[replay.load_model(cnn.CausalCNN, fit_dir/f'{arm}_{seed}.npz', device)
               for seed in original_fit.SEEDS] for arm in original_fit.ARMS]
    args.out.mkdir(parents=True, exist_ok=True)
    for role in args.roles:
        target = args.out/role
        io.require(not any(target.with_suffix(s).exists() for s in ('.json', '.npz')), 'Use a fresh count path')
        grid = inputs.open_grid(args, role)
        with np.load(args.counts/f'{role}.npz', allow_pickle=False) as bank:
            issued_wave, wave_support = bank['counts'], bank['support']
        old, old_pin = prior_timing(args, role, indices)
        path, seal, params, expected, markov_support, markov_pin, posterior_pin = markov_inputs(args, issued, grid)
        rows, supports = [], []
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for first in range(0, len(grid.names), args.workers):
                names = grid.names[first:first+args.workers]
                for name, (axis, ids, waves) in zip(names, pool.map(grid.waveforms, names)):
                    i = len(rows)
                    old_axis, old_calls = grid.calls(name)
                    np.testing.assert_array_equal(axis, old_axis)
                    bank = cnn.waveform_bank(waves, fit['context']['rms_uv'], device)
                    policy = []
                    for a, lags in enumerate(original_fit.LAGS):
                        positions = r10.r4.physical_positions(ids, axis, lags)
                        logits = np.stack([wave.logits(model, bank, positions) for model in models[a]])
                        io.require(np.isfinite(logits).all(), 'Finite waveform logits')
                        np.testing.assert_array_equal(logits.argmax(axis=-1), old_calls[a])
                        calls = r10.intercepts(r10.normalize(logits), r11.OFFSETS)
                        np.testing.assert_array_equal(calls[0], old_calls[a])
                        policy.append(calls)
                    del bank
                    data = posterior_io.load_payload(path, name, seal)
                    np.testing.assert_array_equal(ids, data['ids'])
                    p = data['probability']
                    io.require(p.shape == (len(original_fit.SEEDS), len(ids), 5) and
                               np.isfinite(p).all(), 'Finite issued Current posteriors')
                    lags = r11.SLOTS[0]
                    np.testing.assert_array_equal(lags, original_fit.LAGS[0])
                    slots = r10.slots(ids, axis, p, lags)
                    markov = next(r11.markov_scores(slots, lags, *params))
                    policy.append(r10.intercepts(r10.normalize(markov), r11.OFFSETS))
                    policy = np.stack(policy)
                    nine = r10.r6.grids.grid(ids, tuple(range(9)))
                    subset = np.searchsorted(axis, nine)
                    np.testing.assert_array_equal(axis[subset], nine)
                    refs = grid.refs(name)
                    row, support = zip(*(count_panel(axis, ref, policy) for ref in refs))
                    row, support = np.stack(row), np.stack(support)
                    np.testing.assert_array_equal(row[:, :2, ..., :r10.N_COUNTS], issued_wave[i])
                    np.testing.assert_array_equal(support, wave_support[i])
                    for j, context in enumerate(r11.contexts(nine, refs)):
                        np.testing.assert_array_equal(context[-1], markov_support[i, j])
                        np.testing.assert_array_equal(r11.count(context, policy[2][..., subset]), expected[i, j])
                    if old is not None:
                        take = row[:, :2, indices]
                        panels = len(refs)
                        np.testing.assert_array_equal(take[:, 0, 0, 0, 2], old['support'][i, :panels])
                        np.testing.assert_array_equal(take[..., 4], old['cuts'][i, :panels])
                        np.testing.assert_array_equal(take[..., 5], old['matches'][i, :panels, ..., 0])
                        np.testing.assert_array_equal(take[..., 5]+take[..., -2], old['matches'][i, :panels, ..., 1])
                    rows.append(row)
                    supports.append(support)
                    if len(rows) % 24 == 0 or len(rows) == len(grid.names):
                        print(f'{role}: verified {len(rows)}/{len(grid.names)} ({perf_counter()-start:.1f} s)', flush=True)
        digest = io.npz_atomic(target.with_suffix('.npz'), counts=np.stack(rows), support=np.stack(supports))
        receipt = dict(role=role, psgs=len(rows), arms=list(ARMS), columns=list(COLUMNS), bank_sha256=digest,
                       code_sha256=io.file_sha(Path(__file__)), protocol_sha256=io.file_sha(PLAN),
                       original_waveform_bank_receipt=report['inputs'][role], original_timing_receipt=old_pin,
                       original_waveform_fit=cohort.HMC_FIT, markov_fit=MARKOV_FIT,
                       markov_counts=markov_pin, current_posteriors=posterior_pin,
                       torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
        print(f'{role} count receipt SHA-256 {io.json_atomic(target.with_suffix(".json"), receipt)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    inputs.configure_args(parser)
    for arg in ('counts', 'waveform-report', 'timing-counts', 'markov-fit', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--roles', nargs='+', choices=inputs.ROLES, default=inputs.ROLES)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=3)
    recount(parser.parse_args())
