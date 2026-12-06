"""Score all 192 archived MGH nights and four frozen fits at fixed clocks, aggregate only."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from clinical_sensitivity import DEADLINES, GATES, estimate, quantiles, lock

NIGHT_GROUPS = ('all_verification', 'timed_subset', 'other_verification')
CLOCKS = (0, 10)


def replay_inputs(digital, header, reference, timing, grids, cnn, rms, device):
    n = len(digital) // 3000
    windows = np.empty((n, cnn.SAMPLES), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    for i in range(1, n):
        wave = timing.preprocess(digital[(i - 1) * 3000:(i + 1) * 3000], header['gain'], header['baseline'])
        if wave is not None:
            windows[i] = wave
            valid[i] = True
    coarse_valid = np.flatnonzero(valid[1::2])
    fixed = grids.grid(coarse_valid, tuple(range(9)))
    usable = valid.copy()
    usable[:4] = False
    usable[4:] &= valid[2:-2] & valid[:-4]
    coarse, fine = timing.common_support(fixed, reference, np.where(usable, 0, -1))
    idx = np.cumsum(valid)[fine[:, None] - np.array([4, 2, 0])[None, :]] - 1
    assert np.all(usable[fine]) and len(fine) > 0 and np.all(idx >= 0)
    bank = cnn.waveform_bank(windows[valid], rms, device)
    return coarse, fine, idx, bank, coarse_valid


def make_pair(base, fine, ref, calls, delay):
    keep = fine % 2 == 1
    coarse = fine[keep] // 2
    ns = np.full(fine.shape, delay * 1_000_000, dtype=np.int64)
    pair = (base.Stream(coarse, ref[keep], calls[keep], ns[keep], 30000), base.Stream(fine, ref, calls, ns, 15000))
    assert pair[0].step * len(pair[0].right) == pair[1].step * len(pair[1].right) > 0
    return pair


def descriptive(rows, select):
    prof = [r for r, keep in zip(rows, select) if keep]
    age, female, n2, hours, *stage = np.asarray(prof).T
    return dict(n=len(prof), ages_years=dict(min=float(age.min()), max=float(age.max()), **quantiles(age)),
                female=int(female.sum()), n2_entries=dict(total=int(n2.sum()), **quantiles(n2)),
                scored_edge_hours=float(hours.sum()), stage_percent_macro={name: float(a.mean()) for name, a in zip(('W', 'N1', 'N2', 'N3', 'REM'), stage)})


def run(args, scratch):
    assert 1 <= args.threads <= 4
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    mgh, _, frozen, _ = lock.read_inputs(args.supplements, scratch)
    s5 = args.supplements / lock.S5
    assert sha256(s5.read_bytes()).hexdigest() == '8a7f20f727ae19b5b12ecc650477833abf9bbc0dc9956de003d44cebd6c98773'
    with ZipFile(s5) as z:
        for name in z.namelist():
            if (name.startswith('scripts/') and name.endswith('.py')) or (name.startswith('decisions/') and name.endswith('.md')):
                z.extract(name, scratch)
    os.chdir(scratch)  # S5 checks relative, hash-locked decision records
    sys.path[:0] = [str(scratch), str(args.wfdb_deps)]
    timing, cnn, predictor = (import_module('scripts.' + k) for k in ('sit_bspc_stream_timing', 'sit_bspc_causal_cnn_model', 'sit_bspc_round3_predict'))
    base = import_module('score_n2_budget')
    assert base.digest(Path(timing.scorer.__file__)) == base.digest(Path(base.scoring.__file__))
    grid = timing.inputs.OriginalGrid(args.evidence, 'holdout', args.mgh_verification)
    fit_root = args.evidence / 'round2/fits'
    fit, receipt = timing.hmc_fit.validate(fit_root, timing.cohort.HMC_FIT)
    assert fit['context']['cnn_sha256'] == timing.io.file_sha(Path(cnn.__file__))
    assert tuple(frozen['choices']['6'][str(h)]['interval_s'] for h in (30, 15)) == GATES
    seal = base.read_json(args.timed_traces / 'sealed.json', mgh['verification_trace_sha256'])
    assert seal['scorer_code_sha256'] == base.digest(Path(base.scoring.__file__))
    assert seal['reference_counts_sha256'] == timing.inputs.pins.ROUND6_COUNTS['holdout']
    assert seal['archive_calls_sha256'] == timing.inputs.timing.R6_PRED['holdout']
    names = grid.names
    assert len(names) == len(set(names)) == 192 and timing.select(names) == seal['selected']
    timed = set(seal['selected'])
    _, _, demographics, _ = timing.io.catalog(args.mgh_verification)
    device = torch.device('cpu')
    seeds = timing.hmc_fit.SEEDS
    keys = [f'CNN_near_{s}' for s in seeds]
    assert receipt[keys[0]]['weights_sha256'] == seal['weights'][keys[0]] == frozen['weights_sha256']
    models = [predictor.load_model(cnn.CausalCNN, fit_root / f'{key}.npz', device) for key in keys]
    rms = fit['context']['rms_uv']
    rows = np.empty((len(names), len(seeds), len(CLOCKS), len(DEADLINES), 2, len(base.METRICS)))
    counts = np.zeros((*rows.shape[:-1], len(lock.COUNTS)), dtype='int64')
    archived_diff = np.zeros(len(seeds), dtype=np.int64)
    archived_shared = timed_diff = timed_shared = 0
    profile = []
    start = perf_counter()
    for i, name in enumerate(names):
        digital, header = timing.signed_signal(grid, name)
        reference = grid.refs(name)[0]
        archived_axis, archived_calls = grid.calls(name)
        assert len(reference) == len(digital) // 6000
        grids = timing.inputs.timing.r6.grids
        coarse, fine, idx, bank, valid = replay_inputs(digital, header, reference, timing, grids, cnn, rms, device)
        np.testing.assert_array_equal(grids.grid(valid, grids.COMMON_LAGS), archived_axis)
        common = np.searchsorted(archived_axis, coarse)
        np.testing.assert_array_equal(archived_axis[common], coarse)
        keep = fine % 2 == 1
        np.testing.assert_array_equal(fine[keep] // 2, coarse)
        ref = reference[fine // 2]
        archived_shared += len(coarse)
        for j, model in enumerate(models):
            calls = cnn.predict_tokens(model, bank, idx)
            archived_diff[j] += np.count_nonzero(calls[keep] != archived_calls[0, j, common])
            if j == 0 and name in timed:
                old, old_fine = base.load_pair(args.timed_traces, name, seal['traces'][name], verification=True)
                np.testing.assert_array_equal(old_fine.axis, fine)
                np.testing.assert_array_equal(old_fine.reference, ref)
                timed_diff += np.count_nonzero(calls != old_fine.calls)
                timed_shared += len(calls)
            for k, delay in enumerate(CLOCKS):
                pair = make_pair(base, fine, ref, calls, delay)
                e = tuple(base.reference_episodes(s) for s in pair)
                np.testing.assert_array_equal(e[0].start, e[1].start)
                np.testing.assert_array_equal(e[0].end, e[1].end)
                np.testing.assert_array_equal(e[0].exit_observed, e[1].exit_observed)
                for d, deadline in enumerate(DEADLINES):
                    for h, gate in enumerate(GATES):
                        s = base.count_matches(pair[h], e[h], deadline, gate)
                        rows[i, j, k, d, h] = s['rates']
                        counts[i, j, k, d, h] = [s[x] for x in lock.COUNTS]
        age, sex = demographics[name]['Age'], demographics[name]['Sex']
        assert age.isdigit() and sex in ('F', 'M')
        q = 100. * np.bincount(ref[keep], minlength=5) / len(coarse)
        profile.append([int(age), int(sex == 'F'), len(e[0].start), e[0].edge_ms / 3_600_000, *q])
        if i in (0, 3) or (i + 1) % 12 == 0:
            print(f'Frozen fits replayed on {i+1}/{len(names)} nights in {perf_counter() - start:.1f} s', flush=True)
    selected = np.array([n in timed for n in names])
    assert selected.sum() == 24 and timed_shared > 0
    # The revised computation checks identities; any numerical drift is reported explicitly.
    assert timed_diff / timed_shared < 0.001
    descriptors, results = {}, {}
    for subset, selection in zip(NIGHT_GROUPS, (np.ones(len(names), dtype=bool), selected, ~selected)):
        n = int(selection.sum())
        draws = np.random.default_rng(base.BOOTSTRAP_SEED).integers(n, size=(10000, n))
        descriptors[subset] = descriptive(profile, selection)
        out = {}
        for j, seed in enumerate(seeds):
            out[str(seed)] = {}
            for k, delay in enumerate(CLOCKS):
                by_deadline = {}
                for d, deadline in enumerate(DEADLINES):
                    r = rows[selection, j, k, d]
                    c = counts[selection, j, k, d].sum(axis=0).tolist()
                    assert r.shape[1:] == (2, len(base.METRICS))
                    recall, load = (r[..., base.METRICS.index(m)] for m in ('confirmed_recall_pct', 'notifications_per_h'))
                    by_deadline[str(deadline)] = dict(recall_pct_30_15=[estimate(recall[:, h], draws) for h in range(2)],
                        contrast_pp=estimate(recall[:, 1] - recall[:, 0], draws),
                        workload_per_h_30_15=[float(np.mean(load[:, h])) for h in range(2)],
                        counts_30_15=dict(zip(lock.COUNTS, np.asarray(c).T.tolist())))
                out[str(seed)][str(delay)] = by_deadline
        results[subset] = out
    return dict(protocol_sha256=base.digest(Path(__file__).with_name('R3_MGH_protocol.md')), software=dict(
        python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__, threads=args.threads),
        fit_sha256=timing.cohort.HMC_FIT, weight_sha256={k: receipt[k]['weights_sha256'] for k in keys},
        verified_s5=base.digest(args.supplements / lock.S5), timed_seal_sha256=mgh['verification_trace_sha256'],
        original_grid_counts_sha256=seal['reference_counts_sha256'],
        archived_30s_disagreements_per_fit=archived_diff.tolist(), archived_30s_calls_per_fit=archived_shared,
        timed_15s_disagreements_first_fit=int(timed_diff), timed_15s_calls_first_fit=int(timed_shared),
        profile=descriptors, fixed_delay_results=results)


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ('evidence', 'mgh-verification', 'supplements', 'timed-traces', 'wfdb-deps', 'out'):
        parser.add_argument('--' + k, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument('--threads', type=int, default=3)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError('Use a new output file')
    with TemporaryDirectory(prefix='cmpb-full-mgh-') as name:
        old_dir = Path.cwd()
        try:
            result = run(a, Path(name))
        finally:
            os.chdir(old_dir)
    with a.out.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
    print('Full 192-night, four-fit fixed-clock recount complete; wrote aggregates only', flush=True)


if __name__ == '__main__':
    main()
