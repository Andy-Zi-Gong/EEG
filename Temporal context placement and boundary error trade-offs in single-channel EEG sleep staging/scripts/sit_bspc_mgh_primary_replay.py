"""Replay the MGH primary result using public annotations and frozen predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_mgh_reference as reference
from scripts import sit_bspc_mgh_release as release


SCORE_SHA256 = '0ff2e2f6c9b24249064bd0ffae4c201e34f17a275e4ad9f025ce2fbc6cbad6fb'
ARMS = {'CNN_current': (0,), 'CNN_near': (0, 1, 2), 'CNN_displaced': (0, 5, 6)}
COMMON_LAGS = (0, 1, 2, 5, 6)
require = release.require


def grid(wave_ids, lags):
    """Intersect shifted copies of the physical waveform axis."""
    common = wave_ids
    for lag in lags:
        common = np.intersect1d(common, wave_ids + lag, assume_unique=True)
    return common


def checked_rows(evidence, score, chosen, checksums):
    """Verify all prediction bytes and supports before opening the annotations."""
    receipt_folder = evidence/'mgh_wave'
    candidate = release.json_checked(receipt_folder/'cohort.json')
    wave = release.json_checked(receipt_folder/'complete.json', score['wave_sha256'])
    require(chosen == candidate['records'] == [r['record'] for r in wave['rows']] and
            wave['cohort_sha256'] == release.file_sha(receipt_folder/'cohort.json'), 'locked public cohort')
    folder = evidence/'mgh_original'
    sealed = release.json_checked(folder/'sealed.json', score['prediction_sha256']['mgh_original'])
    scope = sealed['binding']
    require(list(sealed['rows']) == chosen and scope['source_sha256'] == wave['cohort_sha256'] and
            scope['role'] == 'mgh_original' and scope['target_reference_reads'] == 0 and
            scope['protocol_sha256'] == score['protocol_sha256'] == release.PLAN_SHA and
            scope['waveform_decoder_sha256'] == release.file_sha(Path(release.__file__)) and
            score['score_code_sha256'][Path(reference.__file__).name] == release.file_sha(Path(reference.__file__)),
            'frozen wave-only predictions and aligned reference decoder')
    jobs = []
    for source in wave['rows']:
        name = source['record']
        row = sealed['rows'][name]
        path = folder/(name+'.npz')
        head, signal, _, _ = release.keys(name)
        n_full = source['header']['n_samples']//release.CELLS
        require(source['hea_sha256'] == checksums[head] and source['mat_sha256'] == checksums[signal] and
                source['admitted'] and source['n_full'] == row['binding']['source']['n_full'] == n_full and
                row['binding']['scope'] == scope and release.file_sha(path) == row['npz_sha256'],
                f'frozen prediction and waveform clock for {name}')
        with np.load(path, allow_pickle=False) as arrays:
            waves = arrays['wave_ids']
            require(waves.ndim == 1 and waves.dtype.kind in 'iu' and
                    len(waves) == source['valid_cells'] and np.all(np.diff(waves) > 0) and
                    np.all((waves >= 0) & (waves < n_full)), f'physical waveform axis for {name}')
            common = grid(waves, COMMON_LAGS)
            require(np.array_equal(common, arrays['common']), f'original matched grid for {name}')
            decisions = {}
            for arm, lags in ARMS.items():
                axis, pred = arrays[arm+'_ids'], arrays[arm+'_pred']
                require(np.array_equal(axis, grid(waves, lags)) and pred.shape == (2, len(axis)) and
                        pred.dtype == np.uint8 and (pred < 5).all(), f'{arm} native predictions for {name}')
                decisions[arm] = pred[:, np.searchsorted(axis, common)]
            current = arrays['CNN_current_pred']
            a, b, c = current[:, np.searchsorted(waves, common[:, None] - (2, 1, 0))].transpose(2, 0, 1)
            decisions['vote3'] = np.where(a == b, a, c)
            require(np.array_equal(decisions['vote3'], arrays['vote3_pred']), f'nonrecursive vote for {name}')
        jobs.append((name, source['header'], common, decisions))
    return jobs


def count_first_switches(dataset, checksums, job):
    name, header, common, decisions = job
    header_key = release.keys(name)[0]
    header_path = release.signed_object(dataset, header_key, checksums[header_key])
    require(release.read_header(header_path, name) == header, f'public WFDB header for {name}')
    gold, audit = reference.decode_record(dataset, name, checksums, header)
    labels = np.full(header['n_samples']//release.CELLS, -1, dtype=np.int8)
    labels[gold['ids']] = gold['y']
    two_back, old, new = labels[:-2], labels[1:-1], labels[2:]
    first = np.flatnonzero((new >= 0) & (old >= 0) & (old == two_back) & (new != old)) + 2
    matched = np.intersect1d(first, common, assume_unique=True)
    rows = np.searchsorted(common, matched)
    tallies = {}
    for arm, decisions_on_grid in decisions.items():
        predictions = decisions_on_grid[:, rows]
        correct = predictions == labels[matched]
        preceding = predictions == labels[matched-1]
        tallies[arm] = np.stack((correct.sum(axis=1), preceding.sum(axis=1), (~(correct | preceding)).sum(axis=1)), axis=1)
    return audit, len(first), len(matched), int(np.count_nonzero(labels[common] >= 0)), tallies


def run(evidence, dataset, workers):
    score = release.json_checked(evidence/'scored_aligned.json', SCORE_SHA256)
    chosen, checksums, _, _ = release.catalog(dataset, fetch=True)
    jobs = checked_rows(evidence, score, chosen, checksums)
    print(f'Verified {len(jobs)} sealed original prediction files before reference decoding.', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda job: count_first_switches(dataset, checksums, job), jobs))
    summary = score['outcomes']['mgh']
    for name in summary['reference_audit']:
        expected = summary['reference_audit'][name]
        found = reference.MAT_CLOCK_SHIFT_SAMPLES if name == 'mat_clock_shift_samples' else sum(r[0][name] for r in rows)
        require(found == expected, f'independent MGH reference audit: {name}')
    counts = list(zip(*[r[1:4] for r in rows]))
    require(tuple(map(sum, counts)) == (summary['coverage']['reference']['first'],
            summary['coverage']['common']['first'], summary['coverage']['common']['scored']), 'MGH coverage totals')
    tallies = {}
    for method in rows[0][-1]:
        counts = np.stack([r[-1][method] for r in rows])
        require(np.array_equal(counts, summary['first_switch_integer_audit']['common'][method]),
                f'reference-based integer tallies for {method}')
        tallies[method] = counts
    near, far = tallies['CNN_near'], tallies['CNN_displaced']
    totals = near.sum(axis=2)
    require(np.array_equal(totals, far.sum(axis=2)) and np.all(totals[:, 1] == totals[:, 0]), 'paired switch support')
    supported = totals[:, 0] > 0
    differences = (100 * (near[supported, :, 1] - far[supported, :, 1]) / totals[supported]).mean(axis=1)
    params = score['resampling']
    draws = np.random.default_rng(params['seed']).integers(len(differences), size=(params['draws'], len(differences)))
    interval = np.percentile(differences[draws].mean(axis=1), [2.5, 97.5])
    primary = score['decision']['primary']
    require(primary['n'] == len(differences), 'contributing MGH recordings')
    np.testing.assert_allclose([differences.mean(), *interval], [primary['mean'], *primary['ci95']], atol=1e-12, rtol=0)
    require(score['decision']['precision'] == (len(differences) >= 180 and np.diff(interval).item() <= 3), 'precision criterion')
    direction = 'replicated' if interval[0] > 0 else 'reversed' if interval[1] < 0 else 'inconclusive'
    require(score['decision']['direction'] == direction, 'direction criterion')
    print(f'MGH primary: n={len(differences)}, {differences.mean():.6f} pp [{interval[0]:.6f}, {interval[1]:.6f}], {direction}.')
    print('Public annotation clocks, covered switches, all original common-grid tallies and the primary interval verified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=Path('evidence'))
    parser.add_argument('--mgh-data', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    require(1 <= args.workers <= 12, 'use 1 to 12 CPU workers')
    run(args.evidence, args.mgh_data, args.workers)


if __name__ == '__main__':
    main()
