"""Replay sealed two-cohort predictions and collect paired boundary counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_reviewer2_replay as replay
from scripts import sit_bspc_round2_hmc_fit as hfit


io, r2, require = replay.mgh, replay.score, replay.require
REFIT_PIN = '7d62bda49ffda751e83bbfbe911f85462789f3c5c7c70e6678cc2af539ad6ecc'
GROUPS = (*r2.GROUPS, 'within_sleep', 'n1n2_far_new', 'n1n2_far_known_not_new', 'n1n2_far_unknown')
SPEC = {c+'_'+k: (r2.FACTORIAL, r2.FACTOR_SEEDS) if k == 'factorial' else (r2.ORIGINAL, r2.OLD_SEEDS)
        for c in ('mgh', 'hmc') for k in ('original5', 'original7', 'factorial')}
SPEC.update(mgh_refit5=(r2.ORIGINAL, r2.REFIT_SEEDS), mgh_refit7=(r2.ORIGINAL, r2.REFIT_SEEDS),
            mgh_hmc_source=(hfit.ARMS, hfit.SEEDS))
SEQUENCE_FIELDS = ('stable_edges', 'true', 'predicted', 'false_cuts', 'exact_any', 'exact_typed', 'tol_any', 'tol_typed')


def project(original, subset):
    axis, pred = original
    pos = np.searchsorted(axis, subset)
    require(len(subset) <= len(axis) and (pos < len(axis)).all() and np.array_equal(axis[pos], subset),
            'seven-cell grid is an exact subset of five-cell grid')
    return subset, pred[:, :, pos]


def match(reference, prediction, tolerance=1):
    """Maximum cardinality for ordered times with a symmetric tolerance."""
    i = j = n = 0
    while i < len(reference) and j < len(prediction):
        offset = prediction[j]-reference[i]
        if offset < -tolerance:
            j += 1
        elif offset > tolerance:
            i += 1
        else:
            n += 1
            i += 1
            j += 1
    return n


def sequence(y, axis, pred):
    # The next eligible edge across a gap in either endpoint is at least two cells away.
    right = np.flatnonzero((np.diff(axis) == 1) & (y[:-1] >= 0) & (y[1:] >= 0))+1
    rc = 5*y[right-1].astype(int)+y[right]
    change = rc % 6 != 0
    rt = axis[right[change]]
    types = {k: rt[rc[change] == k] for k in np.unique(rc[change])}
    result = np.empty((*pred.shape[:-1], len(SEQUENCE_FIELDS)), dtype=np.int32)
    for pos in np.ndindex(*pred.shape[:-1]):
        p = pred[pos]
        pc = 5*p[right-1].astype(int)+p[right]
        pc_change = pc % 6 != 0
        pt = axis[right[pc_change]]
        a, b = int((pc_change & change).sum()), int((pc_change & (pc == rc)).sum())
        c = match(rt, pt)
        d = sum(match(times, pt[pc[pc_change] == k]) for k, times in types.items())
        require(max(a, d) <= c <= min(len(rt), len(pt)) and b <= min(a, d), 'matching nesting and capacity')
        result[pos] = ((~change).sum(), len(rt), len(pt), (pc_change & ~change).sum(), a, b, c, d)
    return result


def count(labels, axis, pred, name):
    arms, seeds, cells = pred.shape
    require((arms, seeds, cells) == (*map(len, SPEC[name]), len(axis)), f'matched shape for {name}')
    y = labels[axis]
    known = y >= 0
    first = known & (labels[axis-1] >= 0) & (labels[axis-1] == labels[axis-2]) & (labels[axis-1] != y)
    at, p = axis[first], pred[:, :, first]
    old, new = labels[at-1], labels[at]
    sleep = np.flatnonzero(labels > 0)
    interior = ((at-1 >= sleep[0]) & (at <= sleep[-1])) if len(sleep) else np.zeros(len(at), dtype=bool)
    direction = 5*old.astype(int)+new
    far = labels[at[:, None]-(6, 5)]
    n1n2 = direction == 7
    any_new = (far == 2).any(axis=1)
    stages_known = (far >= 0).all(axis=1)
    groups = (*r2.set_membership(labels, at), interior, n1n2 & any_new,
              n1n2 & ~any_new & stages_known, n1n2 & ~any_new & ~stages_known)
    require(len(groups) == len(GROUPS), 'complete group keys')
    category = np.where(p == new, 0, np.where(p == old, 1, 2))
    codes = 3*(direction[:, None, None]*arms*seeds + np.arange(arms*seeds).reshape(arms, seeds)) + category.transpose(2, 0, 1)
    d = np.stack([r2.bin_counts(codes[use], (25, arms, seeds, 3)) for use in groups]).astype(np.int32)
    require(np.array_equal(d[0], d[1:5].sum(axis=0)) and np.array_equal(d[-3:].sum(axis=(0, 1)), d[0, 7]),
            'duration and N1->N2 composition partitions')
    actual = 5*y[known].astype(int)
    cms = np.empty((arms, seeds, 5, 5), dtype=np.int32)
    for pos in np.ndindex(arms, seeds):
        cms[pos] = r2.bin_counts(actual+pred[pos][known], (5, 5))
    result = dict(groups=d, matrices=cms)
    if name.endswith(('original5', 'refit5', 'hmc_source')):
        result['sequence'] = sequence(y, axis, pred)
    return result


def example(labels, axis, picks, name):
    stages = labels[axis]
    for left in range(len(axis)-59):
        sl = slice(left, left+60)
        y = stages[sl]
        if axis[left+59]-axis[left] != 59 or (y < 0).any():
            continue
        d = 5*y[:-1]+y[1:]
        if (d % 6 != 0).sum() >= 4 and (d == 1).any() and (d == 7).any():
            return dict(record=name, first_cell=int(axis[left]), reference=y.tolist(), original=picks[:, 0, sl].tolist())
    return None


def mgh_work(root, sums, item, extra):
    name, header, _, views = item
    key = io.keys(name)[0]
    actual = io.read_header(io.signed_object(root, key, sums[key]), name)
    require(header == actual, 'signed MGH header agrees')
    gold, _ = r2.reference.decode_record(root, name, sums, header)
    labels = r2.label_vector(gold, header['n_samples']//io.CELLS)
    original, refit, factor = (views[k] for k in ('mgh_common', 'mgh_refit', 'mgh_factorial'))
    v = dict(mgh_original5=original, mgh_original7=project(original, factor[0]), mgh_refit5=refit,
             mgh_refit7=project(refit, factor[0]), mgh_factorial=factor)
    if extra is not None:
        v['mgh_hmc_source'] = extra[name]
    return {k: count(labels, *x, k) for k, x in v.items()}, example(labels, *original, name)


def hmc_work(root, sums, item):
    a, b, start, n_full, _, views = item
    for key in (a, b):
        replay.hmc.fetch(root, key, sums[key])
    labels = replay.hmc_reference((root/a).read_bytes(), (root/b).read_bytes(), start, n_full)
    original, factor = (views[k] for k in ('hmc_common', 'hmc_factorial'))
    v = dict(hmc_original5=original, hmc_original7=project(original, factor[0]), hmc_factorial=factor)
    return {k: count(labels, *x, k) for k, x in v.items()}, None


def source_predictions(args, base, jobs):
    if args.hmc_prediction is None:
        require(args.hmc_fit is None and args.hmc_prediction_sha256 is None and args.hmc_fit_sha256 is None,
                'either supply the complete source-control bundle or omit it')
        return None
    require(all((args.hmc_fit, args.hmc_prediction_sha256, args.hmc_fit_sha256)), 'source fit and prediction pins')
    fit, _ = hfit.validate(args.hmc_fit, args.hmc_fit_sha256)
    seal = io.json_checked(args.hmc_prediction/'sealed.json', args.hmc_prediction_sha256)
    bind = seal['binding']
    expected = dict(protocol_sha256=hfit.PIN, role='hmc_source_mgh', source_cohort='HMC v1.1', target_cohort='MGH',
                    source_fit_sha256=args.hmc_fit_sha256, target_reference_reads=0, target_optimization_updates=0,
                    base_score_sha256=replay.primary.SCORE_SHA256, wave_sha256=base['wave_sha256'],
                    rms_uv=fit['context']['rms_uv'], arms=list(hfit.ARMS), seeds=list(hfit.SEEDS))
    require(all(bind[k] == v for k, v in expected.items()) and list(seal['rows']) == [job[0] for job in jobs],
            'frozen retest predictions before scoring')
    result = {}
    for name, header, _, views in jobs:
        row = seal['rows'][name]
        ax = views['mgh_common'][0]
        pred = replay.arrays(args.hmc_prediction, name, row['sha256'])
        require(row['n_full'] == header['n_samples']//io.CELLS and np.array_equal(ax, pred['grid']), 'identical target rows')
        result[name] = ax, replay.checked_decisions(pred['predictions'], (2, len(hfit.SEEDS), len(ax)))
    return result


def run(args):
    hfit.protocol()
    where = args.evidence
    base = io.json_checked(where/'scored_aligned.json', replay.primary.SCORE_SHA256)
    m_jobs, h_jobs, m_sums, h_sums = replay.jobs(args, base, {'refit': REFIT_PIN})
    extra = source_predictions(args, base, m_jobs)
    print('All prediction and support hashes verified before opening scoring companions.', flush=True)
    start = perf_counter()
    packed, trace = {}, None
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for group, jobs, run_job in [('MGH', m_jobs, lambda x: mgh_work(args.mgh_data, m_sums, x, extra)),
                                     ('HMC', h_jobs, lambda x: hmc_work(args.hmc_data, h_sums, x))]:
            for i, (row, snippet) in enumerate(pool.map(run_job, jobs), 1):
                for name, counts in row.items():
                    for key, arr in counts.items():
                        packed.setdefault(name+'__'+key, []).append(arr)
                if trace is None and snippet is not None:
                    trace = snippet
                if i % 32 == 0 or i == len(jobs):
                    print(f'{group} {i}/{len(jobs)} records; {perf_counter()-start:.1f} s', flush=True)
    counts = {key: np.stack(rows) for key, rows in packed.items()}
    for cohort, extra_fits in [('mgh', ('refit7',)), ('hmc', ())]:
        general = [cohort+'_'+k+'__groups' for k in ('original7', 'factorial', *extra_fits)]
        selected = counts[general[0]][:, :, :, 0, 0].sum(axis=-1)
        require(all(np.array_equal(selected, counts[key][:, :, :, 0, 0].sum(axis=-1)) for key in general),
                'identical seven-cell reference event support')
    if extra is not None:
        require(np.array_equal(counts['mgh_hmc_source__groups'][:, :, :, 0, 0].sum(axis=-1),
                               counts['mgh_refit5__groups'][:, :, :, 0, 0].sum(axis=-1)), 'identical source-control event support')
    old_manifest = io.json_checked(where/'revision'/'review2_score_input.json')
    old_path = where/'revision'/'review2_score_counts.npz'
    require(io.file_sha(old_path) == old_manifest['counts_sha256'], 'prior integer evidence')
    with np.load(old_path, allow_pickle=False) as old:
        for a, b in [('mgh_original5', 'mgh_common'), ('hmc_original5', 'hmc_common'), ('mgh_refit5', 'mgh_refit'),
                     ('mgh_factorial', 'mgh_factorial'), ('hmc_factorial', 'hmc_factorial')]:
            new = counts[a+'__groups'][:, :len(r2.GROUPS)].reshape(old[b+'_groups'].shape)
            np.testing.assert_array_equal(new, old[b+'_groups'])
            np.testing.assert_array_equal(counts[a+'__matrices'], old[b+'_matrices'])
    args.out.mkdir(parents=True, exist_ok=True)
    pin = io.npz_atomic(args.out/'round2_counts.npz', **counts)
    context = dict(protocol_sha256=hfit.PIN, count_code_sha256=io.file_sha(Path(__file__)), counts_sha256=pin,
                   base_score_sha256=replay.primary.SCORE_SHA256, prior_arrays_sha256=old_manifest['counts_sha256'],
                   refit_sha256=REFIT_PIN, hmc_clock_sha256=replay.HMC_CLOCK, hmc_fit_sha256=args.hmc_fit_sha256,
                   hmc_prediction_sha256=args.hmc_prediction_sha256, groups=list(GROUPS),
                   sequence_fields=list(SEQUENCE_FIELDS), roster=dict(mgh=[x[0] for x in m_jobs],
                   hmc=[Path(x[0]).name.split('_')[0] for x in h_jobs]), trace=trace)
    print('ROUND2_COUNTS_SHA256='+pin, flush=True)
    print('ROUND2_INPUT_SHA256='+io.json_atomic(args.out/'round2_input.json', context), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('evidence', 'mgh-data', 'hmc-data', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    for key in ('hmc-fit', 'hmc-prediction'):
        parser.add_argument('--'+key, type=Path)
        parser.add_argument('--'+key+'-sha256')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    require(1 <= args.workers <= 12, 'bounded reference readers')
    run(args)


if __name__ == '__main__':
    main()
