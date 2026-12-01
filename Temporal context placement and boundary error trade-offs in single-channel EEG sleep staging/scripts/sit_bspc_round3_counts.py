"""Verify all predictions before official annotation intake; tally per PSG."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_mgh_primary_replay as support
from scripts import sit_bspc_mgh_reference as ref
from scripts import sit_bspc_round3_cohort as cohort
from scripts import sit_bspc_round3_core as core
from scripts import sit_bspc_round2_counts as old


io, require = cohort.io, cohort.require
SEEDS = {'original': (20261201, 20261202), 'refit': (20261201, 20261202, *range(20261207, 20261215)),
         'hmc_cnn': tuple(range(20261215, 20261219)), 'hmc_gru': tuple(range(20261215, 20261219))}
CONTROL = ('current', 'vote', *(f'p{i:02}' for i in range(10, 101, 10)))
OFFSETS = (-2, -1, 0, 1, 2, 3)


def bincount(values, shape):
    return np.bincount(values.ravel(), minlength=int(np.prod(shape))).reshape(shape).astype(np.int32)


def model_counts(p, y, labels, axis, at, before, after, groups, by_comp, trajectory, sustained):
    n_arms, n_seeds, _ = p.shape
    model = np.arange(n_arms*n_seeds).reshape(n_arms, n_seeds, 1)
    known = y >= 0
    matrix = bincount(25*model+5*y[known].astype(int)+p[:, :, known], (n_arms, n_seeds, 5, 5))
    pos = np.searchsorted(axis, at)
    kind = core.first_outcomes(p[:, :, pos], before, after)
    base = dict(epoch=matrix, edges=core.sequence(y, axis, p), first=bincount(3*model+kind, (n_arms, n_seeds, 3)))
    if by_comp:
        bins = 4*25*5
        code = (groups[None, None, :]+bins*model)*3+kind
        base['composition'] = bincount(code, (n_arms, n_seeds, 4,25,5,3)).transpose(2,3,4,0,1,5)
    use, cols = trajectory
    ref_before = before[use, None]
    ref_after = after[use, None]
    k = core.first_outcomes(p[:, :, cols], ref_before, ref_after)
    base['trajectory'] = np.stack([(k == j).sum(axis=-2) for j in range(3)], axis=-1).astype(np.int32)
    use, cols = sustained
    waits = core.time_to_correct(p[:, :, cols], after[use])
    base['wait'] = bincount(4*model+waits, (n_arms, n_seeds, 4))
    require(np.all(base['wait'].sum(axis=-1) == use.sum()) and np.all(base['first'].sum(axis=-1) == len(at)),
            'first-switch and time denominators')
    return base, kind


def similarity(d, groups, kind):
    size = 4*25*5
    n = np.bincount(groups, minlength=size)
    x = d[:, 0]-d[:, 1]
    denom = np.maximum(1, n)
    center = x-np.bincount(groups, x, minlength=size)[groups]/denom[groups]
    differ = (kind[0] == 1).astype(float)-(kind[1] == 1)
    return np.r_[len(x), np.count_nonzero(n > 1), np.dot(center, center), differ@center]


def qc(labels, ids, axis):
    full = np.arange(len(labels))
    t, _, _, run, _, _ = core.first_switches(full, labels)
    _, position = np.unique(axis, return_index=True)
    require(len(position) == len(axis), 'unique support')
    stages = np.stack([np.bincount(labels[x].astype(int)+1, minlength=6) for x in (full, ids, axis)])
    runs = np.stack([np.bincount(run[x], minlength=4) for x in (np.ones(len(t), dtype=bool), np.isin(t, ids), np.isin(t, axis))])
    return stages, runs


def trace(name, axis, labels, at, run, predictions):
    for t in at[run == 2]:
        x = t+np.arange(-12, 24)
        cols = np.searchsorted(axis, x)
        if len(axis) and cols[-1] < len(axis) and np.array_equal(axis[cols], x) and (labels[x] >= 0).all():
            return dict(record=name, cells=x.tolist(), switch=int(t), reference=labels[x].tolist(),
                        hmc_cnn=predictions['hmc_cnn'][:, 0, cols].tolist(),
                        hmc_gru=predictions['hmc_gru'][:, 0, cols].tolist(),
                        controls=predictions['control'][:2, 0, cols].tolist())
    return None


def load_row(folder, name, stamp):
    path = folder/(name+'.npz')
    require(stamp['record'] == name and io.file_sha(path) == stamp['sha256'], f'checked prediction bytes: {name}')
    with np.load(path, allow_pickle=False) as p:
        out = {k: p[k] for k in p.files}
    ids, axis, bank, prob = (out[k] for k in ('ids', 'axis', 'sqrt_power', 'probability'))
    require(set(out) == {'ids','axis','sqrt_power','probability',*SEEDS} and ids.ndim == 1 and
            ids.dtype.kind in 'iu' and (np.diff(ids) > 0).all() and (ids >= 0).all() and (ids < stamp['n_full']).all() and
            np.array_equal(axis, support.grid(ids, support.COMMON_LAGS)) and len(ids) == stamp['n_waves'] and
            len(axis) == stamp['n_grid'] and prob.dtype == np.float32 and prob.shape == (4, len(ids), 5) and
            (prob >= 0).all() and np.allclose(prob.sum(axis=-1), 1.) and bank.shape == (len(ids), 5) and
            np.isfinite(bank).all() and (bank >= 0).all() and np.allclose(np.square(bank).sum(axis=1), 1.),
            f'checked wave and simplex support: {name}')
    for arm, seeds in SEEDS.items():
        require(out[arm].shape == (2, len(seeds), len(axis)) and out[arm].dtype == np.uint8 and
                (out[arm] < 5).all(), 'all matched arm/seed decisions')
    return out


def get_labels(root, name, stamp, sums):
    head, _, a, b = io.keys(name)
    header = io.read_header(io.signed_object(root, head, sums[head]), name)
    require(header == stamp['header'] and header['n_samples']//io.CELLS == stamp['n_full'], 'same scored clock')
    stage_path, companion = [io.signed_object(root, f, sums[f]) for f in (a, b)]
    sources = dict(stage_sha256=sums[a], wfdb_sha256=sums[b])
    try:
        labels, summary = ref.complete_labels(stage_path, companion, header['n_samples'])
    except ValueError as exc:
        # Never choose between disagreeing public exports using prediction agreement.
        return np.full(stamp['n_full'], -1, dtype=np.int8), dict(sources, exclusion=str(exc))
    return labels, dict(sources, **summary)


def tally(labels, out):
    ids, axis, spec, prob = (out[k] for k in ('ids', 'axis', 'sqrt_power', 'probability'))
    targets = labels[axis]
    (at, before, after, run, direction, comp) = core.first_switches(axis, labels)
    group = (run*25+direction)*5+comp
    require(np.all(comp[run == 2] == 0) and np.all(labels[at[:, None]-(2, 1)] == before[:, None]),
            'long runs guarantee old-old; adjacent sees old-old at every first switch')
    trajectory = core.anchored_windows(axis, labels, at, OFFSETS)
    sustained = core.anchored_windows(axis, labels, at, (0, 1, 2), sustained=True)
    spectra = core.lag_distances(spec, ids, at)
    landmarks = run*5+comp
    spec_sum = np.stack([np.bincount(landmarks, weights=weights, minlength=20).reshape(4,5)
                         for weights in (None, spectra[:, 0], spectra[:, 1])], axis=-1)
    vote, mixed = core.smoothing(prob, np.searchsorted(ids, axis[:, None]-(2, 1, 0)))
    models = {k: out[k] for k in SEEDS}
    models['control'] = np.concatenate((mixed[:1], vote[None], mixed[1:]), axis=0)
    stages, runs = qc(labels, ids, axis)
    packed = dict(stages=stages, runs=runs, spectrum=spec_sum)
    for name, p in models.items():
        values, kind = model_counts(p, targets, labels, axis, at, before, after, group,
                                    name != 'control', trajectory, sustained)
        if name != 'control':
            values['association'] = similarity(spectra, group, kind)
        packed.update({name+'__'+k: v for k, v in values.items()})
    return packed, (axis, labels, at, run, models)


def checked_seal(args):
    cohort.protocol()
    root = args.evidence
    doc = io.json_checked(args.prediction/'sealed.json', args.prediction_sha256)
    b = doc['binding']
    require(b['protocol_sha256'] == cohort.PIN and b['hmc_fit_sha256'] == cohort.HMC_FIT and
            b['base_score_sha256'] == cohort.BASE_SCORE and b['refit_sha256'] == cohort.REFIT_FIT and
            b['target_reference_reads'] == b['target_optimization_updates'] == 0 and b['role'] == args.cohort and
            b['fit_sha256'] == args.fit_sha256 and b['code']['sit_bspc_round3_core.py'] == io.file_sha(Path(core.__file__)) and
            b['code']['sit_bspc_round3_predict.py'] == io.file_sha(Path('scripts/sit_bspc_round3_predict.py')) and
            b['seed_counts'] == {k: len(v) for k,v in SEEDS.items()}, 'frozen pre-reference prediction receipt')
    if args.cohort == 'holdout':
        roster, sums = cohort.check_roster(args.roster, args.roster_sha256, args.raw)
        require(roster['roster'] == list(doc['rows']) and b['roster_sha256'] == args.roster_sha256 and
                datetime.fromisoformat(doc['sealed_at_utc']) > datetime.fromisoformat(roster['registered_at_utc']),
                'locked disjoint pre-prediction roster')
        waves = io.json_checked(args.waves, b['wave_sha256'])
        require(waves['target_labels_opened'] == 0 and waves['protocol_sha256'] == cohort.PIN and
                waves['roster_sha256'] == args.roster_sha256 and [r['record'] for r in waves['rows']] == roster['roster'],
                'official waveform-only acquisition before sealing')
        for r in waves['rows']:
            h, s, _, _ = io.keys(r['record'])
            require(r['head_sha256'] == sums[h] and r['signal_sha256'] == sums[s] and
                    r['header'] == doc['rows'][r['record']]['header'], 'prediction header and official release binding')
    else:
        roster, sums, _, _ = io.catalog(args.raw, fetch=True)
        base = io.json_checked(root/'scored_aligned.json', cohort.BASE_SCORE)
        require(roster == list(doc['rows']) == base['recording_counts']['records'] and b['wave_sha256'] == base['wave_sha256'],
                'discovery cohort repeats the locked five-cell evaluation')
    # Verify every frozen artifact before obtaining any target reference.
    checked = {r: load_row(args.prediction, r, row) for r, row in doc['rows'].items()}
    return doc, checked, sums


def run(args):
    require(1 <= args.workers <= 12, 'bounded reference decoders')
    require(not (args.out/(args.cohort+'_input.json')).exists(), 'retain prior scored receipt')
    seal, predictions, sums = checked_seal(args)
    start = perf_counter()
    print('All prediction artifacts verified; opening reference companions only now.', flush=True)
    def per(item):
        name, stamp = item
        labels, ref_audit = get_labels(args.raw, name, stamp, sums)
        values, src = tally(labels, predictions[name])
        return name, values, ref_audit, trace(name, *src)
    entries, audits, example = [], {}, None
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos, (name, counts, audit, sample) in enumerate(pool.map(per, seal['rows'].items()), 1):
            entries.append(counts)
            audits[name] = audit
            if example is None and sample is not None:
                example = sample
            if pos % 16 == 0:
                print(f'{args.cohort}: {pos}/{len(predictions)} official scoring pairs; {perf_counter()-start:.1f} s', flush=True)
    data = {k: np.stack([entry[k] for entry in entries]) for k in entries[0]}
    if args.cohort == 'discovery':
        input_prev = io.json_checked(args.evidence/'round2/round2_input.json',
                                     '77b1cfa993f731ff73a68f0ff88effae6c3ce6185c412df0b25c0c5ecbbc077a')
        archived = args.evidence/'round2/round2_counts.npz'
        require(io.file_sha(archived) == input_prev['counts_sha256'], 'signed prior discovery counts')
        with np.load(archived, allow_pickle=False) as previous:
            for k, mode in (('original', 'mgh_original5'), ('refit', 'mgh_refit5'), ('hmc_cnn','mgh_hmc_source')):
                p = previous[mode+'__groups']
                if k != 'hmc_cnn':
                    p = p[:, :, :, 1:3]
                new = data[k+'__composition'].sum(axis=3)
                np.testing.assert_array_equal(new, p[:, 1:5], err_msg=f'identical discovery run/direction counts: {k}')
    args.out.mkdir(parents=True, exist_ok=True)
    dst = args.out/(args.cohort+'_counts.npz')
    tmp = dst.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **data)
    tmp.replace(dst)
    meta = dict(protocol_sha256=cohort.PIN, role=args.cohort, prediction_sha256=args.prediction_sha256,
                roster_sha256=args.roster_sha256, code_sha256=io.file_sha(Path(__file__)),
                reference_code_sha256=io.file_sha(Path(ref.__file__)), reference_audit=audits,
                counts_sha256=io.file_sha(dst), example=example, records=list(audits),
                axes=dict(run=core.RUN, composition=core.COMPOSITION, sequence=core.SEQUENCE, offsets=OFFSETS,
                          controls=CONTROL, seeds=SEEDS))
    print(args.cohort.upper()+'_COUNT_SHA256='+meta['counts_sha256'])
    print(args.cohort.upper()+'_INPUT_SHA256='+io.json_atomic(args.out/(args.cohort+'_input.json'), meta), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort', required=True, choices=('discovery','holdout'))
    for key in ('evidence','prediction','raw','roster','waves','out'):
        p.add_argument('--'+key, type=Path, required=key not in ('roster','waves'))
    for key in ('prediction','fit','roster'):
        p.add_argument('--'+key+'-sha256', required=key != 'roster')
    p.add_argument('--workers', type=int, default=8)
    run(p.parse_args())


if __name__ == '__main__':
    main()
