"""Authenticate the frozen outputs before scoring MGH and the two ISRUC-I references."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from scripts import sit_bspc_round3_cohort as cohort
from scripts import sit_bspc_round3_counts as mgh
from scripts.sit_bspc_round4_counts import R3 as MGH_SEALS
from scripts import sit_bspc_round6_core as c

io, r5 = c.io, c.r5
ROLES = (*r5.ROLES, 'isruc')
OLD = {'discovery': 'd32df870f98c12706760a886982cea298d4574579b301a4fb8b301acac51a71d',
       'holdout': 'a037b1c3ac74039b606fdb63ec8a57b370b24442c05343acfb2769fd299f260c'}
MAPPING = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}


class ReferenceClockError(ValueError):
    pass


def decode(raw, n_full, trailing_samples):
    text = raw.decode('ascii').strip('\r\n')
    lines = [line.strip() for line in text.splitlines()]
    if not lines or any(re.fullmatch(r'[+-]?[0-9]+', line) is None for line in lines):
        raise ReferenceClockError('noninteger scorer row')
    if len(lines) != n_full and not (trailing_samples > 0 and len(lines) == n_full+1):
        raise ReferenceClockError(f'{len(lines)} scoring rows vs {n_full} full cells')
    labels = np.array([MAPPING.get(int(line), -1) for line in lines[:n_full]], dtype=np.int8)
    return labels, len(lines)


def paired_isruc(raw, name, row):
    subject = str(int(name))
    result, references = {}, []
    for rater in (1, 2):
        path = raw/subject/f'{subject}_{rater}.txt'
        stream = path.read_bytes()
        result[f'scorer{rater}_sha256'] = io.hashlib.sha256(stream).hexdigest()
        try:
            labels, length = decode(stream, row['n_full'], row['trailing_samples'])
        except (ReferenceClockError, UnicodeDecodeError) as error:
            result['exclusion'] = f'scorer {rater} on physical clock: {error}'
            return None, result
        result[f'scorer{rater}_rows'] = length
        result[f'scorer{rater}_unknown'] = int((labels < 0).sum())
        references.append(labels)
    ref = np.stack(references)
    shared = (ref >= 0).all(axis=0)
    ref[:, ~shared] = -1
    result['known_both'] = int(shared.sum())
    return ref, result


def load_row(path, row, isruc):
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    axis, wave, readouts, history = (arrays[k] for k in ('axis', 'wave', 'readouts', 'history'))
    n = len(axis)
    io.require(axis.ndim == 1 and axis.dtype.kind in 'iu' and n == row['n_grid'] and
               (np.diff(axis) > 0).all() and (axis >= 0).all() and (axis < row['n_full']).all() and
               wave.shape == (2, 4, n) and wave.dtype == np.uint8 and (wave < 5).all() and
               readouts.shape == history.shape == (2, 4, n, 5) and
               readouts.dtype == history.dtype == np.float32 and np.isfinite(readouts).all() and
               (history >= 0).all() and np.allclose(history.sum(axis=-1), 1.), 'Signed score and waveform arrays')
    if isruc:
        ids = arrays['ids']
        io.require(len(ids) == row['n_wave'] and (np.diff(ids) > 0).all() and (ids >= 0).all() and
                   (ids < row['n_full']).all() and np.array_equal(axis, c.grids.grid(ids, c.grids.COMMON_LAGS)),
                   'Exact common physical ISRUC grid')
    return axis, wave, readouts, history


def measure(axis, refs, wave, readouts, history):
    sweep = np.stack([r5.policy_calls(z, h) for z,h in zip(readouts, history)])
    results = []
    for reference in refs:
        waveform = c.exact_summary(axis, reference, wave, True)
        shared = c.exact_summary(axis, reference, sweep, False)
        nominal = c.exact_summary(axis, reference, sweep[:, r5.ZERO], True)
        io.require(np.array_equal(nominal['edges'], shared['edges'][:, r5.ZERO]) and
                   np.array_equal(shared['edges'][..., [0, 2]],
                     np.broadcast_to(waveform['edges'][:, None, :, [0, 2]], (2, len(r5.GAMMA), 4, 2))),
                   'Stable and changing opportunities are identical')
        results.append({f'{model}_{k}': v for model, counts in (
            ('wave', waveform), ('shared', shared), ('nominal', nominal)) for k,v in counts.items()})
    packed = {k: np.stack([r[k] for r in results]) for k in results[0]}
    if len(refs) == 2:
        support = axis[(refs[:, axis] >= 0).all(axis=0)]
        interrater = [c.exact_summary(support, refs[i], refs[1-i, support][None, :], True) for i in range(2)]
        packed.update({f'experts_{k}': np.concatenate([r[k] for r in interrater]) for k in interrater[0]})
    return packed


def role_inputs(args, receipt):
    role = args.role
    if role == 'isruc':
        io.require(receipt['original_sha256'] == cohort.HMC_FIT and receipt['current_fit_sha256'] == r5.CURRENT and
                   list(receipt['rows']) == list(c.ROSTER), 'Complete numeric ISRUC-I roster')
        return None, None, None
    issued = io.json_checked(args.evidence/'round3'/role/'sealed.json', MGH_SEALS[role])
    root = args.evidence/'round5/counts'
    count = io.json_checked(root/f'{role}.json', OLD[role])
    io.require(receipt['original_sha256'] == MGH_SEALS[role] and
               list(receipt['rows']) == list(issued['rows']) == count['rows'] and
               io.file_sha(root/f'{role}.npz') == count['counts_sha256'], 'Reproducible MGH comparison axes')
    for name, row in receipt['rows'].items():
        io.require(row['original_sha256'] == issued['rows'][name]['sha256'], 'Same archived original calls')
    with np.load(root/f'{role}.npz', allow_pickle=False) as arrays:
        old = {k: arrays[k] for k in ('wave_stage', 'wave_edges', 'wave_matches')}
    _, sums, _, _ = io.catalog(args.raw, fetch=True)
    return issued['rows'], sums, old


def run(args):
    start = perf_counter()
    new = io.json_checked(args.prediction/'sealed.json', args.prediction_sha256)
    c.verify(new)
    io.require(new['role'] == args.role and new['target_reference_reads'] == new['target_optimization_updates'] == 0,
               'Target-independent predictions')
    isruc = args.role == 'isruc'
    if isruc:
        calibration = io.json_checked(args.calibration, args.calibration_sha256)
        c.verify(calibration)
        io.require(calibration['fit_sha256'] == new['fit_sha256'] and calibration['source_role'] == 'discovery' and
                   calibration['targets'] == list(c.TARGETS), 'Discovery calibration fixed before opening ISRUC scores')
    for name, row in new['rows'].items():
        if 'exclusion' not in row:
            io.require(io.file_sha(args.prediction/f'{name}.npz') == row['sha256'], 'All frozen payloads before any reference read')
    original, sums, old = role_inputs(args, new)
    sources = list(new['rows'].items())

    def task(i):
        name, row = sources[i]
        if 'exclusion' in row:
            return name, None, dict(row)
        axis, wave, out, history = load_row(args.prediction/f'{name}.npz', row, isruc)
        if isruc:
            refs, audit = paired_isruc(args.raw, name, row)
            if refs is None:
                return name, None, dict(row, **audit)
        else:
            labels, audit = mgh.get_labels(args.raw, name, original[name], sums)
            refs = labels[None, :]
        values = measure(axis, refs, wave, out, history)
        if not isruc:
            io.require(all(np.array_equal(values[f'wave_{k}'][0], old[f'wave_{j}'][i]) for k,j in
                (('classes','stage'), ('edges','edges'), ('matches','matches'))), 'Archived waveform counts recovered')
        return name, values, dict(row, **audit)

    items = {}
    arrays = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for lo in range(0, len(sources), args.workers):
            for name, result, audit in pool.map(task, range(lo, min(len(sources), lo+args.workers))):
                items[name] = audit
                if result is not None:
                    arrays.append((name, result))
            if len(items)%24 < args.workers or len(items) == len(sources):
                print(f'{args.role}: {len(items)}/{len(sources)} checked ({perf_counter()-start:.1f} s)', flush=True)
    io.require(bool(arrays), 'Nonempty comparison panel')
    names = [name for name,_ in arrays]
    output = args.out/args.role
    output.parent.mkdir(parents=True, exist_ok=True)
    io.require(not output.with_suffix('.json').exists() and not output.with_suffix('.npz').exists(), 'Preserve earlier counts')
    fields = {k: np.stack([r[k] for _,r in arrays]) for k in arrays[0][1]}
    sha = io.npz_atomic(output.with_suffix('.npz'), **fields)
    pin = io.json_atomic(output.with_suffix('.json'), dict(c.protocol(), role=args.role, scored=names, rows=items,
        counts_sha256=sha, fit_sha256=new['fit_sha256'], prediction_sha256=args.prediction_sha256,
        calibration_sha256=args.calibration_sha256, policies=r5.GAMMA.tolist(),
        code_sha256=io.file_sha(Path(__file__))))
    print(args.role.upper()+'_ROUND6_COUNTS_SHA256='+pin, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role', choices=ROLES, required=True)
    for k in ('out','raw','evidence','prediction'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--prediction-sha256', required=True)
    p.add_argument('--calibration', type=Path)
    p.add_argument('--calibration-sha256')
    p.add_argument('--workers', type=int, default=3, choices=range(1, 7))
    a = p.parse_args()
    if a.role == 'isruc' and (a.calibration is None or a.calibration_sha256 is None):
        p.error('ISRUC requires a signed discovery calibration')
    run(a)
