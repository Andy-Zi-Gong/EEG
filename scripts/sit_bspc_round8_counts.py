"""Measure current controls and one-to-one recovery on authenticated reference clocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_counts as mgh
from scripts import sit_bspc_round6_counts as r6counts
from scripts import sit_bspc_round7_counts as r7counts
from scripts import sit_bspc_round8_core as c
from scripts.sit_bspc_round4_counts import R3 as mgh_pins

io = c.io


def load_logits(folder, name, row):
    with np.load(folder/f'{name}.npz', allow_pickle=False) as bank:
        axis, scores = bank['axis'], bank['scores']
    io.require(len(axis) == row['n_grid'] and axis.dtype.kind in 'iu' and (np.diff(axis)>0).all() and
               (axis >= 0).all() and (axis < row['n_full']).all() and scores.dtype == np.float32 and
               scores.shape == (len(c.ARMS), len(c.r5.SEEDS), len(axis), 5) and np.isfinite(scores).all(),
               'Verified logits on signed physical support')
    return axis, scores


def measure(axis, labels, scores):
    policies = np.stack([c.intercept_calls(arm) for arm in scores])
    nominal = c.r6.exact_summary(axis, labels, policies[:,0], False)
    frontier = c.r7.frontier_counts(axis, labels, policies)
    np.testing.assert_array_equal(nominal['edges'], frontier[:,0,:,:5])
    np.testing.assert_array_equal(nominal['matches'][...,1,0], frontier[:,0,:,5])
    return dict(nominal, frontier=frontier)


def run(args):
    role = args.role
    isruc = role == 'isruc'
    issued = io.json_checked(args.prediction/'sealed.json', args.prediction_sha256)
    c.verify(issued)
    old_counts = io.json_checked(args.r6_counts/f'{role}.json', r7counts.ROUND6_COUNTS[role])
    waveform = io.json_checked(args.r6_prediction/'sealed.json', c.R6_PRED[role])
    for document in (old_counts, waveform):
        c.r6.verify(document)
    io.require(issued['role'] == old_counts['role'] == waveform['role'] == role and
               list(issued['rows']) == list(old_counts['rows']) == list(waveform['rows']) and
               issued['target_reference_reads'] == waveform['target_reference_reads'] == 0 and
               old_counts['prediction_sha256'] == c.R6_PRED[role], 'Verified predecessor and target order')
    old_path = args.r6_counts/f'{role}.npz'
    io.require(io.file_sha(old_path) == old_counts['counts_sha256'], 'Original timing cardinalities')
    with np.load(old_path, allow_pickle=False) as bank:
        original_matches = bank['wave_matches']
    wanted = {name:i for i,name in enumerate(old_counts['scored'])}
    if not isruc:
        prior_reference = io.json_checked(args.evidence/'round3'/role/'sealed.json', mgh_pins[role])['rows']
        _, checksums, _, _ = io.catalog(args.raw, fetch=True)
    for name, row in issued['rows'].items():
        old = waveform['rows'][name]
        if 'exclusion' in row:
            io.require(row == old, 'Original signal exclusion')
        else:
            io.require(row['n_full'] == old['n_full'] and io.file_sha(args.prediction/f'{name}.npz') == row['sha256'] and
                       io.file_sha(args.r6_prediction/f'{name}.npz') == old['sha256'], 'Authenticate both prediction banks')

    def task(name):
        row, old = issued['rows'][name], waveform['rows'][name]
        if 'exclusion' in row:
            return name, None
        if isruc:
            references, audit = r6counts.paired_isruc(args.raw, name, old)
        else:
            reference, audit = mgh.get_labels(args.raw, name, prior_reference[name], checksums)
            references = reference[None]
        io.require(all(old_counts['rows'][name][key] == value for key,value in audit.items()), 'Same released annotation bytes')
        if references is None:
            return name, None
        axis, scores = load_logits(args.prediction,name,row)
        wave_axis, calls, _, _ = r6counts.load_row(args.r6_prediction/f'{name}.npz', old, isruc)
        io.require(np.isin(axis,wave_axis).all(), 'Nested original and expanded grids')
        values = [measure(axis, ref, scores) for ref in references]
        timing = [c.timing_counts(wave_axis, ref, calls) for ref in references]
        for ref_index, (_, offsets) in enumerate(timing):
            np.testing.assert_array_equal(offsets.sum(axis=-1), original_matches[wanted[name],ref_index])
        if isruc:
            timing.append(c.timing_counts(wave_axis, references[0], calls, agree=references[1]))
        packed = {k:np.stack([v[k] for v in values]) for k in values[0]}
        packed.update(timing=np.stack([v[1] for v in timing]), timing_support=np.array([v[0] for v in timing],dtype=np.int32))
        return name, packed

    names, values = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (name, result) in enumerate(pool.map(task, issued['rows']),1):
            if result is not None:
                names.append(name)
                values.append(result)
            if i%48 == 0 or i == len(issued['rows']):
                print(f'{role}: {i}/{len(issued["rows"])} checked', flush=True)
    io.require(names == old_counts['scored'], 'Same scored recordings as Round 6')
    args.out.mkdir(parents=True,exist_ok=True)
    dest = args.out/role
    io.require(not dest.with_suffix('.json').exists() and not dest.with_suffix('.npz').exists(), 'Preserve archived banks')
    pin = io.npz_atomic(dest.with_suffix('.npz'), **{k:np.stack([v[k] for v in values]) for k in values[0]})
    issued_pin = io.json_atomic(dest.with_suffix('.json'), dict(c.context(), role=role, scored=names, counts_sha256=pin,
        fit_sha256=issued['fit_sha256'], history_fit_sha256=c.PREVIOUS_FIT, wave_prediction_sha256=c.R6_PRED[role],
        original_counts_sha256=r7counts.ROUND6_COUNTS[role], prediction_sha256=args.prediction_sha256,
        code_sha256=io.file_sha(Path(__file__))))
    print(role.upper()+'_COUNTS_SHA256='+issued_pin, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=c.ROLES, required=True)
    for flag in ('evidence','prediction','r6-prediction','r6-counts','raw','out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--prediction-sha256', required=True)
    parser.add_argument('--workers', type=int, choices=range(1,7), default=3)
    run(parser.parse_args())
