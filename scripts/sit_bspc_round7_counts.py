"""Count paired default, policy and scorer-stratified results on verified clocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_counts as mgh
from scripts import sit_bspc_round4_counts as previous_mgh
from scripts import sit_bspc_round6_counts as previous
from scripts import sit_bspc_round7_core as c

io = c.io
ROLES = (*c.r5.ROLES, 'isruc')
ISRUC_PRED = '7335353dfd92b1069c764e66645d4fea93b7d27096e3f72414d2a506a1043243'
ROUND6_COUNTS = dict(discovery='865df21b4be0c51bf320a91b5f18680494c1b8302cb39b7b9a86ffc7d7a13683',
                     holdout='df3aafedfe4ad2b75fde2ebb77425d8f102146611ebc8978b6519d5ddb4d24ed',
                     isruc='ea1420fadc76e215fb516d48f1d17e2df9d9fcf3c3d528feda4c4e835dfd4e1f')


def load_prediction(path, stamp):
    with np.load(path, allow_pickle=False) as file:
        axis, ids, logits, historical = (file[key] for key in ('axis','ids','logits','historical'))
    io.require(ids.ndim == 1 and ids.dtype.kind in 'iu' and (np.diff(ids) > 0).all() and
               (ids >= 0).all() and (ids < stamp['n_full']).all() and
               axis.ndim == 1 and axis.dtype.kind in 'iu' and len(axis) == stamp['n_grid'] and
               np.array_equal(axis, c.r6.grids.grid(ids, c.LAGS)) and
               logits.shape == historical.shape == (len(c.LAYOUTS), 4, len(axis), 5) and
               logits.dtype == historical.dtype == np.float32 and np.isfinite(logits).all() and
               (historical >= 0).all() and np.allclose(historical.sum(axis=-1), 1.), 'Signed causal scores on the common grid')
    return axis, logits, historical


def measure(axis, reference, logits, historical):
    nominal = c.r6.exact_summary(axis, reference, logits.argmax(axis=-1).astype(np.uint8), True)
    policies = np.stack([c.policy_calls(logits[i], historical[i]) for i in c.PAIR])
    sweep = c.frontier_counts(axis, reference, policies)
    io.require(np.array_equal(sweep[:, c.r5.ZERO, :, :5], nominal['edges'][list(c.PAIR)]) and
               np.array_equal(sweep[:, len(c.r5.GAMMA), :, :5], sweep[:, c.r5.ZERO, :, :5]) and
               np.array_equal(sweep[:, c.r5.ZERO, :, 5], nominal['matches'][list(c.PAIR), :, 1, 0]),
               'Default policy endpoint consistent throughout')
    return dict(nominal, frontier=sweep)


def run(args):
    role = args.role
    isruc = role == 'isruc'
    prediction = io.json_checked(args.prediction/'sealed.json', args.prediction_sha256)
    c.verify(prediction)
    previous_counts = io.json_checked(args.r6_counts/f'{role}.json', ROUND6_COUNTS[role])
    c.r6.verify(previous_counts)
    io.require(prediction['role'] == role == previous_counts['role'] and
               list(prediction['rows']) == list(previous_counts['rows']) and prediction['target_reference_reads'] == 0,
               'Identical released participants and frozen predictions')
    if isruc:
        pin = ISRUC_PRED
        original = io.json_checked(args.r6_prediction/'sealed.json', pin)
        checksum = None
    else:
        pin = previous_mgh.R3[role]
        original = io.json_checked(args.evidence/'round3'/role/'sealed.json', pin)
        _, checksum, _, _ = io.catalog(args.raw, fetch=True)
    io.require(prediction['original_sha256'] == pin and tuple(prediction['rows']) == tuple(original['rows']),
               'Same physical waveform source')
    for name, row in prediction['rows'].items():
        old = original['rows'][name]
        if 'exclusion' in row:
            io.require(row['exclusion'] == old['exclusion'], 'Same reference-free exclusions')
        else:
            io.require(row['original_sha256'] == old['sha256'] and
                       io.file_sha(args.prediction/f'{name}.npz') == row['sha256'], 'Sealed prediction payloads')
            if isruc:
                io.require(io.file_sha(args.r6_prediction/f'{name}.npz') == old['sha256'], 'Sealed predecessor wave calls')

    def task(name):
        old_count = previous_counts['rows'][name]
        row = prediction['rows'][name]
        old = original['rows'][name]
        if 'exclusion' in row:
            return name, None, row
        if isruc:
            references, audit = previous.paired_isruc(args.raw, name, old)
            io.require(all(old_count[key] == value for key,value in audit.items()), 'Same ISRUC annotation receipts')
            if references is None:
                return name, None, dict(row, **audit)
        else:
            labels, audit = mgh.get_labels(args.raw, name, old, checksum)
            io.require(all(old_count[key] == value for key,value in audit.items()), 'Same MGH annotation receipts')
            references = labels[None]
        axis, logits, historical = load_prediction(args.prediction/f'{name}.npz', row)
        outputs = [measure(axis, ref, logits, historical) for ref in references]
        out = {k: np.stack([x[k] for x in outputs]) for k in outputs[0]}
        if isruc:
            old_axis, wave, _, _ = previous.load_row(args.r6_prediction/f'{name}.npz', old, True)
            stats, directions = c.rater_counts(old_axis, references, wave)
            for i, ref in enumerate(references):
                partition = stats[i].sum(axis=-2)[..., [0,1,2,3]]
                totals = c.r4.edges(old_axis, ref, wave)[0][..., :4]
                io.require(np.array_equal(partition, totals), 'Scoring groups reproduce all original supported edges')
            out.update(agreement=stats, directions=directions)
        return name, out, dict(row, **audit)

    names, rows, columns = [], {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (name, values, audit) in enumerate(pool.map(task, prediction['rows']), 1):
            rows[name] = audit
            if values is not None:
                names.append(name)
                columns.append(values)
            if i%48 == 0 or i == len(prediction['rows']):
                print(f'{role}: {i}/{len(prediction["rows"])} counted', flush=True)
    io.require(names == previous_counts['scored'], 'Same scored roster as Round 6')
    args.out.mkdir(parents=True, exist_ok=True)
    arrays = args.out/f'{role}.npz'
    metadata = args.out/f'{role}.json'
    io.require(not arrays.exists() and not metadata.exists(), 'Preserve earlier count files')
    count_sha = io.npz_atomic(arrays, **{k:np.stack([v[k] for v in columns]) for k in columns[0]})
    sha = io.json_atomic(metadata, dict(c.protocol(), role=role, prediction_sha256=args.prediction_sha256,
        fit_sha256=prediction['fit_sha256'], original_counts_sha256=ROUND6_COUNTS[role], counts_sha256=count_sha,
        scored=names, rows=rows, code_sha256=io.file_sha(Path(__file__))))
    print(role.upper()+'_COUNTS_SHA256='+sha, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=ROLES, required=True)
    for flag in ('evidence','prediction','raw','r6-counts','out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--prediction-sha256', required=True)
    parser.add_argument('--r6-prediction', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1,7), default=3)
    args = parser.parse_args()
    if args.role == 'isruc' and args.r6_prediction is None:
        parser.error('The scorer agreement stratification requires sealed Round 6 waveform calls')
    run(args)
