"""Generate reference-free predictions on the signed nine-cell physical grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_counts as mgh
from scripts import sit_bspc_round4_counts as previous_mgh
from scripts import sit_bspc_round6_predict as previous_isruc
from scripts import sit_bspc_round7_core as c
from scripts import sit_bspc_round7_fit as fit

io = c.io
ISRUC_PIN = '7335353dfd92b1069c764e66645d4fea93b7d27096e3f72414d2a506a1043243'


def emit(dest, name, ids, probability, original, heads):
    axis = c.r6.grids.grid(ids, c.LAGS)
    logits, historical = c.shared_scores(ids, axis, probability, heads)
    sha = io.npz_atomic(dest/f'{name}.npz', axis=axis, ids=ids, logits=logits, historical=historical)
    return dict(sha256=sha, n_grid=len(axis), n_full=original['n_full'], original_sha256=original['sha256'])


def mgh_predictions(evidence, role, dest, heads):
    src = evidence/'round3'/role
    pin = previous_mgh.R3[role]
    stamp = io.json_checked(src/'sealed.json', pin)
    io.require(stamp['binding']['role'] == role and len(stamp['rows']) == 192, 'MGH reference-free seal')
    rows = {}
    for name, row in stamp['rows'].items():
        prior = mgh.load_row(src, name, row)
        rows[name] = emit(dest, name, prior['ids'], prior['probability'], row, heads)
    return pin, rows


def isruc_predictions(evidence, src, raw, dest, heads, workers):
    stamp = io.json_checked(src/'sealed.json', ISRUC_PIN)
    c.r6.verify(stamp)
    io.require(stamp['role'] == 'isruc' and tuple(stamp['rows']) == c.r6.ROSTER and
               stamp['target_reference_reads'] == 0, 'ISRUC reference-free seal')
    original, rms, _ = previous_isruc.current_fit.current_path(evidence)
    device = previous_isruc.gpu.configure_device()
    base = [previous_isruc.prior.load_model(previous_isruc.cnn.CausalCNN, original/f'CNN_current_{seed}.npz', device)
            for seed in c.r5.SEEDS]
    reader = previous_isruc.edf.load_waveform_methods()
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(c.r6.ROSTER), workers):
            roster = c.r6.ROSTER[start:start+workers]
            inputs = pool.map(lambda name: previous_isruc.read_wave(raw, name, reader), roster)
            for name, (current, ids, _, waves) in zip(roster, inputs):
                old = stamp['rows'][name]
                io.require(all(current[key] == old[key] for key in current), 'Same raw signal and admission')
                if 'exclusion' in old:
                    rows[name] = current
                    continue
                issued = src/f'{name}.npz'
                io.require(io.file_sha(issued) == old['sha256'], 'Unchanged Round 6 prediction')
                with np.load(issued, allow_pickle=False) as arrays:
                    io.require(np.array_equal(ids, arrays['ids']), 'Unchanged ISRUC waveform support')
                bank = previous_isruc.cnn.waveform_bank(waves, rms, device)
                probability = np.stack([previous_isruc.prior.probabilities(model, bank) for model in base])
                rows[name] = dict(emit(dest, name, ids, probability, old, heads), lead=old['lead'],
                                  wave_sha256=old['wave_sha256'], trailing_samples=old['trailing_samples'])
            if len(rows)%25 < workers or len(rows) == 100:
                print(f'ISRUC waves: {len(rows)}/100', flush=True)
    return ISRUC_PIN, rows


def run(args):
    heads = fit.load(args.fit, args.fit_sha256)
    dest = args.out/args.role
    dest.mkdir(parents=True, exist_ok=False)
    if args.role == 'isruc':
        original_sha, rows = isruc_predictions(args.evidence, args.r6_prediction, args.raw, dest, heads, args.workers)
    else:
        original_sha, rows = mgh_predictions(args.evidence, args.role, dest, heads)
    sha = io.json_atomic(dest/'sealed.json', dict(c.protocol(), role=args.role, rows=rows,
        original_sha256=original_sha, fit_sha256=args.fit_sha256, target_reference_reads=0,
        code_sha256=io.file_sha(Path(__file__))))
    print(args.role.upper()+'_PREDICTIONS_SHA256='+sha, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=(*c.r5.ROLES,'isruc'), required=True)
    for field in ('evidence','fit','out'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--fit-sha256', required=True)
    parser.add_argument('--r6-prediction', type=Path)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1,7), default=3)
    args = parser.parse_args()
    if args.role == 'isruc' and (args.raw is None or args.r6_prediction is None):
        parser.error('ISRUC requires the REC release and signed earlier predictions')
    run(args)
