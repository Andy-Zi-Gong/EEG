"""Freeze all four input controls without reading target annotations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_counts as mgh
from scripts import sit_bspc_round6_predict as isruc
from scripts import sit_bspc_round7_counts as r7counts
from scripts import sit_bspc_round8_core as c
from scripts import sit_bspc_round8_fit as fit
from scripts.sit_bspc_round4_counts import R3 as mgh_pins

io = c.io


def emit(folder, name, ids, probability, history, old, heads):
    axis, logits, historical = r7counts.load_prediction(folder/f'{name}.npz', history)
    positions = c.r4.physical_positions(ids, axis, (0,))[:,0]
    for arm in c.r7.PAIR:
        slots = c.r4.physical_positions(ids, axis, c.r7.LAYOUTS[arm])
        np.testing.assert_array_equal(probability[:, slots[..., :2]].mean(axis=-2, dtype=np.float32), historical[arm])
    p = probability[:, positions]
    repeated = np.repeat(p[:, :, None, :], 3, axis=2)
    raw = c.r5.slot_scores(repeated)[..., -5:]
    current = np.stack([c.r5.logits(row, weights) for row, weights in zip(repeated, heads)])
    scores = np.concatenate((np.stack((raw, current)), logits[list(c.r7.PAIR)]), axis=0)
    io.require(np.isfinite(scores).all(), 'Finite policy scores')
    sha = io.npz_atomic(old/f'{name}.npz', axis=axis, scores=scores)
    return dict(sha256=sha, history_prediction_sha256=history['sha256'], n_grid=len(axis), n_full=history['n_full'])


def run(args):
    binding = c.context()
    heads = fit.load(args.fit, args.fit_sha256)
    history = args.r7_predictions/args.role
    previous = io.json_checked(history/'sealed.json', c.R7_PRED[args.role])
    c.r7.verify(previous)
    io.require(previous['target_reference_reads'] == 0 and previous['fit_sha256'] == c.PREVIOUS_FIT and
               previous['role'] == args.role, 'Reference-free history inputs')
    for name, row in previous['rows'].items():
        if 'exclusion' not in row:
            io.require(io.file_sha(history/f'{name}.npz') == row['sha256'], 'Same stored history logits')
    dest = args.out/args.role
    dest.mkdir(parents=True, exist_ok=False)
    if args.role == 'isruc':
        proof = io.json_checked(args.r6_prediction/'sealed.json', c.R6_PRED['isruc'])
        c.r6.verify(proof)
        root, scale, _ = isruc.current_fit.current_path(args.evidence)
        device = isruc.gpu.configure_device()
        models = [isruc.prior.load_model(isruc.cnn.CausalCNN, root/f'CNN_current_{s}.npz', device) for s in c.r5.SEEDS]
        parser = isruc.edf.load_waveform_methods()
        rows = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0,len(c.r6.ROSTER),args.workers):
                roster = c.r6.ROSTER[start:start+args.workers]
                for name, (record, ids, _, wave) in zip(roster,pool.map(lambda i:isruc.read_wave(args.raw,i,parser),roster)):
                    old = proof['rows'][name]
                    io.require(all(old[key] == value for key,value in record.items()), 'Frozen waveform source and admission')
                    if 'exclusion' in record:
                        rows[name] = record
                        continue
                    bank = isruc.cnn.waveform_bank(wave,scale,device)
                    probability = np.stack([isruc.prior.probabilities(model,bank) for model in models])
                    cur = previous['rows'][name]
                    rows[name] = emit(history, name, ids, probability, cur, dest, heads)
                if len(rows)%24 < args.workers or len(rows) == 100:
                    print(f'ISRUC-I current probabilities: {len(rows)}/100', flush=True)
    else:
        src = args.evidence/'round3'/args.role
        stamp = io.json_checked(src/'sealed.json', mgh_pins[args.role])
        io.require(list(stamp['rows']) == list(previous['rows']) and stamp['binding']['role'] == args.role,
                   'Original MGH Current probabilities')
        rows = {}
        for name, row in stamp['rows'].items():
            data = mgh.load_row(src,name,row)
            rows[name] = emit(history, name, data['ids'], data['probability'], previous['rows'][name], dest, heads)
    pin = io.json_atomic(dest/'sealed.json',dict(binding, role=args.role, rows=rows, target_reference_reads=0,
        fit_sha256=args.fit_sha256, history_seal_sha256=c.R7_PRED[args.role], code_sha256=io.file_sha(Path(__file__))))
    print(args.role.upper()+'_PREDICTIONS_SHA256='+pin, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role',choices=c.ROLES,required=True)
    for flag in ('evidence','r7-predictions','fit','out'):
        parser.add_argument('--'+flag,type=Path,required=True)
    for flag in ('r6-prediction','raw'):
        parser.add_argument('--'+flag,type=Path)
    parser.add_argument('--fit-sha256',required=True)
    parser.add_argument('--workers',type=int,choices=range(1,7),default=3)
    args = parser.parse_args()
    if args.role == 'isruc' and (args.raw is None or args.r6_prediction is None):
        parser.error('Supply the public ISRUC-I REC release and Round 6 signals-only receipt')
    run(args)
