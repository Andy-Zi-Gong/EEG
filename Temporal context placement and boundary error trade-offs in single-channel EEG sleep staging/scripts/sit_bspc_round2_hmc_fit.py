"""Prepare verified HMC-only inputs, then fit a fixed eight-model source control."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_mgh_release as io


PLAN = Path('decisions/SIT_BSPC_round2_20261201.md')
PIN = '8e01582589c0f68d4cbf9b1dbd97e87b70b696106f389fc202edd4250df6b507'
ARMS = ('CNN_near', 'CNN_displaced')
LAGS = ((2, 1, 0), (6, 5, 0))
SEEDS = tuple(range(20261215, 20261219))
SAMPLES = 3000
RECIPE = dict(epochs=20, encoder_lr=.001, temporal_lr=.001)
require = io.require


def protocol():
    require(io.file_sha(PLAN) == PIN, 'fixed second-round protocol')
    return dict(protocol_sha256=PIN, fit_code_sha256=io.file_sha(Path(__file__)),
                input_cohort='HMC v1.1', lead='F4-M1', target_files_read=0,
                arms=list(ARMS), lags=[list(lag) for lag in LAGS], seeds=list(SEEDS), recipe=RECIPE)


def prepare_record(raw, item, checksums):
    from scipy.signal import resample_poly
    from scripts import sit_bspc_reviewer2_replay as replay
    from scripts import sit_jbhi_two_timescale_intake as intake

    psg, expected = item
    files = replay.hmc.files_for(psg)
    length, _, _ = (replay.hmc.fetch(raw, name, checksums[name]) for name in files)
    name = Path(psg).stem
    require(name == expected['record'] and checksums[psg] == expected['signal_sha256'] and
            length == expected['signal_bytes'] and expected['admitted'], 'same public HMC PSG')
    header, signal, calibration, head_sha = intake.read_edf(raw/psg, 'EEG F4-M1', 256, check_tal=True)
    start = datetime.fromisoformat(expected['start'])
    require(header.start_datetime == start and head_sha == expected['header_sha256'], 'same physical HMC clock')
    wave200, ids, n_full = intake.wave_grid(signal, 256, calibration)
    require(n_full == expected['n_full'] and len(ids) == expected['waveform_valid'], 'archived HMC waveform support')
    wave = resample_poly(wave200, 1, 2, axis=1).astype(np.float32, copy=False)
    stages = replay.hmc_reference((raw/files[1]).read_bytes(), (raw/files[2]).read_bytes(), start, n_full)
    axis = replay.primary.grid(ids, replay.primary.COMMON_LAGS)
    axis = axis[stages[axis] >= 0]
    y = stages[axis].astype(np.int64)
    physical = axis[None, :, None]-np.array(LAGS)[:, None, :]
    rows = np.searchsorted(ids, physical)
    require(len(axis) > 0 and np.array_equal(ids[rows], physical) and
            wave.shape == (len(ids), SAMPLES) and np.isfinite(wave).all(), 'valid shared source sample and labels')
    stamp = dict(record=name, checksums={Path(path).name: checksums[path] for path in files},
                 n_full=n_full, n_waves=len(ids), labels=len(y), counts=np.bincount(y, minlength=5).tolist(),
                 grid_sha256=io.hashlib.sha256(axis.astype('<i8').tobytes()).hexdigest())
    return wave, rows, y, stamp


def prepare(args):
    import scipy
    from scripts import sit_bspc_reviewer2_replay as replay
    from scripts import sit_jbhi_two_timescale_intake as intake

    context = protocol()
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    names, checksums = replay.hmc_catalog(args.raw)
    clock = io.json_checked(args.clock, replay.HMC_CLOCK)['rows']
    bank_path = root/'waves.npy'
    bank = np.lib.format.open_memmap(bank_path, 'w+', np.float32,
                                   (sum(row['waveform_valid'] for row in clock), SAMPLES))
    offset = 0
    rows, labels, receipts = [], [], []
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = list(zip(names, clock))
        for lo in range(0, len(jobs), args.workers):
            for wave, indexing, target, stamp in pool.map(lambda x: prepare_record(args.raw, x, checksums),
                                                          jobs[lo:lo+args.workers]):
                bank[offset:offset+len(wave)] = wave
                rows.append(indexing+offset)
                labels.append(target)
                receipts.append(stamp)
                offset += len(wave)
            if len(receipts) % 16 < args.workers or len(receipts) == len(jobs):
                print(f'HMC source {len(receipts)}/{len(jobs)}; {perf_counter()-start:.1f} s', flush=True)
    require(offset == len(bank) and len(receipts) == 151, 'complete HMC source')
    bank.flush()
    del bank
    y = np.concatenate(labels)
    index_sha = io.npz_atomic(root/'index.npz', rows=np.concatenate(rows, axis=1), labels=y)
    return io.json_atomic(root/'source.json', dict(context, records=receipts, n_train=len(y), n_waves=offset,
                counts=np.bincount(y, minlength=5).tolist(), hmc_clock_sha256=replay.HMC_CLOCK,
                waveform_code_sha256=io.file_sha(Path(intake.__file__)), scipy=scipy.__version__,
                waves_sha256=io.file_sha(bank_path), index_sha256=index_sha))


def weights_checked(at, fit, key):
    stamp = io.json_checked(at/(key+'.json'), fit['models'][key])
    trace = stamp['training']
    n = fit['source']['n_train']
    require(stamp['key'] == key and stamp['context'] == fit['context'] and
            trace['epochs'] == RECIPE['epochs'] and trace['updates_attempted'] == 20*((n+511)//512) and
            0 <= trace['amp_skipped'] < trace['updates_attempted'] and
            len(trace['source_losses']) == 20 and np.isfinite(trace['source_losses']).all() and
            io.file_sha(at/(key+'.npz')) == stamp['weights_sha256'], f'complete HMC fit: {key}')
    return stamp


def validate(at, digest=None):
    doc = io.json_checked(at/'fit.json', digest)
    src = doc['source']
    require(all(src[k] == v for k, v in protocol().items()) and doc['context']['source_sha256'] ==
            io.file_sha(at/'source.json') and src == io.json_checked(at/'source.json') and
            len(src['records']) == 151 and sum(r['labels'] for r in src['records']) == src['n_train'] == sum(src['counts']) and
            set(doc['models']) == {f'{arm}_{seed}' for arm in ARMS for seed in SEEDS} and
            np.isfinite(doc['context']['rms_uv']) and doc['context']['rms_uv'] > 0, 'fixed HMC training scope')
    return doc, {key: weights_checked(at, doc, key) for key in doc['models']}


def fit_source(args):
    import torch
    from scripts import sit_bspc_causal_cnn_model as cnn
    from scripts import sit_bspc_window_factorial as gpu

    start = perf_counter()
    source = io.json_checked(args.source/'source.json', args.source_sha256)
    require(all(source[k] == v for k, v in protocol().items()) and cnn.FIT == RECIPE and cnn.LAGS[1:] == LAGS and
            len(source['records']) == 151 and io.file_sha(args.source/'waves.npy') == source['waves_sha256'] and
            io.file_sha(args.source/'index.npz') == source['index_sha256'], 'sealed HMC-only training data')
    with np.load(args.source/'index.npz', allow_pickle=False) as index:
        rows, y = index['rows'], index['labels']
    waves = np.load(args.source/'waves.npy', mmap_mode='r', allow_pickle=False)
    require(waves.shape == (source['n_waves'], cnn.SAMPLES) and rows.shape == (len(ARMS), len(y), 3) and
            waves.dtype == np.float32 and rows.dtype == y.dtype == np.int64 and
            len(y) == source['n_train'] and np.bincount(y, minlength=5).tolist() == source['counts'] and
            np.all(rows[:, :, -1] == rows[0, :, -1]) and (rows >= 0).all() and (rows < len(waves)).all(),
            'fixed paired examples and shape')
    device = gpu.configure_device()
    scale = cnn.source_rms(waves, rows[0, :, -1])
    bank = cnn.waveform_bank(waves, scale, device)
    del waves
    context = dict(source_sha256=args.source_sha256, rms_uv=scale, cnn_sha256=io.file_sha(Path(cnn.__file__)),
                   torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   gpu=torch.cuda.get_device_name(device))
    args.out.mkdir(parents=True, exist_ok=True)
    require(not (args.out/'fit.json').exists(), 'do not overwrite the HMC fit seal')
    require(io.json_atomic(args.out/'source.json', source) == args.source_sha256, 'source receipt bytes')
    doc = dict(source=source, context=context, models={})
    for seed in SEEDS:
        for arm, index in zip(ARMS, rows):
            key = f'{arm}_{seed}'
            receipt = args.out/(key+'.json')
            if receipt.exists():
                doc['models'][key] = io.file_sha(receipt)
                weights_checked(args.out, doc, key)
                continue

            def log(epoch, loss, sec):
                if epoch == 1 or epoch % 5 == 0:
                    print(f'{key}: {epoch:2d}/20, source loss {loss:.5f}, {sec:.1f} s', flush=True)

            model, trace = cnn.fit_one(bank, index, y, seed, RECIPE, device, progress=log)
            digest = io.npz_atomic(args.out/(key+'.npz'), **cnn.weights_cpu(model))
            doc['models'][key] = io.json_atomic(receipt, dict(key=key, context=context, training=trace, weights_sha256=digest))
            del model
    doc.update(wall_s=perf_counter()-start, peak_cuda_reserved_mib=int(torch.cuda.max_memory_reserved()/2**20))
    digest = io.json_atomic(args.out/'fit.json', doc)
    validate(args.out, digest)
    print('HMC_SOURCE_FIT_SHA256='+digest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    a = sub.add_parser('prepare')
    for key in ('raw', 'clock', 'out'):
        a.add_argument('--'+key, type=Path, required=True)
    a.add_argument('--workers', type=int, default=6)
    b = sub.add_parser('fit')
    b.add_argument('--source', type=Path, required=True)
    b.add_argument('--source-sha256', required=True)
    b.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'prepare':
        require(1 <= args.workers <= 8, 'bounded HMC source readers')
        print('HMC_INPUT_SHA256='+prepare(args), flush=True)
    else:
        fit_source(args)


if __name__ == '__main__':
    main()
