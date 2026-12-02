"""Rebuild the matched nine-lag panel from the signed 151-PSG HMC release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import __version__ as scipy_version
from scipy.signal import resample_poly

from scripts import sit_bspc_mgh_release as io
from scripts import sit_bspc_mgh_primary_replay as grids
from scripts import sit_bspc_reviewer2_replay as replay
from scripts import sit_bspc_round2_prepare_portable as edf
from scripts import sit_bspc_round3_cohort as previous

PLAN = Path('decisions/SIT_BSPC_round4_20261201.md')
LAGS = ((2, 1, 0), (4, 3, 0), (6, 5, 0), (8, 7, 0))
COMMON = tuple(range(9))
SEEDS = tuple(range(20261215, 20261219))
require = io.require


def plans():
    previous.protocol()
    return dict(protocol_sha256=io.file_sha(PLAN), lags=[list(lag) for lag in LAGS],
                support=list(COMMON), seeds=list(SEEDS))


def read_night(raw, checksums, item, reader):
    psg, expected, original = item
    files = replay.hmc.files_for(psg)
    length, _, _ = (replay.hmc.fetch(raw, name, checksums[name]) for name in files)
    name = Path(psg).stem
    require(name == expected['record'] == original['record'] and checksums[psg] == expected['signal_sha256'] and
            length == expected['signal_bytes'] and expected['admitted'], 'archived HMC PSG')
    header, digital, calibration, head_sha = reader.read_edf(raw/psg, 'EEG F4-M1', 256, check_tal=True)
    start = datetime.fromisoformat(expected['start'])
    require(header.start_datetime == start and head_sha == expected['header_sha256'], 'physical source clock')
    first, ids, n_full = reader.wave_grid(digital, 256, calibration)
    del digital
    require(n_full == expected['n_full'] and len(ids) == expected['waveform_valid'], 'original waveform admission')
    waves = resample_poly(first, 1, 2, axis=1).astype(np.float32, copy=False)
    labels = replay.hmc_reference((raw/files[1]).read_bytes(), (raw/files[2]).read_bytes(), start, n_full)
    axis = grids.grid(ids, grids.COMMON_LAGS)
    axis = axis[labels[axis] >= 0]
    require(io.hashlib.sha256(axis.astype('<i8').tobytes()).hexdigest() == original['grid_sha256'],
            'round-three labeled axis recovered')
    common = grids.grid(ids, COMMON)
    common = common[labels[common] >= 0]
    physical = common[None, :, None] - np.asarray(LAGS)[:, None, :]
    rows = np.searchsorted(ids, physical)
    require(np.array_equal(ids[rows], physical) and np.isin(common, axis).all(), 'exact nested grid')
    y = labels[common].astype(np.int64)
    stamp = dict(record=name, n_full=n_full, n_wave=len(ids), labeled_original=len(axis), labeled_new=len(y),
                 grid_sha256=io.hashlib.sha256(common.astype('<i8').tobytes()).hexdigest(),
                 counts=np.bincount(y, minlength=5).tolist(), checksums=original['checksums'])
    return waves, rows, y, common, stamp


def run(raw, evidence, out, workers):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    names, checksums = replay.hmc_catalog(raw)
    clock = io.json_checked(evidence/'hmc_population/sealed.json', replay.HMC_CLOCK)['rows']
    original = io.json_checked(evidence/'round2/fits/source.json', previous.HMC_INPUT)
    reader = edf.load_waveform_methods()
    bank = np.lib.format.open_memmap(out/'waves.npy', 'w+', np.float32, (original['n_waves'], 3000))
    indexed, labels, axes, stamps = [], [], [], []
    offset = 0
    jobs = list(zip(names, clock, original['records']))
    require(len(jobs) == 151, 'complete source release')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start_index in range(0, len(jobs), workers):
            batch = jobs[start_index:start_index+workers]
            for waves, rows, y, axis, stamp in pool.map(lambda x: read_night(raw, checksums, x, reader), batch):
                bank[offset:offset+len(waves)] = waves
                indexed.append(rows+offset)
                offset += len(waves)
                labels.append(y)
                axes.append(axis)
                stamps.append(stamp)
            if len(stamps)%16 < workers or len(stamps) == 151:
                print(f'HMC {len(stamps)}/151 source recordings, {perf_counter()-start:.1f} s', flush=True)
    require(offset == len(bank), 'complete HMC waveform bank')
    bank.flush()
    del bank
    wave_sha = io.file_sha(out/'waves.npy')
    require(wave_sha == original['waves_sha256'], 'byte-identical archived HMC waveform bank')
    y = np.concatenate(labels)
    sha = io.npz_atomic(out/'index.npz', rows=np.concatenate(indexed, axis=1), labels=y,
                        epochs=np.concatenate(axes), sizes=np.asarray([len(x) for x in axes]))
    stamp = dict(plans(), source_code_sha256=io.file_sha(Path(__file__)), source='HMC v1.1', lead='F4-M1',
                 scipy=scipy_version, target_files_read=0, records=stamps, n_train=len(y), n_waves=offset,
                 original_source_sha256=previous.HMC_INPUT, waves_sha256=wave_sha, index_sha256=sha,
                 counts=np.bincount(y, minlength=5).tolist())
    print('SOURCE_SHA256='+io.json_atomic(out/'source.json', stamp), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for argument in ('raw', 'evidence', 'out'):
        ap.add_argument('--'+argument, type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    require(1 <= args.workers <= 6, 'bounded source readers')
    run(args.raw, args.evidence, args.out, args.workers)
