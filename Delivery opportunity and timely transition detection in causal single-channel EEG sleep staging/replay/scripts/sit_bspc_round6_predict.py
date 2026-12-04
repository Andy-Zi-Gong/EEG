"""Freeze shared MGH scores and unchanged HMC models' ISRUC-I predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly

from scripts import sit_bspc_round2_hmc_fit as original_fit
from scripts import sit_bspc_round2_prepare_portable as edf
from scripts import sit_bspc_round3_cohort as cohort
from scripts import sit_bspc_round3_counts as mgh
from scripts import sit_bspc_round3_predict as prior
from scripts.sit_bspc_round4_counts import R3 as MGH_SEALS
from scripts import sit_bspc_round5_fit as current_fit
from scripts import sit_bspc_round6_core as c
from scripts import sit_bspc_round6_fit as shared_fit
from scripts import sit_bspc_window_factorial as gpu

io, cnn, r5 = c.io, prior.cnn, c.r5


def mgh_scores(evidence, shared, pin, out):
    for role in r5.ROLES:
        base = evidence/'round3'/role
        old_pin = MGH_SEALS[role]
        original = io.json_checked(base/'sealed.json', old_pin)
        io.require(len(original['rows']) == 192 and original['binding']['role'] == role, 'Original comparison roster')
        dest = out/role
        dest.mkdir(parents=True, exist_ok=False)
        rows = {}
        for name, item in original['rows'].items():
            data = mgh.load_row(base, name, item)
            axis = data['axis']
            z, h = c.score_grid(data['ids'], axis, data['probability'], shared)
            sha = io.npz_atomic(dest/f'{name}.npz', axis=axis, readouts=z, history=h, wave=data['hmc_cnn'])
            rows[name] = dict(sha256=sha, original_sha256=item['sha256'], n_grid=len(axis), n_full=item['n_full'])
        seal = io.json_atomic(dest/'sealed.json', dict(c.protocol(), role=role, original_sha256=old_pin,
            fit_sha256=pin, target_reference_reads=0, target_optimization_updates=0, rows=rows,
            code_sha256=io.file_sha(Path(__file__))))
        print(role.upper()+'_SHARED_PREDICTIONS_SHA256='+seal, flush=True)


def read_wave(raw, name, reader):
    subject = str(int(name))
    path = raw/subject/(subject+'.rec')
    io.require(path.is_file(), f'Missing released REC for subject {name}')
    file_pin = io.file_sha(path)
    lead = None
    try:
        with path.open('rb') as stream:
            fixed = stream.read(256)
            size = int(fixed[184:192])
            reader.admit(512 <= size <= edf.edf.MAX_HEADER_BYTES, 'bounded RECs')
            header = edf.edf.parse_header(fixed+stream.read(size-256), role='psg')
        leads = [label for label in header.labels if label in c.LEADS]
        reader.admit(len(leads) == 1, 'missing unique F4-M1 or F4-A1')
        lead = leads[0]
        head, digital, scale, _ = reader.read_edf(path, lead, 200, check_tal=True)
        wave, ids, n_full = reader.wave_grid(digital, 200, scale)
        io.require(digital.size == 200*head.n_records*head.record_duration, 'Continuous waveform length')
        axis = c.grids.grid(ids, c.grids.COMMON_LAGS)
        reader.admit(len(axis) > 1, 'insufficient common-grid cells')
        result = dict(wave_sha256=file_pin, lead=lead, n_full=n_full,
                      trailing_samples=int(digital.size % 6000), n_wave=len(ids), n_grid=len(axis))
        return result, ids, axis, resample_poly(wave, 1, 2, axis=1).astype(np.float32, copy=False)
    except (reader.TechnicalExclusion, edf.edf.HeaderAuditError) as error:
        return dict(wave_sha256=file_pin, lead=lead, exclusion=(str(error) if isinstance(error, reader.TechnicalExclusion)
                    else type(error).__name__)), None, None, None


def isruc_scores(raw, evidence, shared, pin, out, workers):
    start = perf_counter()
    reader = edf.load_waveform_methods()
    all_original = evidence/'round2/fits'
    doc, _ = original_fit.validate(all_original, cohort.HMC_FIT)
    current, scale, _ = current_fit.current_path(evidence)
    io.require(doc['context']['rms_uv'] == scale, 'Frozen source scale')
    device = gpu.configure_device()
    wave_models = {f'{arm}_{seed}': prior.load_model(cnn.CausalCNN, all_original/f'{arm}_{seed}.npz', device)
                   for arm in original_fit.ARMS for seed in r5.SEEDS}
    current_models = [prior.load_model(cnn.CausalCNN, current/f'CNN_current_{seed}.npz', device) for seed in r5.SEEDS]
    out.mkdir(parents=True, exist_ok=False)
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for left in range(0, len(c.ROSTER), workers):
            batch = c.ROSTER[left:left+workers]
            for name, (row, ids, axis, waves) in zip(batch, pool.map(lambda k: read_wave(raw, k, reader), batch)):
                if 'exclusion' not in row:
                    bank = cnn.waveform_bank(waves, scale, device)
                    positions = [c.r4.physical_positions(ids, axis, lags) for lags in r5.LAYOUTS]
                    wave = prior.predict_pair(wave_models, bank, positions, original_fit.ARMS, r5.SEEDS)
                    prob = np.stack([prior.probabilities(m, bank) for m in current_models])
                    z, h = c.score_grid(ids, axis, prob, shared)
                    row.update(sha256=io.npz_atomic(out/f'{name}.npz', axis=axis, ids=ids, readouts=z, history=h, wave=wave))
                rows[name] = row
            if len(rows) % 20 < workers or len(rows) == 100:
                print(f'ISRUC-I waves only: {len(rows)}/100 ({perf_counter()-start:.1f} s)', flush=True)
    seal = io.json_atomic(out/'sealed.json', dict(c.protocol(), role='isruc', original_sha256=cohort.HMC_FIT,
        current_fit_sha256=r5.CURRENT, fit_sha256=pin, target_reference_reads=0, target_optimization_updates=0,
        rows=rows, code_sha256=io.file_sha(Path(__file__))))
    print('ISRUC_PREDICTIONS_SHA256='+seal, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('evidence', 'fit', 'out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--fit-sha256', required=True)
    p.add_argument('--isruc', type=Path)
    p.add_argument('--workers', type=int, choices=range(1, 7), default=3)
    a = p.parse_args()
    shared = shared_fit.load(a.fit, a.fit_sha256)
    if a.isruc is None:
        mgh_scores(a.evidence, shared, a.fit_sha256, a.out)
    else:
        isruc_scores(a.isruc, a.evidence, shared, a.fit_sha256, a.out, a.workers)
