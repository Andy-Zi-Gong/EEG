"""Freeze MGH predictions for the FIT16 refits or support-matched FIR sensitivity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.signal import resample_poly
import torch

from scripts import sit_bspc_causal_cnn_model as cnn
from scripts import sit_bspc_mgh_primary_replay as primary
from scripts import sit_bspc_mgh_release as mgh
from scripts import sit_bspc_reviewer2_fit as refit
from scripts import sit_bspc_window_factorial as layout


ROOT = Path('E:/data/EEG_pilot_runs/sit_bspc_reviewer2_v1')
PRIOR = ROOT.parent/'sit_bspc_external_windows_v1'
ORIGINAL_FIT = ROOT.parent/'sit_bspc_causal_cnn_v1'/'fit16'
ARM_NAMES = (*cnn.ARMS, 'vote3')
FIR_RADIUS = 20
require = mgh.require


def load_models(folder, pin, mode, device):
    fit = mgh.json_checked(folder/'fit.json', pin)
    if mode == 'refit':
        stamps = refit.validate_bundle(folder, fit)
        weights = {key: (key+'.npz', stamp['weights_sha256']) for key, stamp in stamps.items()}
        scale = fit['source']['rms_uv']
    else:
        weights = {}
        scale = fit['rms_uv']
        for key, item in fit['models'].items():
            stamp = mgh.json_checked(folder/item['stamp'], item['sha256'])
            require(stamp['rms_uv'] == scale, 'frozen source normalizer')
            weights[key] = stamp['weights']['name'], stamp['weights']['sha256']
    models = {}
    for key, (name, digest) in weights.items():
        path = folder/name
        require(mgh.file_sha(path) == digest, f'frozen weight {key}')
        model = cnn.CausalCNN().to(device=device, memory_format=torch.channels_last).eval()
        shape = model.state_dict()
        with np.load(path, allow_pickle=False) as src:
            require(set(src.files) == set(shape), 'exact frozen CNN parameters')
            params = {}
            for field in shape:
                v = src[field]
                require(v.shape == tuple(shape[field].shape) and np.isfinite(v).all(), f'finite parameter {field}')
                params[field] = torch.from_numpy(v)
        model.load_state_dict(params, strict=True)
        models[key] = model
    return scale, models


def check_wave_ids(wave, source):
    require(wave.ndim == 1 and wave.dtype.kind in 'iu' and len(wave) == source['valid_cells'] and
            np.all(np.diff(wave) > 0) and np.all((wave >= 0) & (wave < source['n_full'])),
            'ordered and qualified waveform cells')


def isolated_grid(dataset, old, source):
    record = source['record']
    row = mgh.json_checked(old/'mgh_wave'/(record+'.json'))
    require(row == source, 'same sealed waveform receipt')
    path = old/'mgh_wave'/(record+'.npz')
    if not path.exists():
        return None
    require(mgh.file_sha(path) == source['npz_sha256'], 'frozen 100 Hz input')
    with np.load(path, allow_pickle=False) as arrays:
        waves, ids = arrays['waves'], arrays['ids']
    check_wave_ids(ids, source)
    require(waves.shape == (len(ids), cnn.SAMPLES) and waves.dtype == np.float32 and
            np.isfinite(waves).all(), 'finite original isolated waveforms')
    return waves, ids


def read_digital(dataset, source, sums):
    name = source['record']
    head, signal, _, _ = mgh.keys(name)
    require(sums[head] == source['hea_sha256'] and sums[signal] == source['mat_sha256'], 'signed public waveform')
    header_path = mgh.signed_object(dataset, head, sums[head])
    header = mgh.read_header(header_path, name)
    require(header == source['header'] and header['n_samples']//mgh.CELLS == source['n_full'], 'same WFDB clock and scale')
    path = mgh.signed_object(dataset, signal, sums[signal])
    return mgh.decode_signal(path, header)


def filtered_cells(dataset, old, source, sums, mode):
    if mode == 'refit':
        supplied = isolated_grid(dataset, old, source)
        if supplied is not None:
            return supplied
    digital = read_digital(dataset, source, sums)
    norm = source['header']
    if mode == 'refit':
        waves, ids = mgh.waveform_grid(digital, norm['gain'], norm['baseline'])
        check_wave_ids(ids, source)
        return waves, ids
    digital = digital[:source['n_full']*mgh.CELLS].reshape(-1, mgh.CELLS)
    uv = (digital.astype(np.float64)-norm['baseline'])/norm['gain']
    rails = (digital == -32768) | (digital == 32767)
    keep = ((uv.std(axis=1) >= .5) & (np.ptp(uv, axis=1) <= 2000.) &
            ~(digital == -32768).any(axis=1) & (rails.mean(axis=1) < .01))
    ids = np.flatnonzero(keep)
    check_wave_ids(ids, source)
    return uv, ids


def connected_bank(uv, grid, lags):
    """Extend each observed cell only into contiguous neighbors read by its arm."""
    steps = np.diff(lags) == -1
    left = np.r_[False, steps]
    right = np.r_[steps, False]
    extension = left.astype(np.int64) + 2*right.astype(np.int64)
    cells = grid[:, None]-lags
    keys, rows = np.unique(4*cells+extension, return_inverse=True)
    all_waves = np.empty((len(keys), cnn.SAMPLES), dtype=np.float32)
    radius = FIR_RADIUS
    for mask in np.unique(extension):
        pick = np.flatnonzero(keys % 4 == mask)
        ids = keys[pick]//4
        parts = [uv[ids]]
        if mask & 1:
            parts.insert(0, uv[ids-1, -radius:])
        if mask & 2:
            parts.append(uv[ids+1, :radius])
        expanded = np.concatenate(parts, axis=1)
        begin = radius//2 if mask & 1 else 0
        all_waves[pick] = resample_poly(expanded, 1, 2, axis=1)[:, begin:begin+cnn.SAMPLES]
    rows = rows.reshape(cells.shape)
    # Verify edge patches using explicit polyphase filtering on whole connected blocks.
    limits = np.r_[0, np.flatnonzero(~steps)+1, len(lags)]
    for index in np.unique([0, len(grid)//2, len(grid)-1]):
        for start, stop in zip(limits[:-1], limits[1:]):
            chunk = uv[cells[index, start:stop]].reshape(-1)
            direct = resample_poly(chunk, 1, 2).astype(np.float32).reshape(-1, cnn.SAMPLES)
            np.testing.assert_array_equal(all_waves[rows[index, start:stop]], direct)
    return all_waves, rows


def forecast(waves, wave_ids, n_full, axis, previous, scale, models, device, mode):
    require(np.array_equal(primary.grid(wave_ids, primary.COMMON_LAGS), axis), 'same five-cell grid')
    n = len(axis)
    if mode == 'continuous':
        new = [previous['CNN_current']]
        for arm, lags in zip(cnn.ARMS[1:], cnn.LAGS[1:]):
            source, rows = connected_bank(waves, axis, lags)
            bank = cnn.waveform_bank(source, scale, device)
            new.append(np.stack([cnn.predict_tokens(models[f'{arm}_{seed}'], bank, rows) for seed in cnn.SEEDS]))
        return np.stack([*new, previous['vote3']])
    bank = cnn.waveform_bank(waves, scale, device)
    new = []
    for arm, lags in zip(cnn.ARMS, cnn.LAGS):
        if arm == cnn.ARMS[0]:
            rows = np.repeat(np.arange(len(wave_ids))[:, None], 3, axis=1)
        else:
            rows = np.searchsorted(wave_ids, axis[:, None]-lags)
        new.append(np.stack([cnn.predict_tokens(models[f'{arm}_{seed}'], bank, rows) for seed in refit.SEEDS]))
    a, b, c = new[0][:, np.searchsorted(wave_ids, axis[:, None]-(2, 1, 0))].transpose(2, 0, 1)
    vote = np.where(a == b, a, c)
    out = np.stack([c, *new[1:], vote])
    require(out.shape == (4, len(refit.SEEDS), n), 'all ten seeds on the matched grid')
    return out


def run(args):
    refit.expected_context()
    prior = mgh.json_checked(args.prior/'scored_aligned.json', primary.SCORE_SHA256)
    roster, sums, _, _ = mgh.catalog(args.mgh_data)
    jobs = primary.checked_rows(args.prior, prior, roster, sums)
    source = mgh.json_checked(args.prior/'mgh_wave'/'complete.json', prior['wave_sha256'])['rows']
    device = layout.configure_device()
    is_refit = args.mode == 'refit'
    if is_refit:
        require(args.fit_sha256 is not None, 'provide XDU fit SHA-256')
    pin = args.fit_sha256 if is_refit else layout.FIT_PIN
    scale, model = load_models(args.out/'refit_fit' if is_refit else args.prior_fit, pin, args.mode, device)
    scope = dict(role=args.mode, protocol_sha256=refit.PLAN_SHA, code_sha256=mgh.file_sha(Path(__file__)),
                 base=mgh.file_sha(Path(cnn.__file__)), source_score_sha256=primary.SCORE_SHA256,
                 wave_sha256=prior['wave_sha256'], fit_sha256=pin, target_reference_reads=0, rms_uv=scale,
                 seeds=list(refit.SEEDS if is_refit else cnn.SEEDS), arms=list(ARM_NAMES), scipy=scipy.__version__,
                 torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device))
    folder = args.out/args.mode
    folder.mkdir(parents=True, exist_ok=True)
    require(not (folder/'sealed.json').exists(), 'retain existing prediction seal')
    rows = {}
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for offset in range(0, len(jobs), 2*args.workers):
            instances = []
            for job, technical in zip(jobs[offset:offset+2*args.workers], source[offset:offset+2*args.workers]):
                name, _, axis, _ = job
                require(name == technical['record'] and len(axis), 'admitted record with paired predictions')
                stamp = folder/(name+'.json')
                target = folder/(name+'.npz')
                binding = dict(scope=scope, header_sha256=technical['hea_sha256'], signal_sha256=technical['mat_sha256'],
                               n_full=technical['n_full'])
                future = None if stamp.exists() else pool.submit(filtered_cells, args.mgh_data, args.prior,
                                                                  technical, sums, args.mode)
                instances.append((job, stamp, target, binding, future))
            for (name, _, axis, previous), stamp, target, binding, pending in instances:
                if pending is None:
                    row = mgh.json_checked(stamp)
                    require(row['binding'] == binding and mgh.file_sha(target) == row['npz_sha256'], 'same prediction on resume')
                else:
                    waves, ids = pending.result()
                    forecasts = forecast(waves, ids, binding['n_full'], axis, previous, scale, model, device, args.mode)
                    require(forecasts.shape == (4, len(scope['seeds']), len(axis)) and forecasts.dtype == np.uint8 and
                            np.all(forecasts < 5), 'complete common-grid decisions')
                    row = dict(binding=binding, npz_sha256=mgh.npz_atomic(target, wave_ids=ids, grid=axis,
                                                                        predictions=forecasts))
                    mgh.json_atomic(stamp, row)
                rows[name] = row
                if len(rows) % 16 == 0:
                    print(f'{args.mode}: {len(rows)}/{len(jobs)} in {perf_counter()-start:.1f} s', flush=True)
    document = dict(binding=scope, rows=rows, peak_cuda_reserved_mib=int(torch.cuda.max_memory_reserved()/2**20))
    print(f'{args.mode.upper()}_SHA256='+mgh.json_atomic(folder/'sealed.json', document), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('continuous', 'refit'))
    parser.add_argument('--out', type=Path, default=ROOT)
    parser.add_argument('--prior', type=Path, default=PRIOR)
    parser.add_argument('--prior-fit', type=Path, default=ORIGINAL_FIT)
    parser.add_argument('--mgh-data', type=Path, default=mgh.ROOT)
    parser.add_argument('--fit-sha256')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    require(1 <= args.workers <= 8, '1–8 waveform readers')
    run(args)


if __name__ == '__main__':
    main()
