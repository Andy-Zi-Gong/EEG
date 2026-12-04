"""Generate and seal matched-grid predictions without opening MGH annotations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from scripts import sit_bspc_reviewer2_predict as prev
from scripts import sit_bspc_round2_counts as old
from scripts import sit_bspc_round3_cohort as cohort
from scripts import sit_bspc_round3_core as core
from scripts import sit_bspc_round3_fit as extension


cnn, io, layout, primary, require = prev.cnn, prev.mgh, prev.layout, prev.primary, prev.require
OLD_SEALS = {'original': 'mgh_original/sealed.json', 'refit': 'revision/refit/sealed.json',
             'hmc_cnn': 'round2/hmc_mgh/sealed.json'}
SEED_COUNTS = {'original': 2, 'refit': 10, 'hmc_cnn': 4, 'hmc_gru': 4}


def load_model(factory, path, device):
    m = factory().to(device=device, memory_format=torch.channels_last).eval()
    with np.load(path, allow_pickle=False) as p:
        require(set(p.files) == set(m.state_dict()), 'complete fitted parameters')
        tensors = {field: torch.from_numpy(p[field]) for field in p.files}
    require(all(torch.isfinite(v).all() for v in tensors.values()), 'finite fitted parameters')
    m.load_state_dict(tensors, strict=True)
    return m


def fit_paths(evidence, fit_path, fit_pin, device, holdout):
    base, hmc = old.hfit.validate(evidence/'round2/fits', cohort.HMC_FIT)
    recent, new = extension.validate(fit_path, fit_pin)
    require(abs(base['context']['rms_uv']-recent['binding']['rms_uv']) < 1e-8, 'same HMC scalar')
    scale = base['context']['rms_uv']
    models = {k: load_model(extension.CausalGRU if k.startswith('GRU') else cnn.CausalCNN,
                            fit_path/(k+'.npz'), device) for k in new}
    if holdout:
        for k in hmc:
            models[k] = load_model(cnn.CausalCNN, evidence/'round2/fits'/(k+'.npz'), device)
        a, fits = prev.load_models(evidence/'original/fit16', layout.FIT_PIN, 'original', device)
        b, refits = prev.load_models(evidence/'revision/refit_fit', cohort.REFIT_FIT, 'refit', device)
        require(abs(a-b) < 1e-8, 'FIT16 scalar')
        return scale, models, a, fits, refits
    return scale, models, None, None, None


@torch.inference_mode()
def probabilities(model, bank):
    if not len(bank):
        return np.empty((0, 5), dtype=np.float32)
    with torch.cuda.amp.autocast(enabled=bank.device.type == 'cuda'):
        z = torch.cat([model.encode(waves.float()) for waves in bank.split(cnn.BATCH)])
        logits = [model.temporal(part[:, None, :].expand(-1, 3, -1)) for part in z.split(2048)]
    return torch.cat(logits).float().softmax(dim=-1).cpu().numpy()


def predict_pair(models, bank, rows, arms, seeds):
    if not len(rows[0]):
        return np.empty((2, len(seeds), 0), dtype=np.uint8)
    return np.stack([np.stack([cnn.predict_tokens(models[f'{arm}_{seed}'], bank, x)
                               for seed in seeds]) for arm, x in zip(arms, rows)])


def waveform(name, row, args, sums):
    header = row['header']
    if 'reason' in header:
        return np.empty((0, 3000), dtype=np.float32), np.empty(0, dtype=np.int64)
    if args.discovery_cache is not None and args.cohort == 'discovery':
        path = args.discovery_cache/(name+'.npz')
        if path.is_file():
            require(io.file_sha(path) == row['npz_sha256'], 'signed isolated waveform cache')
            with np.load(path, allow_pickle=False) as arrays:
                return arrays['waves'], arrays['ids']
    head, signal, _, _ = io.keys(name)
    require(row.get('head_sha256', row.get('hea_sha256')) == sums[head] and
            row.get('signal_sha256', row.get('mat_sha256')) == sums[signal], 'released waveform receipt')
    h = io.read_header(io.signed_object(args.raw, head, sums[head]), name)
    require(h == header, 'unchanged waveform clock')
    signal_path = args.raw/signal
    require(signal_path.is_file(), 'wave-only acquisition must complete first')
    path = io.signed_object(args.raw, signal, sums[signal], 24+2*h['width']*h['n_samples'])
    return io.waveform_grid(io.decode_signal(path, h), h['gain'], h['baseline'])


def discovery_rows(evidence):
    base = io.json_checked(evidence/'scored_aligned.json', cohort.BASE_SCORE)
    wave_receipt = io.json_checked(evidence/'mgh_wave/complete.json', base['wave_sha256'])
    seals = {mode: io.json_checked(evidence/file, pin) for (mode, file), pin in
             zip(OLD_SEALS.items(), (base['prediction_sha256']['mgh_original'], old.REFIT_PIN, cohort.HMC_PRED))}
    rows = wave_receipt['rows']
    require([r['record'] for r in rows] == base['recording_counts']['records'] and
            all(list(s['rows']) == base['recording_counts']['records'] for s in seals.values()), 'same discovery roster')
    return base['wave_sha256'], rows, seals


def archived_pairs(evidence, name, grid, waves, seals):
    out = {}
    for mode, file in OLD_SEALS.items():
        row = seals[mode]['rows'][name]
        f = (evidence/file).parent/(name+'.npz')
        require(io.file_sha(f) == row.get('npz_sha256', row.get('sha256')), 'sealed discovery prediction bytes')
        with np.load(f, allow_pickle=False) as p:
            if mode == 'original':
                require(np.array_equal(waves, p['wave_ids']) and np.array_equal(grid, p['common']), 'same original physical axes')
                out[mode] = np.stack([p[f'{arm}_pred'][:, np.searchsorted(p[f'{arm}_ids'], grid)] for arm in cnn.ARMS[1:]])
            else:
                key = 'common' if 'common' in p.files else 'grid'
                require(np.array_equal(grid, p[key]), 'same discovery grid')
                out[mode] = p['predictions'][1:3] if mode == 'refit' else p['predictions']
    return out


def run(args):
    cohort.protocol()
    require(not (args.out/'sealed.json').exists(), 'do not overwrite the prediction seal')
    holdout = args.cohort == 'holdout'
    if holdout:
        require(all((args.roster, args.roster_sha256, args.waves, args.wave_sha256)), 'locked holdout roster and wave receipt')
        roster, sums = cohort.check_roster(args.roster, args.roster_sha256, args.raw)
        acquisition = io.json_checked(args.waves, args.wave_sha256)
        rows = acquisition['rows']
        require(acquisition['protocol_sha256'] == cohort.PIN and acquisition['roster_sha256'] == args.roster_sha256 and
                acquisition['target_labels_opened'] == 0 and acquisition['wave_decoder_sha256'] == io.file_sha(Path(io.__file__)) and
                [r['record'] for r in rows] == roster['roster'], 'complete waveform-only acquisition')
        require(all(not (args.raw/path).exists() for r in rows for path in io.keys(r['record'])[2:]),
                'no holdout annotations in the waveform cache before prediction seal')
        wave_pin = args.wave_sha256
    else:
        _, sums, _, _ = io.catalog(args.raw, fetch=True)
        wave_pin, rows, prior_seals = discovery_rows(args.evidence)
    device = layout.configure_device()
    scale, models, edf_scale, fits, refits = fit_paths(args.evidence, args.fit, args.fit_sha256, device, holdout)
    args.out.mkdir(parents=True, exist_ok=True)
    binding = dict(protocol_sha256=cohort.PIN, role=args.cohort, wave_sha256=wave_pin, fit_sha256=args.fit_sha256,
                   hmc_fit_sha256=cohort.HMC_FIT, original_fit_sha256=layout.FIT_PIN, refit_sha256=cohort.REFIT_FIT,
                   base_score_sha256=cohort.BASE_SCORE, roster_sha256=args.roster_sha256, target_reference_reads=0,
                   target_optimization_updates=0, seed_counts=SEED_COUNTS, torch=str(torch.__version__),
                   scipy=scipy.__version__, gpu=torch.cuda.get_device_name(device),
                   code={p.name: io.file_sha(p) for p in (Path(__file__), Path(core.__file__), Path(cohort.__file__),
                                                         Path(cnn.__file__), Path(io.__file__))})
    start = perf_counter()
    stamped = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for left in range(0, len(rows), args.workers):
            todo = []
            for row in rows[left:left+args.workers]:
                name = row['record']
                f = args.out/(name+'.npz')
                stamp = args.out/(name+'.json')
                if stamp.is_file():
                    rec = io.json_checked(stamp)
                    require(rec['binding'] == binding and io.file_sha(f) == rec['sha256'], 'unchanged resumed predictions')
                    stamped[name] = rec
                else:
                    todo.append((row, f, stamp, pool.submit(waveform, name, row, args, sums)))
            for row, f, stamp, fut in todo:
                name = row['record']
                waves, ids = fut.result()
                n_full = row['header']['n_samples']//io.CELLS
                axis, pos = layout.physical_windows(ids, n_full, cnn.LAGS[1:], primary.COMMON_LAGS)
                pred = archived_pairs(args.evidence, name, axis, ids, prior_seals) if not holdout else {}
                band = core.spectra(waves)
                bank = cnn.waveform_bank(waves, scale, device)
                prob = np.stack([probabilities(models[f'CNN_current_{seed}'], bank) for seed in extension.SEEDS])
                pred['hmc_gru'] = predict_pair(models, bank, pos, extension.ARMS[1:], extension.SEEDS)
                if holdout:
                    pred['hmc_cnn'] = predict_pair(models, bank, pos, cnn.ARMS[1:], extension.SEEDS)
                    del bank
                    bank = cnn.waveform_bank(waves, edf_scale, device)
                    pred['original'] = predict_pair(fits, bank, pos, cnn.ARMS[1:], cnn.SEEDS)
                    pred['refit'] = predict_pair(refits, bank, pos, cnn.ARMS[1:], prev.refit.SEEDS)
                del bank
                require(all(pred[k].shape == (2, n, len(axis)) and pred[k].dtype == np.uint8 and
                            (pred[k] < 5).all() for k, n in SEED_COUNTS.items()), 'matched hard predictions')
                require(prob.shape == (4, len(ids), 5) and np.allclose(prob.sum(axis=-1), 1.) and (prob >= 0).all(),
                        'current-only probability simplex')
                digest = io.npz_atomic(f, ids=ids, axis=axis, probability=prob, sqrt_power=band, **pred)
                rec = dict(binding=binding, record=name, n_full=n_full, n_waves=len(ids), n_grid=len(axis), sha256=digest,
                           header=row['header'])
                io.json_atomic(stamp, rec)
                stamped[name] = rec
            if len(stamped)%16 < args.workers or len(stamped) == len(rows):
                print(f'{args.cohort}: {len(stamped)}/{len(rows)} waveform-only predictions; {perf_counter()-start:.1f} s', flush=True)
    ordered = {row['record']: stamped[row['record']] for row in rows}
    payload = {n: {k: v for k, v in rec.items() if k != 'binding'} for n, rec in ordered.items()}
    seal = dict(binding=binding, rows=payload, sealed_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=perf_counter()-start)
    print('MGH_'+args.cohort.upper()+'_SHA256='+io.json_atomic(args.out/'sealed.json', seal), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cohort', choices=('discovery', 'holdout'), required=True)
    for k in ('evidence', 'fit', 'raw', 'out', 'roster', 'waves', 'discovery-cache'):
        ap.add_argument('--'+k, type=Path, required=k in ('evidence', 'fit', 'raw', 'out'))
    ap.add_argument('--roster-sha256')
    ap.add_argument('--fit-sha256', required=True)
    ap.add_argument('--wave-sha256')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    require(1 <= args.workers <= 8, 'bounded waveform readers')
    run(args)


if __name__ == '__main__':
    main()
