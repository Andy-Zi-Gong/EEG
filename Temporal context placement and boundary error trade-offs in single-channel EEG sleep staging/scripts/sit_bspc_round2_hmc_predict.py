"""Seal target-blind MGH inference from the HMC-source fit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from scripts import sit_bspc_reviewer2_predict as inherited
from scripts import sit_bspc_round2_hmc_fit as hmc


cnn, io, primary, require = inherited.cnn, inherited.mgh, inherited.primary, inherited.require


def run(args):
    fit, stamps = hmc.validate(args.fit, args.fit_sha256)
    code_hash = io.file_sha(Path(cnn.__file__))
    require(fit['context']['cnn_sha256'] == code_hash, 'same CNN code in source fit and target inference')
    base = io.json_checked(args.evidence/'scored_aligned.json', primary.SCORE_SHA256)
    roster, sums, _, _ = io.catalog(args.mgh_data, fetch=True)
    jobs = primary.checked_rows(args.evidence, base, roster, sums)
    wave_receipt = io.json_checked(args.evidence/'mgh_wave'/'complete.json', base['wave_sha256'])
    device = inherited.layout.configure_device()
    scale = fit['context']['rms_uv']
    models = {}
    for key in stamps:
        model = cnn.CausalCNN().to(device=device, memory_format=torch.channels_last).eval()
        with np.load(args.fit/(key+'.npz'), allow_pickle=False) as p:
            require(set(model.state_dict()) == set(p.files), 'complete model parameters')
            tensors = {field: torch.from_numpy(p[field]) for field in p.files}
        require(all(torch.isfinite(v).all() for v in tensors.values()), 'finite fitted parameters')
        model.load_state_dict(tensors, strict=True)
        models[key] = model
    scope = dict(protocol_sha256=hmc.PIN, role='hmc_source_mgh', source_cohort='HMC v1.1', target_cohort='MGH',
                 source_fit_sha256=args.fit_sha256, target_reference_reads=0, target_optimization_updates=0,
                 base_score_sha256=primary.SCORE_SHA256, wave_sha256=base['wave_sha256'], cnn_sha256=code_hash,
                 code_sha256=io.file_sha(Path(__file__)), arms=list(hmc.ARMS), seeds=list(hmc.SEEDS), rms_uv=scale,
                 torch=str(torch.__version__), scipy=scipy.__version__, gpu=torch.cuda.get_device_name(device))
    require(not (args.out/'sealed.json').exists(), 'do not overwrite target prediction seal')
    args.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    rows = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for offset in range(0, len(jobs), args.workers):
            batch = jobs[offset:offset+args.workers]
            source = wave_receipt['rows'][offset:offset+args.workers]
            batches = pool.map(lambda row: inherited.filtered_cells(args.mgh_data, args.evidence, row, sums, 'refit'), source)
            for (name, _, axis, _), source_row, (waves, ids) in zip(batch, source, batches):
                require(source_row['record'] == name and np.array_equal(primary.grid(ids, primary.COMMON_LAGS), axis),
                        'original five-cell axis on the signed waveforms')
                bank = cnn.waveform_bank(waves, scale, device)
                pred = []
                for arm, lags in zip(hmc.ARMS, hmc.LAGS):
                    lagged = axis[:, None]-lags
                    x = np.searchsorted(ids, lagged)
                    require(np.array_equal(ids[x], lagged), 'physical input positions')
                    pred.append(np.stack([cnn.predict_tokens(models[f'{arm}_{seed}'], bank, x) for seed in hmc.SEEDS]))
                decisions = np.stack(pred)
                require(decisions.shape == (2, len(hmc.SEEDS), len(axis)) and (decisions < 5).all(), 'target decisions')
                rows[name] = dict(n_full=source_row['n_full'], sha256=io.npz_atomic(args.out/(name+'.npz'),
                                                                                  grid=axis, predictions=decisions))
                if len(rows) % 16 == 0:
                    print(f'HMC->MGH prediction {len(rows)}/{len(jobs)} in {perf_counter()-start:.1f} s', flush=True)
    require(list(rows) == roster, 'complete ordered MGH target')
    pin = io.json_atomic(args.out/'sealed.json', dict(binding=scope, rows=rows, wall_s=perf_counter()-start,
                                                      peak_cuda_reserved_mib=int(torch.cuda.max_memory_reserved()/2**20)))
    print('HMC_SOURCE_MGH_SHA256='+pin, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('evidence', 'fit', 'out', 'mgh-data'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--fit-sha256', required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    require(1 <= args.workers <= 8, 'bounded waveform readers')
    run(args)


if __name__ == '__main__':
    main()
