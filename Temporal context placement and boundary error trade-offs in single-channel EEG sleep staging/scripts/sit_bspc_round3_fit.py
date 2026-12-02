"""Fit HMC current controls and a second temporal readout with the same source pack."""
import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from scripts import sit_bspc_causal_cnn_model as cnn
from scripts import sit_bspc_round2_hmc_fit as old
from scripts import sit_bspc_round3_cohort as cohort
from scripts import sit_bspc_window_factorial as gpu


io, require = cohort.io, cohort.require
CURRENT = 'CNN_current'
ARMS = (CURRENT, 'GRU_near', 'GRU_displaced')
SEEDS = old.SEEDS


class GRUHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.route = nn.GRU(64, 80, batch_first=True)
        self.classify = nn.Sequential(nn.ReLU(), nn.Dropout(.10), nn.Linear(80, 5))

    def forward(self, tokens):
        with torch.cuda.amp.autocast(enabled=False):
            _, h = self.route(tokens.float())
        return self.classify(h[0])


class CausalGRU(cnn.CausalCNN):
    def __init__(self):
        super().__init__()
        self.temporal = GRUHead()


def expected_models():
    return {f'{arm}_{seed}' for seed in SEEDS for arm in ARMS}


def validate(folder, digest):
    doc = io.json_checked(folder/'fit.json', digest)
    ctx = doc['binding']
    require(ctx['protocol_sha256'] == cohort.protocol() and ctx['source_sha256'] == cohort.HMC_INPUT and
            ctx['base_source_fit_sha256'] == cohort.HMC_FIT and ctx['n_train'] == 127904 and
            ctx['recipe'] == cnn.FIT and ctx['target_files_read'] == 0 and
            ctx['cnn_sha256'] == io.file_sha(Path(cnn.__file__)) and ctx['fit_code_sha256'] == io.file_sha(Path(__file__)) and
            abs(ctx['rms_uv']-34.17661782331563) < 1e-8 and set(doc['models']) == expected_models(),
            'locked HMC readout fit scope')
    stamps = {}
    for key, sha in doc['models'].items():
        s = io.json_checked(folder/(key+'.json'), sha)
        t = s['training']
        require(s['binding'] == ctx and s['key'] == key and t['epochs'] == 20 and t['updates_attempted'] == 5000 and
                0 <= t['amp_skipped'] < 5000 and len(t['source_losses']) == 20 and np.isfinite(t['source_losses']).all() and
                io.file_sha(folder/(key+'.npz')) == s['weights_sha256'], f'complete model and source trace: {key}')
        stamps[key] = s
    return doc, stamps


def run(args):
    cohort.protocol()
    source = io.json_checked(args.source/'source.json', cohort.HMC_INPUT)
    require(all(source[k] == v for k, v in old.protocol().items()) and
            io.file_sha(args.source/'waves.npy') == source['waves_sha256'] and
            io.file_sha(args.source/'index.npz') == source['index_sha256'], 'original signed source arrays')
    with np.load(args.source/'index.npz', allow_pickle=False) as index:
        rows, y = index['rows'], index['labels']
    waves = np.load(args.source/'waves.npy', mmap_mode='r', allow_pickle=False)
    require(rows.shape == (2, 127904, 3) and np.array_equal(rows[0, :, -1], rows[1, :, -1]) and
            rows.dtype == y.dtype == np.int64 and waves.shape == (source['n_waves'], cnn.SAMPLES) and
            waves.dtype == np.float32 and (rows >= 0).all() and (rows < len(waves)).all() and
            np.bincount(y, minlength=5).tolist() == source['counts'], 'identical HMC rows and labels')
    scale = cnn.source_rms(waves, rows[0, :, -1])
    require(abs(scale-34.17661782331563) < 1e-8, 'reproduced HMC RMS')
    device = gpu.configure_device()
    bank = cnn.waveform_bank(waves, scale, device)
    del waves
    ctx = dict(protocol_sha256=cohort.PIN, source_sha256=cohort.HMC_INPUT, base_source_fit_sha256=cohort.HMC_FIT,
               cnn_sha256=io.file_sha(Path(cnn.__file__)), fit_code_sha256=io.file_sha(Path(__file__)), n_train=len(y),
               rms_uv=scale, recipe=cnn.FIT, target_files_read=0, torch=str(torch.__version__),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(device))
    args.out.mkdir(parents=True, exist_ok=True)
    require(not (args.out/'fit.json').exists(), 'never overwrite a complete training seal')
    doc = dict(binding=ctx, models={})
    start = perf_counter()
    source_rows = (np.repeat(rows[0, :, -1:], 3, axis=1), rows[0], rows[1])
    base = cnn.CausalCNN
    for seed in SEEDS:
        for arm, index in zip(ARMS, source_rows):
            key = f'{arm}_{seed}'
            path = args.out/(key+'.json')
            if path.exists():
                stamp = io.json_checked(path)
                require(stamp['binding'] == ctx and stamp['key'] == key and
                        io.file_sha(args.out/(key+'.npz')) == stamp['weights_sha256'], 'resumed source-only fit')
                doc['models'][key] = io.file_sha(path)
                continue

            def log(epoch, loss, sec):
                if epoch == 1 or epoch % 5 == 0:
                    print(f'{key}: {epoch:2d}/20, source loss {loss:.5f}, {sec:.1f} s', flush=True)

            factory = base if arm == CURRENT else CausalGRU
            # The pinned optimizer has a hard-coded constructor. Swap only that constructor during this fit.
            with patch.object(cnn, 'CausalCNN', factory):
                model, trace = cnn.fit_one(bank, index, y, seed, cnn.FIT, device, progress=log)
            digest = io.npz_atomic(args.out/(key+'.npz'), **cnn.weights_cpu(model))
            params = sum(x.numel() for x in model.parameters())
            doc['models'][key] = io.json_atomic(path, dict(key=key, binding=ctx, training=trace,
                                                          weights_sha256=digest, parameters=params))
            del model
    doc.update(wall_s=perf_counter()-start, peak_cuda_reserved_mib=int(torch.cuda.max_memory_reserved()/2**20))
    fit_pin = io.json_atomic(args.out/'fit.json', doc)
    validate(args.out, fit_pin)
    print('HOLDOUT_SUPPLEMENTARY_FIT_SHA256='+fit_pin, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())


if __name__ == '__main__':
    main()
