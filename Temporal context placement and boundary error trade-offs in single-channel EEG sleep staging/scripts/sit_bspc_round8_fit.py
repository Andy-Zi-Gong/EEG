"""Train the parameter-matched current-only control on signed HMC inputs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import sit_bspc_round7_fit as r7fit
from scripts import sit_bspc_round8_core as c

io, r5 = c.io, c.r5


def run(evidence, dest):
    context = c.context()
    probability, rows, labels = r7fit.source_arrays(evidence)
    dest.mkdir(parents=True, exist_ok=False)
    device = r7fit.gpu.configure_device()
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {}
    for k, seed in enumerate(r5.SEEDS):
        current = r5.slot_scores(np.repeat(probability[k, rows[0, :, -1], None, :], 3, axis=1))
        features = np.broadcast_to(current, (len(c.r7.LAYOUTS), *current.shape)).copy()
        weights, losses = r7fit.train(features, labels, seed, device)
        digest = io.npz_atomic(dest/f'current_{seed}.npz', **weights)
        models[str(seed)] = dict(weights_sha256=digest, losses=losses, updates=r7fit.UPDATES, parameters=r5.PARAMETERS)
        print(f'{seed}: loss {losses[-1]:.6f}, {r7fit.UPDATES} updates', flush=True)
    digest = io.json_atomic(dest/'fit.json', dict(context, models=models, n_train=len(labels),
        n_examples_per_epoch=len(labels)*len(c.r7.LAYOUTS), target_files_read=0, current_fit_sha256=r5.CURRENT,
        torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(device), code_sha256=io.file_sha(Path(__file__))))
    print('CURRENT_FIT_SHA256='+digest, flush=True)


def load(folder, pin):
    fit = io.json_checked(folder/'fit.json', pin)
    c.verify(fit)
    io.require(fit['target_files_read'] == 0 and fit['current_fit_sha256'] == r5.CURRENT and
               fit['n_train'] == r7fit.N_SOURCE and fit['n_examples_per_epoch'] == r7fit.N_SOURCE*len(c.r7.LAYOUTS),
               'Source-only control fit')
    heads = []
    for seed in r5.SEEDS:
        path = folder/f'current_{seed}.npz'
        stamp = fit['models'][str(seed)]
        io.require(io.file_sha(path) == stamp['weights_sha256'] and stamp['updates'] == r7fit.UPDATES and
                   stamp['parameters'] == r5.PARAMETERS and len(stamp['losses']) == r7fit.EPOCHS and
                   np.isfinite(stamp['losses']).all(), 'Verified terminal control weights')
        with np.load(path, allow_pickle=False) as arrays:
            weights = dict(arrays)
        io.require(weights.keys() == r5.WEIGHTS.keys() and all(v.shape == r5.WEIGHTS[k] and
            v.dtype == np.float32 and np.isfinite(v).all() for k, v in weights.items()), 'Control tensors')
        heads.append(weights)
    return heads


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.evidence, args.out)
