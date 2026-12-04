"""Fit a single readout for five layouts from the authenticated HMC score cache."""
import argparse
from math import ceil, cos, pi
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts import sit_bspc_round5_fit as prior
from scripts import sit_bspc_round7_core as c
from scripts import sit_bspc_window_factorial as gpu

io, r5 = c.io, c.r5
N_SOURCE, N_WAVES, EPOCHS = 123489, 134517, 20
UPDATES = EPOCHS*ceil(N_SOURCE/512)


def source_arrays(evidence):
    source = evidence/'round4/source'
    cache = evidence/'round5/cache'
    stamp = io.json_checked(source/'source.json', c.SOURCE)
    score_stamp = io.json_checked(cache/'cache.json', c.r6.CACHE)
    r5.verify_binding(score_stamp)
    original = io.json_checked(evidence/'round5/source/source.json', r5.SOURCE)
    io.require(stamp['original_source_sha256'] == r5.SOURCE and stamp['n_waves'] == original['n_waves'] == N_WAVES and
               stamp['waves_sha256'] == original['waves_sha256'] == score_stamp['waves_sha256'] and
               stamp['n_train'] == N_SOURCE and score_stamp['target_files_read'] == 0 and
               io.file_sha(source/'index.npz') == stamp['index_sha256'] and
               io.file_sha(cache/'scores.npz') == score_stamp['scores_sha256'], 'Same HMC bank and nine-cell source rows')
    with np.load(source/'index.npz', allow_pickle=False) as archive:
        rows, labels = archive['rows'], archive['labels']
    with np.load(cache/'scores.npz', allow_pickle=False) as archive:
        probability = archive['probability']
    prior.simplex(probability, (len(r5.SEEDS), N_WAVES, 5))
    current = rows[0, :, -1]
    io.require(np.array_equal(rows, current[None, :, None]-np.asarray(stamp['lags'])[:, None, :]) and
               rows.min() >= 0 and rows.max() < N_WAVES and len(labels) == N_SOURCE and
               np.bincount(labels, minlength=5).tolist() == stamp['counts'], 'Complete physical cells at lags zero through eight')
    return probability, current[None, :, None]-np.asarray(c.LAYOUTS)[:, None, :], labels


def train(x, y, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    network = prior.factory().to(device).train()
    features, labels = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    weights = torch.tensor(np.sqrt(len(y)/(5*np.bincount(y, minlength=5))), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.005)
    losses = []
    updates = 0
    for epoch in range(EPOCHS):
        optimizer.param_groups[0]['lr'] = .001*(.05+.95*(1+cos(pi*epoch/(EPOCHS-1)))/2)
        batch_losses = []
        for batch in prior.cnn.batches(len(y), rng):
            indices = torch.as_tensor(batch, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            scores = network(features[:, indices].reshape(-1, 15))
            loss = F.cross_entropy(scores, labels[indices].repeat(len(c.LAYOUTS)), weight=weights)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.detach())
            updates += 1
        losses.append(torch.stack(batch_losses).mean().item())
    io.require(updates == UPDATES and np.isfinite(losses).all(), 'Complete FP32 joint fit')
    return prior.cnn.weights_cpu(network), losses


def run(evidence, dest):
    protocol = c.protocol()
    probability, rows, labels = source_arrays(evidence)
    dest.mkdir(parents=True, exist_ok=False)
    device = gpu.configure_device()
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {}
    for k, seed in enumerate(r5.SEEDS):
        weights, losses = train(r5.slot_scores(probability[k, rows]), labels, seed, device)
        digest = io.npz_atomic(dest/f'shared_{seed}.npz', **weights)
        models[str(seed)] = dict(weights_sha256=digest, losses=losses, updates=UPDATES, parameters=r5.PARAMETERS)
        print(f'{seed}: loss {losses[-1]:.6f}, {UPDATES} updates', flush=True)
    digest = io.json_atomic(dest/'fit.json', dict(protocol, models=models, n_train=len(labels),
        n_examples_per_epoch=len(labels)*len(c.LAYOUTS), target_files_read=0, current_fit_sha256=r5.CURRENT,
        torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(device), code_sha256=io.file_sha(Path(__file__))))
    print('FIT_SHA256='+digest, flush=True)


def load(folder, pin):
    stamp = io.json_checked(folder/'fit.json', pin)
    c.verify(stamp)
    io.require(stamp['n_train'] == N_SOURCE and stamp['n_examples_per_epoch'] == N_SOURCE*len(c.LAYOUTS) and
               stamp['target_files_read'] == 0 and stamp['current_fit_sha256'] == r5.CURRENT, 'Source-only readouts')
    heads = {}
    for s in r5.SEEDS:
        path = folder/f'shared_{s}.npz'
        meta = stamp['models'][str(s)]
        io.require(meta['updates'] == UPDATES and meta['parameters'] == r5.PARAMETERS and
                   len(meta['losses']) == EPOCHS and np.isfinite(meta['losses']).all() and
                   io.file_sha(path) == meta['weights_sha256'], 'Exact fitted weights')
        with np.load(path, allow_pickle=False) as data:
            weights = dict(data)
        io.require(weights.keys() == r5.WEIGHTS.keys() and all(v.shape == r5.WEIGHTS[k] and
            v.dtype == np.float32 and np.isfinite(v).all() for k, v in weights.items()), 'Readout tensors')
        heads[s] = weights
    return heads


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.evidence, args.out)
