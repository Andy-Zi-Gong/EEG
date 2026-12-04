"""Train the same source-only score readout on both layouts with equal weight."""
import argparse
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts import sit_bspc_round5_fit as prior
from scripts import sit_bspc_round6_core as c
from scripts import sit_bspc_window_factorial as gpu

io, r5 = c.io, c.r5


def train(x, y, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = prior.factory().to(device).train()
    features, gold = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    weights = torch.tensor(np.sqrt(len(y)/(5*np.bincount(y, minlength=5))), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=prior.RECIPE['lr'], weight_decay=prior.RECIPE['weight_decay'])
    losses, updates = [], 0
    for epoch in range(prior.RECIPE['epochs']):
        opt.param_groups[0]['lr'] = .001*(.05+.95*(1+cos(pi*epoch/19))/2)
        batch_losses = []
        for order in prior.cnn.batches(len(y), rng):
            indices = torch.as_tensor(order, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            logits = model(features[:, indices].reshape(-1, 15))
            loss = F.cross_entropy(logits, gold[indices].repeat(2), weight=weights)
            loss.backward()
            opt.step()
            batch_losses.append(loss.detach())
            updates += 1
        losses.append(torch.stack(batch_losses).mean().item())
    io.require(np.isfinite(losses).all() and updates == 5000, 'Full joint-layout source fit')
    return prior.cnn.weights_cpu(model), losses, updates


def run(evidence, out):
    protocol, start = c.protocol(), perf_counter()
    source = evidence/'round5/source'
    cache = evidence/'round5/cache'
    src = io.json_checked(source/'source.json', r5.SOURCE)
    cached = io.json_checked(cache/'cache.json', c.CACHE)
    r5.verify_binding(cached)
    _, scale, weights = prior.current_path(evidence)
    io.require(cached['weights'] == {str(k): v for k,v in weights.items()} and cached['rms_uv'] == scale and
               src['target_files_read'] == cached['target_files_read'] == 0 and
               io.file_sha(source/'index.npz') == src['index_sha256'] and
               io.file_sha(cache/'scores.npz') == cached['scores_sha256'], 'Frozen HMC caches and weights')
    with np.load(source/'index.npz', allow_pickle=False) as data:
        rows, labels = data['rows'], data['labels']
    with np.load(cache/'scores.npz', allow_pickle=False) as data:
        bank = data['probability']
    prior.simplex(bank, (len(r5.SEEDS), src['n_waves'], 5))
    io.require(rows.shape == (2, 127904, 3) and len(labels) == 127904 and
               np.array_equal(rows[0, :, -1], rows[1, :, -1]) and np.bincount(labels, minlength=5).tolist() == src['counts'] and
               rows.min() >= 0 and rows.max() < bank.shape[1], 'Identical source supervision for both layouts')
    out.mkdir(parents=True, exist_ok=False)
    device = gpu.configure_device()
    torch.backends.cuda.matmul.allow_tf32 = False
    entries = {}
    for i, seed in enumerate(r5.SEEDS):
        model_start = perf_counter()
        parameters, losses, updates = train(r5.slot_scores(bank[i, rows]), labels, seed, device)
        entries[str(seed)] = dict(weights_sha256=io.npz_atomic(out/f'shared_{seed}.npz', **parameters),
                                  source_losses=losses, updates=updates, parameters=r5.PARAMETERS)
        print(f'Shared {seed}: final loss {losses[-1]:.6f}, {updates} updates, {perf_counter()-model_start:.1f} s', flush=True)
    pin = io.json_atomic(out/'fit.json', dict(protocol, source_sha256=r5.SOURCE, n_train=len(labels),
        examples_per_epoch=2*len(labels), source_class_counts=src['counts'], current_fit_sha256=r5.CURRENT,
        recipe=dict(prior.RECIPE, layouts_per_batch=2), target_files_read=0, models=entries,
        torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(device), fit_code_sha256=io.file_sha(Path(__file__))))
    print(f'SHARED_FIT_SHA256={pin} ({perf_counter()-start:.1f} s)', flush=True)


def load(path, pin):
    stamp = io.json_checked(path/'fit.json', pin)
    c.verify(stamp)
    io.require(stamp['source_sha256'] == r5.SOURCE and stamp['current_fit_sha256'] == r5.CURRENT and
               stamp['examples_per_epoch'] == 2*stamp['n_train'] == 255808 and stamp['target_files_read'] == 0 and
               stamp['recipe'] == dict(prior.RECIPE, layouts_per_batch=2) and
               set(stamp['models']) == {str(seed) for seed in r5.SEEDS}, 'Complete source-only shared fits')
    models = {}
    for seed in r5.SEEDS:
        item = stamp['models'][str(seed)]
        file = path/f'shared_{seed}.npz'
        io.require(item['updates'] == 5000 and item['parameters'] == r5.PARAMETERS and
                   len(item['source_losses']) == 20 and np.isfinite(item['source_losses']).all() and
                   io.file_sha(file) == item['weights_sha256'], 'Signed terminal shared weights')
        with np.load(file, allow_pickle=False) as weights:
            parameters = dict(weights)
        io.require(parameters.keys() == r5.WEIGHTS.keys() and all(
            v.shape == r5.WEIGHTS[k] and v.dtype == np.float32 and np.isfinite(v).all()
            for k,v in parameters.items()), 'FP32 shared readout')
        models[seed] = parameters
    return models


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    run(a.evidence, a.out)
