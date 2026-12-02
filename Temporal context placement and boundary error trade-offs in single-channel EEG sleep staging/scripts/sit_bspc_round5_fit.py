"""Cache pinned single-epoch HMC scores and train eight source-only fusion readouts."""
import argparse
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import sit_bspc_round3_fit as prior
from scripts import sit_bspc_round3_predict as predict
from scripts import sit_bspc_round5_core as c
from scripts import sit_bspc_window_factorial as gpu

io, cnn = c.io, prior.cnn
RECIPE = dict(epochs=20, batch=512, block=32, lr=.001, lr_min=.00005,
              weight_decay=.005, dropout=.10, precision='float32', optimizer='AdamW', gain_augmentation=False)


def current_path(evidence):
    p = evidence/'round3/fits'
    doc, stamps = prior.validate(p, c.CURRENT)
    models = {seed: stamps[f'CNN_current_{seed}']['weights_sha256'] for seed in c.SEEDS}
    return p, doc['binding']['rms_uv'], models


def simplex(p, shape):
    io.require(p.shape == shape and p.dtype == np.float32 and np.isfinite(p).all() and (p >= 0).all() and
               np.allclose(p.sum(axis=-1), 1.), 'Full five-class Current probabilities')


def cache(source, evidence, out):
    plan, start = c.protocol(), perf_counter()
    stamp = io.json_checked(source/'source.json', c.SOURCE)
    io.require(stamp['target_files_read'] == 0 and io.file_sha(source/'waves.npy') == stamp['waves_sha256'],
               'Signed HMC waveform bank')
    p, scale, models = current_path(evidence)
    waves = np.load(source/'waves.npy', mmap_mode='r', allow_pickle=False)
    io.require(waves.shape == (stamp['n_waves'], cnn.SAMPLES) and waves.dtype == np.float32, 'Exact HMC cells')
    out.mkdir(parents=True, exist_ok=False)
    device = gpu.configure_device()
    bank = cnn.waveform_bank(waves, scale, device)
    all_scores = []
    for seed in c.SEEDS:
        m = predict.load_model(cnn.CausalCNN, p/f'CNN_current_{seed}.npz', device)
        all_scores.append(predict.probabilities(m, bank))
        del m
        print(f'HMC Current {seed}: {len(bank):,} cell scores ({perf_counter()-start:.1f} s)', flush=True)
    scores = np.stack(all_scores)
    simplex(scores, (len(c.SEEDS), stamp['n_waves'], 5))
    scores_pin = io.npz_atomic(out/'scores.npz', probability=scores)
    pin = io.json_atomic(out/'cache.json', dict(plan, waves_sha256=stamp['waves_sha256'], target_files_read=0,
        torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(device), rms_uv=scale, weights={str(k): v for k,v in models.items()},
        scores_sha256=scores_pin, n_cells=len(bank), elapsed_s=perf_counter()-start))
    print('CACHE_SHA256='+pin, flush=True)


def factory():
    return nn.Sequential(nn.Linear(15, 128), nn.ReLU(), nn.Dropout(.10), nn.Linear(128, 128),
                         nn.ReLU(), nn.Dropout(.10), nn.Linear(128, 5))


def train(x, y, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = factory().to(device).train()
    x, gold = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    weight = torch.as_tensor(np.sqrt(len(y)/(5*np.bincount(y, minlength=5))), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE['lr'], weight_decay=RECIPE['weight_decay'])
    losses, updates = [], 0
    for step in range(RECIPE['epochs']):
        opt.param_groups[0]['lr'] = RECIPE['lr']*(.05+.95*(1+cos(pi*step/19))/2)
        batch_losses = []
        for order in cnn.batches(len(y), rng):
            i = torch.as_tensor(order, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[i]), gold[i], weight=weight)
            loss.backward()
            opt.step()
            batch_losses.append(loss.detach())
            updates += 1
        losses.append(torch.stack(batch_losses).mean().item())
    io.require(np.isfinite(losses).all() and updates == 5000, 'Terminal, finite, full source fit')
    return cnn.weights_cpu(model), losses, updates


def fit(source, cached, pin, evidence, out):
    plan, start = c.protocol(), perf_counter()
    src = io.json_checked(source/'source.json', c.SOURCE)
    k = io.json_checked(cached/'cache.json', pin)
    c.verify_binding(k)
    _, scale, w = current_path(evidence)
    io.require(src['target_files_read'] == k['target_files_read'] == 0 and src['n_train'] == 127904 and
               src['waves_sha256'] == k['waves_sha256'] and k['rms_uv'] == scale and
               k['weights'] == {str(seed): v for seed,v in w.items()} and
               io.file_sha(source/'index.npz') == src['index_sha256'] and
               io.file_sha(cached/'scores.npz') == k['scores_sha256'], 'Locked source index and score bank')
    with np.load(source/'index.npz', allow_pickle=False) as z:
        rows, y = z['rows'], z['labels']
    with np.load(cached/'scores.npz', allow_pickle=False) as z:
        bank = z['probability']
    simplex(bank, (len(c.SEEDS), src['n_waves'], 5))
    io.require(rows.shape == (2, len(y), 3) and np.array_equal(rows[0, :, -1], rows[1, :, -1]) and
               len(y) == src['n_train'] and np.bincount(y, minlength=5).tolist() == src['counts'] and
               rows.min() >= 0 and rows.max() < bank.shape[1], 'Same labeled rows in both layouts')
    out.mkdir(parents=True, exist_ok=False)
    device = gpu.configure_device()
    torch.backends.cuda.matmul.allow_tf32 = False
    entries = {}
    for j, seed in enumerate(c.SEEDS):
        for arm in range(len(c.LAYOUTS)):
            name = model_name(arm, seed)
            t = perf_counter()
            weights, losses, updates = train(c.slot_scores(bank[j, rows[arm]]), y, seed, device)
            entries[name] = dict(weights_sha256=io.npz_atomic(out/(name+'.npz'), **weights),
                source_losses=losses, updates=updates, parameters=c.PARAMETERS, elapsed_s=perf_counter()-t)
            print(f'{name}: loss {losses[0]:.5f} -> {losses[-1]:.5f}, {updates} updates ({perf_counter()-t:.1f} s)', flush=True)
    fit_pin = io.json_atomic(out/'fit.json', dict(plan, cache_sha256=pin, source_index_sha256=src['index_sha256'],
        target_files_read=0, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
        source_class_counts=src['counts'], n_train=len(y), training=RECIPE, models=entries,
        code_sha256={p.name: io.file_sha(p) for p in (Path(__file__), Path(c.__file__))}, elapsed_s=perf_counter()-start))
    print('FUSION_FIT_SHA256='+fit_pin, flush=True)


def model_name(arm, seed):
    return f'fusion_{arm}_{seed}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    for name in ('cache', 'fit'):
        ap = commands.add_parser(name)
        for key in ('source', 'evidence', 'out'):
            ap.add_argument('--'+key, type=Path, required=True)
        if name == 'fit':
            ap.add_argument('--cache', type=Path, required=True)
            ap.add_argument('--cache-sha256', required=True)
    a = p.parse_args()
    if a.command == 'cache':
        cache(a.source, a.evidence, a.out)
    else:
        fit(a.source, a.cache, a.cache_sha256, a.evidence, a.out)


if __name__ == '__main__':
    main()
