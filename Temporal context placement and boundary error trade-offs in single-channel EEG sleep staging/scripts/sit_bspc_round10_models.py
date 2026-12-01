"""Fit the expanded layout head and regenerate archived waveform-model inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts import sit_bspc_round6_predict as wave
from scripts import sit_bspc_round7_fit as prior
from scripts import sit_bspc_round4_fit as spectral
from scripts import sit_bspc_round4_predict as spectral_predict
from scripts import sit_bspc_round10_core as c

io = c.io
SPECTRAL_FIT = '892823d6e582199a8ebaf2e4e33dbc3c2242a1442d8ed0d6222e548c559a8838'


def fit_layouts(args):
    binding = c.binding()
    probability, old_positions, labels = prior.source_arrays(args.evidence)
    positions = old_positions[0, :, -1][None, :, None] - np.asarray(c.LAYOUTS)[:, None, :]
    args.out.mkdir(parents=True, exist_ok=False)
    device = wave.gpu.configure_device()
    torch.backends.cuda.matmul.allow_tf32 = False
    gold = torch.as_tensor(labels, device=device)
    balance = torch.tensor(np.sqrt(len(labels)/(5*np.bincount(labels, minlength=5))),
                           dtype=torch.float32, device=device)
    models = {}
    for index, seed in enumerate(c.r5.SEEDS):
        start = perf_counter()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        network = prior.prior.factory().to(device)
        features = torch.as_tensor(c.r5.slot_scores(probability[index, positions]), device=device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.005)
        losses, updates = [], 0
        for epoch in range(prior.EPOCHS):
            optimizer.param_groups[0]['lr'] = .001*(.05+.95*(1+cos(pi*epoch/(prior.EPOCHS-1)))/2)
            batch_losses = []
            for batch in prior.prior.cnn.batches(len(labels), rng):
                batch = torch.as_tensor(batch, dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                logits = network(features[:, batch].reshape(-1, 15))
                loss = F.cross_entropy(logits, gold[batch].repeat(len(c.LAYOUTS)), weight=balance)
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.detach())
                updates += 1
            losses.append(torch.stack(batch_losses).mean().item())
        io.require(updates == prior.UPDATES and np.isfinite(losses).all(), 'Eight-layout fit completed')
        weight_sha = io.npz_atomic(args.out/f'shared_{seed}.npz', **prior.prior.cnn.weights_cpu(network))
        models[str(seed)] = dict(weights_sha256=weight_sha, source_losses=losses, updates=updates,
                                parameters=sum(w.numel() for w in network.parameters()))
        print(f'{seed}: loss {losses[-1]:.6f}, {updates} updates, {perf_counter()-start:.1f} s', flush=True)
    receipt = dict(binding, models=models, source_sha256=c.r7.SOURCE, cache_sha256=c.r6.CACHE,
                   source_rows=len(labels), target_files_read=0, cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version(), torch=str(torch.__version__),
                   gpu=torch.cuda.get_device_name(device), fit_code_sha256=io.file_sha(Path(__file__)))
    print('LAYOUT_FIT_SHA256='+io.json_atomic(args.out/'fit.json', receipt), flush=True)


def regenerate(args):
    binding = c.binding()
    stamp = io.json_checked(args.r6/'predictions_isruc_final/sealed.json', c.previous.R6_PRED['isruc'])
    c.r6.verify(stamp)
    args.out.mkdir(parents=True, exist_ok=False)
    current, rms, _ = wave.current_fit.current_path(args.evidence)
    spectral_fit = args.evidence/'round4/fits'
    spectral.checked_models(spectral_fit, SPECTRAL_FIT)
    with np.load(spectral_fit/'spectral_scale.npz', allow_pickle=False) as archive:
        mean, std = archive['mean'], archive['std']
    device = wave.gpu.configure_device()
    base = [wave.prior.load_model(wave.cnn.CausalCNN, current/f'CNN_current_{seed}.npz', device)
            for seed in c.r5.SEEDS]
    gru = {key:wave.prior.load_model(wave.prior.extension.CausalGRU, current/f'{key}.npz', device)
           for key in [f'GRU_{tag}_{seed}' for tag in ('near', 'displaced') for seed in c.r5.SEEDS]}
    att = [[wave.prior.load_model(spectral.SpectralAttention, spectral_fit/f'attention_{arm}_{seed}.npz', device)
            for seed in c.r5.SEEDS] for arm in (0, 2)]
    reader = wave.edf.load_waveform_methods()
    start = perf_counter()
    rows = {}
    roster = tuple(stamp['rows'])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for first in range(0, len(roster), args.workers):
            batch = roster[first:first+args.workers]
            for name, (record, ids, _, waves) in zip(batch, pool.map(lambda key:wave.read_wave(args.raw, key, reader), batch)):
                old = stamp['rows'][name]
                io.require(all(old[key] == value for key, value in record.items()), 'Same waveforms and admissions')
                if 'exclusion' in record:
                    rows[name] = record
                    continue
                axis = c.r6.grids.grid(ids, c.r7.LAGS)
                positions = [c.r4.physical_positions(ids, axis, layout) for layout in c.r5.LAYOUTS]
                bank = wave.cnn.waveform_bank(waves, rms, device)
                probability = np.stack([wave.prior.probabilities(model, bank) for model in base])
                gru_calls = wave.prior.predict_pair(gru, bank, positions, ('GRU_near', 'GRU_displaced'), c.r5.SEEDS)
                feat = spectral.spectral_bank(waves)
                feat = torch.as_tensor(np.clip((feat-mean)/std, -12, 12), device=device, dtype=torch.float16)
                att_calls = np.stack([np.stack([spectral_predict.cached_calls(model, spectral_predict.enc(model, feat), pos)
                                               for model in weights]) for weights, pos in zip(att, positions)])
                digest = io.npz_atomic(args.out/f'{name}.npz', ids=ids, axis=axis, probability=probability,
                                       gru=gru_calls, attention=att_calls)
                rows[name] = dict(record, sha256=digest)
            if len(rows)%20 < args.workers or len(rows) == len(roster):
                print(f'ISRUC-I waveform inference {len(rows)}/{len(roster)} ({perf_counter()-start:.1f} s)', flush=True)
    receipt = dict(binding, rows=rows, target_reference_reads=0, original_sha256=c.previous.R6_PRED['isruc'],
                   current_and_gru_weights=c.r5.CURRENT, spectral_weights=SPECTRAL_FIT,
                   inference_code_sha256=io.file_sha(Path(__file__)))
    print('ISRUC_CELL_PREDICTION_SHA256='+io.json_atomic(args.out/'sealed.json', receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('fit', 'isruc'):
        cli = sub.add_parser(command)
        for flag in ('evidence', 'out'):
            cli.add_argument('--'+flag, type=Path, required=True)
    cli.add_argument('--raw', type=Path, required=True)
    cli.add_argument('--r6', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    (fit_layouts if args.command == 'fit' else regenerate)(args)
