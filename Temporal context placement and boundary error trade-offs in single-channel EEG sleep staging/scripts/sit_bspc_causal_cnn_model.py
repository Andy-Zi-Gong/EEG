"""End-to-end local/global EEG CNN with bounded causal inputs."""
from math import cos, pi
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SAMPLES = 3000
SEEDS = (20261201, 20261202)
ARMS = ('CNN_current', 'CNN_near', 'CNN_displaced')
LAGS = ((0, 0, 0), (2, 1, 0), (6, 5, 0))
BATCH, BLOCK = 512, 32
FIT = dict(epochs=20, encoder_lr=.001, temporal_lr=.001)
PERSONAL = dict(epochs=10, encoder_lr=.0001, temporal_lr=.0005)


def local_block(inputs, width, first_kernel, second_kernel, stride, pool):
    return nn.Sequential(
        nn.Conv2d(inputs, width, (1, first_kernel), (1, stride), (0, first_kernel//2), bias=False),
        nn.BatchNorm2d(width), nn.ReLU(),
        nn.Conv2d(width, width, (1, second_kernel), padding=(0, second_kernel//2), bias=False),
        nn.BatchNorm2d(width), nn.ReLU(),
        nn.MaxPool2d((1, pool)), nn.Dropout2d(.05),
    )


class CausalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Height one permits a channel-last cuDNN layout for these 1-D filters.
        self.local = nn.Sequential(
            local_block(1, 16, 51, 5, 5, 3),
            local_block(16, 32, 3, 3, 1, 2),
            local_block(32, 64, 3, 3, 1, 2),
            local_block(64, 128, 3, 3, 1, 2),
            nn.Flatten(), nn.Linear(128*25, 64), nn.LayerNorm(64), nn.ReLU(),
        )
        # Width-three cross-epoch convolution evaluated once at the right edge,
        # followed by two pointwise operations. There is no recurrent cache.
        self.temporal = nn.Sequential(nn.Flatten(start_dim=1), nn.Linear(3*64, 128), nn.ReLU(),
                                      nn.Dropout(.10), nn.Linear(128, 128), nn.ReLU(),
                                      nn.Dropout(.10), nn.Linear(128, 5))

    def encode(self, waves):
        return self.local(waves[:, None, None, :].contiguous(memory_format=torch.channels_last))

    def forward(self, waves, rows):
        return self.temporal(self.encode(waves)[rows])


def source_rms(waves, current):
    """Scalar RMS after epoch-local DC removal, using only labeled source cells."""
    squared = 0.
    for group in np.array_split(current, max(1, (len(current) + 1023)//1024)):
        cells = waves[group].astype(np.float64)
        cells -= cells.mean(axis=1, keepdims=True)
        squared += float(np.square(cells).sum())
    value = np.sqrt(squared/(len(current)*SAMPLES))
    if not np.isfinite(value) or value <= 0.:
        raise ValueError('invalid source-only EEG scale')
    return float(value)


def waveform_bank(waves, scale, device):
    """Each cell is normalized without reading any other time cell."""
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    bank = torch.empty(waves.shape, dtype=dtype, device=device)
    for start in range(0, len(waves), 4096):
        cells = torch.as_tensor(waves[start:start+4096], dtype=torch.float32, device=device)
        cells = ((cells - cells.mean(dim=1, keepdim=True))/scale).clamp(-12., 12.)
        bank[start:start+len(cells)] = cells
    return bank


def batches(length, rng):
    """Shuffle blocks of source current rows. History ids remain explicit."""
    starts = rng.permutation(np.arange(0, length, BLOCK))
    order = (starts[:, None] + np.arange(BLOCK)).reshape(-1)
    order = order[order < length]
    return [order[i:i+BATCH] for i in range(0, length, BATCH)]


def fit_one(bank, windows, labels, seed, settings, device, initial=None, progress=None):
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    cnn = CausalCNN().to(device=device, memory_format=torch.channels_last)
    if initial is not None:
        cnn.load_state_dict({k: torch.from_numpy(v) for k, v in initial.items()})
    cnn.train()
    rates = (settings['encoder_lr'], settings['temporal_lr'])
    optimizer = torch.optim.AdamW([dict(params=part.parameters(), lr=lr)
                                   for part, lr in zip((cnn.local, cnn.temporal), rates)],
                                  weight_decay=.005, foreach=True)
    amp = device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=1024., growth_interval=1_000_000_000)
    counts = np.bincount(labels, minlength=5)
    present = counts > 0
    weights = np.zeros(5, dtype=np.float32)
    weights[present] = np.sqrt(len(labels)/(present.sum()*counts[present]))
    weights = torch.as_tensor(weights, device=device)
    gold = torch.as_tensor(labels, dtype=torch.int64, device=device)
    fit_start = perf_counter()
    losses, skipped, attempts = [], 0, 0
    for epoch in range(settings['epochs']):
        fraction = .05 + .95*(1 + cos(pi*epoch/max(settings['epochs']-1, 1)))/2
        for rate, group in zip(rates, optimizer.param_groups):
            group['lr'] = rate*fraction
        batch_losses = []
        for order in batches(len(labels), generator):
            unique, row_ids = np.unique(windows[order], return_inverse=True)
            train_rows = torch.as_tensor(order, dtype=torch.long, device=device)
            cells = bank[torch.as_tensor(unique, dtype=torch.long, device=device)]
            row_indices = torch.as_tensor(row_ids.reshape(-1, 3), dtype=torch.long, device=device)
            gain = torch.empty((len(cells), 1), dtype=torch.float32, device=device)
            gain.uniform_(-.25, .25).exp_()
            x = (cells.float()*gain).clamp(-12., 12.)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = F.cross_entropy(cnn(x, row_indices), gold[train_rows], weight=weights)
            scaler.scale(loss).backward()
            # Track AMP-skipped updates using tensors without a batch-level host sync.
            old_scale = scaler._get_scale_async().clone() if amp else None
            scaler.step(optimizer)
            scaler.update()
            if amp:
                skipped += scaler._get_scale_async() < old_scale
            attempts += 1
            batch_losses.append(loss.detach())
        value = torch.stack(batch_losses).mean().item()
        if not np.isfinite(value):
            raise ValueError('nonfinite source training loss')
        losses.append(value)
        if progress:
            progress(epoch + 1, value, perf_counter() - fit_start)
    return cnn.eval(), dict(epochs=settings['epochs'], updates_attempted=attempts,
                            amp_skipped=int(skipped), source_losses=losses,
                            elapsed_s=perf_counter()-fit_start)


@torch.inference_mode()
def predict_tokens(cnn, bank, windows):
    if cnn.training:
        raise ValueError('inference requires frozen evaluation statistics')
    amp = bank.device.type == 'cuda'
    embeddings = []
    with torch.cuda.amp.autocast(enabled=amp):
        for cells in bank.split(BATCH):
            embeddings.append(cnn.encode(cells.float()))
        z = torch.cat(embeddings)
        rows = torch.as_tensor(windows, dtype=torch.long, device=bank.device)
        forecast = [cnn.temporal(z[group]).argmax(dim=1).to(torch.uint8) for group in rows.split(2048)]
    return torch.cat(forecast).cpu().numpy()


def weights_cpu(cnn):
    return {k: v.detach().cpu().numpy().copy() for k, v in cnn.state_dict().items()}
