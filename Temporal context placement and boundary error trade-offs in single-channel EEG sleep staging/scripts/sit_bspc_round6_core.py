"""Shared-layout policies and paired exact edge outcomes."""
from pathlib import Path

import numpy as np

from scripts import sit_bspc_mgh_primary_replay as grids
from scripts import sit_bspc_round5_core as r5

io, r4 = r5.io, r5.r4
PLAN = Path('decisions/SIT_BSPC_round6_20261201.md')
PIN = '92219d550ab19a9a26542b9a4ac81fec8ca469c81a23d7925ef9db3f5a27814c'
CACHE = 'f00c460ebaafe9d0f1c79b6a98c1a0e5613b10b362378deac9a6bdea665c737f'
ROSTER = tuple(f'{i:03d}' for i in range(1, 101))
LEADS = ('F4-M1', 'F4-A1')
TARGETS = (18., 12., 15., 21., 24.)
N_BOOT, BOOT_SEED = 10000, 20261221
DIRECTIONS = np.array(r4.DIRECTIONS)
STAGES = ('W', 'N1', 'N2', 'N3', 'R')
METRICS = ('false_cut', 'exact_miss', 'wrong_pair', 'correct_pair', 'typed_f1_0',
           'untyped_f1_0', 'ba', 'accuracy', 'typed_f1_30', 'typed_f1_60',
           'untyped_f1_30', 'untyped_f1_60')


def protocol():
    io.require(io.file_sha(PLAN) == PIN, 'Exact experiment protocol')
    return dict(protocol_sha256=PIN, cache_sha256=CACHE, layouts=[list(x) for x in r5.LAYOUTS],
                seeds=list(r5.SEEDS), common_lags=list(grids.COMMON_LAGS))


def verify(receipt):
    io.require(all(receipt[k] == v for k, v in protocol().items()), 'Locked experiment scope')


def roster_hash(axis):
    return io.hashlib.sha256(axis.astype('<i8', copy=False).tobytes()).hexdigest()


def score_grid(ids, axis, prob, shared):
    readouts, history = [], []
    for lags in r5.LAYOUTS:
        windows = prob[:, r4.physical_positions(ids, axis, lags)]
        readouts.append(np.stack([r5.logits(p, shared[s]) for s, p in zip(r5.SEEDS, windows)]))
        history.append(windows[..., :2, :].mean(axis=-2, dtype=np.float32))
    return np.stack(readouts), np.stack(history)


def three_outcomes(axis, labels, models):
    """Counts on changing reference edges, with ordered stage pairs retained."""
    edges, right, change = r4.edges(axis, labels, models)
    t = right[change]
    y = labels[axis].astype(np.int16)
    ref = 5*y[t-1]+y[t]
    previous = models[..., t-1].astype(np.int16)
    current = models[..., t].astype(np.int16)
    kind = np.where(current == previous, 0, np.where(5*previous+current == ref, 2, 1))
    types = r4.count_codes(3*ref+kind, 75).reshape(*models.shape[:-1], 25, 3)[..., DIRECTIONS, :]
    total = types.sum(axis=-2)
    io.require(np.array_equal(total[..., 0], edges[..., 3]) and
               np.array_equal(total.sum(axis=-1), edges[..., 2]), 'Reference change partition')
    return edges, types


def exact_summary(axis, labels, models, complete):
    edges, types = three_outcomes(axis, labels, models)
    classes = r4.stage_counts(axis, labels, models)
    if complete:
        _, match = r5.matching_counts(axis, labels, models)
        io.require(np.array_equal(match[..., 1, 0], types[..., 2].sum(axis=-1)),
                   'Typed exact matches equal the correct-pair count')
    else:
        match = np.stack((edges[..., 2]-edges[..., 3], types[..., 2].sum(axis=-1)), axis=-1)[..., None]
    return dict(edges=edges, types=types, classes=classes, matches=match)


def metrics(counts):
    edges, types, classes, matches = (counts[k] for k in ('edges', 'types', 'classes', 'matches'))
    stable, false, changes, misses, predicted = np.moveaxis(edges, -1, 0)
    typed = types[..., 2].sum(axis=-1)
    wrong_pair = changes-misses-typed
    diag = np.diagonal(classes, axis1=-2, axis2=-1)
    support = classes.sum(axis=-1)
    recalls = r4.divide(diag, support)
    ba = r4.divide(np.nansum(recalls, axis=-1), (support > 0).sum(axis=-1))
    f1 = r4.divide(2*matches, (predicted+changes)[..., None, None])
    f1 = np.where(changes[..., None, None] > 0, f1, np.nan)
    rates = [r4.divide(false, stable), r4.divide(misses, changes), r4.divide(wrong_pair, changes),
             r4.divide(typed, changes), f1[..., 1, 0], f1[..., 0, 0], ba,
             r4.divide(diag.sum(axis=-1), support.sum(axis=-1))]
    if matches.shape[-1] == 3:
        rates.extend([f1[..., 1, 1], f1[..., 1, 2], f1[..., 0, 1], f1[..., 0, 2]])
    return 100*np.stack(rates, axis=-1)
