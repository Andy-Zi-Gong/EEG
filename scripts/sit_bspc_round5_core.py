"""Bounded score inputs, fixed policies and paired boundary measurements."""
from pathlib import Path

import numpy as np

from scripts import sit_bspc_mgh_release as io
from scripts import sit_bspc_round4_core as r4

PLAN = Path('decisions/SIT_BSPC_round5_20261201.md')
PIN = '56cefa207c0c78ceecfb2a120595bd05e335185d24a04182ad40d97c8852a6a4'
SOURCE = '6c5d5522ecd00bbcf6a5f478eaa54cba5b08f940ca92dfd08b297c579d224420'
CURRENT = '8dea8695542b1496e7cbabe357f9757201473005b7be33e6499397d871a3838c'
LAYOUTS = ((2, 1, 0), (6, 5, 0))
SEEDS = (20261215, 20261216, 20261217, 20261218)
GAMMA = np.arange(-8., 16.25, .25, dtype=np.float32)
ZERO = int(np.flatnonzero(GAMMA == 0)[0])
METRICS = ('false_cut', 'exact_miss', 'typed_f1_0', 'typed_f1_30', 'typed_f1_60',
           'untyped_f1_0', 'untyped_f1_30', 'untyped_f1_60', 'ba', 'accuracy', 'macro_f1', 'wrong_old')
WEIGHTS = {f'{i}.{name}': shape for i, size, before in ((0, 128, 15), (3, 128, 128), (6, 5, 128))
           for name, shape in (('weight', (size, before)), ('bias', (size,)))}
PARAMETERS = sum(int(np.prod(shape)) for shape in WEIGHTS.values())
ROLES = ('discovery', 'holdout')


def protocol():
    io.require(io.file_sha(PLAN) == PIN, 'Locked score-fusion protocol')
    return dict(protocol_sha256=PIN, source_sha256=SOURCE, current_fit_sha256=CURRENT,
                seeds=list(SEEDS), layouts=[list(x) for x in LAYOUTS])


def verify_binding(receipt):
    io.require(all(receipt[k] == v for k, v in protocol().items()), 'Identical source, arms and protocol')


def slot_scores(prob):
    """[... ,3,5] probabilities -> 15 centered log scores, oldest first."""
    z = np.log(np.maximum(prob, np.float32(1e-8)))
    z -= z.mean(axis=-1, keepdims=True)
    return z.reshape(*prob.shape[:-2], 15)


def logits(prob, weights):
    z = slot_scores(prob)
    for i in (0, 3, 6):
        z = z @ weights[f'{i}.weight'].T + weights[f'{i}.bias']
        if i != 6:
            z = np.maximum(z, 0.)
    return z


def policy_calls(z, history):
    """Input [seed,epoch,stage]; result [policy,seed,epoch]."""
    return np.stack([(z+gamma*history).argmax(axis=-1).astype(np.uint8) for gamma in GAMMA])


def matching_counts(axis, labels, models):
    """Return edge counts and [untyped/typed, 0/1/2 epochs] match counts."""
    edges, right, change = r4.edges(axis, labels, models)
    shape = models.shape[:-1]
    result = np.zeros((int(np.prod(shape)), 2, 3), dtype=np.int32)
    if not change.any():
        return edges, result.reshape(*shape, 2, 3)
    p = models.reshape(-1, models.shape[-1]).astype(np.int16, copy=False)
    call = p[:, right] != p[:, right-1]
    which = 5*p[:, right-1]+p[:, right]
    y = labels[axis].astype(np.int16)
    ref = 5*y[right-1]+y[right]
    result[:, 0, 0] = call[:, change].sum(axis=-1)
    result[:, 1, 0] = (which[:, change] == ref[change]).sum(axis=-1)
    limits = np.r_[0, np.flatnonzero(np.diff(axis[right]) != 1)+1, len(right)]
    for start, stop in zip(limits[:-1], limits[1:]):
        refs = np.flatnonzero(change[start:stop])+start
        if not len(refs):
            continue
        for k, tol in enumerate((1, 2), 1):
            # Greedy earliest feasible within each type maximizes match cardinality.
            used = np.full((26, len(result)), start-1, dtype=np.int32)
            for i in refs:
                left, end = max(start, i-tol), min(stop, i+tol+1)
                candidates = np.arange(left, end)
                d = int(ref[i])
                for typed, group, mask in ((0, 25, call[:, left:end]), (1, d, which[:, left:end] == d)):
                    allowed = mask & (candidates > used[group, :, None])
                    hit = allowed.any(axis=-1)
                    used[group, hit] = left+allowed[hit].argmax(axis=-1)
                    result[:, typed, k] += hit
    result = result.reshape(*shape, 2, 3)
    io.require(np.array_equal(result[..., 0, 0], edges[..., 2]-edges[..., 3]) and
               (result[..., 1, :] <= result[..., 0, :]).all() and (np.diff(result, axis=-1) >= 0).all(),
               'Consistent typed, exact and tolerant cardinalities')
    return edges, result


def tally(axis, labels, models):
    e, b = matching_counts(axis, labels, models)
    at, before, _, _, _, _ = r4.first_switches(axis, labels)
    old = (models[..., np.searchsorted(axis, at)] == before).sum(axis=-1).astype(np.int32)
    return dict(stage=r4.stage_counts(axis, labels, models), edges=e, matches=b,
                old=old, switches=np.full_like(old, len(at)))


def match(curve, target, axis):
    """Match along one metric on the fixed policy grid, with arbitrary leading dimensions."""
    distance = curve[..., axis] - target[..., None, axis]
    lo, hi = distance[..., :-1], distance[..., 1:]
    crossing = np.isfinite(lo) & np.isfinite(hi) & (np.sign(lo)*np.sign(hi) <= 0.)
    steps = np.arange(len(GAMMA)-1)
    # Distance to the interval in quarter-logit units, then prefer the positive side.
    order = np.lexsort((-steps, np.maximum.reduce((ZERO-steps-1, steps-ZERO, np.zeros_like(steps)))))
    offset = crossing[..., order].argmax(axis=-1)
    valid = crossing.any(axis=-1)
    ix = order[offset]
    a = np.take_along_axis(curve, ix[..., None, None], axis=-2)[..., 0, :]
    b = np.take_along_axis(curve, (ix+1)[..., None, None], axis=-2)[..., 0, :]
    fraction = np.zeros_like(a[..., axis])
    np.divide(target[..., axis]-a[..., axis], b[..., axis]-a[..., axis],
              out=fraction, where=b[..., axis] != a[..., axis])
    fraction = np.clip(fraction, 0., 1.)
    return np.where(valid[..., None], a+(b-a)*fraction[..., None], np.nan), np.where(valid, ix, -1), np.where(valid, fraction, np.nan)
