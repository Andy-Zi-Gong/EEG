"""Same-budget score readouts and reference-scored event counts for Round 11."""
from itertools import combinations, product
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round10_core as r10

io = r10.io
PLAN = Path('decisions/SIT_BSPC_round11_20261202.md')
PIN = '4acfa79e64950ed03da987ccc397bbc546fcf6d012b65c7896c57049f89063f8'
SLOTS = r10.r5.LAYOUTS
POWERS = (1., .5, 2.)
STAGES = tuple(r10.r6.STAGES)
DIRECTIONS = ((0, 1), (2, 3), (3, 2), (2, 4))
ARMS = (*r10.previous.ARMS, 'smooth_a', 'smooth_d', 'markov_a', 'markov_d', 'linear_a', 'linear_d')
PANELS = ('false_cut', 'miss', 'correct_pair', 'ba', 'wrong_pair', 'typed_precision', 'typed_f1',
          *(f'recall_{stage}' for stage in STAGES), *(f'predicted_{stage}' for stage in STAGES),
          *(f'{STAGES[a]}->{STAGES[b]}' for a, b in DIRECTIONS))
CONTRASTS = (('adjacent','smooth_a'), ('adjacent','markov_a'), ('adjacent','linear_a'),
             ('displaced','smooth_d'), ('displaced','markov_d'), ('displaced','linear_d'),
             ('adjacent','displaced'), ('smooth_a','smooth_d'), ('markov_a','markov_d'), ('linear_a','linear_d'))
COLUMNS = ('stable', 'false_cut', 'change', 'miss', 'predicted_change', 'correct_pair',
           *(f'hit_{stage}' for stage in STAGES), *(f'predicted_{stage}' for stage in STAGES),
           *(f'hit_{STAGES[a]}->{STAGES[b]}' for a,b in DIRECTIONS))


def two_class_offsets():
    for a, b in combinations(range(5), 2):
        for x, y in product((-.25, .25), repeat=2):
            row = np.zeros(5, dtype=np.float64)
            row[[a,b]] = (x,y)
            yield row


OFFSETS = np.concatenate((r10.INTERCEPTS, np.stack(list(two_class_offsets()))))
N_RULES = len(OFFSETS)


def binding():
    io.require(io.file_sha(PLAN) == PIN, 'Locked Round 11 study protocol')
    return dict(protocol_sha256=PIN, wave_seeds=list(r10.r5.SEEDS), core_sha256=io.file_sha(Path(__file__)))


def markov_fit(y, epochs, sizes):
    y = np.asarray(y)
    epochs = np.asarray(epochs)
    sizes = np.asarray(sizes)
    io.require(y.ndim == 1 and y.shape == epochs.shape and sizes.sum() == len(epochs) and
               (sizes > 0).all() and (y >= 0).all() and (y < 5).all(), 'Valid physical HMC labels')
    neighbors = np.diff(epochs) == 1
    neighbors[np.cumsum(sizes)[:-1]-1] = False
    count = np.bincount(5*y[:-1][neighbors]+y[1:][neighbors], minlength=25).reshape(5,5)
    stage_count = np.bincount(y, minlength=5)
    prior = (stage_count+1)/(len(y)+5)
    transition = (count+1)/(count.sum(axis=-1, keepdims=True)+5)
    return prior, transition, stage_count, count


def markov_scores(p, lags, prior, transition):
    powers = [np.linalg.matrix_power(transition, a-b) for a,b in zip(lags, lags[1:])]
    log_proxy = np.log(np.maximum(p.astype(np.float64), 1e-8))-.5*np.log(prior)
    for exponent in POWERS:
        potentials = np.exp(exponent*log_proxy)
        alpha = prior * potentials[...,0,:]
        alpha /= alpha.sum(axis=-1, keepdims=True)
        for step, matrix in enumerate(powers, 1):
            alpha = (alpha @ matrix) * potentials[...,step,:]
            alpha /= alpha.sum(axis=-1, keepdims=True)
        yield np.log(alpha)


def affine_scores(p, slope, intercept):
    shape = (*p.shape[:-2], 15)
    x = r10.centered_log(p).reshape(shape).astype(np.float64)
    return x @ slope + intercept[:,None,:]


def score_batches(ids, axis, p, logits, fit):
    for arm, values in zip(r10.previous.ARMS, logits):
        yield arm, values
    for suffix, lags in zip('ad', SLOTS):
        slots = r10.slots(ids, axis, p, lags)
        for values in r10.smooth_scores(slots):
            yield 'smooth_'+suffix, values
        for values in markov_scores(slots, lags, fit['prior'], fit['transition']):
            yield 'markov_'+suffix, values
        yield 'linear_'+suffix, affine_scores(slots, fit['slope'], fit['intercept'])


def n_candidates(arm):
    bases = len(r10.WEIGHTS) if arm.startswith('smooth_') else len(POWERS) if arm.startswith('markov_') else 1
    return N_RULES*bases


def subset_indices(arm):
    return np.flatnonzero(np.arange(n_candidates(arm)) % N_RULES < r10.N_SHIFT)


def describe(arm, rule):
    base, choice = divmod(int(rule), N_RULES)
    offset = OFFSETS[choice]
    item = dict(id=int(rule), offsets=dict(zip(STAGES, offset.tolist())))
    if arm.startswith('smooth_'):
        item['weights'] = list(r10.WEIGHTS[base])
    if arm.startswith('markov_'):
        item['emission_power'] = POWERS[base]
    return item


def contexts(axis, refs):
    for ref in refs:
        base = r10.count_context(axis, ref)
        _, before, after, _, _, stage_support = base
        directions = [(before == a) & (after == b) for a,b in DIRECTIONS]
        yield base, directions, np.r_[stage_support, [mask.sum() for mask in directions]]


def count(context, calls):
    base, directions, _ = context
    right, before, after, _, masks, _ = base
    known = np.logical_or.reduce(masks)
    known_calls = calls[..., known]
    stage_counts = [(known_calls == k).sum(axis=-1) for k in range(5)]
    hits = [((calls[..., right[mask]-1] == before[mask]) &
             (calls[..., right[mask]] == after[mask])).sum(axis=-1) for mask in directions]
    return np.concatenate((r10.counts(base, calls), np.stack((*stage_counts, *hits), axis=-1)), axis=-1)


def rates(counts, support):
    base = r10.rates(counts[..., :r10.N_COUNTS], support[..., :5])
    scale = r10.r4.divide
    change, miss, predicted, correct = np.moveaxis(counts[..., 2:6], -1, 0)
    wrong = change.astype(np.int32)-miss-correct
    recall = scale(counts[..., 6:11], support[..., None, None, :5])*100
    fractions = scale(counts[..., 11:16], support[..., None, None, :5].sum(axis=-1, keepdims=True))*100
    direction = scale(counts[..., 16:], support[..., None, None, 5:])*100
    extra = 100*np.stack((scale(wrong, change), scale(correct, predicted),
                          scale(2*correct.astype(np.int32), predicted.astype(np.int32)+change)), axis=-1)
    return np.concatenate((base, extra, recall, fractions, direction), axis=-1)
