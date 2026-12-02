"""Common-support history layouts, policies and dual-rater edge counts."""
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round6_core as r6

io, r4, r5 = r6.io, r6.r4, r6.r5
PLAN = Path('decisions/SIT_BSPC_round7_20261201.md')
PIN = 'a7259df99672004d30ef0166e660f20a56155fbcf5f3c13ee62d8a7d33aaba4e'
SOURCE = 'e3f74f1cd98fdf47043c5ada9973fd83a06da7858a7a3a309af39d9dc418c3bd'
LAYOUTS = ((2, 1, 0), (3, 2, 0), (4, 3, 0), (6, 5, 0), (8, 7, 0))
LAGS = tuple(range(9))
PAIR = (0, 3)
EQUAL_REUSE = (1, 3)
CAPS = (18., 21., 24.)
TAU = np.r_[np.arange(0, 6.125, .125, dtype=np.float32), np.float32(np.inf)]
N_POLICIES = len(r5.GAMMA)+len(TAU)
FAMILIES = {'additive': np.arange(len(r5.GAMMA)), 'gate': np.arange(len(r5.GAMMA), N_POLICIES),
            'union': np.arange(N_POLICIES)}
FRONTIER_METRICS = ('false_cut','exact_miss','correct_pair','typed_f1_0')
GROUPS = ('identical_stable','identical_change','both_stable_different_stage',
          'r1_only_change','r2_only_change','different_changes')
BOOTSTRAP, BOOT_SEED = 10000, 20261223


def protocol():
    io.require(io.file_sha(PLAN) == PIN, 'Exact Round 7 design')
    return dict(protocol_sha256=PIN, source_sha256=SOURCE, cache_sha256=r6.CACHE,
                layouts=[list(layout) for layout in LAYOUTS], common_lags=list(LAGS), seeds=list(r5.SEEDS))


def verify(receipt):
    io.require(all(receipt[key] == val for key, val in protocol().items()), 'Round 7 receipt binding')


def shared_scores(ids, axis, probability, heads):
    readout, historical = [], []
    for layout in LAYOUTS:
        slots = probability[:, r4.physical_positions(ids, axis, layout)]
        readout.append(np.stack([r5.logits(p, heads[s]) for s, p in zip(r5.SEEDS, slots)]))
        historical.append(slots[..., :2, :].mean(axis=-2, dtype=np.float32))
    return np.stack(readout), np.stack(historical)


def policy_calls(logits, historical):
    baseline = logits.argmax(axis=-1).astype(np.uint8)
    past = historical.argmax(axis=-1).astype(np.uint8)
    margin = logits.max(axis=-1)-np.take_along_axis(logits, past[..., None], axis=-1)[..., 0]
    gate = np.where(margin[None] > TAU[:, None, None], baseline, past)
    gate[0] = baseline
    return np.concatenate((r5.policy_calls(logits, historical), gate), axis=0)


def frontier_counts(axis, reference, policies):
    edge, types = r6.three_outcomes(axis, reference, policies)
    return np.concatenate((edge, types[..., 2].sum(axis=-1, keepdims=True)), axis=-1)


def frontier_metrics(count):
    stable, false, changes, misses, predicted, typed = np.moveaxis(count, -1, 0)
    return 100*np.stack((r4.divide(false, stable), r4.divide(misses, changes), r4.divide(typed, changes),
                        np.where(changes > 0, r4.divide(2*typed, predicted+changes), np.nan)), axis=-1)


def rater_counts(axis, references, calls):
    y = references[:, axis].astype(np.int16)
    right = np.flatnonzero((np.diff(axis) == 1) & (y[:, :-1] >= 0).all(axis=0) & (y[:, 1:] >= 0).all(axis=0))+1
    left = right-1
    change = y[:, left] != y[:, right]
    equal = (y[0, left] == y[1, left]) & (y[0, right] == y[1, right])
    groups = (equal & ~change[0], equal & change[0], ~equal & ~change.any(axis=0),
              change[0] & ~change[1], change[1] & ~change[0], ~equal & change.all(axis=0))
    io.require(np.all(np.stack(groups).sum(axis=0) == 1), 'Unique dual-rater reference category per edge')
    prediction = 5*calls[..., left].astype(np.int16)+calls[..., right]
    cuts = prediction % 6 != 0
    grouped = []
    for ref in range(2):
        reference = 5*y[ref, left]+y[ref, right]
        outcome = np.where(~cuts, 0, np.where(prediction == reference, 2, 1))
        group_counts = []
        for group in groups:
            stable = group & ~change[ref]
            switching = group & change[ref]
            summary = [np.full(cuts.shape[:-1], stable.sum()), cuts[..., stable].sum(axis=-1),
                       np.full(cuts.shape[:-1], switching.sum())]
            summary.extend((outcome[..., switching] == k).sum(axis=-1) for k in range(3))
            group_counts.append(np.stack(summary, axis=-1))
        grouped.append(np.stack(group_counts, axis=-2))
    chosen = groups[1]
    reference = 5*y[0, left]+y[0, right]
    outcome = np.where(~cuts, 0, np.where(prediction == reference, 2, 1))
    directed = r4.count_codes(3*reference[chosen]+outcome[..., chosen], 75).reshape(*calls.shape[:-1],25,3)
    directed = directed[..., r6.DIRECTIONS, :]
    packed = np.stack(grouped).astype(np.int32)
    io.require(np.array_equal(packed[0, ..., 1, 3:], directed.sum(axis=-2)), 'Consistent agreed directed support')
    return packed, directed
