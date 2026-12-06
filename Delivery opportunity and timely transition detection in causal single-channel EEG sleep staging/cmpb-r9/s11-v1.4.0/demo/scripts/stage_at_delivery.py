"""Score ordered sleep-stage transitions with documented target continuity at delivery."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts import score_ordered_transitions as scoring

EPOCH = 30000
STRATA = ('one_epoch_confirmed_exit', 'documented_continuation', 'indeterminate')
ENDPOINTS = ('strict', 'confirmed', 'possible')
METRICS = ('recall', 'precision', 'f1', 'unmatched_per_hour', 'predicted_per_hour')


@dataclass(frozen=True)
class Group:
    rows: np.ndarray
    offset: np.ndarray
    available: np.ndarray
    delay: np.ndarray
    post_input: np.ndarray


def groups(event):
    """Keep anchor indices so assigned matches can be attributed after matching."""
    def indexed(blocks, kinds):
        buckets = defaultdict(list)
        for i, (block, (source, target)) in enumerate(zip(blocks, kinds)):
            buckets[block, source, target].append(i)
        return buckets

    reference = indexed(event.reference_block, event.reference_kind)
    prediction = indexed(event.predicted_block, event.predicted_kind)
    for key, rows in reference.items():
        if key in prediction:
            cols = prediction[key]
            anchor = event.reference[rows, None]
            available = event.delivered[cols]
            yield Group(np.asarray(rows), event.predicted[cols] - anchor, available,
                        available - anchor, event.input_end[cols] > anchor)


def assign(clock, allowed, limit, preferred=None):
    """Return matched row indices, maximizing count and minimizing displacement.

    With a tertiary row preference (-1, 0 or 1), its sum breaks only optimal ties.
    Otherwise use the solver's deterministic result for chronological input rows.
    """
    if not np.any(allowed):
        return np.empty(0, dtype=np.int64)
    size = min(clock.shape)
    displacement = np.abs(clock)
    max_cost = limit
    if preferred is not None:
        factor = 2 * size + 1
        displacement = factor * displacement + preferred[:, None] + 1
        max_cost = factor * limit + 2
    row, col = linear_sum_assignment(np.where(allowed, displacement, (size + 1) * (max_cost + 1)))
    return row[allowed[row, col]]


def followup(axis, reference, prediction, anchors, step):
    """Find exclusive episode ends within each contiguous scored block."""
    cut = (np.diff(axis) != 1) | (reference[:-1] != reference[1:])
    if len(axis) == 0:
        return tuple(np.empty(0, dtype=int) for _ in range(3))
    valid = (reference >= 0) & (prediction >= 0)
    between = (np.diff(axis) == 1) & valid[:-1] & valid[1:]
    stop = np.r_[np.flatnonzero(cut | ~between), len(axis) - 1]
    position = np.searchsorted(axis, anchors // step)
    last = stop[np.searchsorted(stop, position)]
    switch = np.r_[between, False][last]
    end = (axis[last] + 1) * step
    duration = end - anchors
    stratum = np.where(switch & (duration == EPOCH), 0, np.where(duration > EPOCH, 1, 2))
    return end, switch, stratum


def evaluate(axis, reference, prediction, conditions, *, epoch_ms=EPOCH, input_end_ms=None, delivered_ms=None):
    """Count on unchanged calls for (deadline in ms, additional delivery in ms).

    Standard, confirmed and censoring-inclusive matches are independent assignments
    over nested candidate sets. Within each, count strata only after assignment.
    """
    axis, reference, prediction = map(np.asarray, (axis, reference, prediction))
    event = scoring.events(axis, reference, prediction, epoch_ms, input_end_ms, delivered_ms)
    end, switch, duration = followup(axis, reference, prediction, event.reference, epoch_ms)
    matched = np.zeros((len(conditions), len(ENDPOINTS), len(STRATA)), dtype=np.int32)
    symmetric = 0
    for group in groups(event):
        rows = group.rows
        symmetric += len(assign(group.offset, np.abs(group.offset) <= 60000, 60000))
        for i, (deadline, extra) in enumerate(conditions):
            delay = group.delay + extra
            strict = group.post_input & (delay > 0) & (delay <= deadline)
            ongoing = group.available + extra < end[rows, None]
            for j, allowed in enumerate((strict, strict & ongoing, strict & (ongoing | ~switch[rows, None]))):
                match = assign(delay, allowed, deadline)
                matched[i, j] += np.bincount(duration[rows[match]], minlength=len(STRATA))
    total = matched.sum(axis=-1)
    assert np.all(total[:, 1] <= total[:, 2]) and np.all(total[:, 2] <= total[:, 0])
    support = np.bincount(duration.astype(int), minlength=len(STRATA))
    assert np.all(matched <= support) and support.sum() == event.counts.changes
    c = event.counts
    return np.array([c.edges, c.changes, c.predicted, symmetric]), support, matched


def divide(numerator, denominator):
    a, b = np.broadcast_arrays(numerator, denominator)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def rates(counts, matches, epoch_ms):
    """Rate policy follows the issued analysis (including zero support exclusions)."""
    edges, references, predictions = np.moveaxis(counts[..., :3], -1, 0)
    trailing = (None,) * (matches.ndim - edges.ndim)
    e, r, p = (a[(...,) + trailing] for a in (edges, references, predictions))
    workload = 3600000 / epoch_ms
    return np.stack((100 * divide(matches, r),
                     np.where(r > 0, 100 * divide(matches, p), np.nan),
                     np.where(r > 0, 200 * divide(matches, r + p), np.nan),
                     workload * divide(p - matches, e),
                     np.broadcast_to(workload * divide(p, e), matches.shape)), axis=-1)
