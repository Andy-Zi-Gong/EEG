"""Shared, reference-independent features and boundary-counting primitives."""
import numpy as np
from scipy.signal import welch


RUN = ('2-3', '4-6', '>=7', 'censored')
COMPOSITION = ('old_old', 'contains_new', 'old_other', 'other_other', 'unknown')
SMOOTH = np.linspace(0, 1, 11)
SEQUENCE = ('stable', 'false', 'true', 'exact_any', 'predicted', 'typed_early', 'typed_exact', 'typed_late', 'typed_unmatched')
BANDS = (0.5, 4, 8, 12, 16, 30)


def history_class(far, old, new):
    n_old = (far == old[:, None]).sum(axis=1)
    has_new = (far == new[:, None]).any(axis=1)
    return np.select([(far < 0).any(axis=1), has_new, n_old == 2, n_old == 1], [4, 1, 0, 2], default=3)


def run_lengths(labels):
    length = np.zeros(len(labels), dtype=np.int16)
    censored = np.zeros(len(labels), dtype=bool)
    if not len(labels):
        return length, censored
    starts = np.r_[True, labels[1:] != labels[:-1]]
    ix = np.arange(len(labels))
    origin = np.maximum.accumulate(np.where(starts, ix, -1))
    known = labels >= 0
    length[known] = (ix-origin+1)[known]
    censored[known] = ((origin == 0) | (labels[np.maximum(origin-1, 0)] < 0))[known]
    return length, censored


def first_switches(axis, labels):
    safe = axis[axis >= 2]
    prev, new = labels[safe-1], labels[safe]
    use = (new >= 0) & (prev >= 0) & (prev != new) & (prev == labels[safe-2])
    times, prev, new = safe[use], prev[use], new[use]
    length, censored = run_lengths(labels)
    n = length[times-1]
    run = np.select([n >= 7, censored[times-1], n >= 4], [2, 3, 1], default=0)
    direction = 5*prev.astype(int)+new
    slots = times[:, None]-(6, 5)
    far = np.where(slots >= 0, labels[slots.clip(0)], -1) if len(times) else np.empty((0, 2), dtype=int)
    hist = history_class(far, prev, new)
    return times, prev, new, run, direction, hist


def smoothing(prob, rows):
    """Returns a hard vote and one decision array per fixed probability mixture."""
    v = prob[:, rows]
    preds = v.argmax(axis=-1)
    vote = np.where(preds[..., 0] == preds[..., 1], preds[..., 0], preds[..., 2])
    past = v[:, :, :2].mean(axis=2)
    now = v[:, :, 2]
    grid = np.stack([((1-a)*now+a*past).argmax(axis=-1) for a in SMOOTH])
    return vote.astype(np.uint8), grid.astype(np.uint8)


def spectra(waves):
    roots = []
    for start in range(0, len(waves), 128):
        freq, power = welch(waves[start:start+128], fs=100, window='hann', nperseg=400, noverlap=200,
                            detrend='constant', axis=-1, scaling='density')
        fraction = np.stack([.25*power[:, (freq >= a) & (freq < b)].sum(axis=1, dtype=np.float64)
                             for a, b in zip(BANDS, BANDS[1:])], axis=-1)+1e-12
        roots.append(np.sqrt(fraction/fraction.sum(axis=-1, keepdims=True)).astype(np.float32))
    return np.concatenate(roots) if roots else np.empty((0, len(BANDS)-1), dtype=np.float32)


def lag_distances(sqrt_power, ids, times):
    present = times[:, None]-np.array((0, 1, 2, 5, 6))
    rows = np.searchsorted(ids, present)
    if not np.array_equal(ids[rows], present):
        raise ValueError('history distances require common waveform support')
    src = sqrt_power[rows].astype(np.float64)
    d = np.sqrt(.5*np.square(src[:, 1:]-src[:, :1]).sum(axis=-1))
    return np.stack((d[:, :2].mean(axis=1), d[:, 2:].mean(axis=1)), axis=-1)


def signed_matches(ref, pred, counts):
    """Earliest feasible same-pair matches; all counts use reference as denominator."""
    i = j = 0
    while i < len(ref) and j < len(pred):
        delta = int(pred[j]-ref[i])
        if delta < -1:
            j += 1
        elif delta > 1:
            i += 1
        else:
            counts[delta+1] += 1
            i += 1
            j += 1


def sequence(y, axis, p):
    # Eligible edges on opposite sides of a gap differ by >=2 physical cells.
    right = np.flatnonzero((np.diff(axis) == 1) & (y[:-1] >= 0) & (y[1:] >= 0))+1
    rc = 5*y[right-1].astype(int)+y[right]
    change = rc % 6 != 0
    rt = axis[right[change]]
    types = {k: rt[rc[change] == k] for k in np.unique(rc[change])}
    edges = np.empty((*p.shape[:-1], len(SEQUENCE)), dtype=np.int32)
    for loc in np.ndindex(*p.shape[:-1]):
        row = p[loc]
        code = 5*row[right-1].astype(int)+row[right]
        cut = code % 6 != 0
        pt, pc = axis[right[cut]], code[cut]
        matched = np.zeros(3, dtype=np.int32)
        for k, ts in types.items():
            signed_matches(ts, pt[pc == k], matched)
        if matched.sum() > min(len(pt), len(rt)):
            raise ValueError('typed matching cannot reuse boundaries')
        edges[loc] = ((~change).sum(), (cut & ~change).sum(), len(rt), (cut & change).sum(), len(pt),
                      *matched, len(rt)-matched.sum())
    return edges


def anchored_windows(axis, labels, times, offsets, sustained=False):
    """Return physically complete, known windows and indices into common predictions."""
    cells = times[:, None]+np.asarray(offsets)
    rows = np.searchsorted(axis, cells)
    rows = rows.clip(0, max(0, len(axis)-1))
    if not len(axis):
        return np.zeros(len(times), dtype=bool), rows[:0]
    known = ((cells >= 0) & (cells < len(labels)) & (axis[rows] == cells) &
             (labels[cells.clip(0, len(labels)-1)] >= 0)).all(axis=1)
    if sustained:
        known &= (labels[cells.clip(0, len(labels)-1)] == labels[times, None]).all(axis=1)
    return known, rows[known]


def first_outcomes(p, old, new):
    return np.where(p == new, 0, np.where(p == old, 1, 2))


def time_to_correct(p, new):
    eq = p == new[..., None]
    return np.where(eq.any(axis=-1), eq.argmax(axis=-1), eq.shape[-1])
