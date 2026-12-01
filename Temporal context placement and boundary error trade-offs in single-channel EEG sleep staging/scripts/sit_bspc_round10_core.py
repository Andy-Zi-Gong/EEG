"""Matched-budget causal policies and sufficient statistics on physical epochs."""
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from scripts import sit_bspc_round8_core as previous

io, r4, r5, r6, r7 = previous.io, previous.r4, previous.r5, previous.r6, previous.r7
PLAN = Path('decisions/SIT_BSPC_round10_20261201.md')
PIN = 'f4fbb321ef4de5c9e90247ace230bfcbff13c26e600e89d7d49d31cf35c6f845'
LAYOUTS = (*r7.LAYOUTS, (3, 1, 0), (4, 2, 0), (5, 1, 0))
LAYOUT_NAMES = ('A', 'G', 'I', 'D', 'F', 'B', 'C', 'E')
ARMS = (*previous.ARMS, 'smooth_a', 'smooth_d', 'ema', 'hysteresis_current', 'hysteresis_a', 'hysteresis_d')
ARCHITECTURES = ('waveform_cnn', 'cnn_gru', 'spectral_attention')
ROLES = previous.ROLES
SHIFTS = np.array((-.125, .125, -.25, .25, -.5, .5, -1., 1.), dtype=np.float32)
INTERCEPTS = np.concatenate((np.zeros((1, 5), dtype=np.float32),
    (np.eye(5, dtype=np.float32)[:, None, :] * SHIFTS[None, :, None]).reshape(-1, 5)))
N_SHIFT = len(INTERCEPTS)
WEIGHTS = [(1/3, 1/3, 1/3)] + [(a/4, b/4, (4-a-b)/4) for a in range(5) for b in range(5-a)]
ALPHA = (.05, .10, .20, .35, .50, .70, .85, 1.)
HYSTERESIS = (0., .025, .05, .075, .10, .15, .20, .30, .40, .60, .80, 1.)
METRICS = ('false_cut', 'miss', 'correct_pair', 'ba')
# [stable edges, false cuts, changes, misses, predictions, correct pairs, five diagonal counts]
N_COUNTS = 11


def binding():
    io.require(io.file_sha(PLAN) == PIN, 'Locked Round 10 analysis design')
    return dict(protocol_sha256=PIN, wave_seeds=list(r5.SEEDS), layouts=[list(v) for v in LAYOUTS],
                code_sha256=io.file_sha(Path(__file__)))


def centered_log(p):
    z = np.log(np.maximum(p, np.float32(1e-8)))
    return z - z.mean(axis=-1, keepdims=True)


def normalize(z):
    """Use an equivalent origin with exactly represented endpoints for ties."""
    scores = np.asarray(z, dtype=np.float64)
    lower = scores.min(axis=-1, keepdims=True)
    ranges = scores.max(axis=-1, keepdims=True) - lower
    return np.divide(scores - lower, ranges, out=np.zeros_like(scores), where=ranges > 0)


def intercepts(z, offsets=INTERCEPTS):
    return np.argmax(z[None] + offsets[:, None, None, :], axis=-1).astype(np.uint8)


def slots(ids, axis, p, layout):
    return p[:, r4.physical_positions(ids, axis, layout)]


def smooth_scores(p):
    for w in WEIGHTS:
        yield centered_log((p * np.asarray(w, dtype=np.float32)[None, None, :, None]).sum(axis=-2))


def partitions(axis):
    return zip(np.r_[0, np.flatnonzero(np.diff(axis) != 1)+1],
               np.r_[np.flatnonzero(np.diff(axis) != 1)+1, len(axis)])


def ema(p, ids, alpha):
    result = np.empty_like(p)
    for a, b in partitions(ids):
        if a == b:
            continue
        first = p[:, a:a+1, :] * (1-alpha)
        result[:, a:b, :] = lfilter([alpha], [1., alpha-1], p[:, a:b, :], axis=1, zi=first)[0]
    return result


def hysteresis(z, axis):
    """States reset only at nonconsecutive epochs; threshold zero is argmax."""
    default = np.argmax(z, axis=-1).astype(np.uint8)
    distances = z.max(axis=-1, keepdims=True) - z
    levels = np.asarray(HYSTERESIS, dtype=z.dtype)[:, None]
    seeds = np.arange(z.shape[0])[None, :]
    output = np.tile(default, (len(levels), 1, 1))
    for start, stop in partitions(axis):
        for t in range(start+1, stop):
            old = output[:, :, t-1]
            keepon = distances[seeds, t, old] <= levels
            keepon[0] = False
            output[:, :, t] = np.where(keepon, old, default[:, t])
    return output


def policy_batches(ids, axis, p, logits):
    """Yield each arm with a batch of candidates in a fixed documented order."""
    normalized = normalize(logits)
    for arm, z, zn in zip(previous.ARMS, logits, normalized):
        yield arm, intercepts(zn)
        yield arm, intercepts(z, previous.INTERCEPTS[1:])
    for arm, layout in zip(('smooth_a', 'smooth_d'), r5.LAYOUTS):
        for s in smooth_scores(slots(ids, axis, p, layout)):
            yield arm, intercepts(normalize(s))
    positions = np.searchsorted(ids, axis)
    for a in ALPHA:
        s = centered_log(ema(p, ids, a)[:, positions])
        yield 'ema', intercepts(normalize(s))
    for name, s in zip(ARMS[-3:], normalized[1:]):
        yield name, hysteresis(s, axis)


def describe(arm, index):
    if arm.startswith('hysteresis'):
        return f'hysteresis:{HYSTERESIS[index]:g}'
    base, rule = divmod(index, N_SHIFT)
    if arm.startswith('smooth'):
        prefix = 'posterior:' + '/'.join(f'{w:.9g}' for w in WEIGHTS[base])
    elif arm == 'ema':
        prefix = f'ema:{ALPHA[base]:g}'
    elif index >= N_SHIFT:
        stage, step = divmod(index-N_SHIFT, 24)
        return f'legacy:{r6.STAGES[stage]}:+{.25*(step+1):g}'
    else:
        prefix = 'normalized'
    if rule == 0:
        return prefix + ':default'
    stage, step = divmod(rule-1, len(SHIFTS))
    return f'{prefix}:{r6.STAGES[stage]}:{SHIFTS[step]:+g}'


def ranges(arm, family):
    if arm in previous.ARMS:
        if family == 'normalized':
            return np.arange(N_SHIFT)
        if family == 'legacy':
            return np.r_[0, np.arange(N_SHIFT, N_SHIFT+len(previous.INTERCEPTS)-1)]
        raise ValueError(f'Unrecognized family {family}')
    if arm.startswith('smooth'):
        return np.arange(N_SHIFT*len(WEIGHTS))
    if arm == 'ema':
        return np.arange(N_SHIFT*len(ALPHA))
    return np.arange(len(HYSTERESIS))


def default(arm):
    return (len(ALPHA)-1)*N_SHIFT if arm == 'ema' else 0


def count_context(axis, reference):
    labels = reference[axis].astype(np.int16)
    right = np.flatnonzero((np.diff(axis) == 1) & (labels[:-1] >= 0) & (labels[1:] >= 0))+1
    before, after = labels[right-1], labels[right]
    change = before != after
    stage_masks = tuple(labels == stage for stage in range(5))
    support = np.array([int(mask.sum()) for mask in stage_masks], dtype=np.int32)
    return right, before, after, change, stage_masks, support


def counts(context, calls):
    right, before, after, change, masks, support = context
    left_call, right_call = calls[..., right-1], calls[..., right]
    cut = left_call != right_call
    false = cut[..., ~change].sum(axis=-1)
    correct = ((left_call == before) & (right_call == after))[..., change].sum(axis=-1)
    hits = [(calls[..., m] == k).sum(axis=-1) for k, m in enumerate(masks)]
    stable = np.full(cut.shape[:-1], int((~change).sum()))
    changes = np.full_like(stable, int(change.sum()))
    return np.stack((stable, false, changes, changes-cut[..., change].sum(axis=-1),
                     cut.sum(axis=-1), correct, *hits), axis=-1).astype(np.int32)


def rates(data, stage_support):
    stable, false, change, miss, _, correct = np.moveaxis(data[..., :6], -1, 0)
    support = stage_support[..., None, None, :]
    recall = r4.divide(data[..., 6:], support)
    ba = r4.divide(np.nansum(recall, axis=-1), (support > 0).sum(axis=-1))
    return 100*np.stack((r4.divide(false, stable), r4.divide(miss, change), r4.divide(correct, change), ba), axis=-1)


def overlap(layout):
    return len(set(layout) & {lag+1 for lag in layout})
