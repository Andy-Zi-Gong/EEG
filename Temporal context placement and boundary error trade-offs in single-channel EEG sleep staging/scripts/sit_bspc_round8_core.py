"""Current-only controls and one-to-one matching on physical time support."""
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round7_core as r7

io, r4, r5, r6 = r7.io, r7.r4, r7.r5, r7.r6
PLAN = Path('decisions/SIT_BSPC_round8_20261201.md')
PIN = 'a42acac0058f9e8c091742ead0b3603522d7b2af3e054e301976cbfe4dd326a8'
PREVIOUS_FIT = '8eb51f3f0a4e9f6ef450e1d2e18c0436181c9b0c74d05e64b1e62703bc2f5c4e'
R6_PRED = dict(discovery='472bc24662747434bb1252498c61120647ec0f3677a8f18c06e717f5b7c78ff4',
               holdout='e29563489f70227edd1a9f8e98484735a52fd3d8ae1f2554b6829d64857bbb35',
               isruc='7335353dfd92b1069c764e66645d4fea93b7d27096e3f72414d2a506a1043243')
R7_PRED = dict(discovery='7b2db133116e9a9ef117e4ec2cbcdccedff2eb4d70404aec180a9fd7b44506ee',
               holdout='778fe207f379111a3f4c27de4f4b9ab7f4dee9820b6fa7fed4261211c0b4e219',
               isruc='08aafd74dbd6a1b47bd3286905ff0b9b9b2595fbe41ae4419061f3b2144bcd72')
ROLES = (*r5.ROLES, 'isruc')
ARMS = ('raw_current', 'fitted_current', 'adjacent', 'displaced')
CONTRASTS = {'adjacent_minus_current': (2, 1), 'displaced_minus_current': (3, 1),
             'adjacent_minus_displaced': (2, 3), 'fitted_minus_raw': (1, 0)}
INTERCEPTS = np.concatenate((np.zeros((1, 5), dtype=np.float32),
    (np.eye(5, dtype=np.float32)[:, None, :] * np.arange(.25, 6.25, .25, dtype=np.float32)[None, :, None]).reshape(-1, 5)))
BOOT_SEED = 20261225


def context():
    io.require(io.file_sha(PLAN) == PIN, 'Locked current and timing design')
    r7.protocol()
    return dict(protocol_sha256=PIN, previous_fit_sha256=PREVIOUS_FIT, arms=list(ARMS),
                seed_list=list(r5.SEEDS), source_sha256=r7.SOURCE, cache_sha256=r6.CACHE)


def verify(receipt):
    io.require(all(receipt[key] == value for key, value in context().items()), 'Round 8 receipt scope')


def intercept_calls(logits):
    return (logits[None] + INTERCEPTS[:, None, None, :]).argmax(axis=-1).astype(np.uint8)


def timing_counts(axis, labels, calls, agree=None):
    """Counts with panel-specific references and predictions on every eligible edge."""
    axis = axis.astype(np.int64, copy=False)
    edges, right, changes = r4.edges(axis, labels, calls)
    truth = labels[axis].astype(np.int16)
    code = 5 * truth[right-1] + truth[right]
    chosen = changes.copy()
    if agree is not None:
        same = labels[axis] == agree[axis]
        chosen &= same[right-1] & same[right]
    counts = np.zeros((*calls.shape[:-1], 2, 3, 5), dtype=np.int32)
    gaps = np.flatnonzero(np.diff(axis[right]) != 1)+1
    for block in np.split(np.arange(len(right)), gaps):
        active = block[chosen[block]]
        if not len(active):
            continue
        reference = axis[right[active]]
        directed = code[active]
        available = right[block]
        for index in np.ndindex(calls.shape[:-1]):
            model = calls[index].astype(np.int16)
            pair = 5*model[available-1]+model[available]
            cut = pair % 6 != 0
            pairs = [(0, reference, axis[available[cut]])]
            for kind in np.intersect1d(directed, pair[cut]):
                pairs.append((1, reference[directed == kind], axis[available[cut & (pair == kind)]]))
            for typed, ref, pred in pairs:
                for tol in (0, 1, 2):
                    offset = r4.signed_offsets(ref, pred, tol, min_offset=True)
                    counts[index+(typed, tol)] += np.bincount(offset+2, minlength=5)
    total = counts.sum(axis=-1)
    support = int(chosen.sum())
    io.require((total[..., 1, :] <= total[..., 0, :]).all() and (np.diff(total, axis=-1) >= 0).all() and
               (total <= support).all() and (total <= edges[..., 4, None, None]).all(), 'One match per eligible reference and prediction')
    return support, counts
