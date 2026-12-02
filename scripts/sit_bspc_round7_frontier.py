"""Upper concave envelopes of finite causal policies under false-cut limits."""
from bisect import bisect_right

import numpy as np

from scripts import sit_bspc_round7_core as c

OBJECTIVES = {'min_miss': (1, -1.), 'max_correct': (2, 1.)}
TOL = 1e-10


def choose(curve, indices, objective, caps=c.CAPS):
    """Return two policy indices and upper weight for each feasible cap."""
    column, sign = OBJECTIVES[objective]
    x = curve[:, 0]
    y = sign*curve[:, column]
    finite = indices[np.isfinite(x[indices]) & np.isfinite(y[indices])]
    points = sorted(((float(x[i]), float(y[i]), int(i)) for i in finite), key=lambda p: (p[0],-p[1],p[2]))
    hull = []
    best = -np.inf
    last_x = -np.inf
    for rate, utility, index in points:
        if rate == last_x:
            continue
        last_x = rate
        if utility <= best+TOL:
            continue
        while len(hull) >= 2:
            first_x, first_y, _ = hull[-2]
            middle_x, middle_y, _ = hull[-1]
            if (middle_y-first_y)*(rate-middle_x) > (utility-middle_y)*(middle_x-first_x):
                break
            hull.pop()
        hull.append((rate, utility, index))
        best = utility
    cut = [x for x, _, _ in hull]
    indices_out = np.full((len(caps), 2), -1, dtype=np.int16)
    upper_weight = np.full(len(caps), np.nan)
    for k, cap in enumerate(caps):
        left = bisect_right(cut, cap+TOL)-1
        if left < 0:
            continue
        if left+1 == len(hull) or abs(cut[left]-cap) <= TOL:
            indices_out[k] = hull[left][2]
            upper_weight[k] = 0.
        else:
            indices_out[k] = (hull[left][2], hull[left+1][2])
            upper_weight[k] = (cap-cut[left])/(cut[left+1]-cut[left])
    return indices_out, upper_weight


def select(curves):
    """Shape [..., arm, policy, metric] -> [..., family, objective, arm, cap, endpoint]."""
    prefix = curves.shape[:-3]
    structure = (len(c.FAMILIES), len(OBJECTIVES), curves.shape[-3], len(c.CAPS))
    indices = np.empty((*prefix, *structure, 2), dtype=np.int16)
    upper = np.empty((*prefix, *structure), dtype=np.float64)
    for cohort_index in np.ndindex(prefix):
        for arm, curve in enumerate(curves[cohort_index]):
            for i, family in enumerate(c.FAMILIES.values()):
                for j, goal in enumerate(OBJECTIVES):
                    key = (*cohort_index, i, j, arm)
                    indices[key], upper[key] = choose(curve, family, goal)
    return indices, upper


def apply(curve, indices, upper):
    """Evaluate the chosen policy mixtures on calibration or another cohort."""
    if indices.ndim < 5:
        raise ValueError('Selection has family, objective, arm, cap and endpoints')
    if curve.shape[:-3] != indices.shape[:-5]:
        indices = np.broadcast_to(indices, (*curve.shape[:-3], *indices.shape[-5:]))
        upper = np.broadcast_to(upper, (*curve.shape[:-3], *upper.shape[-4:]))
    values = curve[..., None, None, :, None, :, :]
    low = np.take_along_axis(values, np.maximum(indices[..., 0],0)[..., None, None], axis=-2)[..., 0, :]
    high = np.take_along_axis(values, np.maximum(indices[..., 1],0)[..., None, None], axis=-2)[..., 0, :]
    return low+(high-low)*upper[..., None]
