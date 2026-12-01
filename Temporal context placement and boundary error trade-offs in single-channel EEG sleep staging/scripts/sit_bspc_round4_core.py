"""Boundary definitions, precise reference-run strata and causal control policies."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import welch

from scripts import sit_bspc_round3_core as prior

LAGS = ((2, 1, 0), (4, 3, 0), (6, 5, 0), (8, 7, 0))
COMMON = tuple(range(9))
DIRECTIONS = tuple(code for code in range(25) if code % 6)
RUNS = ('2', '3', '4', '5', '6', '>=7', 'censored')
SMOOTH = np.linspace(0., 1., 51)
EDGES = ('stable', 'false', 'true', 'miss', 'predicted')
FIRST = ('new', 'old', 'other')
BANDS = prior.BANDS


def divide(n, d):
    return np.divide(n, d, out=np.full(np.broadcast(n,d).shape, np.nan), where=np.asarray(d) > 0)


def first_switches(axis, labels):
    t, a, b, _, direction, composition = prior.first_switches(axis, labels)
    length, censored = prior.run_lengths(labels)
    run = np.minimum(length[t-1]-2, 5)
    run[censored[t-1]] = 6
    return t, a, b, run, direction, composition


def physical_positions(ids, axis, lags):
    slots = axis[:,None]-np.asarray(lags)
    ix = np.searchsorted(ids, slots)
    if len(axis) and (ix.max() >= len(ids) or not np.array_equal(ids[ix], slots)):
        raise ValueError('indices must be physical and supported')
    return ix


def count_codes(codes, size):
    shape = codes.shape[:-1]
    offset = np.arange(np.prod(shape), dtype=np.int64).reshape(*shape, 1)*size
    return np.bincount((codes+offset).ravel(), minlength=int(np.prod(shape)*size)).reshape(*shape,size).astype(np.int32)


def stage_counts(axis, labels, models):
    y = labels[axis]
    known = y >= 0
    return count_codes(5*y[known].astype(int)+models[...,known], 25).reshape(*models.shape[:-1],5,5)


def switch_counts(axis, labels, models):
    t, a, b, run, direction, composition = first_switches(axis, labels)
    pos = np.searchsorted(axis, t)
    kind = prior.first_outcomes(models[...,pos], a, b)
    group = (run*25+direction)*5+composition
    counts = count_codes(group*3+kind, len(RUNS)*25*5*3).reshape(*models.shape[:-1],len(RUNS),25,5,3)
    return counts, (t, a, b, run, direction, composition), kind


def persistence(axis, labels, models, pair, anchors):
    t, old, new, _, _, _ = anchors
    r = np.searchsorted(axis, t-1)
    if not len(t):
        return np.zeros((models.shape[1],2,4),dtype=np.int32)
    take = (axis[r] == t-1)
    r = r[take]
    supported_old = old[take]
    p = models[list(pair)][:,:,r]
    use = (p == supported_old).all(axis=0)
    now = models[list(pair)][:,:,r+1]
    old_call = (now == supported_old) & use[None]
    correct = (now == new[take]) & use[None]
    # Count pair-selected subset, old and new outcomes, and all supported first switches.
    size = np.broadcast_to(use.sum(axis=-1), old_call.shape[:2])
    total = np.full_like(size, take.sum())
    return np.moveaxis(np.stack((size,old_call.sum(axis=-1),correct.sum(axis=-1),total),axis=-1), 0,1)


def edges(axis, labels, models):
    y = labels[axis]
    right = np.flatnonzero((np.diff(axis) == 1) & (y[:-1] >= 0) & (y[1:] >= 0))+1
    change = y[right] != y[right-1]
    cut = models[...,right] != models[...,right-1]
    true = int(change.sum())
    totals = np.stack((np.full(cut.shape[:-1],len(right)-true), cut[...,~change].sum(axis=-1),
                       np.full(cut.shape[:-1],true), true-cut[...,change].sum(axis=-1), cut.sum(axis=-1)),axis=-1)
    return totals.astype(np.int32), right, change


def signed_offsets(reference, prediction, tolerance, min_offset):
    if not len(reference) or not len(prediction):
        return np.empty(0, dtype=np.int64)
    if tolerance == 0:
        return np.zeros(len(np.intersect1d(reference,prediction,assume_unique=True)), dtype=np.int64)
    if min_offset:
        # The infeasible cost dominates the largest feasible sum, prioritizing cardinality.
        delta = prediction[None,:]-reference[:,None]
        cost = np.abs(delta)
        penalty = (min(len(reference),len(prediction))+1)*(tolerance+1)
        row, col = linear_sum_assignment(np.where(cost <= tolerance,cost,penalty))
        accepted = delta[row,col]
        return accepted[np.abs(accepted) <= tolerance]
    i = j = 0
    result = []
    r, p = reference.tolist(), prediction.tolist()
    while i < len(r) and j < len(p):
        d = p[j]-r[i]
        if d < -tolerance:
            j += 1
        elif d > tolerance:
            i += 1
        else:
            result.append(d)
            i += 1
            j += 1
    return np.asarray(result,dtype=np.int64)


def boundaries(axis, labels, models):
    totals, right, change = edges(axis,labels,models)
    result = np.zeros((*models.shape[:-1],2,3,2,5),dtype=np.int32)
    if not len(right):
        return totals, result
    blocks = np.split(np.arange(len(right)),np.flatnonzero(np.diff(axis[right]) != 1)+1)
    gold = labels[axis].astype(int)
    gold_code = 5*gold[right-1]+gold[right]
    for block in blocks:
        reference = right[block[change[block]]]
        if not len(reference):
            continue
        true_code = gold_code[block[change[block]]]
        for index in np.ndindex(models.shape[:-1]):
            y_hat = models[index].astype(int)
            support = right[block]
            pred_code = 5*y_hat[support-1]+y_hat[support]
            moving = pred_code % 6 != 0
            prediction, pred_code = support[moving], pred_code[moving]
            pairs = [(0,reference,prediction)]
            pairs += [(1, reference[true_code==d], prediction[pred_code==d]) for d in np.intersect1d(true_code,pred_code)]
            for typed, ref, pr in pairs:
                for tol in range(3):
                    d = signed_offsets(ref,pr,tol,False)
                    counts = np.bincount(d+2,minlength=5)
                    result[index+(typed,tol,0)] += counts
                    if tol:
                        d = signed_offsets(ref,pr,tol,True)
                        result[index+(typed,tol,1)] += np.bincount(d+2,minlength=5)
                    else:
                        result[index+(typed,tol,1)] += counts
    assert np.array_equal(result[...,0,0,0,:].sum(axis=-1),totals[...,2]-totals[...,3])
    assert np.array_equal(result[...,0,:].sum(axis=-1),result[...,1,:].sum(axis=-1))
    assert (result.sum(axis=-1) <= np.minimum(totals[...,2],totals[...,4])[...,None,None,None]).all()
    return totals, result


def dense_smoother(probabilities, ids, axis):
    rows = physical_positions(ids,axis,LAGS[0])
    x = probabilities[:,rows]
    p_t, p_past = x[:,:,2], x[:,:,:2].mean(axis=2)
    percent = [((1-alpha)*p_t+alpha*p_past).argmax(axis=-1) for alpha in SMOOTH]
    return np.asarray(percent,dtype=np.uint8)


def spectral_power(waves):
    parts = []
    for x in np.array_split(waves, max(1, (len(waves)+127)//128)):
        if not len(x):
            continue
        freq, psd = welch(x, fs=100,window='hann',nperseg=400,noverlap=200,detrend='constant',axis=-1,scaling='density')
        parts.append(np.stack([.25*psd[:,(freq>=a)&(freq<b)].sum(axis=1,dtype=np.float64)
                               for a,b in zip(BANDS,BANDS[1:])],axis=1)+1e-12)
    return np.concatenate(parts).astype(np.float32) if parts else np.empty((0,5),dtype=np.float32)


def distance_features(ids, powers, cos, at):
    ix = physical_positions(ids,at,(2,1,6,5,0))
    w = powers[ix].astype(float)
    absolute = np.log10(w)
    relative = w/w.sum(axis=-1,keepdims=True)
    log_distance = np.abs(absolute[:,:4]-absolute[:,4:])
    rel_distance = np.abs(relative[:,:4]-relative[:,4:])
    hellinger = np.sqrt(.5*np.square(np.sqrt(relative[:,:4])-np.sqrt(relative[:,4:])).sum(axis=-1,keepdims=True))
    spectral = np.concatenate((log_distance,rel_distance,hellinger),axis=-1)
    sd = spectral[:,:2].mean(axis=1)-spectral[:,2:].mean(axis=1)
    # Dot products of unit vectors in each frozen seed's common representation.
    z = cos[:,ix].astype(float)
    cosine = 1.-(z[:,:,:4]*z[:,:,4:]).sum(axis=-1)
    cd = (cosine[:,:,:2].mean(axis=2)-cosine[:,:,2:].mean(axis=2)).mean(axis=0)
    return np.column_stack((sd,cd))


def spectral_moments(features, anchors, kind, pair):
    _, _, _, run, direction, comp = anchors
    y = ((kind[pair[0]]==1).astype(float)-(kind[pair[1]]==1)).mean(axis=0)
    # Center within recording (this invocation), exact-duration category, direction, composition.
    group = (run*25+direction)*5+comp
    counts = np.bincount(group,minlength=len(RUNS)*25*5)
    center = features.copy()
    for j in range(features.shape[1]):
        sums = np.bincount(group,features[:,j],minlength=len(counts))
        center[:,j] -= sums[group]/counts[group]
    out = np.zeros((25,4,features.shape[1]),dtype=np.float64)
    for d in DIRECTIONS:
        use = (direction==d)
        out[d,0] = use.sum()
        out[d,1] = features[use].sum(axis=0)
        out[d,2] = np.square(center[use]).sum(axis=0)
        out[d,3] = y[use]@center[use]
    return out


def coverage(ids, old, new, labels, domains):
    axes = (np.arange(len(labels)), ids, old, new, *domains)
    t,a,b,_,_,_ = first_switches(axes[0],labels)
    stages = np.stack([np.bincount(labels[ax]+1,minlength=6) for ax in axes]).astype(np.int32)
    switches = np.stack([np.bincount((5*a+b)[np.isin(t,ax)],minlength=25) for ax in axes]).astype(np.int32)
    return stages, switches


def short_histories(labels, anchors):
    t, a, b, run, _, comp = anchors
    keep = (run<2)&(comp==0)
    slots = t[keep,None]-np.array((4,3,2,1))
    path = labels[slots]
    codes = np.where(path < 0, 3, np.where(path==a[keep,None],0,np.where(path==b[keep,None],1,2)))
    out = np.bincount(codes@np.array((64,16,4,1)),minlength=256).astype(np.int32)
    return out
