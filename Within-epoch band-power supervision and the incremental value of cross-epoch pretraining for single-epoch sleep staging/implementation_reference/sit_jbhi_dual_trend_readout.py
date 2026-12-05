"""Source-block readouts and a support-only guard; no query-label API."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax

from scripts import sit_jbhi_trend_local_calibration as cal

HIST_MODES = ('NONE', 'JOINT', 'ANCHOR40', 'GUARD')
ROBUST_MODES = ('NONE', 'ANCHOR40', 'GUARD')


@dataclass(frozen=True)
class Candidate:
    mix: float
    balanced: bool = False
    strength: int = 0

    @property
    def label(self):
        if self.mix == 1.:
            return 'native'
        return '{}__{}__{}'.format('mix50' if self.mix else 'ridge', 'balanced' if self.balanced else 'equal',
                                   ('1', 'n_div_32', 'n_div_4')[self.strength])

    def blend(self, linear, native_probability):
        if not self.mix:
            return linear
        if native_probability.shape != linear.shape:
            raise ValueError('native probabilities match ridge shape')
        return (1-self.mix)*linear+self.mix*native_probability


def ridge_candidate(x, y, candidate):
    n, k = len(y), cal.N_CLASSES
    if x.ndim != 2 or len(x) != n or not np.isfinite(x).all():
        raise ValueError('finite source array required')
    Y = cal._onehot(y)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd < 1e-12, 1., sd)
    if candidate.mix == 1.:
        return cal.Source(np.zeros((x.shape[1], k)), np.zeros(k), mu, sd)
    if candidate == Candidate(0.):
        return cal.fit_source(x, y)
    z = (x-mu)/sd
    if candidate.balanced:
        count = np.bincount(y, minlength=k)
        w = n / (np.count_nonzero(count)*count[y])
    else:
        w = np.ones(n)
    zm = np.average(z, weights=w, axis=0)
    ym = np.average(Y, weights=w, axis=0)
    s = np.sqrt(w[:, None])
    a, b = (z-zm)*s, (Y-ym)*s
    lam = (1., n/32., n/4.)[candidate.strength]
    if n < a.shape[1]:
        W = a.T @ cal._solve(a @ a.T + lam*np.eye(n), b)
    else:
        W = cal._solve(a.T @ a + lam*np.eye(a.shape[1]), a.T @ b)
    return cal.Source(W, ym-zm@W, mu, sd)


def validation_ba(y, p):
    count = np.bincount(y, minlength=cal.N_CLASSES)
    correct = np.bincount(y[p == y], minlength=cal.N_CLASSES)
    keep = count > 0
    return float(np.mean(correct[keep]/count[keep]))


def source_select(x, y, native_logits=None):
    """All folds, targets and selection are entirely inside the source night."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    n = len(y)
    if n < 3 or len(x) != n:
        raise ValueError('at least three aligned source rows')
    native = None if native_logits is None else softmax(native_logits.astype(np.float64), axis=-1)
    if native is not None and (native.shape != (n, cal.N_CLASSES) or not np.isfinite(native).all()):
        raise ValueError('finite source native logits')
    rows = np.arange(n)
    ridges = [(balanced, strength) for balanced in (False, True) for strength in range(3)]
    grid = [Candidate(0., *v) for v in ridges]
    if native is not None:
        grid = [Candidate(1.)]+grid+[Candidate(.5, *v) for v in ridges]
    predictions = {c: np.empty(n, dtype=np.int64) for c in grid}
    for valid in np.array_split(rows, 3):
        keep = (rows < valid[0]) | (rows > valid[-1])
        if native is not None:
            predictions[grid[0]][valid] = native[valid].argmax(-1)
        for balanced, strength in ridges:
            c = Candidate(0., balanced, strength)
            s = ridge_candidate(x[keep], y[keep], c)
            l = s.standardize(x[valid]) @ s.W + s.b
            predictions[c][valid] = l.argmax(-1)
            if native is not None:
                mix = Candidate(.5, balanced, strength)
                predictions[mix][valid] = mix.blend(l, native[valid]).argmax(-1)
    scores = {c: validation_ba(y, predictions[c]) for c in grid}
    pick = max(grid, key=scores.__getitem__)
    return ridge_candidate(x, y, pick), pick, scores[pick]


class HistoricalPrefix:
    """Reuse the frozen prefix's ridge factor for each appended branch."""
    def __init__(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        Y = cal._onehot(y)
        self.mu, self.sd = x.mean(axis=0), x.std(axis=0)
        self.sd = np.where(self.sd < 1e-12, 1., self.sd)
        z = (x-self.mu)/self.sd
        self.zm, self.ym = z.mean(axis=0), Y.mean(axis=0)
        self.A, self.R = z-self.zm, Y-self.ym
        n, d = self.A.shape
        self.dual = n < d
        cov = self.A @ self.A.T if self.dual else self.A.T @ self.A
        cov.flat[::len(cov)+1] += cal.LAM
        self.factor = cho_factor(cov, lower=True, check_finite=False)
        if self.dual:
            self.alpha = self.solve(self.R)
            W = self.A.T @ self.alpha
        else:
            W = self.solve(self.A.T @ self.R)
        self.base = cal.Source(W, self.ym-self.zm@W, self.mu, self.sd)

    def solve(self, r):
        return cho_solve(self.factor, r, check_finite=False)

    def append(self, x):
        x = np.asarray(x, dtype=np.float64)
        mu, sd = x.mean(axis=0), x.std(axis=0)
        sd = np.where(sd < 1e-12, 1., sd)
        z = (x-mu)/sd
        zm = z.mean(axis=0)
        B = z-zm
        if self.dual:
            H = self.solve(B)
            t = cal._solve(np.eye(B.shape[1])+B.T@H, B.T@self.alpha)
            alpha = self.alpha-H@t
            W = np.vstack((self.A.T@alpha, B.T@alpha))
        else:
            cross = self.A.T@B
            H = self.solve(cross)
            wb = cal._solve(B.T@B-cross.T@H+cal.LAM*np.eye(B.shape[1]), B.T@(self.R-self.A@self.base.W))
            W = np.vstack((self.base.W-H@wb, wb))
        return cal.Source(W, self.ym-np.r_[self.zm, zm]@W, np.r_[self.mu, mu], np.r_[self.sd, sd])


def _kgram(kernel, n_penalty):
    return kernel / cal.LAM + n_penalty*np.eye(len(kernel)) + n_penalty/cal.ANCHOR


def _gram(z, n_penalty):
    return _kgram(z @ z.T, n_penalty)


def anchored(z, residual):
    n = len(z)
    coef = cal._solve(_gram(z, n), residual)
    return z.T @ coef / cal.LAM, coef.sum(axis=0)*n/cal.ANCHOR


def loo_increments(kernel, residual):
    """Exact leave-one-out prediction with fold-sized regularization n-1."""
    n = len(kernel)
    if n < 2 or kernel.shape != (n, n) or residual.shape != (n, cal.N_CLASSES):
        raise ValueError('leave-one-out support dimensions')
    solved = cal._solve(_kgram(kernel, n-1), np.column_stack((residual, np.eye(n))))
    return residual - solved[:, :cal.N_CLASSES]/np.diag(solved[:, cal.N_CLASSES:])[:, None]


def support_guard(kernel, y, residual):
    """Conservative shrinkage of one fixed anchored direction, not a CI."""
    n = len(y)
    count = np.bincount(y, minlength=cal.N_CLASSES)
    n_present = np.count_nonzero(count)
    if n < 5 or n_present < 2:
        return 0.
    increment = loo_increments(kernel, residual)
    w = 1./(n_present*count[y])
    a = (residual*increment).sum(axis=-1)
    g = w@a
    h = w@(increment*increment).sum(axis=-1)
    neff = 1/(w@w)
    se = np.sqrt((w@((a-g)**2))/max(1., neff-1))
    return float(np.clip((g-se)/max(h, 1e-12), 0., 1.)*n/(n+10))


def support_predict(source, target, logits, support, y, query, historic):
    """The only target truth provided is the explicit support vector."""
    z, q = target[support], target[query]
    r = cal._onehot(y)-logits[support]
    base = logits[query]
    if historic:
        shifts = cal.changes(z, y, source.W, source.b)
        pred = cal.predict_on(q, base, shifts)
        out = {k: pred[k] for k in ('NONE', 'JOINT', 'ANCHOR40')}
        dw, db = shifts['ANCHOR40']
    else:
        dw, db = anchored(z, r)
        out = dict(NONE=base.argmax(-1), ANCHOR40=(base + q@dw + db).argmax(-1))
    a = support_guard(z@z.T, y, r)
    out['GUARD'] = out['NONE'].copy() if a == 0. else (base+a*(q@dw+db)).argmax(-1)
    return out, a


def kernel_predict(logits, cross, support, support_cols, y, query):
    """The same historical ridge updates in support-space coordinates."""
    k = cross[np.ix_(support, support_cols)]
    q = cross[np.ix_(query, support_cols)]
    n = len(k)
    base, res = logits[query], cal._onehot(y)-logits[support]
    rm, km = res.mean(axis=0), k.mean(axis=0)
    Kc = k-km-km[:, None]+km.mean()
    Qc = q-km-q.mean(axis=1, keepdims=True)+km.mean()
    jt = Qc @ cal._solve(Kc/cal.LAM+n*np.eye(n), res-rm)/cal.LAM + rm
    coef = cal._solve(_kgram(k, n), res)
    delta = q @ coef/cal.LAM + coef.sum(axis=0)*n/cal.ANCHOR
    w = support_guard(k, y, res)
    out = dict(NONE=base.argmax(-1), JOINT=(base+jt).argmax(-1), ANCHOR40=(base+delta).argmax(-1))
    out['GUARD'] = out['NONE'].copy() if w == 0. else (base+w*delta).argmax(-1)
    return out, w
