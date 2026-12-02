"""Fit the Round 11 affine readout and Markov parameters on authenticated HMC data."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import minimize

from scripts import sit_bspc_round7_fit as source
from scripts import sit_bspc_round11_core as c

io = c.io
L2 = .001


def objective(theta, inputs, labels, sample_weights):
    slope = theta[:75].reshape(15,5)
    intercept = theta[75:]
    scores = inputs @ slope + intercept
    scores -= scores.max(axis=-1, keepdims=True)
    rows = np.arange(len(labels))
    correct = scores[rows, labels].copy()
    np.exp(scores, out=scores)
    denom = scores.sum(axis=-1, keepdims=True)
    loss = sample_weights @ (np.log(denom[:,0])-correct) + .5*L2*np.sum(slope**2)
    scores /= denom
    scores[rows, labels] -= 1.
    scores *= sample_weights[:,None]
    gradient = np.r_[(inputs.T @ scores + L2*slope).ravel(), scores.sum(axis=0)]
    return loss, gradient


def fit(evidence, out):
    binding = c.binding()
    probability, rows, labels = source.source_arrays(evidence)
    with np.load(evidence/'round4/source/index.npz', allow_pickle=False) as bank:
        prior, transition, stage_counts, transitions = c.markov_fit(labels, bank['epochs'], bank['sizes'])
    out.mkdir(parents=True, exist_ok=False)
    response = np.tile(labels, len(rows))
    weights = 1./np.sqrt(stage_counts[response])
    weights /= weights.sum()
    slopes, intercepts, audit = [], [], []
    for seed, probs in zip(c.r10.r5.SEEDS, probability):
        start = perf_counter()
        features = c.r10.centered_log(probs[rows]).reshape(-1,15).astype(np.float64)
        result = minimize(objective, np.zeros(80, dtype=np.float64), args=(features,response,weights),
                          jac=True, method='L-BFGS-B', options=dict(ftol=1e-10, gtol=1e-6, maxiter=300))
        max_gradient = np.abs(result.jac).max()
        io.require(result.success and np.isfinite(result.x).all() and max_gradient < 2e-5,
                   f'Converged HMC affine fit: {result.message}, gradient {max_gradient:g}')
        slopes.append(result.x[:75].reshape(15,5))
        intercepts.append(result.x[75:])
        audit.append(dict(seed=seed, loss=float(result.fun), max_gradient=float(max_gradient),
                          iterations=result.nit, evaluations=result.nfev, status=result.status, message=str(result.message)))
        print(f'Affine HMC seed {seed}: objective {result.fun:.7f}, {result.nit} iterations ({perf_counter()-start:.1f} s)', flush=True)
    pin = io.npz_atomic(out/'parameters.npz', prior=prior, transition=transition, slope=np.stack(slopes),
                        intercept=np.stack(intercepts))
    receipt = dict(binding, parameter_sha256=pin, models=audit, l2=L2, source_rows=len(labels),
                   source_layouts=[list(x) for x in c.r10.r7.LAYOUTS], scipy=scipy.__version__, numpy=np.__version__,
                   source_sha256=c.r10.r7.SOURCE, cache_sha256=c.r10.r6.CACHE,
                   stage_counts=stage_counts.tolist(), transition_counts=transitions.tolist(),
                   target_reads=0, fit_code_sha256=io.file_sha(Path(__file__)))
    print('ROUND11_FIT_SHA256='+io.json_atomic(out/'fit.json', receipt), flush=True)


def load(path, pin):
    receipt = io.json_checked(path/'fit.json', pin)
    io.require(receipt['protocol_sha256'] == c.PIN and receipt['core_sha256'] == c.binding()['core_sha256'] and
               receipt['target_reads'] == 0 and io.file_sha(path/'parameters.npz') == receipt['parameter_sha256'],
               'Verified HMC-only fit')
    with np.load(path/'parameters.npz', allow_pickle=False) as bank:
        return dict(bank)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('evidence','out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    fit(args.evidence, args.out)
