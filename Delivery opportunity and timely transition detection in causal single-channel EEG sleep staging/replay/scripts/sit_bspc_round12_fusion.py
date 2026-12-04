"""Fit and count evidence-conditioned fusion on the issued BSPC support."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit, softmax

from scripts import sit_bspc_round7_fit as source
from scripts import sit_bspc_round10_counts as inputs
from scripts import sit_bspc_round11_core as r11

r10, io = r11.r10, r11.io
PLAN = Path('decisions/SIT_BSPC_round12_adaptive_fusion_20261203.md')
PLAN_SHA = '40fd6bf85261b649ea0cfee5481f7b84a9fbdee4b676f12883e7af482cbc97ca'
ORIGINAL_SCORE = '50e73da3c0551271cd4e7d2c325a8ed89b4baf4d120e58c3a69856d348c9b9e9'
ISRUC_SCORE_STREAM = 'c6d8ea526ab7018c988eb70840d27ec6a827abacfb57d67061cadb621b341661'
LAYOUTS = {'a': (2, 1, 0), 'd': (6, 5, 0)}
ARMS = tuple(f'{mode}_{layout}' for layout in LAYOUTS for mode in ('adaptive', 'static'))
MODES = ('adaptive', 'static')
L2 = .001


def binding():
    io.require(io.file_sha(PLAN) == PLAN_SHA, 'Frozen fusion experiment protocol')
    return dict(protocol_sha256=PLAN_SHA, fusion_code_sha256=io.file_sha(Path(__file__)),
                seeds=list(r10.r5.SEEDS), original_score_sha256=ORIGINAL_SCORE)


def predictors(slots, context_logits):
    """Each row uses only the two selected historical cells and current cell."""
    current = slots[..., -1, :].astype(np.float64)
    context = softmax(context_logits.astype(np.float64), axis=-1)
    historical_stage = np.argmax(slots[..., :2, :].mean(axis=-2, dtype=np.float64), axis=-1)
    current_top = current.max(axis=-1)
    gap = current_top - np.take_along_axis(current, historical_stage[..., None], axis=-1)[..., 0]
    margin_current = current_top - np.partition(current, -2, axis=-1)[..., -2]
    margin_context = context.max(axis=-1) - np.partition(context, -2, axis=-1)[..., -2]
    design = np.stack((np.ones_like(gap), margin_current - margin_context, gap), axis=-1)
    return current, context, design


def blend(current, context, design, coefficients):
    weight = expit(np.sum(design * coefficients, axis=-1))
    return weight[..., None] * current + (1. - weight[..., None]) * context, weight


def objective(theta, design, prob_current, prob_context, weights):
    weight = expit(design @ theta)
    difference = prob_current - prob_context
    correct = np.maximum(prob_context + weight * difference, 1e-30)
    derivative = -weights * difference / correct * weight * (1. - weight)
    return -(weights @ np.log(correct)) + .5 * L2 * (theta @ theta), design.T @ derivative + L2 * theta


def optimize(design, current, context, weights, mode):
    dim = 1 if mode == 'static' else 3
    x = np.ascontiguousarray(design[:, :dim])
    bounds = [(-6., 6.), *[(0., 8.)] * (dim-1)]
    fit = minimize(objective, np.zeros(dim), args=(x, current, context, weights), jac=True,
                   method='L-BFGS-B', bounds=bounds,
                   options=dict(maxiter=300, ftol=1e-12, gtol=1e-8))
    low, high = np.asarray(bounds).T
    projected = np.max(np.abs(fit.x - np.clip(fit.x-fit.jac, low, high)))
    io.require(fit.success and np.isfinite(fit.fun) and projected < 2e-6,
               f'Complete {mode} optimization: {fit.message}, projected gradient {projected:g}')
    result = np.pad(fit.x, (0, 3-dim))
    diagnostics = dict(parameters=result.tolist(), objective=float(fit.fun),
                       projected_gradient=float(projected), iterations=int(fit.nit),
                       mean_current_weight=float(expit(design @ result).mean()))
    return result, diagnostics


def fit_source(evidence, out):
    provenance = binding()
    io.require(not out.exists(), 'New source fit directory required')
    heads = source.load(evidence/'round7/fit', r10.previous.PREVIOUS_FIT)
    probabilities, rows, labels = source.source_arrays(evidence)
    stage_counts = np.bincount(labels, minlength=5)
    targets = np.tile(labels, rows.shape[0])
    weights = 1. / np.sqrt(stage_counts[targets])
    weights /= weights.sum()
    diagnostics, coefficients = {}, {mode: [] for mode in MODES}
    for seed, probability in zip(r10.r5.SEEDS, probabilities):
        slots = probability[rows].reshape(-1, 3, 5)
        logits = r10.r5.logits(slots, heads[seed])
        current, context, design = predictors(slots, logits)
        correct = np.arange(len(targets)), targets
        diagnostics[str(seed)] = {}
        for mode in MODES:
            theta, meta = optimize(design, current[correct], context[correct], weights, mode)
            coefficients[mode].append(theta)
            diagnostics[str(seed)][mode] = meta
            print(f'HMC {seed} {mode}: {theta.tolist()}, objective={meta["objective"]:.8f}', flush=True)
        io.require(diagnostics[str(seed)]['adaptive']['objective'] <=
                   diagnostics[str(seed)]['static']['objective'] + 1e-10, 'Nested fit objective')
    out.mkdir(parents=True, exist_ok=False)
    digest = io.npz_atomic(out/'parameters.npz', **{k: np.stack(v) for k, v in coefficients.items()})
    receipt = dict(provenance, parameter_sha256=digest, annotated_target_reads=0,
                   mlp_fit_sha256=r10.previous.PREVIOUS_FIT, hmc_posterior_sha256=r10.r6.CACHE,
                   hmc_index_sha256=r10.r7.SOURCE, source_rows=len(labels),
                   stage_counts=stage_counts.tolist(), source_layouts=r10.r7.LAYOUTS,
                   numpy=np.__version__, scipy=scipy.__version__, models=diagnostics)
    print('Fit SHA256', io.json_atomic(out/'fit.json', receipt), flush=True)


def load_fit(out):
    receipt = io.json_checked(out/'fit.json')
    io.require(all(receipt[k] == val for k, val in binding().items()) and
               receipt['annotated_target_reads'] == 0 and
               receipt['mlp_fit_sha256'] == r10.previous.PREVIOUS_FIT and
               io.file_sha(out/'parameters.npz') == receipt['parameter_sha256'], 'Checked frozen gate fit')
    with np.load(out/'parameters.npz', allow_pickle=False) as f:
        parameters = dict(f)
    for mode in MODES:
        theta = parameters[mode]
        io.require(theta.shape == (len(r10.r5.SEEDS), 3) and np.isfinite(theta).all(), 'Finite gate parameters')
        if mode == 'static':
            io.require(np.all(theta[:, 1:] == 0.), 'Static mixture has one free parameter')
    return parameters, io.file_sha(out/'fit.json')


def original_bank(evidence, role):
    directory = evidence/'round11'
    result = io.json_checked(directory/'score.json', ORIGINAL_SCORE)
    stem = directory/'counts'/role
    receipt = io.json_checked(stem.with_suffix('.json'), result['input_counts'][role])
    path = stem.with_suffix('.npz')
    io.require(receipt['role'] == role and receipt['columns'] == list(r11.COLUMNS) and
               io.file_sha(path) == receipt['bank_sha256'], 'Authenticated Round 11 comparator bank')
    return path, receipt, result['input_counts'][role]


def counts(contexts, scores):
    calls = r10.intercepts(r10.normalize(scores), r11.OFFSETS)
    return np.stack([r11.count(context, calls) for context in contexts])


def count_subject(cohort, index_name, coefficients, control_a, control_d, support):
    index, name = index_name
    refs, ids, axis, probability, logits = cohort.one(name)
    contexts = tuple(r11.contexts(axis, refs))
    np.testing.assert_array_equal(np.stack([c[-1] for c in contexts]), support[index])
    result = {}
    summaries = []
    for (layout, lags), raw, archived in zip(LAYOUTS.items(), logits[2:], (control_a, control_d)):
        np.testing.assert_array_equal(counts(contexts, raw), archived[index])
        current, context, design = predictors(r10.slots(ids, axis, probability, lags), raw)
        for mode in MODES:
            posterior, weight = blend(current, context, design, coefficients[mode][:, None, :])
            measured = counts(contexts, np.log(posterior.clip(1e-30)))
            io.require(0 <= measured.min() and measured.max() <= np.iinfo(np.uint16).max and
                       np.array_equal(measured[..., [0, 2]], archived[index][..., [0, 2]]) and
                       (measured[..., 3] + measured[..., 5] <= measured[..., 2]).all(),
                       'Identical edge supports and valid outcomes')
            result[f'{mode}_{layout}'] = measured.astype(np.uint16)
            if mode == 'adaptive':
                by_reference = []
                for base, _, _ in contexts:
                    right, _, _, change, _, _ = base
                    masks = (~change, change)
                    by_reference.append(np.stack([weight[:, right[m]].mean(axis=-1) if m.any()
                                                  else np.full(weight.shape[0], np.nan) for m in masks], axis=-1))
                summaries.append(np.stack(by_reference))
    result['weights_by_edge'] = np.stack(summaries)
    return result


def count_role(args):
    provenance = binding()
    coefficients, fit_sha = load_fit(args.fit)
    old_path, receipt, old_sha = original_bank(args.evidence, args.role)
    args.isruc_prediction = args.evidence/'round10/isruc_prediction'
    args.isruc_sha256 = ISRUC_SCORE_STREAM
    cohort = inputs.Cohort(args)
    io.require(cohort.names == receipt['scored'], 'Same scored PSGs as submission baseline')
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out/args.role
    io.require(not stem.with_suffix('.json').exists() and not stem.with_suffix('.npz').exists(), 'New count paths')
    with np.load(old_path, allow_pickle=False) as f:
        controls = f['adjacent'], f['displaced'], f['support']
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = pool.map(lambda task: count_subject(cohort, task, coefficients, *controls), enumerate(cohort.names))
        for i, row in enumerate(jobs, 1):
            rows.append(row)
            if i % 32 == 0 or i == len(cohort.names):
                print(f'{args.role}: {i}/{len(cohort.names)} PSGs with matched original MLP counts', flush=True)
    digest = io.npz_atomic(stem.with_suffix('.npz'), **{k: np.stack([row[k] for row in rows]) for k in rows[0]},
                           support=controls[-1])
    print(args.role, 'count SHA256', io.json_atomic(stem.with_suffix('.json'), dict(
        provenance, **inputs.audit(cohort), fit_sha256=fit_sha, r11_count_sha256=old_sha,
        bank_sha256=digest, arms=ARMS, columns=r11.COLUMNS)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='stage', required=True)
    fit = subparsers.add_parser('fit')
    fit.add_argument('--evidence', type=Path, required=True)
    fit.add_argument('--out', type=Path, required=True)
    tally = subparsers.add_parser('count')
    inputs.cli(tally)
    tally.add_argument('--fit', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'fit':
        fit_source(args.evidence, args.out)
    else:
        count_role(args)


if __name__ == '__main__':
    main()
