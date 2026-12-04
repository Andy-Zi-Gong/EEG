"""Score two-reference replication, directed errors and independently bootstrapped transport."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_score as r3_score
from scripts import sit_bspc_round4_score as summary
from scripts import sit_bspc_round6_core as c
from scripts import sit_bspc_round6_counts as count

io, r5, divide = c.io, c.r5, c.r4.divide


def load(root, role, pin):
    receipt = io.json_checked(root/f'{role}.json', pin)
    c.verify(receipt)
    path = root/f'{role}.npz'
    io.require(receipt['role'] == role and receipt['policies'] == r5.GAMMA.tolist() and
               io.file_sha(path) == receipt['counts_sha256'] and
               receipt['scored'] == [k for k,v in receipt['rows'].items() if 'exclusion' not in v], 'Sealed counts')
    with np.load(path, allow_pickle=False) as npz:
        arrays = dict(npz)
    io.require(all(len(v) == len(receipt['scored']) for v in arrays.values()), 'Matched recording rows')
    return receipt, arrays


def weights(n, rng):
    return rng.multinomial(n, np.full(n, 1/n), size=c.N_BOOT).astype(float)


def metric_arrays(arrays, name):
    return c.metrics({k: arrays[f'{name}_{k}'] for k in ('edges','types','classes','matches')})


def false_cut_match(curve, target):
    targets = np.full_like(curve[..., 0, :], target)
    return r5.match(curve, targets, 0)


def chosen(curves, interval, fraction):
    j = np.broadcast_to(np.maximum(0, interval), curves.shape[:-2])
    q = np.broadcast_to(fraction, curves.shape[:-2])[..., None]
    lower = np.take_along_axis(curves, j[..., None, None], axis=-2)[..., 0, :]
    upper = np.take_along_axis(curves, (j+1)[..., None, None], axis=-2)[..., 0, :]
    return np.where(interval[..., None] >= 0, (1-q)*lower+q*upper, np.nan)


def selection(index, mix):
    return [dict(index=int(j), lower_gamma=float(r5.GAMMA[j]) if j >= 0 else None,
                 upper_gamma=float(r5.GAMMA[j+1]) if j >= 0 else None, upper_probability=float(q))
            for j,q in zip(index, mix)]


def signed_calibration(root, pin, out):
    receipt, arrays = load(root, 'discovery', pin)
    values = metric_arrays(arrays, 'shared')[:, 0].mean(axis=-2)
    curve, _ = summary.draws(values, np.ones((1, len(values))))
    calibrations = [selection(*false_cut_match(curve, t)[1:]) for t in c.TARGETS]
    io.require(not out.exists(), 'Calibration is issued once')
    sha = io.json_atomic(out, r3_score.finite(dict(c.protocol(), fit_sha256=receipt['fit_sha256'],
        source_role='discovery', discovery_counts_sha256=pin, targets=c.TARGETS, matches=calibrations,
        calibration_ranges=np.stack((np.min(curve[..., 0], axis=-1), np.max(curve[..., 0], axis=-1)), axis=-1),
        code_sha256=io.file_sha(Path(__file__)))))
    print('CALIBRATION_SHA256='+sha, flush=True)


def compare(center, samples):
    return dict(rates=summary.summarize(center, samples),
                delta=summary.summarize(center[0]-center[1], samples[:, 0]-samples[:, 1]))


def nominal_table(arrays, name, ref, w):
    values = metric_arrays(arrays, name)[:, ref]
    io.require(np.all(np.isfinite(values[:, 0]) == np.isfinite(values[:, 1])), 'Identical arm denominators')
    x, b = summary.draws(values.mean(axis=-2), w)
    conditional = arrays[f'{name}_types'][:, ref].mean(axis=2)  # record, arm, direction, outcome
    totals = conditional.sum(axis=-1)
    length = len(conditional)
    pooled = 100*divide(conditional.sum(axis=0), totals.sum(axis=0)[..., None])
    denominator = (w @ totals.reshape(length, -1)).reshape(len(w), *totals.shape[1:])
    numerator = (w @ conditional.reshape(length,-1)).reshape(len(w), *conditional.shape[1:])
    sampled = 100*divide(numerator, denominator[..., None])
    return dict(compare(x,b), direction=dict(rates=summary.summarize(pooled, sampled),
                delta=summary.summarize(pooled[0]-pooled[1], sampled[:,0]-sampled[:,1]),
                support=totals[:,0].sum(axis=0).astype(int), recordings=(totals[:,0] > 0).sum(axis=0)),
                by_seed=summary.draws(values[:,0]-values[:,1], np.ones((1, len(values))))[0])


def within(curve, samples, target):
    point, ix, mix = false_cut_match(curve, target)
    draws, bix, _ = false_cut_match(samples, target)
    joint = (bix >= 0).all(axis=1)
    return dict(compare(np.where((ix >= 0).all(), point, np.nan), np.where(joint[:, None, None], draws, np.nan)),
                selection=selection(ix, mix), both_supported=float(joint.mean()),
                bracket_fraction=(bix >= 0).mean(axis=0))


def transport(curve, samples, boot_calibration, choices, target):
    _, indices, mixes = false_cut_match(boot_calibration, target)
    ix = np.asarray([item['index'] for item in choices])
    mix = np.asarray([item['upper_probability'] if item['upper_probability'] is not None else np.nan for item in choices])
    point = chosen(curve, ix, mix)
    fixed_draws = chosen(samples, ix, mix)
    draws = chosen(samples, indices, mixes)
    jointly = (indices >= 0).all(axis=1)
    return dict(compare(np.where((ix >= 0).all(), point, np.nan), np.where(jointly[:,None,None], draws, np.nan)),
                conditional_on_fixed_calibration=compare(np.where((ix >= 0).all(), point, np.nan),
                    np.where((ix >= 0).all(), fixed_draws, np.nan)),
                both_supported=float(jointly.mean()), bracket_fraction=(indices >= 0).mean(axis=0))


def count_support(arrays, ref):
    e = arrays['wave_edges'][:, ref, 0, 0]
    classes = arrays['wave_classes'][:, ref, 0, 0]
    known = int(classes.sum())
    return dict(epochs=known, stable=int(e[:,0].sum()), changes=int(e[:,2].sum()),
                recordings_with_changes=int((e[:,2] > 0).sum()), recordings_with_stable=int((e[:,0] > 0).sum()),
                classes=classes.sum(axis=(0,2)))


def evaluate(arrays, rng, calibrated=None, boot_calibration=None):
    n = len(arrays['wave_edges'])
    w = weights(n, rng)
    references, shared_boot = [], []
    for ref in range(arrays['wave_edges'].shape[1]):
        wave = nominal_table(arrays, 'wave', ref, w)
        nominal = nominal_table(arrays, 'nominal', ref, w)
        curve, boot = summary.draws(metric_arrays(arrays, 'shared')[:, ref].mean(axis=-2), w)
        panel = dict(n=n, support=count_support(arrays, ref), wave=wave, nominal=nominal,
                     curve=summary.summarize(curve, boot), matches=[])
        for i, target in enumerate(c.TARGETS):
            match = within(curve, boot, target)
            if calibrated is not None:
                match['transport'] = transport(curve, boot, boot_calibration, calibrated[i], target)
            panel['matches'].append(dict(target=target, **match))
        if 'experts_edges' in arrays:
            experts = metric_arrays(arrays, 'experts')[:, ref]
            panel['experts'] = summary.summarize(*summary.draws(experts, w))
        shared_boot.append(boot)
        references.append(panel)
    return references, shared_boot


def coverage(receipt):
    rows = receipt['rows']
    scored = [rows[k] for k in receipt['scored']]
    return dict(requested=len(rows), scored=len(scored), wave_admitted=sum('sha256' in row for row in rows.values()),
                lead_counts={lead: sum(row.get('lead') == lead for row in scored) for lead in c.LEADS},
                scored_full_cells=sum(row['n_full'] for row in scored),
                scored_grid_cells=sum(row['n_grid'] for row in scored),
                signal_cells=sum(row['n_wave'] for row in scored) if receipt['role'] == 'isruc' else None,
                exclusions={k:v['exclusion'] for k,v in rows.items() if 'exclusion' in v},
                unknown_rows=[sum(row[f'scorer{j}_unknown'] for row in scored) for j in (1,2)]
                             if receipt['role'] == 'isruc' else None)


def run(root, pins, cal_path, cal_pin, out):
    calibration = io.json_checked(cal_path, cal_pin)
    c.verify(calibration)
    io.require(calibration['discovery_counts_sha256'] == pins[0] and calibration['targets'] == list(c.TARGETS),
               'Independent discovery transport choices')
    results = {}
    rng = np.random.default_rng(c.BOOT_SEED)
    calibration_draws = None
    for role, pin in zip(count.ROLES, pins):
        receipt, arrays = load(root, role, pin)
        io.require(receipt['fit_sha256'] == calibration['fit_sha256'] and
            (role != 'isruc' or receipt['calibration_sha256'] == cal_pin), 'Frozen fit and pre-scoring calibration')
        reff, sampled = evaluate(arrays, rng, None if role == 'discovery' else calibration['matches'], calibration_draws)
        results[role] = dict(coverage=coverage(receipt), references=reff, prediction_sha256=receipt['prediction_sha256'],
                             counts_sha256=receipt['counts_sha256'], receipt_sha256=pin)
        if role == 'discovery':
            calibration_draws = sampled[0]
            io.require(r3_score.finite([item['selection'] for item in reff[0]['matches']]) == calibration['matches'],
                       'Sealed calibration equals retrospective discovery state')
        if role == 'isruc':
            ds = np.stack([r['wave']['delta'] for r in reff])
            results[role]['opposing_waveform_signs_replicated'] = bool((ds[:,0,2] < 0).all() and (ds[:,1,1] > 0).all())
            f4 = [receipt['rows'][name]['lead'] == 'F4-M1' for name in receipt['scored']]
            sensitivity = {k:v[f4] for k,v in arrays.items()}
            results[role]['f4_m1_only'] = evaluate(sensitivity, rng, calibration['matches'], calibration_draws)[0]
        print(f'{role}: {len(receipt["scored"])} scored PSGs, {len(reff)} reference panels', flush=True)
    io.require(not out.exists(), 'Preserve previous score')
    sha = io.json_atomic(out, r3_score.finite(dict(c.protocol(), n_draws=c.N_BOOT, bootstrap_seed=c.BOOT_SEED,
        calibration_sha256=cal_pin, fit_sha256=calibration['fit_sha256'], metrics=c.METRICS,
        directions=[c.STAGES[d//5]+'->'+c.STAGES[d%5] for d in c.DIRECTIONS], targets=c.TARGETS,
        gamma=r5.GAMMA, cohorts=results, code_sha256=io.file_sha(Path(__file__)))))
    print('ROUND6_SCORE_SHA256='+sha, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest='action', required=True)
    for action in ('calibrate', 'score'):
        a = s.add_parser(action)
        a.add_argument('--counts', type=Path, required=True)
        a.add_argument('--out', type=Path, required=True)
        a.add_argument('--discovery-sha256', required=True)
        if action == 'score':
            a.add_argument('--holdout-sha256', required=True)
            a.add_argument('--isruc-sha256', required=True)
            a.add_argument('--calibration', type=Path, required=True)
            a.add_argument('--calibration-sha256', required=True)
    args = p.parse_args()
    if args.action == 'calibrate':
        signed_calibration(args.counts, args.discovery_sha256, args.out)
    else:
        run(args.counts, (args.discovery_sha256, args.holdout_sha256, args.isruc_sha256),
            args.calibration, args.calibration_sha256, args.out)
