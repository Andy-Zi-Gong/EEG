"""Fixed-rule validation and common absolute BA floor sensitivity."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round10_score as s

io = s.io
ARMS = ('fitted_current', 'adjacent', 'displaced', 'smooth_a', 'smooth_d',
        'ema', 'hysteresis_current', 'hysteresis_a', 'hysteresis_d')


def fitted(row):
    if not row['available']:
        return None
    return (np.array([policy['index'] for policy in row['policies']]),
            np.array([policy['probability'] for policy in row['policies']]))


def add_delta(values, defaults):
    return np.concatenate((values, (values[..., 3]-defaults)[..., None]), axis=-1)


def summarize_fixed(values, weights):
    point, boot = s.stats.draws(values, weights)
    comparable = np.isfinite(boot[:,0]) & np.isfinite(boot[:,4])
    compliant = comparable & (boot[:,0] <= 18.+1e-8) & (boot[:,4] >= -2.-1e-8)
    return dict(estimates=s.pack(s.stats.summarize(point, boot)),
                joint_constraint_fraction=float(compliant.mean()) if comparable.any() else None,
                joint_constraint_point=bool(point[0]<=18.+1e-8 and point[4]>=-2.-1e-8) if comparable.any() else None)


def fixed_evaluation(policy_score, tensors, role, label, ref):
    arms = policy_score['panels'][label]['arms']
    weights = s.bootstrap_weights(len(tensors['adjacent']), s.BOOT_DEFAULT, 20261228)
    results = dict(transport={}, local={}, contrasts={}, seed={})
    cross = {key:[] for key in ARMS}
    subjects = policy_score['isruc_crossfit']['folds']
    for arm in ARMS:
        seeded = tensors[arm][:,ref]
        values = s.average(seeded,-2)
        default = s.c.default(arm)
        defaults = values[:, default, 3]
        results['transport'][arm] = []
        for row in arms[arm]['transport']:
            trial = add_delta(s.apply(values, fitted(row)), defaults)
            results['transport'][arm].append(dict(cap=row['calibration_cap'], mode=row['mode'],
                                                   **summarize_fixed(trial, weights)))
        seeds = s.average(seeded,0).transpose(1,0,2)
        results['seed'][arm] = dict(default=s.pack(seeds[:,default]), joint={})
        for mode in s.MODES:
            results['seed'][arm]['joint'][mode] = [s.pack(s.apply(curve, s.select(curve, s.c.ranges(arm,'normalized'),
                       18., s.ba_threshold(curve, arm, 'rel2'), 'min_miss', mode))) for curve in seeds]
        if role != 'isruc':
            continue
        results['local'][arm] = []
        for row in policy_score['isruc_crossfit']['arms'][arm]:
            values_out = np.full((len(values), len(s.c.METRICS)), np.nan)
            if row['covered'] == len(values):
                for fold in row['fold_choices']:
                    mask = np.asarray([value == fold['fold'] for value in subjects.values()])
                    values_out[mask] = s.apply(values[mask], fitted(fold['calibration']))
            cross[arm].append(values_out)
            outcome = summarize_fixed(add_delta(values_out, defaults), weights)
            results['local'][arm].append(dict(cap=row['calibration_cap'], mode=row['mode'],
                                               coverage=row['covered'], **outcome))
    if role == 'isruc':
        for a, b in (('adjacent', 'smooth_a'), ('adjacent', 'hysteresis_current'), ('adjacent', 'ema')):
            results['contrasts'][f'{a}-{b}'] = [s.pack(s.stats.summarize_record(x-y,weights)) for x,y in zip(cross[a],cross[b])]
    return results


def absolute_floor(arms, floor):
    weights = s.bootstrap_weights(len(arms['adjacent']),s.BOOT_MAIN,20261227)
    results = {}
    for arm, values in arms.items():
        if arm not in ARMS[:5]:
            continue
        indices = s.c.ranges(arm,'normalized')
        point, boot = s.stats.draws(values, weights)
        results[arm] = (np.stack([s.apply(point,s.select(point,indices,18.,floor,'min_miss',mode)) for mode in s.MODES]),
                        np.stack([np.stack([s.apply(row,s.select(row,indices,18.,floor,'min_miss',mode))
                                            for mode in s.MODES]) for row in boot]))
    return dict(ba_floor=floor, arms={arm:s.report_joint(p,b) for arm,(p,b) in results.items()},
                contrasts={f'{a}-{b}':s.report_joint(results[a][0]-results[b][0],results[a][1]-results[b][1])
                           for a,b in s.MAIN_CONTRASTS})


def run(args):
    policy = io.json_checked(args.score, args.score_sha256)
    io.require(policy['protocol_sha256']==s.c.PIN and not args.out.exists(), 'New fixed-policy validation')
    out = dict(s.c.binding(), score_sha256=args.score_sha256, panels={}, fixed_metrics=[*s.c.METRICS, 'ba_change'],
               validation_code_sha256=io.file_sha(Path(__file__)))
    for role in ('holdout', 'isruc'):
        receipt, tensors, pin = s.load(args.counts,role)
        io.require(pin == policy['input_counts'][role], 'Same policy counts')
        if role == 'isruc':
            io.require(receipt['scored'] == list(policy['isruc_crossfit']['folds']), 'Sorted subject IDs in the crossfit map')
        for ref,label in enumerate(s.PANELS[role]):
            values = {arm:s.average(array[:,ref],-2) for arm,array in tensors.items()}
            out['panels'][label] = dict(fixed=fixed_evaluation(policy,tensors,role,label,ref),
                                       absolute=absolute_floor(values,65. if ref==0 and role=='holdout' else 55.))
            print(f'{label}: common floor and fixed-policy validation',flush=True)
    print('ROUND10_VALIDATION_SHA256='+io.json_atomic(args.out,out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('score','counts','out'):
        parser.add_argument('--'+option,type=Path,required=True)
    parser.add_argument('--score-sha256',required=True)
    run(parser.parse_args())
