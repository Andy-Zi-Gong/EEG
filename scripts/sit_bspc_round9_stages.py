"""Score the frozen class-intercept choices on the stage classification task."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round8_core as c
from scripts import sit_bspc_round8_counts as count8
from scripts import sit_bspc_round8_score as score8

io = c.io
PLAN = Path('decisions/SIT_BSPC_round9_20261201.md')
PLAN_PIN = 'ec3726d0e54b6a4948f3be274a197c65f493cffa44447f5a5ef5b6a1d0081a22'
R8_SCORE = 'd281d2b273f9c8d80c2193dae479e53816570b31d27fcabc41e2884c2555e522'
R8_COUNTS = dict(discovery='5d19d9424303f53e5881363c96a2d809d27ea738d5c484934f0b2e07b5218790',
                 holdout='d4fe43de4ac3cacabf2c0222078c6db6f6128af78739f262481dae8d12425fbf',
                 isruc='7279179f1f21797c9e76da5a76cbb10b17f6174849a99dda4651a4767c45b151')
STAGES = c.r6.STAGES
METRICS = ('accuracy', 'ba', *(f'recall_{stage}' for stage in STAGES),
           *(f'predicted_{stage}' for stage in STAGES), 'largest_predicted_share')
BOOT_SEED = 20261226


def context():
    io.require(io.file_sha(PLAN) == PLAN_PIN, 'Locked analysis of selected operating points')
    return dict(protocol_sha256=PLAN_PIN, round8_score_sha256=R8_SCORE, code_sha256=io.file_sha(Path(__file__)))


def load_round8(root):
    context()
    score = io.json_checked(root/'score.json', R8_SCORE)
    c.verify(score)
    return score


def choices(panel, arm):
    for mode in ('within', 'transport'):
        if mode not in panel:
            continue
        selected = panel[mode]['chosen']
        for j, goal in enumerate(score8.frontier.OBJECTIVES):
            for k, cap in enumerate(c.r7.CAPS):
                endpoints = selected['indices'][j][arm][k]
                upper = selected['upper_probability'][j][arm][k]
                yield (mode, goal, cap), (*endpoints, upper), (j, k)


def endpoint_indices(panels):
    return [sorted({0} | {index for panel in panels for _, (low, high, _), _ in choices(panel, arm)
                         for index in (low, high) if index >= 0}) for arm in range(len(c.ARMS))]


def stage_metrics(counts):
    support = counts.sum(axis=-1)
    total = support.sum(axis=-1)
    hit = np.diagonal(counts, axis1=-2, axis2=-1)
    recall = c.r4.divide(hit, support)
    ba = c.r4.divide(np.nansum(recall, axis=-1), (support > 0).sum(axis=-1))
    acc = c.r4.divide(hit.sum(axis=-1), total)
    share = c.r4.divide(counts.sum(axis=-2), total[..., None])
    return 100*np.concatenate((acc[..., None], ba[..., None], recall, share, share.max(axis=-1)[..., None]), axis=-1)


def mix(metrics, ids, selection):
    low, high, probability = selection
    if low == high == -1:
        io.require(probability is None, 'Undefined choice')
        return np.full_like(metrics[:, 0], np.nan)
    io.require(0 <= probability <= 1, 'Mixture probability')
    left, right = metrics[:, ids.index(low)], metrics[:, ids.index(high)]
    return left+(right-left)*probability


def recount(args):
    role = args.role
    r8 = load_round8(args.round8)
    panels = r8['cohorts'][role]['panels']
    ids = endpoint_indices(panels)
    signed, prior = score8.load(args.round8/'counts', role, R8_COUNTS[role])
    root = args.round8/'predictions'/role
    pred = io.json_checked(root/'sealed.json', signed['prediction_sha256'])
    c.verify(pred)
    original = io.json_checked(args.round6/'counts'/f'{role}.json', signed['original_counts_sha256'])
    c.r6.verify(original)
    if role == 'isruc':
        wave = io.json_checked(args.round6/'predictions_isruc_final'/'sealed.json', c.R6_PRED[role])
        c.r6.verify(wave)
    else:
        stamps = io.json_checked(args.evidence/'round3'/role/'sealed.json', count8.mgh_pins[role])['rows']
        _, checksums, _, _ = io.catalog(args.raw, fetch=True)
    names = signed['scored']
    io.require(pred['role'] == original['role'] == role and names == original['scored'] and
               signed['fit_sha256'] == pred['fit_sha256'] == r8['fit_sha256'], 'Reference and fit bindings')

    def task(item):
        i, name = item
        row = pred['rows'][name]
        if role == 'isruc':
            references, audit = count8.r6counts.paired_isruc(args.raw, name, wave['rows'][name])
        else:
            reference, audit = count8.mgh.get_labels(args.raw, name, stamps[name], checksums)
            references = reference[None, :]
        io.require(references is not None and len(references) == len(panels) and
                   all(original['rows'][name][key] == value for key, value in audit.items()),
                   'Same decoded annotations as the reference count bank')
        io.require(io.file_sha(root/f'{name}.npz') == row['sha256'], 'Frozen Round 8 logits')
        axis, logits = count8.load_logits(root, name, row)
        matrices = []
        for arm, used in enumerate(ids):
            offsets = c.INTERCEPTS[used, None, None, :]
            calls = (logits[arm][None]+offsets).argmax(axis=-1).astype(np.uint8)
            by_reference = []
            for ref, labels in enumerate(references):
                matrix = c.r4.stage_counts(axis, labels, calls)
                expected = prior['classes'][i, ref, arm]
                np.testing.assert_array_equal(matrix[0], expected)
                np.testing.assert_array_equal(matrix.sum(axis=-1), np.broadcast_to(expected.sum(axis=-1), matrix.shape[:-1]))
                edge = c.r7.frontier_counts(axis, labels, calls)
                np.testing.assert_array_equal(edge, prior['frontier'][i, ref, arm, used])
                by_reference.append(matrix)
            matrices.append(np.stack(by_reference))
        return matrices

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        measured = list(pool.map(task, enumerate(names)))
    dest = args.out/role
    args.out.mkdir(parents=True, exist_ok=True)
    io.require(not dest.with_suffix('.json').exists() and not dest.with_suffix('.npz').exists(), 'Use a new output bank')
    arrays = {name: np.stack([row[i] for row in measured]) for i, name in enumerate(c.ARMS)}
    arrays_pin = io.npz_atomic(dest.with_suffix('.npz'), **arrays)
    report = dict(context(), role=role, scored=names, indices=ids, matrix_sha256=arrays_pin,
                  round8_counts_sha256=R8_COUNTS[role], round8_predictions_sha256=signed['prediction_sha256'])
    print(role.upper()+'_MATRIX_SHA256='+io.json_atomic(dest.with_suffix('.json'), report), flush=True)


def summarize_panel(panel, matrices, ids, weights):
    by_arm = [stage_metrics(counts).mean(axis=-2) for counts in matrices]
    default = np.stack([arm[:,0] for arm in by_arm], axis=1)
    stage_support = matrices[0][:,0,0].sum(axis=-1)
    share = 100*c.r4.divide(stage_support, stage_support.sum(axis=-1, keepdims=True))
    settings = {}
    for arm, metrics in enumerate(by_arm):
        for key, selection, (j, k) in choices(panel, arm):
            mode, _, _ = key
            rows = settings.setdefault(key, [])
            rate = panel[mode]['levels'][j][arm][k][0][0]
            rows.append(dict(arm=c.ARMS[arm], selection=selection, false_cut=rate,
                             per_psg=mix(metrics, ids[arm], selection)))
    report = dict(name=panel['name'], default=score8.s.summarize_record(default, weights),
                  stage_support=stage_support.sum(axis=0), stage_psgs=(stage_support > 0).sum(axis=0),
                  reference_share=score8.s.summarize_record(share, weights), settings=[])
    np.testing.assert_allclose(report['default'][:,0,0], np.asarray(panel['nominal']['levels'])[:,7,0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(report['default'][:,1,0], np.asarray(panel['nominal']['levels'])[:,6,0], rtol=0, atol=1e-10)
    io.require(int(stage_support.sum()) == panel['nominal']['cells'], 'Same reference epoch count')
    for (mode, goal, cap), rows in settings.items():
        selected = np.stack([row.pop('per_psg') for row in rows], axis=1)
        arms = score8.s.summarize_record(np.concatenate((selected, selected-default), axis=1), weights)
        for arm, row in enumerate(rows):
            row['metrics'] = arms[arm]
            row['delta_default'] = arms[arm+len(c.ARMS)]
        deltas = score8.s.summarize_record(np.stack([selected[:,a]-selected[:,b] for a,b in c.CONTRASTS.values()], axis=1), weights)
        report['settings'].append(dict(mode=mode, objective=goal, cap=cap, arms=rows,
                                       contrasts=dict(zip(c.CONTRASTS, deltas))))
    idx = score8.NOMINAL_METRICS.index('correct_pair')
    report['fitted_minus_raw_correct_pair'] = panel['nominal']['contrasts']['fitted_minus_raw'][idx]
    return report


def summarize(args):
    score = load_round8(args.round8)
    rng = np.random.default_rng(BOOT_SEED)
    results, pins = {}, {}
    for role in c.ROLES:
        panels = score['cohorts'][role]['panels']
        fit = args.counts/role
        receipt = fit.with_suffix('.json')
        pins[role] = io.file_sha(receipt)
        count = io.json_checked(receipt, pins[role])
        old = io.json_checked(args.round8/'counts'/f'{role}.json', R8_COUNTS[role])
        io.require(all(count[k] == v for k, v in context().items()) and count['role'] == role and
                   count['scored'] == old['scored'] and count['indices'] == endpoint_indices(panels) and
                   count['round8_counts_sha256'] == R8_COUNTS[role] and
                   count['round8_predictions_sha256'] == old['prediction_sha256'] and
                   count['matrix_sha256'] == io.file_sha(fit.with_suffix('.npz')), 'Verified stage matrices')
        with np.load(fit.with_suffix('.npz'), allow_pickle=False) as bank:
            arrays = [bank[arm] for arm in c.ARMS]
        n = len(count['scored'])
        for a, used in zip(arrays, count['indices']):
            io.require(a.shape == (n,len(panels),len(used),len(c.r5.SEEDS),5,5) and
                       a.dtype == np.int32 and (a >= 0).all(), 'Stage count axes')
        weights = score8.draw_weights(n, rng)
        results[role] = [summarize_panel(panel, [a[:,i] for a in arrays], count['indices'], weights)
                         for i, panel in enumerate(panels)]
    io.require(not args.out.exists(), 'Write a new score file')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(context(), counts_receipts=pins, metrics=METRICS, stages=STAGES, seed=BOOT_SEED,
                  bootstrap=c.r7.BOOTSTRAP, cohorts=results)
    pin = io.json_atomic(args.out, score8.r3.finite(report))
    print('STAGE_SCORE_SHA256='+pin, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    count = subparsers.add_parser('count')
    count.add_argument('--role', choices=c.ROLES, required=True)
    count.add_argument('--workers', type=int, choices=range(1,7), default=3)
    for key in ('round8', 'round6', 'evidence', 'raw', 'out'):
        count.add_argument('--'+key, type=Path, required=True)
    score = subparsers.add_parser('score')
    for key in ('round8', 'counts', 'out'):
        score.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    (recount if args.command == 'count' else summarize)(args)
