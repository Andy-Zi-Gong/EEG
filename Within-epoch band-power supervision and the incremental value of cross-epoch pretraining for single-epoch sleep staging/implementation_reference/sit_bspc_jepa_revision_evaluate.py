"""Evaluate the seven added native units on the archived, paired target grids."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import sit_bspc_jepa_revision_train as train
from scripts import sit_bspc_jepa_score_followup as followup

fe, ev, cx, stats = followup.fe, followup.ev, followup.cx, followup.stats
need, sha = fe.need, fe.sha
ENDPOINT = train.ENDPOINT
ARMS = (*fe.ARMS, ENDPOINT)
CONTRASTS = {k: (*coefficients.tolist(), 0) for k, coefficients in fe.CONTRASTS.items()}
CONTRASTS.update(E_with_P=(0, -1, 0, 0, 1), B_minus_E=(0, 0, 0, 1, -1))
GROUPS = ('gx36m', 'sc29', 'wearanize')


def read_unit(work, seed, arm):
    path = work/f'seed_{seed}'/arm/'complete.json'
    pin = sha(path)
    unit = train.v.read_new_json(path, pin)
    identity = unit['identity']
    need((unit['seed'], unit['arm'], unit['updates']) == (seed, arm, train.parent.STEPS)
         and identity['runner_sha256'] == sha(Path(train.__file__))
         and identity['protocol_sha256'] == sha(train.PROTOCOL)
         and identity['parent_runner_sha256'] == sha(Path(train.parent.__file__))
         and unit['best']['step'] == train.parent.best_row(unit['validation'])['step']
         and unit['terminal']['step'] == train.parent.STEPS, 'verified revision unit')
    return unit, pin


def unit_identity(unit, receipt_pin, checkpoint):
    info = ev.identity('sit', receipt_pin)
    info.update(family='native_factorial_revision_unit', arms=[unit['arm']], seeds=[unit['seed']], checkpoint=checkpoint)
    info['code'].update({Path(p).name: sha(Path(p)) for p in (__file__, train.__file__, fe.cache.__file__)})
    return info


def load_model(work, unit, artifact, device):
    arm, seed = unit['arm'], unit['seed']
    path = work/f'seed_{seed}'/arm/artifact['name']
    need(artifact['name'] in ('best.pt', 'terminal.pt') and sha(path) == artifact['weights_sha256'], 'checkpoint digest')
    state = train.sb._torch_load(str(path))
    need((state['schema'], state['arm'], state['seed'], state['updates']) ==
         (train.parent.SCHEMA, arm, seed, artifact['step']), 'checkpoint identity')
    config = train.sb.b.encoder_config(train.config(seed, device))
    frozen = train.parent.native.frozen.encoder(state, config, artifact['encoder_sha256'], device,
                                               field='encoder_state_dict')
    need(frozen.norm_hash == train.mh.NORMALIZER_SHA, 'same FIT16 scaling')
    return {(arm, seed): train.parent.native.SITEncoder(frozen)}, {
        f'{arm}:{seed}': dict(weights_sha256=artifact['weights_sha256'], encoder_sha256=artifact['encoder_sha256'],
                             normalizer_sha256=frozen.norm_hash, step=artifact['step'])}


def get_folder(work, unit, receipt_pin, checkpoint, cohort):
    label = unit[checkpoint]['name'].removesuffix('.pt')
    folder = work/'matched_units'/f'seed_{unit["seed"]}'/unit['arm']/label/cohort
    return folder, unit_identity(unit, receipt_pin, label)


def evaluate_unit(work, seed, arm, device, points, groups):
    unit, receipt_pin = read_unit(work, seed, arm)
    evaluated = set()
    for checkpoint in points:
        artifact = unit[checkpoint]
        if artifact['name'] in evaluated:
            continue
        evaluated.add(artifact['name'])
        units, pins = load_model(work, unit, artifact, device)
        encode = fe.cache.encoder(work, device, pins)
        for cohort in groups:
            folder, info = get_folder(work, unit, receipt_pin, checkpoint, cohort)
            if (folder/'evaluation'/'verify.json').exists():
                confirmed_counts(folder, info, cohort)
                continue
            anchors = cx.archived_counts(cohort) if cohort != 'wearanize' else None
            with patch.object(ev, 'SEEDS', (seed,)), patch.object(cx, 'SEEDS', (seed,)), patch.object(ev.oa, 'SEEDS', (seed,)), \
                 patch.object(cx, 'archived_counts', return_value=anchors), patch.object(ev, 'encode', encode):
                if cohort == 'wearanize':
                    pin = ev.predict_oa(folder, info, units, pins, device)
                    ev.score_oa(folder, info, pin)
                    ev.score_oa(folder, info, pin, verify=True)
                else:
                    pin = ev.predict_crossnight(folder, cohort, info, units, pins, device)
                    ev.score_crossnight(folder, cohort, info, pin)
                    ev.score_crossnight(folder, cohort, info, pin, verify=True)
            confirmed_counts(folder, info, cohort)
            print(f'[{seed}/{arm}/{artifact["name"]}/{cohort}] prediction and exact recount verified', flush=True)
        del units
    if device.type == 'cuda':
        used = torch.cuda.max_memory_reserved(device) / (1024**2)
        print(f'[{seed}/{arm}] maximum reserved GPU memory: {used:.0f} MiB', flush=True)
        torch.cuda.empty_cache()


def confirmed_counts(folder, info, cohort):
    evaluation = folder/'evaluation'
    score = stats.load_json(evaluation/'score.json')
    verification = stats.load_json(evaluation/'verify.json')
    prediction = ev.checked_claim(folder/'predictions', score['prediction_sha256'], cohort, info, score['people'])
    guard = stats.load_json(evaluation/'before_reference.json', score['before_reference_sha256'])
    need(guard == dict(prediction_sha256=score['prediction_sha256'], prediction_files=len(prediction['records']),
                       query_labels_read=0, schema=ev.SCHEMA), 'pre-reference guard')
    counts, = cx.gx.npz_with_digest(evaluation/'counts.npz', score['counts_sha256'], ('counts',))
    need(verification['score_sha256'] == sha(evaluation/'score.json') and score['identity'] == info
         and verification['matched_all_cells'] and verification['confusion_matrices'] == counts.size // 25
         and verification['prediction_sha256'] == score['prediction_sha256']
         and verification['counts_sha256'] == score['counts_sha256'] and counts.dtype == np.int64
         and (counts >= 0).all(), 'confusion ledger and independent recount')
    if cohort == 'wearanize':
        need(score['references'] == list(stats.REFERENCES) and counts.shape == (4, len(score['people']), 1, 1, 5, 5), 'OA axes')
        parts = {r: counts[i].transpose(1, 0, 2, 3, 4)[:, :, :, None, None] for i, r in enumerate(stats.REFERENCES)}
        directions = ['population']
    else:
        directions = score['directions']
        need(all(score[k] == prediction[k] for k in ('directions', 'draws', 'budgets'))
             and counts.shape == (1, len(score['people']), 1, len(directions), 2, 20, 5, 5), 'repeat-night axes')
        parts = {f'{cohort}_{budget}': counts[:, :, :, :, j] for j, budget in enumerate(score['budgets'])}
    return parts, directions, score['people'], {k: score[k] for k in ('prediction_sha256', 'before_reference_sha256', 'counts_sha256')}


def effect(values, seeds):
    """Mean within participant across fixed seeds, then resample participant slots."""
    admitted = np.isfinite(values).all(axis=1)
    values = values[admitted]
    if not len(values):
        return dict(n=0)
    mean = values.mean(axis=1)
    result = stats.paired(mean)
    result['by_seed'] = dict(zip(map(str, seeds), values.mean(axis=0).tolist()))
    if len(mean) > 1:
        leave_one = (mean.sum() - mean) / (len(mean) - 1)
        result['loo_range'] = [float(leave_one.min()), float(leave_one.max())]
    return result


def summarize_cells(cells, seeds):
    averages = {k: np.asarray(v) for k, v in cells.items()}
    ba, recall = averages['ba'], averages['recall']
    result = dict(n=len(ba[0]), absolute={}, contrasts={})
    for i, arm in enumerate(ARMS):
        result['absolute'][arm] = dict(ba=effect(ba[i], seeds), recall={k: effect(recall[i, ..., j], seeds)
                                    for j, k in enumerate(stats.STAGES)})
    for name, coeff in CONTRASTS.items():
        use = np.flatnonzero(coeff)
        w = np.array(coeff)[use]
        result['contrasts'][name] = dict(ba=effect(np.tensordot(w, ba[use], axes=(0, 0)), seeds),
            recall={k: effect(np.tensordot(w, recall[use, ..., j], axes=(0, 0)), seeds) for j, k in enumerate(stats.STAGES)},
            directed={f'{a}_to_{b}': effect(np.tensordot(w, averages['row_rates'][use, ..., i, j], axes=(0, 0)), seeds)
                      for i, a in enumerate(stats.STAGES) for j, b in enumerate(stats.STAGES) if i != j})
    return result


def person_cells(counts):
    need(counts.ndim == 7 and np.all(counts.sum(-1) == counts[:1, :, :1].sum(-1)), 'one reference grid for all arms and seeds')
    values, _, rows = fe.metrics(counts)
    available = np.isfinite(rows).sum(axis=(3, 4))
    row_rates = np.divide(np.nansum(rows, axis=(3, 4)), available, where=available > 0,
                          out=np.full(available.shape, np.nan))
    return dict(ba=values['ba'].mean(axis=(3, 4)), recall=row_rates.diagonal(axis1=-2, axis2=-1), row_rates=row_rates)


def gather(work, training, original):
    new_pin = sha(work/'trained.json')
    old_pin = followup.TRAINED
    old_training = fe.training_record(original, old_pin)
    need(training['schema'] == 'sit-bspc-jepa-revision-v1'
         and training['downstream_payload_reads'] == training['optimization_target_label_reads'] == 0,
         'training completed without downstream access')
    for seed, arms in train.DESIGN.items():
        record = training['seeds'][str(seed)]
        train.mh.attribution_archive.fit_access(record['access'])
        reference = (old_training['seeds'][str(seed)] if seed in fe.SEEDS else record)
        need(set(record['units']) == set(arms), 'all trained units')
        for arm in arms:
            unit, _ = read_unit(work, seed, arm)
            need(unit == record['units'][arm] and unit['init'] == reference['units']['A']['init']
                 and unit['identity'] == training['identity'], 'identical initial parameters within seed and sealed metadata')
        if seed in fe.SEEDS:
            need(record['schedule'] == reference['schedule']
                 and record['geometry'] == reference['geometry'], 'identical FIT sampling and reference differences for the added control')
    results, anonymous, provenance = {}, {}, {}
    for checkpoint in fe.CHECKPOINTS:
        results[checkpoint], provenance[checkpoint] = {}, {}
        for cohort in GROUPS:
            parts, directions, people, old_receipt = fe.verified_counts(original/'matched'/checkpoint/cohort,
                                                                         fe.identity(old_pin, checkpoint), cohort)
            sources = {}
            for seed, arms in train.DESIGN.items():
                for arm in arms:
                    unit, receipt_pin = read_unit(work, seed, arm)
                    folder, info = get_folder(work, unit, receipt_pin, checkpoint, cohort)
                    matrices, dirs, participants, stamps = confirmed_counts(folder, info, cohort)
                    need(participants == people and dirs == directions and set(matrices) == set(parts), 'exact original roster, grid and direction')
                    sources[arm, seed] = matrices, stamps
            provenance[checkpoint][cohort] = dict(original=old_receipt, added={f'{k[0]}:{k[1]}': v[1] for k, v in sources.items()})
            for label, matrix in parts.items():
                blocks = []
                for index, arm in enumerate(ARMS):
                    seeds = []
                    for j, seed in enumerate(train.SEEDS):
                        if (arm, seed) in sources:
                            seeds.append(sources[arm, seed][0][label][0, :, 0])
                        else:
                            seeds.append(matrix[index, :, j])
                    blocks.append(np.stack(seeds, axis=1))
                counts = np.stack(blocks)
                cells = person_cells(counts)
                results[checkpoint][label] = dict(directions=directions, query_occurrences=int(counts[0, :, 0].sum()),
                     three_seed=summarize_cells(cells, train.SEEDS),
                     original_two_seed=summarize_cells({k: v[:, :, :2] for k, v in cells.items()}, fe.SEEDS))
                for key, value in cells.items():
                    anonymous[f'{checkpoint}/{label}/{key}'] = value
    out = work/'analysis'
    out.mkdir(exist_ok=True)
    file = out/'anonymous_cells.npz'
    if not file.exists():
        ev.store.save_npz(file, **anonymous)
    with np.load(file, allow_pickle=False) as stored:
        for key, value in anonymous.items():
            np.testing.assert_array_equal(value, stored[key])
    held = {arm: training['seeds'][str(train.ADDED_SEED)]['units'][arm]['diagnostics'] for arm in ('A_P_B', ENDPOINT)}
    need(held['A_P_B']['nights'] == held[ENDPOINT]['nights'], 'same held windows for reconstruction models')
    stamp = ev.seal(out/'results.json', dict(arms=list(ARMS), seeds=list(train.SEEDS), training_sha256=new_pin,
                    original_training_sha256=old_pin, anonymous_sha256=sha(file), cohort_provenance=provenance,
                    grids=results, held=held,
                    checkpoint_selection={f'{a}:{s}': [
                        dict(step=r['step'], ba_pct=r['ba_pct']) for r in (
                            training if a == ENDPOINT or s == train.ADDED_SEED else old_training)['seeds'][str(s)]['units'][a]['validation']]
                        for a in ARMS for s in train.SEEDS}))
    for label in stats.PRIMARY:
        print(label, {k: v['ba']['mean'] for k, v in results['terminal'][label]['three_seed']['contrasts'].items()}, flush=True)
    print('REVISION_RESULTS_SHA256=' + stamp, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('evaluate', 'summarize'))
    cli.add_argument('--work', type=Path, default=train.WORK)
    cli.add_argument('--original', type=Path, default=train.parent.WORK)
    cli.add_argument('--checkpoint', choices=(*fe.CHECKPOINTS, 'both'), default='both')
    cli.add_argument('--device', default='cuda:0')
    cli.add_argument('--cohort', choices=(*GROUPS, 'all'), default='all')
    cli.add_argument('--seed', type=int, choices=train.SEEDS)
    cli.add_argument('--arm', choices=ARMS)
    args = cli.parse_args()
    if args.action == 'summarize':
        gather(args.work, stats.load_json(args.work/'trained.json'), args.original)
        return
    points = ('terminal', 'best') if args.checkpoint == 'both' else (args.checkpoint,)
    cohorts = GROUPS if args.cohort == 'all' else (args.cohort,)
    device = train.v.configure_runtime(args.device)
    for seed, arms in train.DESIGN.items():
        if args.seed is not None and seed != args.seed:
            continue
        for arm in arms:
            if args.arm is None or arm == args.arm:
                evaluate_unit(args.work, seed, arm, device, points, cohorts)


if __name__ == '__main__':
    main()
