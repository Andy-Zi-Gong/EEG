"""Score the matched A+E control and complete the six-arm endpoint factorial.

The frozen four-arm factorial, the five-arm revision and this A+E control share one
evaluation recipe, so the counts of the added arm are produced by the archived
predict/score/recount code and then spliced into the sealed native grid.  Nothing in
this module retrains, refits a target readout, or reads a query label before the
identical archived confusion counts have been reproduced.
"""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import sit_bspc_jepa_revision_evaluate as revision_evaluate
from scripts import sit_bspc_jepa_revision_train as revision
from scripts import sit_bspc_jepa_score_followup as followup

fe, ev, cx, stats = revision_evaluate.fe, revision_evaluate.ev, revision_evaluate.cx, revision_evaluate.stats
need, sha, store = fe.need, fe.sha, ev.store
confirmed_counts = revision_evaluate.confirmed_counts

RUN = 'sit_bspc_jepa_review_followup_20261203'
WORK = revision.mh.ARCHIVE / RUN / 'factorial'
UNITS = revision.mh.ARCHIVE / RUN / 'training'
ORIGINAL = revision.parent.WORK
REVISED = revision.WORK
PROTOCOL = revision.PROTOCOL.with_name('SIT_BSPC_JEPA_review_followup_20261203.md')
RUNNER = Path(__file__).with_name('sit_bspc_jepa_review_train.py')
SCRATCH = Path('scratch')/RUN
ENDPOINT = 'A_E'
ORIGINAL_ARMS = tuple(fe.ARMS)
REVISION_ARMS = tuple(revision_evaluate.ARMS)
ARMS = (*REVISION_ARMS, ENDPOINT)
ARCHIVED_SEEDS = tuple(fe.SEEDS)
SEEDS = tuple(revision.SEEDS)
COHORTS = tuple(revision_evaluate.GROUPS)
CHECKPOINTS = tuple(fe.CHECKPOINTS)
FAMILY = 'native_factorial_review_unit'
SCORE_RUNNER_PIN = '65ae9cb585ff22353e42371aa0b8f86b3a43fadbd53d89c7324762af11cfc33f'
REVISED_FAMILY = 'native_factorial_revision_unit'
# Coefficients follow ARMS: A, A+P, A+B, A+P+B, A+P+E, A+E.
CONTRASTS = dict(
    B_with_P=(0, -1, 0, 1, 0, 0),
    B_without_P=(-1, 0, 1, 0, 0, 0),
    I_P_B=(1, -1, -1, 1, 0, 0),
    E_with_P=(0, -1, 0, 0, 1, 0),
    E_without_P=(-1, 0, 0, 0, 0, 1),
    I_P_E=(1, -1, 0, 0, 1, -1),
    B_minus_E_with_P=(0, 0, 0, 1, -1, 0),
    B_minus_E_without_P=(0, 0, 1, 0, 0, -1),
    I_P_change=(0, 0, -1, 1, -1, 1),
)
# The sealed five-arm receipt names five of these axes differently; only its replay uses them.
REVISION_CONTRASTS = {name: (*tuple(fe.CONTRASTS[key]), 0) for name, key in
                      (('B_with_P', 'B_with_P'), ('B_without_P', 'B_without_P'), ('interaction', 'interaction'))}
REVISION_CONTRASTS.update(E_with_P=(0, -1, 0, 0, 1), B_minus_E=(0, 0, 0, 1, -1))
SEED_AXIS = dict(ba=2, recall=2, row_rates=2, cells=2, support=1)
SIGN_TOLERANCE_PP = 1e-10


def placement(arm, seed):
    """Return where the sealed counts of one arm and seed already live."""
    if arm in ORIGINAL_ARMS and seed in ARCHIVED_SEEDS:
        return 'archived'
    return 'followup' if arm == ENDPOINT else 'revised'


def unit_identity(unit, receipt_pin, checkpoint):
    info = ev.identity('sit', receipt_pin)
    info.update(family=FAMILY, arms=[unit['arm']], seeds=[unit['seed']], checkpoint=checkpoint)
    info['code'].update({Path(p).name: sha(Path(p)) for p in (__file__, RUNNER, fe.cache.__file__)})
    return info


def read_unit(root, seed, arm):
    """Check one A+E receipt against the frozen runner, protocol and parent runner."""
    path = root/f'seed_{seed}'/arm/'complete.json'
    pin = sha(path)
    unit = revision.v.read_new_json(path, pin)
    identity = unit['identity']
    need((unit['seed'], unit['arm'], unit['updates']) == (seed, arm, revision.parent.STEPS)
         and identity['runner_sha256'] == sha(RUNNER)
         and identity['protocol_sha256'] == sha(PROTOCOL)
         and identity['parent_runner_sha256'] == sha(Path(revision.parent.__file__))
         and identity['original_sha256'] == sha(ORIGINAL/'trained.json')
         and identity['revision_sha256'] == sha(REVISED/'trained.json')
         and unit['best']['step'] == revision.parent.best_row(unit['validation'])['step']
         and unit['terminal']['step'] == revision.parent.STEPS, 'verified A+E unit')
    return unit, pin


def sealed_unit(arm, seed, units):
    """Read whichever sealed receipt owns this arm and seed."""
    if placement(arm, seed) == 'followup':
        return read_unit(units, seed, arm), FAMILY
    return revision_evaluate.read_unit(REVISED, seed, arm), REVISED_FAMILY


def folder_for(root, unit, checkpoint, cohort):
    label = unit[checkpoint]['name'].removesuffix('.pt')
    return root/'matched_units'/f'seed_{unit["seed"]}'/unit['arm']/label/cohort, label


def sealed_identity(family, unit, receipt_pin, label, folder):
    if family != FAMILY:
        return revision_evaluate.unit_identity(unit, receipt_pin, label)
    info = unit_identity(unit, receipt_pin, label)
    saved = stats.load_json(folder/'evaluation'/'score.json')['identity']['code'][Path(__file__).name]
    need(saved in (info['code'][Path(__file__).name], SCORE_RUNNER_PIN), 'authorised scoring runner digest')
    info['code'][Path(__file__).name] = saved
    return info


def load_model(root, unit, artifact, device):
    arm, seed = unit['arm'], unit['seed']
    path = root/f'seed_{seed}'/arm/artifact['name']
    need(artifact['name'] in ('best.pt', 'terminal.pt') and sha(path) == artifact['weights_sha256'],
         'checkpoint digest')
    state = revision.sb._torch_load(str(path))
    need((state['schema'], state['arm'], state['seed'], state['updates']) ==
         (revision.parent.SCHEMA, arm, seed, artifact['step']), 'unchanged parent checkpoint schema')
    config = revision.sb.b.encoder_config(revision.config(seed, device))
    frozen = revision.parent.native.frozen.encoder(state, config, artifact['encoder_sha256'], device,
                                                  field='encoder_state_dict')
    need(frozen.norm_hash == revision.mh.NORMALIZER_SHA, 'same FIT16 scaling')
    return {(arm, seed): revision.parent.native.SITEncoder(frozen)}, {
        f'{arm}:{seed}': dict(weights_sha256=artifact['weights_sha256'], encoder_sha256=artifact['encoder_sha256'],
                             normalizer_sha256=frozen.norm_hash, step=artifact['step'])}


def evaluate_unit(units_root, work, scratch, seed, arm, device, points, cohorts):
    """Predict, score and independently recount one unit on the frozen cohorts."""
    unit, receipt_pin = read_unit(units_root, seed, arm)
    evaluated = set()
    for checkpoint in points:
        artifact = unit[checkpoint]
        if artifact['name'] in evaluated:
            continue
        evaluated.add(artifact['name'])
        units, pins = load_model(units_root, unit, artifact, device)
        encode = fe.cache.encoder(scratch, device, pins)
        for cohort in cohorts:
            folder, label = folder_for(work, unit, checkpoint, cohort)
            info = unit_identity(unit, receipt_pin, label)
            if (folder/'evaluation'/'verify.json').exists():
                confirmed_counts(folder, sealed_identity(FAMILY, unit, receipt_pin, label, folder), cohort)
                continue
            anchors = cx.archived_counts(cohort) if cohort != 'wearanize' else None
            with patch.object(ev, 'SEEDS', (seed,)), patch.object(cx, 'SEEDS', (seed,)), \
                 patch.object(ev.oa, 'SEEDS', (seed,)), patch.object(cx, 'archived_counts', return_value=anchors), \
                 patch.object(ev, 'encode', encode):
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
        import torch
        print(f'[{seed}/{arm}] maximum reserved GPU memory: '
              f'{torch.cuda.max_memory_reserved(device)/(1024**2):.0f} MiB', flush=True)
        torch.cuda.empty_cache()


def effect(values, seeds, zero_tolerance=SIGN_TOLERANCE_PP):
    """Mean within participant across fixed seeds, then resample participant slots."""
    admitted = np.isfinite(values).all(axis=1)
    values = values[admitted]
    if not len(values):
        return dict(n=0)
    mean = values.mean(axis=1)
    result = stats.paired(mean)
    # Differences smaller than the subtraction roundoff at the percent scale are ties.
    result['people_positive'] = int((mean > zero_tolerance).sum())
    result['people_negative'] = int((mean < -zero_tolerance).sum())
    result['by_seed'] = dict(zip(map(str, seeds), values.mean(axis=0).tolist()))
    if len(mean) > 1:
        leave_one = (mean.sum() - mean)/(len(mean) - 1)
        result['loo_range'] = [float(leave_one.min()), float(leave_one.max())]
    return result


def summarize_cells(cells, arms, seeds, contrasts, zero_tolerance=SIGN_TOLERANCE_PP):
    averages = {k: np.asarray(v) for k, v in cells.items()}
    ba, recall = averages['ba'], averages['recall']
    measure = partial(effect, seeds=seeds, zero_tolerance=zero_tolerance)
    result = dict(n=len(ba[0]), absolute={}, contrasts={})
    for i, arm in enumerate(arms):
        result['absolute'][arm] = dict(ba=measure(ba[i]),
                                       recall={k: measure(recall[i, ..., j])
                                               for j, k in enumerate(stats.STAGES)})
    for name, coeff in contrasts.items():
        use = np.flatnonzero(coeff)
        w = np.array(coeff)[use]
        result['contrasts'][name] = dict(
            ba=measure(np.tensordot(w, ba[use], axes=(0, 0))),
            recall={k: measure(np.tensordot(w, recall[use, ..., j], axes=(0, 0)))
                    for j, k in enumerate(stats.STAGES)},
            directed={f'{a}_to_{b}': measure(np.tensordot(w, averages['row_rates'][use, ..., i, j], axes=(0, 0)))
                      for i, a in enumerate(stats.STAGES) for j, b in enumerate(stats.STAGES) if i != j})
    return result


def person_cells(counts):
    """Participant cells plus the reference support and recall denominators."""
    need(counts.ndim == 7 and np.all(counts.sum(-1) == counts[:1, :, :1].sum(-1)),
         'one reference grid for all arms and seeds')
    values, _, rows = fe.metrics(counts)
    available = np.isfinite(rows).sum(axis=(3, 4))
    row_rates = np.divide(np.nansum(rows, axis=(3, 4)), available, where=available > 0,
                          out=np.full(available.shape, np.nan))
    support = counts.sum(-1)[0].sum(axis=(2, 3))
    return dict(ba=values['ba'].mean(axis=(3, 4)), recall=row_rates.diagonal(axis1=-2, axis2=-1),
                row_rates=row_rates, cells=available.diagonal(axis1=-2, axis2=-1), support=support)


def truncate(cells, seeds=ARCHIVED_SEEDS):
    """The first-two-seed view the sealed five-arm summary reported."""
    return {k: np.take(v, range(len(seeds)), axis=SEED_AXIS[k]) for k, v in cells.items()}


def gather(original, work, checkpoint, cohorts, arms, seeds, contrasts, *,
           units=UNITS, zero_tolerance=SIGN_TOLERANCE_PP):
    """Splice sealed per-unit counts into one arm-by-participant-by-seed grid."""
    original_pin, revision_pin = sha(original/'trained.json'), sha(REVISED/'trained.json')
    need(original_pin == followup.TRAINED, 'archived four-arm receipt')
    results, anonymous, provenance = {}, {}, {}
    for cohort in cohorts:
        parts, directions, people, old_receipt = fe.verified_counts(
            original/'matched'/checkpoint/cohort, fe.identity(original_pin, checkpoint), cohort)
        sources = {}
        for seed in seeds:
            for arm in arms:
                if placement(arm, seed) == 'archived':
                    continue
                (unit, receipt_pin), family = sealed_unit(arm, seed, units)
                root = work if family == FAMILY else REVISED
                folder, label = folder_for(root, unit, checkpoint, cohort)
                matrices, dirs, participants, stamps = confirmed_counts(
                    folder, sealed_identity(family, unit, receipt_pin, label, folder), cohort)
                need(participants == people and dirs == directions and set(matrices) == set(parts),
                     'exact original roster, grid and direction')
                sources[arm, seed] = matrices, stamps
        provenance[cohort] = dict(original=old_receipt,
                                  added={f'{k[0]}:{k[1]}': v[1] for k, v in sources.items()})
        for label, matrix in parts.items():
            blocks = []
            for arm in arms:
                seed_blocks = []
                for j, seed in enumerate(seeds):
                    if (arm, seed) in sources:
                        seed_blocks.append(sources[arm, seed][0][label][0, :, 0])
                    else:
                        seed_blocks.append(matrix[ORIGINAL_ARMS.index(arm), :, j])
                blocks.append(np.stack(seed_blocks, axis=1))
            counts = np.stack(blocks)
            cells = person_cells(counts)
            results[label] = dict(directions=directions, people=len(people),
                                  query_occurrences=int(counts[0, :, 0].sum()),
                                  three_seed=summarize_cells(cells, arms, seeds, contrasts, zero_tolerance),
                                  original_two_seed=summarize_cells(truncate(cells), arms, seeds[:2], contrasts,
                                                                     zero_tolerance))
            for key, value in cells.items():
                anonymous[f'{checkpoint}/{label}/{key}'] = value
    return results, anonymous, provenance


def same_value(left, right, path=''):
    """Exact structural comparison used to replay a sealed JSON summary."""
    if isinstance(left, dict):
        need(isinstance(right, dict) and set(left) == set(right), ('same keys', path))
        for key in left:
            same_value(left[key], right[key], f'{path}/{key}')
    elif isinstance(left, list):
        need(isinstance(right, list) and len(left) == len(right), ('same length', path))
        for i, (a, b) in enumerate(zip(left, right)):
            same_value(a, b, f'{path}/{i}')
    elif isinstance(left, (int, float)) and not isinstance(left, bool):
        need(np.isclose(float(left), float(right), rtol=0, atol=1e-12), ('same estimate', path, left, right))
    else:
        need(left == right, ('same field', path, left, right))


def preflight(original, sealed, checkpoints, cohorts):
    """Replay the sealed five-arm summary from the existing sealed units alone."""
    file, receipt = sealed/'analysis'/'anonymous_cells.npz', sealed/'analysis'/'results.json'
    need(file.exists() and receipt.exists(), 'sealed five-arm analysis')
    stored = stats.load_json(receipt, sha(receipt))
    compared = 0
    with np.load(file, allow_pickle=False) as previous:
        arrays = {key: previous[key] for key in previous.files}
    for checkpoint in checkpoints:
        table, anonymous, _ = gather(original, sealed, checkpoint, cohorts,
                                     REVISION_ARMS, SEEDS, REVISION_CONTRASTS, zero_tolerance=0)
        for label, value in table.items():
            for field in ('three_seed', 'original_two_seed'):
                same_value(stored['grids'][checkpoint][label][field], value[field], f'{checkpoint}/{label}/{field}')
            need(stored['grids'][checkpoint][label]['query_occurrences'] == value['query_occurrences']
                 and stored['grids'][checkpoint][label]['directions'] == value['directions'],
                 ('same query grid', checkpoint, label))
        for key, value in anonymous.items():
            if key not in arrays:
                continue
            need(np.array_equal(value, arrays[key], equal_nan=True), ('same anonymous array', key))
            compared += 1
        missing = sorted(k for k in arrays if k not in anonymous and k.split('/')[0] == checkpoint)
        need(not missing, ('sealed arrays replayed', missing))
        primary = stats.PRIMARY[0]
        axis = table[primary]['three_seed']['contrasts']
        print(f'[{checkpoint}] replayed {len(table)} grids and {compared} anonymous arrays | {primary} '
              + ' '.join(f'{k}={v["ba"]["mean"]:+.4f}' for k, v in axis.items()), flush=True)
    return compared


def contrasts_csv(path, results):
    rows = []
    for label, table in results.items():
        for name, contrast in table['three_seed']['contrasts'].items():
            entries = {'BA': contrast['ba']}
            entries.update({f'recall {stage}': value for stage, value in contrast['recall'].items()})
            for metric, estimate in entries.items():
                rows.append(dict(grid=label, contrast=name, metric=metric, people=estimate['n'],
                                 mean_pp=estimate['mean'], lower_95=estimate['ci95'][0],
                                 upper_95=estimate['ci95'][1],
                                 loo_lower_pp=estimate.get('loo_range', [None, None])[0],
                                 loo_upper_pp=estimate.get('loo_range', [None, None])[1],
                                 positive_people=estimate['people_positive'],
                                 negative_people=estimate['people_negative'],
                                 **{f'seed_{seed}_pp': value for seed, value in estimate['by_seed'].items()}))
    stats.table_csv(path, rows)
    return len(rows)


def arms_csv(path, results, arms=ARMS):
    rows = []
    for label, table in results.items():
        for arm in arms:
            entry = table['three_seed']['absolute'][arm]
            for stage, estimate in [('BA', entry['ba']), *entry['recall'].items()]:
                rows.append(dict(grid=label, arm=arm, metric=stage, people=estimate['n'],
                                 mean_pct=estimate['mean'],
                                 **{f'seed_{seed}_pct': value for seed, value in estimate['by_seed'].items()}))
    stats.table_csv(path, rows)
    return len(rows)


def write_analysis(work, checkpoint, results, anonymous, provenance, extra):
    work.mkdir(parents=True, exist_ok=True)
    file = work/f'anonymous_cells_{checkpoint}.npz'
    if not file.exists():
        store.save_npz(file, **anonymous)
    with np.load(file, allow_pickle=False) as saved:
        need(set(saved.files) == set(anonymous)
             and all(np.array_equal(saved[k], v, equal_nan=True) for k, v in anonymous.items()),
             'verified anonymous arrays')
    rows = contrasts_csv(work/f'contrasts_{checkpoint}.csv', results)
    entries = arms_csv(work/f'absolute_{checkpoint}.csv', results)
    stamp = ev.seal(work/f'results_{checkpoint}.json', dict(
        schema='sit-bspc-jepa-review-factorial-v1', checkpoint=checkpoint, arms=list(ARMS), seeds=list(SEEDS),
        contrasts={k: list(v) for k, v in CONTRASTS.items()},
        bootstrap=dict(unit='participant', draws=20000, seed=20261124),
        anonymous_sha256=sha(file), anonymous_arrays=len(anonymous), contrast_rows=rows, absolute_rows=entries,
        cohort_provenance=provenance, grids=results, **extra))
    return stamp, file


def summarize(original, units, work, checkpoint, cohorts, output):
    training_pin = sha(units/'trained.json')
    training = revision.v.read_new_json(units/'trained.json', training_pin)
    need(training['schema'] == 'sit-bspc-jepa-review-training-v1'
         and training['optimization_target_label_reads'] == training['downstream_payload_reads'] == 0,
         'review training completed without downstream access')
    revised_pin = sha(REVISED/'trained.json')
    revised = revision.v.read_new_json(REVISED/'trained.json', revised_pin)
    archived = fe.training_record(original, sha(original/'trained.json'))
    selection = {}
    for seed in SEEDS:
        record = training['seeds'][str(seed)]
        revision.mh.attribution_archive.fit_access(record['access'])
        unit, _ = read_unit(units, seed, ENDPOINT)
        reference = revised['seeds'][str(seed)]
        need(unit['identity'] == training['identity'] and unit == record['units'][ENDPOINT],
             'sealed A+E unit and training receipt')
        baseline = archived['seeds'][str(seed)] if seed in ARCHIVED_SEEDS else reference
        need(unit['init'] == baseline['units']['A']['init'] == reference['units']['A_P_E']['init'],
             'identical initial parameters within seed')
        need(record['schedule'] == reference['schedule'] and record['geometry'] == reference['geometry']
             and record['endpoint_target_sha256'] == reference['endpoint_target_sha256'],
             'identical FIT sampling, geometry and endpoint targets')
        need(record['initialization_file_sha256'] == reference['initialization_file_sha256'],
             'archived initial tensor bytes')
        if seed in ARCHIVED_SEEDS:
            need(record['schedule'] == baseline['schedule'] and record['geometry'] == baseline['geometry'],
                 'archived four-arm sampling and geometry parity')
        selection[str(seed)] = dict(
            terminal_encoder_sha256=unit['terminal']['encoder_sha256'],
            best_encoder_sha256=unit['best']['encoder_sha256'], best_step=unit['best']['step'],
            validation=[dict(step=row['step'], ba_pct=row['ba_pct']) for row in unit['validation']])
    results, anonymous, provenance = gather(original, work, checkpoint, cohorts, ARMS, SEEDS, CONTRASTS, units=units)
    extra = dict(training_sha256=training_pin, revision_training_sha256=revised_pin,
                 original_training_sha256=sha(original/'trained.json'), runner_sha256=sha(RUNNER),
                 protocol_sha256=sha(PROTOCOL), parent_runner_sha256=sha(Path(revision.parent.__file__)),
                 score_runner_archive_sha256=SCORE_RUNNER_PIN, summary_runner_sha256=sha(Path(__file__)),
                 sign_tolerance_pp=SIGN_TOLERANCE_PP,
                 identity=training['identity'], checkpoint_selection=selection)
    return write_analysis(output, checkpoint, results, anonymous, provenance, extra)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('evaluate', 'summarize', 'preflight'))
    cli.add_argument('--units', type=Path, default=UNITS, help='review training root holding seed_{seed}/A_E')
    cli.add_argument('--work', type=Path, default=WORK, help='matched score and recount receipts')
    cli.add_argument('--analysis-out', type=Path, help='anonymous summary directory, defaults to --work')
    cli.add_argument('--scratch', type=Path, default=SCRATCH, help='waveform feature cache')
    cli.add_argument('--original', type=Path, default=ORIGINAL, help='sealed four-arm factorial run')
    cli.add_argument('--checkpoint', choices=(*CHECKPOINTS, 'both'), default='both')
    cli.add_argument('--cohort', choices=(*COHORTS, 'all'), default='all')
    cli.add_argument('--device', default='cuda:0')
    cli.add_argument('--seed', type=int, choices=SEEDS)
    args = cli.parse_args()
    points = CHECKPOINTS if args.checkpoint == 'both' else (args.checkpoint,)
    cohorts = COHORTS if args.cohort == 'all' else (args.cohort,)
    if args.action == 'preflight':
        print('PREFLIGHT_OK anonymous_arrays=' + str(preflight(args.original, REVISED, points, cohorts)), flush=True)
        return
    if args.action == 'summarize':
        for checkpoint in points:
            stamp, file = summarize(args.original, args.units, args.work, checkpoint, cohorts,
                                    args.analysis_out or args.work)
            print(f'{checkpoint} anonymous={sha(file)}', flush=True)
            print(f'REVIEW_FACTORIAL_RESULTS_SHA256={stamp}', flush=True)
        return
    device = revision.v.configure_runtime(args.device)
    for seed in SEEDS:
        if args.seed is not None and seed != args.seed:
            continue
        evaluate_unit(args.units, args.work, args.scratch, seed, ENDPOINT, device, points, cohorts)


if __name__ == '__main__':
    main()