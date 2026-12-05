"""Score eight frozen native encoders and estimate the paired P × B interaction."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import sit_bspc_jepa_evaluate as ev
from scripts import sit_bspc_jepa_results as stats
from scripts import sit_bspc_jepa_spectral_factorial as train
from scripts import sit_bspc_jepa_spectral_factorial_cache as cache

ARMS, SEEDS = train.ARMS, train.SEEDS
COHORTS = ('gx36m', 'sc29', 'wearanize')
CHECKPOINTS = ('best', 'terminal')
PAIRS = (('A_P_B', 'A_P'), ('A_B', 'A'), ('A_P_B', 'A_B'), ('A_P', 'A'))
CONTRASTS = dict(B_with_P=np.array([0, -1, 0, 1]), B_without_P=np.array([-1, 0, 1, 0]),
                 interaction=np.array([1, -1, -1, 1]))
need, sha = ev.need, ev.sha


def training_record(work, pin):
    doc = train.v.read_new_json(work/'trained.json', pin)
    need(doc['schema'] == train.SCHEMA and doc['arms'] == list(ARMS) and doc['checkpoint_grid'] == list(train.GRID)
         and set(doc['seeds']) == set(map(str, SEEDS)) and doc['total_updates'] == 32000
         and doc['identity']['runner_sha256'] == sha(Path(train.__file__))
         and doc['identity']['protocol_sha256'] == sha(train.PROTOCOL)
         and doc['identity']['historical_sha256'] == train.native.BASE_PIN
         and doc['normalizer_sha256'] == train.mh.NORMALIZER_SHA
         and doc['optimization_target_label_reads'] == doc['downstream_payload_reads'] == 0, 'frozen training receipt')
    for seed in SEEDS:
        row = doc['seeds'][str(seed)]
        train.mh.attribution_archive.fit_access(row['access'])
        units = row['units']
        need(set(units) == set(ARMS) and all(units[a]['init'] == units['A']['init'] for a in ARMS), 'common initialization')
        for arm, unit in units.items():
            trace = unit['validation']
            need(unit['seed'] == seed and unit['arm'] == arm and unit['identity'] == doc['identity']
                 and train.best_row(trace)['step'] == unit['best']['step']
                 and trace[0] == units['A']['validation'][0]
                 and unit['terminal']['step'] == unit['updates'] == train.STEPS, 'independent best checkpoint')
            for readout in trace:
                val_ba = np.array(readout['participant_ba_pct'])
                need(val_ba.shape == (10,) and np.all((val_ba >= 0) & (val_ba <= 100))
                     and np.isclose(val_ba.mean(), readout['ba_pct'], rtol=0, atol=1e-12), 'VAL10 calculation')
    return doc


def load_units(work, record, device, checkpoint, seeds=SEEDS, arms=ARMS):
    units, pins, shared = {}, {}, {}
    for arm in arms:
        for seed in seeds:
            artifact = record['seeds'][str(seed)]['units'][arm][checkpoint]
            need(artifact['name'] in ('best.pt', 'terminal.pt'), 'checkpoint filename')
            path = work/f'seed_{seed}'/arm/artifact['name']
            need(sha(path) == artifact['weights_sha256'], 'checkpoint file digest')
            state = train.sb._torch_load(str(path))
            step = artifact['step']
            need((state['schema'], state['arm'], state['seed'], state['updates']) == (train.SCHEMA, arm, seed, step),
                 'checkpoint identity')
            enc = artifact['encoder_sha256']
            config = train.sb.b.encoder_config(train.original.config(seed, device))
            unit = train.native.frozen.encoder(state, config, enc, device, field='encoder_state_dict')
            if enc not in shared:
                shared[enc] = train.native.SITEncoder(unit)
            units[arm, seed] = shared[enc]
            pins[f'{arm}:{seed}'] = dict(weights_sha256=artifact['weights_sha256'], encoder_sha256=enc,
                                        normalizer_sha256=unit.norm_hash, step=step)
    return units, pins


def identity(training_pin, checkpoint):
    doc = ev.identity('sit', training_pin)
    doc.update(family='native_factorial', arms=list(ARMS), checkpoint_selection=checkpoint)
    doc['code'].update({Path(p).name: sha(Path(p)) for p in (__file__, train.__file__, stats.__file__, cache.__file__)})
    return doc


def verified_counts(folder, info, cohort):
    path = folder/'evaluation'
    score_pin = sha(path/'score.json')
    score = stats.load_json(path/'score.json', score_pin)
    verify_pin = sha(path/'verify.json')
    verify = stats.load_json(path/'verify.json', verify_pin)
    pin = score['prediction_sha256']
    prediction = ev.checked_claim(folder/'predictions', pin, cohort, info, score['people'])
    guard = stats.load_json(path/'before_reference.json', score['before_reference_sha256'])
    need(guard == dict(prediction_sha256=pin, prediction_files=len(prediction['records']),
                       query_labels_read=0, schema=ev.SCHEMA), 'verified prescore seal')
    counts, = ev.cx.gx.npz_with_digest(path/'counts.npz', score['counts_sha256'], ('counts',))
    need(score['identity'] == info and score['cohort'] == cohort and verify['score_sha256'] == score_pin
         and verify['counts_sha256'] == score['counts_sha256'] and verify['prediction_sha256'] == pin
         and verify['schema'] == ev.SCHEMA and verify['matched_all_cells']
         and verify['confusion_matrices'] == counts.size//25 and counts.dtype == np.int64 and (counts >= 0).all(),
         'verified score receipt')
    receipts = dict(score_sha256=score_pin, verify_sha256=verify_pin, counts_sha256=score['counts_sha256'], prediction_sha256=pin)
    people = score['people']
    if cohort == 'wearanize':
        need(score['references'] == list(stats.REFERENCES) and counts.shape == (4, len(people), 4, 2, 5, 5), 'OA count axes')
        parts = {name: counts[i].transpose(1, 0, 2, 3, 4)[:, :, :, None, None] for i, name in enumerate(stats.REFERENCES)}
        return parts, ['population'], people, receipts
    directions = score['directions']
    need(all(score[k] == prediction[k] for k in ('directions', 'draws', 'budgets'))
         and counts.shape == (4, len(people), 2, len(directions), 2, 20, 5, 5), 'cross-night count axes')
    parts = {f'{cohort}_{budget}': counts[:, :, :, :, i] for i, budget in enumerate(score['budgets'])}
    return parts, directions, people, receipts


def metrics(matrix):
    support = matrix.sum(-1)
    eligible = support[0, :, 0].sum((1, 2, 3)) > 0
    matrix, support = matrix[:, eligible], support[:, eligible]
    need(np.array_equal(support, np.broadcast_to(support[:1], support.shape)), 'common references throughout factorial')
    present = (support > 0).sum(-1)
    hit = matrix.diagonal(axis1=-2, axis2=-1)
    recall = stats.ratios(hit, support, 0.)
    values = dict(ba=recall.sum(-1)/present,
                  macro_f1=stats.ratios(2*hit, support + matrix.sum(-2), 0.).mean(-1),
                  accuracy=stats.ratios(hit.sum(-1), support.sum(-1)))
    weights = recall / present[..., None]
    confusion_rates = stats.ratios(matrix, support[..., None])
    return values, weights, confusion_rates


def summarize_contrast(weights, values, by_stage, rates, directions):
    def shift(x):
        return np.tensordot(weights, x, axes=(0, 0))

    result = {metric: stats.paired(shift(val).mean(axis=(1, 2, 3))) for metric, val in values.items()}
    diff = shift(values['ba'])
    result['ba']['by_seed'] = dict(zip(map(str, SEEDS), diff.mean((0, 2, 3)).tolist()))
    result['ba']['by_direction'] = dict(zip(directions, diff.mean((0, 1, 3)).tolist()))
    result['ba_contribution'] = dict(zip(stats.STAGES, shift(by_stage).mean((0, 1, 2, 3)).tolist()))
    stage = shift(rates)
    result['recall'], result['row_percent'] = {}, {}
    for i, name in enumerate(stats.STAGES):
        use = np.isfinite(stage[..., i, i]).any(axis=(1, 2, 3))
        per_person = np.nanmean(stage[use, ..., i, :], axis=(1, 2, 3))
        result['row_percent'][name] = {target: stats.paired(per_person[:, j]) for j, target in enumerate(stats.STAGES)}
        result['recall'][name] = result['row_percent'][name][name]
    np.testing.assert_allclose(sum(result['ba_contribution'].values()), result['ba']['mean'], atol=1e-10)
    return result


def assess(work, training_pin, record):
    results, receipts, selection_shifts, people_ba_rows = {}, {}, {}, []
    supports = {}
    for checkpoint in CHECKPOINTS:
        results[checkpoint], receipts[checkpoint] = {}, {}
        for cohort in COHORTS:
            path = work/'matched'/checkpoint/cohort
            parts, directions, people, receipt = verified_counts(path, identity(training_pin, checkpoint), cohort)
            receipts[checkpoint][cohort] = receipt
            for grid, matrix in parts.items():
                cells, by_stage, rates = metrics(matrix)
                table = stats.grid_table(ARMS, matrix, directions, PAIRS, people_ba_rows, f'{checkpoint}/{grid}')
                table['contrasts'] = {c: summarize_contrast(w, cells, by_stage, rates, directions)
                                      for c, w in CONTRASTS.items()}
                results[checkpoint][grid] = table
                key = (people, directions, matrix.sum(-1))
                if checkpoint == 'best':
                    supports[grid] = (key, cells['ba'])
                else:
                    old, selected_ba = supports[grid]
                    need(key[:2] == old[:2] and np.array_equal(key[2], old[2]), 'best and same-update tests on identical queries')
                    change = selected_ba - cells['ba']
                    selection_shifts[grid] = {c: stats.paired(np.tensordot(w, change, axes=(0, 0)).mean((1, 2, 3)))
                                              for c, w in CONTRASTS.items()}
    selection = {f'{arm}:{seed}': {k: record['seeds'][str(seed)]['units'][arm][k] for k in ('best', 'terminal', 'validation')}
                 for arm in ARMS for seed in SEEDS}
    stamp = ev.seal(work/'results.json', dict(schema=train.SCHEMA, training_sha256=training_pin,
                    contrasts={k: w.tolist() for k, w in CONTRASTS.items()}, arms=list(ARMS), seeds=list(SEEDS),
                    bootstrap=dict(unit='participant', draws=20000, seed=20261124), provenance=receipts,
                    grids=results, selected_minus_terminal_pp=selection_shifts, validation=selection))
    stats.table_csv(work/'participant_ba.csv', people_ba_rows)
    print('SPECTRAL_FACTORIAL_RESULTS_SHA256=' + stamp, flush=True)
    for checkpoint in CHECKPOINTS:
        for grid in (*stats.PRIMARY, *stats.SECONDARY):
            table = results[checkpoint][grid]
            arms = ' '.join(f'{a}={table["arms"][a]["ba"]:.4f}' for a in ARMS)
            deltas = ' '.join(f'{k}={v["ba"]["mean"]:+.4f} {v["ba"]["ci95"]}' for k, v in table['contrasts'].items())
            print(f'{checkpoint}/{grid} {arms} | {deltas}', flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('all', 'summarize'))
    cli.add_argument('--work', type=Path, default=train.WORK)
    cli.add_argument('--training-sha', required=True)
    cli.add_argument('--device', default='cuda:0')
    cli.add_argument('--cohort', choices=(*COHORTS, 'all'), default='all')
    cli.add_argument('--checkpoint', choices=(*CHECKPOINTS, 'both'), default='both')
    args = cli.parse_args()
    record = training_record(args.work, args.training_sha)
    if args.stage == 'all':
        device = train.v.configure_runtime(args.device)
        modes = CHECKPOINTS if args.checkpoint == 'both' else (args.checkpoint,)
        cohorts = COHORTS if args.cohort == 'all' else (args.cohort,)
        for checkpoint in modes:
            info = identity(args.training_sha, checkpoint)
            units, pins = load_units(args.work, record, device, checkpoint)
            encode = cache.encoder(args.work, device, pins)
            for cohort in cohorts:
                folder = args.work/'matched'/checkpoint/cohort
                with patch.object(ev, 'encode', encode):
                    pred = (ev.predict_oa(folder, info, units, pins, device) if cohort == 'wearanize'
                            else ev.predict_crossnight(folder, cohort, info, units, pins, device))
                if cohort == 'wearanize':
                    ev.score_oa(folder, info, pred)
                    score = ev.score_oa(folder, info, pred, verify=True)
                else:
                    ev.score_crossnight(folder, cohort, info, pred)
                    score = ev.score_crossnight(folder, cohort, info, pred, verify=True)
                print(f'{checkpoint}/{cohort} count and recount SHA256={score}', flush=True)
        if args.cohort != 'all' or args.checkpoint != 'both':
            return
    assess(args.work, args.training_sha, record)


if __name__ == '__main__':
    main()
