"""Recompute the manuscript's paired analyses, tables and figures from its numerical inputs."""
from argparse import ArgumentParser
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import csv
import json

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (20261120, 20261124, 20261203)
ARMS = ('A', 'A_P', 'A_B', 'A_P_B', 'A_E', 'A_P_E')
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
NAMES = dict(zip(ARMS, ('$A$', '$A+P$', '$A+B$', '$A+P+B$', '$A+E$', '$A+P+E$')))
REPEAT = {'sc29_1%': r'SC29 ($\sim$1\%)', 'gx36m_1%': r'GX36M ($\sim$1\%)',
          'sc29_0%': r'SC29 (0\%)', 'gx36m_0%': r'GX36M (0\%)'}
OA = {'scorer1': 'OA scorer 1', 'scorer2': 'OA scorer 2',
      'scorer1_common': 'OA scorer 1 (common)', 'scorer2_common': 'OA scorer 2 (common)'}
PRIMARY = (*tuple(REPEAT)[:2], 'scorer1', 'scorer2')
BASE_CONTRASTS = {
    'B_with_P': {'A_P_B': 1, 'A_P': -1}, 'E_with_P': {'A_P_E': 1, 'A_P': -1},
    'B_without_P': {'A_B': 1, 'A': -1}, 'E_without_P': {'A_E': 1, 'A': -1},
    'I_P_B': {'A_P_B': 1, 'A_P': -1, 'A_B': -1, 'A': 1},
    'I_P_E': {'A_P_E': 1, 'A_P': -1, 'A_E': -1, 'A': 1},
    'B_minus_E_with_P': {'A_P_B': 1, 'A_P_E': -1},
    'B_minus_E_without_P': {'A_B': 1, 'A_E': -1},
    'I_P_change': {'A_P_B': 1, 'A_P_E': -1, 'A_B': -1, 'A_E': 1},
}
LABELS = dict(zip(BASE_CONTRASTS, (
    r'$B$ with $P$', r'$E$ with $P$', r'$B$ without $P$', r'$E$ without $P$',
    r'$P\times B$', r'$P\times E$', '$B-E$ with $P$', '$B-E$ without $P$',
    r'$P\times(B-E)$',
)))


def require(condition, label):
    if not condition:
        raise ValueError(label)


@dataclass
class Grid:
    scores: dict
    effects: dict
    margins: np.ndarray
    diagnostics: dict


def read_json(path):
    return json.loads(path.read_bytes())


def validate_inputs(data):
    manifest = read_json(data/'manifest.json')
    for name, checksum in manifest['inputs'].items():
        actual = sha256((data/name).read_bytes()).hexdigest()
        require(actual == checksum, f'Input SHA-256 differs for {name}')


@lru_cache(maxsize=None)
def resamples(people):
    return np.random.RandomState(20261124).randint(people, size=(20_000, people))


def estimate(values, seeds, zero_tolerance=1e-12):
    require(values.ndim == 2 and values.shape[1] == len(seeds) and np.isfinite(values).all(),
            'Invalid participant-by-seed estimates')
    means = values.mean(axis=1)
    limits = np.percentile(means[resamples(len(means))].mean(axis=1), [2.5, 97.5])
    return dict(mean=float(means.mean()), ci95=limits.tolist(),
                by_seed=dict(zip(map(str, seeds), values.mean(axis=0).tolist())),
                n=len(means), positive=int((means > zero_tolerance).sum()),
                negative=int((means < -zero_tolerance).sum()))


def check(result, archived, label, *, check_signs=False):
    expected = [archived['mean'], *archived['ci95']]
    actual = [result['mean'], *result['ci95']]
    seeds = archived.get('by_seed', archived.get('seed_means'))
    if isinstance(seeds, dict):
        expected.extend(seeds[str(seed)] for seed in result['by_seed'])
    elif seeds is not None:
        expected.extend(seeds)
    if seeds is not None:
        actual.extend(result['by_seed'].values())
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0, err_msg=label)
    require(result['n'] == archived['n'], f'{label}: participant count')
    if check_signs:
        for sign in ('positive', 'negative'):
            require(result[sign] == archived[f'people_{sign}'], f'{label}: participant sign count')


def derive(values, arms, seeds, margins, extra=None, zero_tolerance=1e-12):
    require(values.shape == (len(arms), len(margins), len(seeds))
            and np.isfinite(values).all() and ((values >= 0) & (values <= 100)).all(), 'BA axes or range')
    by_arm = dict(zip(arms, values))
    effects = dict(BASE_CONTRASTS) if set(ARMS) <= set(arms) else {}
    effects.update(extra or {})
    scores = {arm: estimate(value, seeds, zero_tolerance) for arm, value in by_arm.items()}
    contrasts = {}
    for term, weights in effects.items():
        delta = sum(coef * by_arm[arm] for arm, coef in weights.items())
        contrasts[term] = estimate(delta, seeds, zero_tolerance)
    return Grid(scores, contrasts, margins, {})


def check_grid(grid, receipt, name, *, check_signs=False):
    for arm, result in grid.scores.items():
        check(result, receipt['absolute'][arm], f'{name}, {arm}', check_signs=check_signs)
    for term, result in grid.effects.items():
        if term in receipt['contrasts']:
            check(result, receipt['contrasts'][term], f'{name}, {term}', check_signs=check_signs)


def factorial(data, checkpoint):
    study = f'factorial_{checkpoint}'
    receipt = read_json(data/f'{study}.json')
    arms, seeds = tuple(receipt['arms']), tuple(receipt['seeds'])
    require(set(arms) == set(ARMS) and seeds == SEEDS, 'Native factorial design')
    results = {}
    with np.load(data/f'{study}.npz', allow_pickle=False) as arrays:
        for key in (*REPEAT, *OA):
            prefix = f'{checkpoint}/{key}/'
            ba, counts, recall, rows, defined = (arrays[prefix + k] for k in
                                                 ('ba', 'support', 'recall', 'row_rates', 'cells'))
            saved = receipt['grids'][key]
            people, seed_count = saved['people'], len(seeds)
            require(counts.shape == (people, seed_count, 5) and counts.dtype.kind in 'iu' and (counts >= 0).all(),
                    'Native reference coverage axes')
            require(recall.shape == defined.shape == (len(arms), people, seed_count, 5)
                    and rows.shape == (*recall.shape, 5), 'Native stage arrays')
            np.testing.assert_array_equal(counts, np.broadcast_to(counts[:, :1], counts.shape))
            np.testing.assert_array_equal(defined > 0, np.isfinite(recall))
            np.testing.assert_allclose(recall, rows.diagonal(axis1=-2, axis2=-1), atol=1e-10, rtol=0)
            margins = counts[:, 0]
            require(margins.sum() == saved['query_occurrences'], f'{study}, {key}: total reference occurrences')
            np.testing.assert_array_equal(defined, np.broadcast_to(defined[:1, :, :1], defined.shape))
            np.testing.assert_array_equal(defined[0] > 0, counts > 0)
            np.testing.assert_allclose(np.nansum(rows, axis=-1), 100 * (defined > 0), atol=1e-10, rtol=0)
            grid = derive(ba, arms, seeds, margins, zero_tolerance=1e-10)
            require(set(grid.effects) == set(saved['contrasts']), 'Complete factorial contrast receipt')
            check_grid(grid, saved, f'{study}, {key}', check_signs=True)
            ia, ib = arms.index('A_P'), arms.index('A_P_B')
            for first, second in (('W', 'W'), ('N1', 'N1'), ('N2', 'N2'), ('N3', 'N3'), ('REM', 'REM'),
                                  ('N1', 'REM'), ('REM', 'N1')):
                i, j = STAGES.index(first), STAGES.index(second)
                delta = rows[ib, ..., i, j] - rows[ia, ..., i, j]
                paired = np.isfinite(delta).all(axis=1)
                result = estimate(delta[paired], seeds, zero_tolerance=1e-10)
                field, name = ('recall', first) if i == j else ('directed', f'{first}_to_{second}')
                check(result, saved['stage_diagnostics'][field][name], f'{study}, {key}, {name}', check_signs=True)
                grid.diagnostics[name] = result
            results[key] = grid
    for cohort in ('sc29', 'gx36m'):
        np.testing.assert_array_equal(results[f'{cohort}_0%'].margins, results[f'{cohort}_1%'].margins)
    np.testing.assert_array_equal(results['scorer1_common'].margins.sum(axis=1),
                                  results['scorer2_common'].margins.sum(axis=1))
    return results


def confusion_rates(counts, expected):
    require(counts.shape == expected and counts.dtype == np.int64 and (counts >= 0).all(), 'Confusion count axes')
    margins = counts.sum(axis=-1)
    common = margins[:1, :, :1]
    np.testing.assert_array_equal(margins, np.broadcast_to(common, margins.shape))
    defined = margins > 0
    recall = np.divide(100.*counts.diagonal(axis1=-2, axis2=-1), margins,
                       out=np.full(margins.shape, np.nan), where=defined)
    require(defined.any(axis=-1).all(), 'Each query cell contains one or more reference stages')
    return np.nanmean(recall, axis=-1), recall, common[0, :, 0]


def hmc_counts(data):
    receipt = read_json(data/'hmc.json')
    arms, seeds = tuple(receipt['arms']), tuple(receipt['seeds'])
    with np.load(data/'hmc_native.npz', allow_pickle=False) as native, \
         np.load(data/'hmc_endpoint.npz', allow_pickle=False) as endpoint:
        counts = np.concatenate([native['counts'], endpoint['counts']], axis=1)
    ba, recall, margins = confusion_rates(counts.transpose(1, 0, 2, 3, 4), (len(arms), 151, len(seeds), 5, 5))
    require(margins.sum() == 134512, 'HMC: total stage count')
    extra = {f'{kind}_with_P_minus_Rich46': {f'A_P_{kind}': 1, 'Rich46Ridge': -1} for kind in ('B', 'E')}
    grid = derive(ba, arms, seeds, margins, extra)
    check_grid(grid, receipt, 'hmc')
    a, b = map(arms.index, ('Rich46Ridge', 'A_P_B'))
    np.testing.assert_array_equal(counts[:, a, 0], counts[:, a, 1])
    rem = recall[..., STAGES.index('REM')]
    slots = np.isfinite(rem[a]).all(axis=1)
    for arm, i in (('Rich46Ridge', a), ('A_P_B', b)):
        check(estimate(rem[i, slots], seeds), receipt['rem']['absolute'][arm], f'HMC REM {arm}')
    grid.diagnostics['REM_vs_Rich46'] = estimate(rem[b, slots] - rem[a, slots], seeds)
    check(grid.diagnostics['REM_vs_Rich46'], receipt['contrasts']['B_with_P_minus_Rich46']['stage_recall']['REM'],
          'HMC paired REM recall versus Rich46')
    return grid


def amri_counts(data):
    receipt = read_json(data/'amri_corrected.json')
    arms, seeds = tuple(receipt['arms']), tuple(receipt['seeds'])
    results = {}
    with np.load(data/'amri_corrected.npz', allow_pickle=False) as arrays:
        for clock, target_queries in (('clock0', 8084), ('clock30', 7989)):
            ba, _, margins = confusion_rates(arrays[clock], (6, 13, 3, 2, 20, 5, 5))
            np.testing.assert_array_equal(margins[:, 0], margins[:, 1])
            query = margins[:, 0].sum(axis=(0, 2))
            require(np.all(query == target_queries), f'AMRI {clock}: query count per draw')
            saved = receipt['grids'][clock]
            for i, budget in enumerate(receipt['budgets']):
                grid = derive(ba[..., i, :].mean(axis=-1), arms, seeds, margins[:, i].sum(axis=1))
                check_grid(grid, dict(absolute=saved['absolute'][budget],
                                      contrasts={key: value[budget] for key, value in saved['contrasts'].items()}),
                           clock + '_' + budget)
                results[f'{clock}_{budget}'] = grid
    return results


def alignment_counts(data):
    receipt = read_json(data/'alignment.json')
    arms, seed = receipt['arms'], receipt['seed']
    require(arms == ['Aligned', 'Deranged', 'A_P_start'] and seed == SEEDS[0], 'Alignment arm identity')
    results = {}
    with np.load(data/'alignment.npz', allow_pickle=False) as arrays:
        for grid in ('gx36m_0%', 'gx36m_1%'):
            ba, _, margins = confusion_rates(arrays[f'{grid}_counts'], (3, 15, 1, 1, 20, 5, 5))
            result = derive(ba.mean(axis=(3, 4)), arms, (seed,), margins[:, 0].sum(axis=1),
                            {'aligned_minus_reassigned': {'Aligned': 1, 'Deranged': -1}})
            saved = receipt['results'][grid]
            np.testing.assert_allclose([x['mean'] for x in result.scores.values()], saved['ba_pct'], rtol=0, atol=1e-10)
            check(result.effects['aligned_minus_reassigned'], saved['contrast'], grid + ' reassignment')
            results[grid] = result
    np.testing.assert_array_equal(results['gx36m_0%'].margins, results['gx36m_1%'].margins)
    return results


def reconstruction(data):
    receipt = read_json(data/'reconstruction.json')
    require(receipt['arms'] == ['A_P_B', 'A_P_E'] and tuple(receipt['seeds']) == SEEDS
            and len(receipt['replay_exact']) == 6 and all(receipt['replay_exact'].values()), 'Reconstruction identity')
    with np.load(data/'reconstruction.npz', allow_pickle=False) as arrays:
        mae, mse, linear = (arrays[key] for key in ('head_mae', 'residual_mse', 'linear_mae'))
        for values in (mae, mse, linear):
            require(values.shape == (3, 2, 10, 3, 2) and np.isfinite(values).all() and (values >= 0).all(),
                    'Reconstruction metrics axes')
        np.testing.assert_allclose(linear, np.broadcast_to(linear[:1, :1], linear.shape), rtol=0, atol=1e-12)
        require(arrays['windows'].shape == (20, 2) and arrays['windows'][:, 0].sum() == 2542, 'VAL10 windows')
        gradient = arrays['gradient']
        require(receipt['gradient_arms'] == ['A_E', 'A_P_B', 'A_P_E'] and gradient.shape == (3, 3, 5, 2)
                and np.isfinite(gradient).all() and (gradient > 0).all(), 'Auxiliary gradient axes')
        ratio = gradient[:, 2] / gradient[:, 1]
        return dict(mae_b=mae[:, 0].mean(), mae_e=mae[:, 1].mean(), mae_linear=linear.mean(),
                    mae_difference=estimate((mae[:, 0] - mae[:, 1]).mean(axis=(2, 3)).T, SEEDS),
                    mse_difference=estimate((mse[:, 0] - mse[:, 1]).mean(axis=(2, 3)).T, SEEDS),
                    loss_ratio=np.median(ratio[..., 0]), gradient_ratio=np.median(ratio[..., 1]),
                    gradient_min=ratio[..., 1].min(), gradient_max=ratio[..., 1].max())


def signed(value, digits=2):
    text = f'{value:+.{digits}f}'
    return text[1:] if float(text) == 0 else text


def interval(result, digits=2):
    mean, lo, hi = (signed(value, digits) for value in (result['mean'], *result['ci95']))
    return f'${mean}$ [${lo}$, ${hi}$]'


def table(out, name, columns, headers, rows):
    row_end = r' \\'
    content = [r'\begin{tabular}{@{}' + columns + '@{}}', r'\toprule', ' & '.join(headers) + row_end, r'\midrule']
    content += [' & '.join(row) + row_end for row in rows]
    content += [r'\bottomrule', r'\end{tabular}']
    (out/f'{name}.tex').write_text('\n'.join(content) + '\n', encoding='utf-8')


def absolute_table(out, name, grids, labels):
    rows = [[label, *[f'{grids[key].scores[a]["mean"]:.2f}' for a in ARMS]] for key, label in labels.items()]
    table(out, name, 'lrrrrrr', ['Evaluation grid', *[NAMES[a] for a in ARMS]], rows)


def effects_table(out, name, grids, labels):
    rows = [[text, *[interval(grids[key].effects[term]) for key in labels]] for term, text in LABELS.items()]
    table(out, name, 'l' + 'r'*len(labels), ['Contrast', *labels.values()], rows)


def grid_csv(out, all_grids):
    fields = ['analysis', 'grid', 'metric', 'comparison', 'participants', 'mean', 'ci95_low', 'ci95_high',
              'positive', 'negative', *[f'seed_{s}' for s in SEEDS]]
    with (out/'estimates.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for study, grids in all_grids.items():
            for key, grid in grids.items():
                for metric, entries in (('BA (%)', grid.scores), ('BA (pp)', grid.effects),
                                        ('Stage comparison (pp)', grid.diagnostics)):
                    for name, result in entries.items():
                        writer.writerow(dict(analysis=study, grid=key, metric=metric, comparison=name,
                                             participants=result['n'], mean=result['mean'],
                                             ci95_low=result['ci95'][0], ci95_high=result['ci95'][1],
                                             positive=result['positive'], negative=result['negative'],
                                             **{f'seed_{s}': val for s, val in result['by_seed'].items()}))


def checkpoint_table(data, out):
    saved = read_json(data/'checkpoints.json')
    rows = []
    require(set(saved) == {f'{arm}:{seed}' for arm in ARMS for seed in SEEDS}, '18 checkpoint traces')
    for seed in SEEDS:
        starts = []
        for arm in ARMS:
            record = saved[f'{arm}:{seed}']
            trace = record['validation']
            require([row['step'] for row in trace] == list(range(0, 4001, 400)), 'VAL10 checkpoint grid')
            best = max(trace, key=lambda row: (row['ba_pct'], -row['step']))
            require(best['step'] == record['best_step'], 'Earliest maximum in VAL10 trace')
            starts.append(trace[0]['ba_pct'])
            rows.append([str(seed), NAMES[arm], f'{best["step"]:,}', f'{best["ba_pct"]:.2f}', f'{trace[-1]["ba_pct"]:.2f}'])
        np.testing.assert_allclose(starts, starts[0], atol=1e-10, rtol=0)
    table(out, 'checkpoints', 'llrrr', ['Seed', 'Arm', 'Selected step', 'Selected BA (\\%)', 'Terminal BA (\\%)'], rows)


def make_tables(data, out, terminal, best, repeat, population, amri):
    repeat_labels = {**dict(list(REPEAT.items())[:2]), 'amri_1%': 'AMRI (first sample)'}
    absolute_table(out, 'repeat_ba', repeat, repeat_labels)
    for label, grids in (('terminal', terminal), ('best', best)):
        absolute_table(out, f'{label}_native', grids, {**REPEAT, **OA})
        effects_table(out, f'{label}_repeat', grids, REPEAT)
        effects_table(out, f'{label}_oa', grids, OA)
    checkpoint_table(data, out)
    rows = [[REPEAT[key], LABELS[term], *[f'${signed(v)}$' for v in terminal[key].effects[term]['by_seed'].values()]]
            for key in tuple(REPEAT)[:2] for term in ('B_with_P', 'B_without_P', 'I_P_B', 'B_minus_E_with_P')]
    table(out, 'repeat_seeds', 'llrrr', ['Grid', 'Contrast', *map(str, SEEDS)], rows)
    metrics = ['N1', 'REM', 'N1_to_REM', 'REM_to_N1']
    rows = [[{**REPEAT, **OA}[key], *[interval(terminal[key].diagnostics[metric]) for metric in metrics]] for key in PRIMARY]
    table(out, 'stage_diagnostics', 'lrrrr', ['Grid', 'N1 recall', 'REM recall', r'N1$\to$REM', r'REM$\to$N1'], rows)

    references = read_json(data/'reference_support.json')
    rows = [[key, *[f'{epoch:,} ({people})' for epoch, people in zip(ref['epochs'], ref['participants'])]]
            for key, ref in references.items()]
    coverage_grids = [(REPEAT[key], terminal[key]) for key in tuple(REPEAT)[:2]]
    coverage_grids.extend(population.items())
    coverage_grids.append(('AMRI (first sample)', amri['clock0_1%']))
    for label, grid in coverage_grids:
        rows.append([label, *[f'{n:,} ({p})' for n, p in zip(grid.margins.sum(axis=0), (grid.margins > 0).sum(axis=0))]])
    table(out, 'coverage', 'lrrrrr', ['Grid', *STAGES], rows)
    hmc_only = {'HMC v1.1': 'HMC v1.1'}
    absolute_table(out, 'external_native', population, hmc_only)
    effects_table(out, 'external_effects', population, hmc_only)
    rows = [[label, *[f'{grid.scores[a]["mean"]:.2f}' for a in ('A_P', 'A_P_B', 'A_P_E')],
             *[interval(grid.effects[x]) for x in ('B_with_P', 'E_with_P')]] for label, grid in population.items()]
    table(out, 'population', 'lrrrrr', ['Population grid', '$A+P$', '$A+P+B$', '$A+P+E$', '$B$ increment', '$E$ increment'], rows)
    labels = {f'{clock}_{budget}': f'{where} ' + (r'($\sim$1\%)' if budget == '1%' else r'(0\%)')
              for clock, where in (('clock0', 'First sample'), ('clock30', '30 s offset')) for budget in ('1%', '0%')}
    absolute_table(out, 'amri_absolute', amri, labels)
    rows = [[label, *[interval(amri[name].effects[x]) for x in ('B_with_P', 'E_with_P', 'B_minus_E_with_P')]]
            for name, label in labels.items()]
    table(out, 'amri_sensitivity', 'lrrr', ['Alignment and support', '$B$ increment', '$E$ increment', '$B-E$ with $P$'], rows)


def historical_tables(data, out):
    saved = read_json(data/'historical.json')
    require(tuple(saved['seeds']) == SEEDS[:2], 'Historical seed set')
    rows = []
    for key in ('sc29_1%', 'gx36m_1%'):
        row = saved['grids'][key]
        rows.append([REPEAT[key], *[f'{row[a]:.2f}' for a in ('spectral28', 'rich46', 'boosting', 'joint')],
                     interval(row['joint_minus_rich46'])])
    table(out, 'historical_baselines', 'lrrrrr',
          ['Grid', 'Spectral28', 'Rich46 ridge', 'Rich46 boosting', '$A+P+B$', 'Joint minus Rich46 ridge'], rows)
    rows = [[label, *[interval(saved['grids'][key][kind]) for key in ('sc29_1%', 'gx36m_1%')]]
            for kind, label in (('head', 'Fixed response minus independent horizons'),
                                ('continuation', 'Measured target added to public continuation'))]
    table(out, 'historical_controls', 'lrr', ['Contrast', REPEAT['sc29_1%'], REPEAT['gx36m_1%']], rows)
    return saved['cnn']


def write_values(out, terminal, hmc, amri, alignment, held, cnn):
    primary_amri = amri['clock0_1%']
    macros = {}
    for name, key in (('Sc', 'sc29_1%'), ('Gx', 'gx36m_1%')):
        grid = terminal[key]
        for label, term in (('BOne', 'B_with_P'), ('EOne', 'E_with_P')):
            macros[name + label] = interval(grid.effects[term])
            macros[f'{name}{label}Point'] = f'${signed(grid.effects[term]["mean"])}$'
        macros.update({name + label: interval(grid.effects[term]) for label, term in
                       (('BEOne', 'B_minus_E_with_P'), ('BLow', 'B_without_P'),
                        ('ELow', 'E_without_P'), ('Interaction', 'I_P_B'))})
        spectral_gain = grid.scores['A_P']['mean'] - grid.scores['A']['mean']
        macros[f'{name}PPoint'] = f'${signed(spectral_gain)}$'
        macros[f'{name}AP'] = f'{grid.scores["A_P"]["mean"]:.2f}'
        macros[f'{name}Rem'] = interval(grid.diagnostics['REM'])
    macros['ScAPB'] = f'{terminal["sc29_1%"].scores["A_P_B"]["mean"]:.2f}'
    macros['ScAPE'] = f'{terminal["sc29_1%"].scores["A_P_E"]["mean"]:.2f}'
    for label, grid in (('Amri', primary_amri), ('AmriShift', amri['clock30_1%'])):
        for name, term in (('B', 'B_with_P'), ('E', 'E_with_P'), ('BE', 'B_minus_E_with_P')):
            macros[f'{label}{name}'] = interval(grid.effects[term])
            if name in ('B', 'E'):
                macros[f'{label}{name}Point'] = f'${signed(grid.effects[term]["mean"])}$'
    macros.update(GxNToRem=interval(terminal['gx36m_1%'].diagnostics['N1_to_REM']),
                  HmcJoint=f'{hmc.scores["A_P_B"]["mean"]:.2f}', HmcRich=f'{hmc.scores["Rich46Ridge"]["mean"]:.2f}',
                  HmcBRich=interval(hmc.effects['B_with_P_minus_Rich46']),
                  HmcRemRich=interval(hmc.diagnostics['REM_vs_Rich46']),
                  AmriAP=f'{primary_amri.scores["A_P"]["mean"]:.2f}',
                  AmriAPB=f'{primary_amri.scores["A_P_B"]["mean"]:.2f}',
                  AmriAPE=f'{primary_amri.scores["A_P_E"]["mean"]:.2f}',
                  AmriBNoP=interval(primary_amri.effects['B_without_P']),
                  AmriENoP=interval(primary_amri.effects['E_without_P']),
                  AmriInteraction=interval(primary_amri.effects['I_P_B']),
                  AlignmentZero=interval(alignment['gx36m_0%'].effects['aligned_minus_reassigned']),
                  AlignmentOne=interval(alignment['gx36m_1%'].effects['aligned_minus_reassigned']),
                  HeldB=f'{held["mae_b"]:.3f}', HeldE=f'{held["mae_e"]:.3f}', HeldLinear=f'{held["mae_linear"]:.3f}',
                  HeldMAE=interval(held['mae_difference'], 3), HeldMSE=interval(held['mse_difference'], 4),
                  HeldLossRatio=f'{held["loss_ratio"]:.2f}', HeldNormRatio=f'{held["gradient_ratio"]:.2f}',
                  HeldNormMin=f'{held["gradient_min"]:.2f}', HeldNormMax=f'{held["gradient_max"]:.2f}',
                  CnnBA=f'{cnn["ba"]:.2f}', CnnDifference=interval(cnn['paired_ba']),
                  CnnPasses=f'{cnn["passes"]:,}', CnnSteps=f'{cnn["steps"]:,}')
    (out/'values.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in macros.items()), encoding='utf-8')


def replay(data, out):
    from figures import geometry, repeat_effects

    validate_inputs(data)
    terminal, best = (factorial(data, rule) for rule in ('terminal', 'best'))
    hmc = hmc_counts(data)
    amri = amri_counts(data)
    alignment = alignment_counts(data)
    held = reconstruction(data)
    for key in terminal:
        np.testing.assert_array_equal(terminal[key].margins, best[key].margins)
    population = {'OA scorer 1': terminal['scorer1'], 'OA scorer 2': terminal['scorer2'],
                  'HMC v1.1': hmc}
    repeat = {**terminal, 'amri_1%': amri['clock0_1%']}
    out.mkdir(parents=True, exist_ok=True)
    make_tables(data, out, terminal, best, repeat, population, amri)
    cnn = historical_tables(data, out)
    write_values(out, terminal, hmc, amri, alignment, held, cnn)
    grid_csv(out, {'Terminal': terminal, 'VAL10 max': best, 'HMC': {'hmc': hmc},
                   'Corrected AMRI': amri, 'Residual reassignment': alignment})
    from level_replay import write_level
    from practical_replay import write_practical
    levels = write_level(data, out, terminal, amri, read_json, require, interval, signed)
    write_practical(data, out, terminal, amri, levels)
    geometry(out/'geometry.pdf')
    repeat_effects(out/'repeat_effects.pdf', levels)
    from spectral_exhibits import write_spectral
    write_spectral(data, out, terminal, hmc, amri, read_json=read_json, interval=interval, signed=signed,
                   table=table, confusion_rates=confusion_rates, weights=BASE_CONTRASTS['I_P_B'])
    print('Verified factorial, matched level, practical references, population, AMRI, reassignment and reconstruction inputs.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE/'data')
    parser.add_argument('--out', type=Path, default=HERE/'generated')
    args = parser.parse_args()
    replay(args.data, args.out)
