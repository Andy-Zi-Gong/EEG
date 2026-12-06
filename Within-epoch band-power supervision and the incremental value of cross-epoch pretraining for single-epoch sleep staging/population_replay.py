"""Rebuild the major revision population metrics, tables and figure from frozen cells."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from replay import HERE, SEEDS, STAGES, estimate, read_json, resamples, validate_inputs
from population_figures import design_figure, effect_figure

ARMS = ('A', 'A_P', 'A_B', 'A_P_B')
GRIDS = {'scorer1_common': 'OA scorer 1', 'hmc': 'HMC', 'scorer2_common': 'OA scorer 2'}
ARM_NAMES = dict(zip(ARMS, ('$A$', '$A+P$', '$A+B$', '$A+P+B$')))
ARM_NAMES.update(Rich46Ridge='Rich46 ridge', SupervisedMSCNN='Supervised CNN')
METRICS = {'BA': 'BA', 'F1': 'Macro-F1', 'accuracy': 'Accuracy', 'kappa': r"Cohen's $\kappa$"}
CONTRASTS = {
    'without': ('A_B', 'A'),
    'with': ('A_P_B', 'A_P'),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def restore_oa(archive, grid, arm_indices):
    prefix = f'terminal/{grid}/'
    rates = archive[prefix + 'row_rates'][arm_indices]
    cells = archive[prefix + 'cells'][arm_indices]
    support = archive[prefix + 'support']
    present = np.broadcast_to(support[None] > 0, cells.shape)
    check(np.array_equal(cells, present), 'Each OA cell must have zero or one reference row')
    check(np.array_equal(np.isfinite(rates), np.broadcast_to(present[..., None], rates.shape)),
          'OA row-rate availability disagrees with support')
    scaled = np.where(present[..., None], rates * support[None, ..., None] / 100, 0)
    counts = np.rint(scaled).astype(np.int64)
    residual = float(np.max(np.abs(counts - scaled)))
    check(residual < 1e-9 and (counts >= 0).all(), 'Ambiguous OA count reconstruction')
    np.testing.assert_array_equal(counts.sum(axis=-1), np.broadcast_to(support[None], cells.shape))
    m = measures(counts)
    np.testing.assert_allclose(m['BA'], archive[prefix + 'ba'][arm_indices], rtol=0, atol=1e-10)
    np.testing.assert_allclose(m['recall'], archive[prefix + 'recall'][arm_indices], rtol=0, atol=1e-10)
    return counts, residual


def count_grids(data):
    factorial = read_json(data / 'factorial_terminal.json')
    hmc = read_json(data / 'hmc.json')
    index = [factorial['arms'].index(arm) for arm in ARMS]
    check(tuple(factorial['seeds']) == SEEDS and tuple(hmc['seeds']) == SEEDS[:2], 'Seed axis')
    grids, reconstruction = {}, {}
    with np.load(data / 'factorial_terminal.npz', allow_pickle=False) as oa, \
         np.load(data / 'hmc_native.npz', allow_pickle=False) as clinical, \
         np.load(data / 'oa_cnn_counts.npz', allow_pickle=False) as supervised:
        order = ARMS + ('Rich46Ridge',)
        hmc_index = [hmc['arms'].index(arm) for arm in order]
        grids['hmc'] = dict((arm, values) for arm, values in
                            zip(order, clinical['counts'][:, hmc_index].transpose(1, 0, 2, 3, 4)))
        for grid in ('scorer1_common', 'scorer2_common'):
            restored, reconstruction[grid] = restore_oa(oa, grid, index)
            check(restored.shape == (4, 96, 3, 5, 5), 'OA shape')
            match = supervised[grid]
            np.testing.assert_array_equal(restored[:, :, :2], match[:4])
            np.testing.assert_array_equal(match[4, :, 0], match[4, :, 1])
            grids[grid] = dict(zip(ARMS, restored), SupervisedMSCNN=match[4, :, :1])
    # Each scorer must have the same number of queries and prediction marginals per fit.
    for arm in (*ARMS, 'SupervisedMSCNN'):
        np.testing.assert_array_equal(grids['scorer1_common'][arm].sum(axis=-2),
                                      grids['scorer2_common'][arm].sum(axis=-2))
    for grid, arms in grids.items():
        counts = arms['A']
        units, epochs = (151, 134512) if grid == 'hmc' else (96, 89627)
        truth = counts[:, 0].sum(axis=-1)
        check(truth.shape == (units, 5) and truth.sum() == epochs, 'Query accounting')
        for arm_counts in arms.values():
            check(np.issubdtype(arm_counts.dtype, np.integer) and (arm_counts >= 0).all(), 'Invalid counts')
            support = arm_counts.sum(axis=-1)
            np.testing.assert_array_equal(support, np.broadcast_to(truth[:, None, :], support.shape))
    return grids, reconstruction


def measures(counts):
    truth, predicted = counts.sum(axis=-1), counts.sum(axis=-2)
    tp = np.diagonal(counts, axis1=-2, axis2=-1)
    totals = truth.sum(axis=-1)
    check((totals > 0).all(), 'Empty population query')
    acc = tp.sum(axis=-1) / totals
    by_chance = ((truth.astype(np.float64) * predicted).sum(axis=-1) / totals.astype(np.float64)**2)
    check((by_chance < 1).all(), 'Undefined kappa on population grid')
    with np.errstate(divide='ignore', invalid='ignore'):
        recall = np.where(truth > 0, 100 * tp / truth, np.nan)
        f1 = np.where(truth > 0, 200 * tp / (truth + predicted), np.nan)
    return dict(BA=np.nanmean(recall, axis=-1), F1=np.nanmean(f1, axis=-1), accuracy=100 * acc,
                kappa=(acc - by_chance) / (1 - by_chance), recall=recall)


def summaries(grids, data):
    receipt = read_json(data / 'factorial_terminal.json')
    clinical = read_json(data / 'hmc.json')
    out = {}
    for grid, counts in grids.items():
        seeds = SEEDS[:2] if grid == 'hmc' else SEEDS
        stage_counts = counts['A'][:, 0].sum(axis=-1)
        stats = {arm: measures(cm) for arm, cm in counts.items()}
        stage_support = dict(zip(STAGES, [(int(epochs), int(units)) for epochs, units in
                                          zip(stage_counts.sum(axis=0), (stage_counts > 0).sum(axis=0))]))
        metrics = {}
        for metric in (*METRICS, *STAGES):
            if metric in STAGES:
                present = stage_counts[:, STAGES.index(metric)] > 0
                values = {arm: m['recall'][present, :, STAGES.index(metric)] for arm, m in stats.items()}
            else:
                values = {arm: m[metric] for arm, m in stats.items()}
            numbers = {arm: estimate(cell, seeds[:cell.shape[1]]) for arm, cell in values.items()}
            without = values['A_B'] - values['A']
            with_p = values['A_P_B'] - values['A_P']
            interaction = with_p - without
            numbers.update(without=estimate(without, seeds), **{'with': estimate(with_p, seeds)},
                           interaction=estimate(interaction, seeds))
            if grid == 'hmc':
                numbers['versus_reference'] = estimate(values['A_P_B'] - values['Rich46Ridge'], seeds)
            else:
                numbers['versus_reference'] = estimate(values['A_P_B'][:, :2] - values['SupervisedMSCNN'], seeds[:2])
                numbers['joint_matched'] = estimate(values['A_P_B'][:, :2], seeds[:2])
                numbers['SupervisedMSCNN']['by_seed'] = {'20261204': numbers['SupervisedMSCNN']['mean']}
            if metric == 'BA':
                saved = clinical['absolute'] if grid == 'hmc' else receipt['grids'][grid]['absolute']
                for arm in ARMS:
                    np.testing.assert_allclose([numbers[arm]['mean'], *numbers[arm]['ci95']],
                                               [saved[arm]['mean'], *saved[arm]['ci95']], rtol=0, atol=1e-9)
                unit = interaction.mean(axis=1)
                draws = unit[resamples(len(unit))].mean(axis=1)
                leave_one = (unit.sum() - unit) / (len(unit) - 1)
                numbers['interaction']['ci97_5'] = np.percentile(draws, [1.25, 98.75]).tolist()
                numbers['interaction']['leave_one'] = [float(leave_one.min()), float(leave_one.max())]
            metrics[metric] = numbers
        out[grid] = dict(metrics=metrics, stage_support=stage_support, seeds=list(seeds))
    return out


def n1_confusion(grids):
    """Compare N1 reference-row distributions on identical within-grid queries."""
    stage = STAGES.index('N1')
    result = {}
    for grid, arms in grids.items():
        matched_seeds = SEEDS[:arms['A_P'].shape[1]]
        support = arms['A_P'][:, 0, stage].sum(axis=-1)
        present = support > 0
        denominator = support[present, None, None]
        baseline = 100 * arms['A_P'][present, :, stage] / denominator
        joint = 100 * arms['A_P_B'][present, :, stage] / denominator
        difference = joint - baseline
        np.testing.assert_allclose(difference.sum(axis=-1), 0, rtol=0, atol=1e-12)
        result[grid] = {
            label: {'A_P': estimate(baseline[..., j], matched_seeds),
                    'A_P_B': estimate(joint[..., j], matched_seeds),
                    'with': estimate(difference[..., j], matched_seeds)}
            for j, label in enumerate(STAGES)
        }
    return result


def decimal(value, digits=2, signed=False):
    return f'{value:{"+" if signed else ""}.{digits}f}'


def tex_interval(result, digits=2, signed=False, key='ci95'):
    mean = decimal(result['mean'], digits, signed)
    low, high = (decimal(x, digits, signed) for x in result[key])
    return f'${mean}$ [$%s$, $%s$]' % (low, high)


def table(out, name, alignment, headers, rows):
    lines = [rf'\begin{{tabular}}{{@{{}}{alignment}@{{}}}}', r'\toprule', ' & '.join(headers) + r' \\', r'\midrule']
    lines.extend(' & '.join(map(str, row)) + r' \\' for row in rows)
    lines += [r'\bottomrule', r'\end{tabular}']
    (out / f'{name}.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def exhibits(result, receipt, n1, out):
    metric = lambda grid, name: result[grid]['metrics'][name]
    role_names = ['OA scorer 1', 'HMC', 'OA scorer 2 (sensitivity)']
    table(out, 'mr_population_ba', 'lcccc', ['Grid', *map(ARM_NAMES.get, ARMS)],
          [[label, *(tex_interval(metric(grid, 'BA')[arm]) for arm in ARMS)]
           for grid, label in zip(GRIDS, role_names)])
    for key, label in METRICS.items():
        digits = 3 if key == 'kappa' else 2
        table(out, f'mr_{key}_effects', 'lccc', ['Grid', r'$\Delta_{B\mid\neg P}$', r'$\Delta_{B\mid P}$', 'Interaction'],
              [[name, *(tex_interval(metric(grid, key)[effect], digits, True)
                        for effect in ('without', 'with', 'interaction'))] for grid, name in GRIDS.items()])
        if key != 'BA':
            table(out, f'mr_{key}_absolute', 'lcccc', ['Grid', *map(ARM_NAMES.get, ARMS)],
                  [[name, *(tex_interval(metric(grid, key)[arm], digits) for arm in ARMS)]
                   for grid, name in GRIDS.items()])
    grid_subset = ('scorer1_common', 'hmc')
    table(out, 'minor_metric_interactions', 'lccc', ['Metric', *GRIDS.values()],
          [[label, *(tex_interval(metric(grid, key)['interaction'], 3 if key == 'kappa' else 2, True)
                     for grid in GRIDS)] for key, label in METRICS.items()])
    stage_rows = []
    for stage in STAGES:
        row = [r'\textbf{N1}' if stage == 'N1' else stage]
        for grid in grid_subset:
            joint = decimal(metric(grid, stage)['A_P_B']['mean'])
            row.extend([rf'\textbf{{{joint}}}' if stage == 'N1' else joint,
                        tex_interval(metric(grid, stage)['with'], signed=True)])
        stage_rows.append(row)
    table(out, 'mr_stage_main', 'lcccc', ['Stage', 'OA joint', r'OA $\Delta_{B\mid P}$', 'HMC joint', r'HMC $\Delta_{B\mid P}$'], stage_rows)
    table(out, 'minor_n1_confusion', 'lccc', ['Prediction', *GRIDS.values()],
          [[stage, *(tex_interval(n1[grid][stage]['with'], signed=True) for grid in GRIDS)] for stage in STAGES])
    for grid, name in GRIDS.items():
        reference = 'Rich46Ridge' if grid == 'hmc' else 'SupervisedMSCNN'
        table(out, f'mr_{grid}_recall', 'lrrrrrr',
              ['Stage', 'Epochs (units)', *map(ARM_NAMES.get, ARMS), ARM_NAMES[reference]],
              [[stage, '{:,} ({})'.format(*result[grid]['stage_support'][stage]),
                *(decimal(metric(grid, stage)[arm]['mean']) for arm in (*ARMS, reference))] for stage in STAGES])
        table(out, f'mr_{grid}_stage_effects', 'lccc',
              ['Stage', r'$\Delta_{B\mid\neg P}$', r'$\Delta_{B\mid P}$', 'Joint minus reference'],
              [[stage, *(tex_interval(metric(grid, stage)[effect], signed=True)
                         for effect in ('without', 'with', 'versus_reference'))] for stage in STAGES])
    table(out, 'mr_references', 'llccc', ['Grid', 'Metric', 'Joint', 'Reference', 'Difference'],
          [[name, label,
            tex_interval(metric(grid, key)['A_P_B' if grid == 'hmc' else 'joint_matched'], digits),
            tex_interval(metric(grid, key)['Rich46Ridge' if grid == 'hmc' else 'SupervisedMSCNN'], digits),
            tex_interval(metric(grid, key)['versus_reference'], digits, True)]
           for grid, name in GRIDS.items() for key, label in METRICS.items()
           for digits in [3 if key == 'kappa' else 2]])
    timing = {(row['seed'], row['arm']): row for row in receipt['training']}
    check(len(timing) == 12 and all(row['updates'] == 4000 for row in timing.values()), 'Timing scope')
    time_rows = []
    for seed in SEEDS:
        seconds = {arm: timing[seed, arm]['seconds'] for arm in ARMS}
        increase = [100 * (seconds[full] / seconds[base] - 1) for full, base in CONTRASTS.values()]
        check(all(value > 0 for value in increase), 'Unexpected timing difference')
        time_rows.append([seed, *(f'{seconds[arm]/60:.2f}' for arm in ARMS),
                          *(f'{v:+.1f}' for v in increase), timing[seed, 'A_B']['remapped']])
    table(out, 'mr_wall_times', 'lrrrrrrr', ['Seed', *map(ARM_NAMES.get, ARMS),
          r'$B$ without $P$ (\%)', r'$B$ with $P$ (\%)', 'Remaps'], time_rows)
    table(out, 'mr_uncertainty', 'lccc', ['Focal grid', r'97.5\% interval', 'Seed range', 'Leave-one-out range'],
          [[GRIDS[grid], tex_interval(metric(grid, 'BA')['interaction'], signed=True, key='ci97_5'),
            r'$[{:+.2f}, {:+.2f}]$'.format(*sorted(metric(grid, 'BA')['interaction']['by_seed'].values())[::len(result[grid]['seeds'])-1]),
            r'$[{:+.2f}, {:+.2f}]$'.format(*metric(grid, 'BA')['interaction']['leave_one'])] for grid in grid_subset])
    design_figure(out / 'population_design.pdf')
    effect_figure(out / 'population_effects.pdf', GRIDS, result)


def export_csv(result, out):
    fields = ('grid', 'metric', 'arm_or_contrast', 'unit_count', 'estimate', 'ci95_low', 'ci95_high',
              *[f'seed_{seed}' for seed in (*SEEDS, 20261204)])
    with (out / 'population_metrics.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for grid, info in result.items():
            for metric, measures_by_arm in info['metrics'].items():
                for name, stats in measures_by_arm.items():
                    writer.writerow([grid, metric, name, stats['n'], stats['mean'], *stats['ci95'],
                                     *(stats['by_seed'].get(str(seed), '') for seed in (*SEEDS, 20261204))])


def export_confusions(grids, n1, out):
    archive = {'native_arms': np.array(ARMS), 'stages': np.array(STAGES),
               'oa_seeds': np.array(SEEDS), 'hmc_seeds': np.array(SEEDS[:2]), 'oa_cnn_seed': np.array(20261204)}
    for grid, arms in grids.items():
        archive[grid] = np.stack([arms[arm] for arm in ARMS])
        reference = 'Rich46Ridge' if grid == 'hmc' else 'SupervisedMSCNN'
        archive[grid + '_reference'] = arms[reference][:, 0]
    np.savez_compressed(out / 'population_counts.npz', **archive)
    with (out / 'n1_confusion.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['grid', 'predicted_stage_of_reference_N1', 'arm_or_contrast', 'unit_count',
                         'estimate', 'ci95_low', 'ci95_high', *[f'seed_{seed}' for seed in SEEDS]])
        for grid in GRIDS:
            for stage, effects in n1[grid].items():
                for arm, value in effects.items():
                    writer.writerow([grid, stage, arm, value['n'], value['mean'], *value['ci95'],
                                     *(value['by_seed'].get(str(seed), '') for seed in SEEDS)])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE / 'data')
    parser.add_argument('--out', type=Path, default=HERE / 'generated')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    validate_inputs(args.data)
    grids, reconstruction = count_grids(args.data)
    result = summaries(grids, args.data)
    n1 = n1_confusion(grids)
    for grid in grids:
        np.testing.assert_allclose(n1[grid]['N1']['with']['ci95'], result[grid]['metrics']['N1']['with']['ci95'], rtol=0, atol=1e-10)
    exhibits(result, read_json(args.data / 'major_revision_receipt.json'), n1, args.out)
    export_csv(result, args.out)
    export_confusions(grids, n1, args.out)
    for grid in GRIDS:
        ba, f1 = (result[grid]['metrics'][key]['interaction'] for key in ('BA', 'F1'))
        print(f"{grid}: BA interaction {ba['mean']:+.2f}, macro-F1 interaction {f1['mean']:+.2f}")
    print('Maximum OA count reconstruction residual:', max(reconstruction.values()))


if __name__ == '__main__':
    main()
