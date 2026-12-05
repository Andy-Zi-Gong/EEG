"""Build the reframed manuscript's exhibits from verified historical estimates.

This module does not fit a model, open a reference file or acquire a new cohort.
Precision scenarios are conditional on fixed fits, not estimates of external performance.
"""
from math import ceil, sqrt
from statistics import NormalDist
import csv

import numpy as np

from figures import BLUE, GOLD, GRID, INK, TEAL, plt, save

POPULATION = (
    ('OAone', 'OA, scorer 1', 'OA scorer 1', 'scorer1_common', 3),
    ('OAtwo', 'OA, scorer 2', 'OA scorer 2', 'scorer2_common', 3),
    ('HMC', 'HMC', 'HMC', None, 2),
)
FOUR = ('A', 'A_P', 'A_B', 'A_P_B')


def population_grids(terminal, hmc):
    return [(code, label, name, part, seeds, terminal[part] if part is not None else hmc)
            for code, label, name, part, seeds in POPULATION]


def draw_forest(path, pop, terminal, amri):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.3),
                                      gridspec_kw={'width_ratios': [1.01, 1.30]})

    def axes(ax, title, labels, limits, ticks):
        ys = list(range(len(labels) - 1, -1, -1))
        ax.set_title(title, loc='left', fontweight='bold', fontsize=9.6, pad=9)
        ax.set(yticks=ys, yticklabels=labels, xlim=limits, xticks=ticks,
               ylim=(-0.62, len(labels) - 0.41))
        ax.tick_params(axis='y', length=0, pad=5, labelsize=8.2)
        ax.tick_params(axis='x', labelsize=8.2, length=3, color=GRID)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, lw=.45, alpha=.68)
        ax.axvline(0, color=INK, lw=.85, alpha=.72, zorder=1)
        for sp in ('top', 'left', 'right'):
            ax.spines[sp].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        return ys

    def point(ax, y, term, color, marker):
        mean = term['mean']
        low, high = term['ci95']
        ax.errorbar(mean, y, xerr=[[mean-low], [high-mean]], fmt=marker, markersize=4.5,
                    lw=1.15, capsize=2, markeredgewidth=.9, color=color, zorder=3)

    ys = axes(left, 'a  Increment from adding $B$', [x[1] for x in pop], (-.7, 7.6), (0, 2, 4, 6))
    for y, row in zip(ys, pop):
        effects = row[-1].effects
        point(left, y + .15, effects['B_without_P'], GOLD, 's')
        point(left, y - .15, effects['B_with_P'], BLUE, 'o')
    left.set_xlabel('Change in balanced accuracy (pp)', fontsize=8.3)
    left.legend(handles=[plt.Line2D([0], [0], color=GOLD, marker='s', lw=1.1, markersize=4.5),
                         plt.Line2D([0], [0], color=BLUE, marker='o', lw=1.1, markersize=4.5)],
                labels=['Without $P$', 'With $P$'], loc='lower center',
                bbox_to_anchor=(.5, -.43), ncol=2, columnspacing=.8, handlelength=1.5,
                frameon=False, borderaxespad=0, fontsize=8.2)

    labels = [x[1] for x in pop] + ['SC29', 'GX36M', 'AMRI, first sample', 'AMRI, +30 s']
    grids = [row[-1] for row in pop] + [terminal['sc29_1%'], terminal['gx36m_1%'],
                                       amri['clock0_1%'], amri['clock30_1%']]
    ys = axes(right, 'b  Direct interaction $I_B$', labels, (-5.85, 6.7), (-5, -2.5, 0, 2.5, 5))
    right.axhline(3.5, color=GRID, lw=.85)
    right.axhline(1.5, color=GRID, lw=.85)
    for i, (y, grid) in enumerate(zip(ys, grids)):
        color, marker = (BLUE, 'o') if i < 3 else (TEAL, 'D') if i < 5 else (GOLD, '^')
        point(right, y, grid.effects['I_P_B'], color, marker)
    right.set_xlabel(r'$B$ increment with $P$ minus without $P$ (pp)', fontsize=8.3)
    fig.subplots_adjust(left=.133, right=.985, bottom=.26, top=.866, wspace=.52)
    save(fig, path)


def planning_rows(data, pop, read_json, confusion_rates, weights):
    factorial_arms = read_json(data/'factorial_terminal.json')['arms']
    hmc_meta = read_json(data/'hmc.json')
    hmc_arms = hmc_meta['arms']
    # Native counts occupy the first positions in the concatenated HMC receipt.
    summaries = []
    with np.load(data/'factorial_terminal.npz', allow_pickle=False) as fa, \
            np.load(data/'hmc_native.npz', allow_pickle=False) as hmc:
        counts = hmc['counts'].transpose(1, 0, 2, 3, 4)
        old_hmc_arms = tuple(hmc_arms[:len(counts)])
        if set(old_hmc_arms) != {*FOUR, 'Rich46Ridge'}:
            raise ValueError('HMC native factorial arm order disagrees with archive')
        ba_hmc, _, _ = confusion_rates(counts, (5, 151, len(hmc_meta['seeds']), 5, 5))
        for _, _, name, part, _, result in pop:
            if part is not None:
                ba, arms = fa[f'terminal/{part}/ba'], factorial_arms
            else:
                ba, arms = ba_hmc, old_hmc_arms
            delta = sum(coef*ba[arms.index(arm)] for arm, coef in weights.items()).mean(axis=1)
            np.testing.assert_allclose(delta.mean(), result.effects['I_P_B']['mean'], atol=1e-10, rtol=0)
            summaries.append((name, len(delta), float(delta.std(ddof=1))))
    return summaries


def write_spectral(data, out, terminal, hmc, amri, *, read_json, interval, signed, table,
                   confusion_rates, weights):
    pop = population_grids(terminal, hmc)
    draw_forest(out/'spectral_interaction.pdf', pop, terminal, amri)
    rows = [[label, str(grid.effects['I_P_B']['n']), str(grid.margins.sum()),
             *[f'{grid.scores[a]["mean"]:.2f}' for a in FOUR]]
            for _, label, _, _, _, grid in pop]
    table(out, 'spectral_population', 'lrrrrrr',
          ['Grid', 'Units', 'Epochs', '$A$', '$A+P$', '$A+B$', '$A+P+B$'], rows)
    terms = ('B_without_P', 'B_with_P', 'I_P_B')
    table(out, 'spectral_population_effects', 'lrrr',
          ['Grid', '$B$ without $P$', '$B$ with $P$', '$I_B$'],
          [[label, *[interval(grid.effects[term]) for term in terms]] for _, label, _, _, _, grid in pop])
    seed_keys = read_json(data/'factorial_terminal.json')['seeds']
    seed_rows = [[label, *[f'${signed(value)}$' if (value := grid.effects['I_P_B']['by_seed'].get(str(seed)))
                           is not None else '\\textemdash' for seed in seed_keys]]
                 for _, label, _, _, _, grid in pop]
    table(out, 'spectral_population_seeds', 'lrrr', ['Grid', *map(str, seed_keys)], seed_rows)
    amri_rows = []
    for clock, grid_name in (('clock0', 'First sample'), ('clock30', '+30 s')):
        for budget, name in (('0%', r'0\%'), ('1%', r'$\sim$1\%')):
            grid = amri[f'{clock}_{budget}']
            amri_rows.append([f'{grid_name}, {name}', *[interval(grid.effects[term]) for term in terms]])
    table(out, 'spectral_amri', 'lrrr', ['Alignment and support', '$B$ without $P$', '$B$ with $P$', '$I_B$'],
          amri_rows)
    macros = {}
    for code, _, _, _, _, grid in pop:
        for term, suffix in (('B_without_P', 'Without'), ('B_with_P', 'With'), ('I_P_B', 'Interaction')):
            r = grid.effects[term]
            macros[f'Px{code}{suffix}'] = interval(r)
            macros[f'Px{code}{suffix}Point'] = f'${signed(r["mean"])}$'
    for code, grid in (('AmriFirst', amri['clock0_1%']), ('AmriShift', amri['clock30_1%']),
                       ('ScSource', terminal['sc29_0%']), ('GxSource', terminal['gx36m_0%'])):
        r = grid.effects['I_P_B']
        macros[f'Px{code}Interaction'] = interval(r)
        macros[f'Px{code}InteractionPoint'] = f'${signed(r["mean"])}$'
    (out/'spectral_values.tex').write_text(''.join(f'\\newcommand{{\\{key}}}{{{value}}}\n'
                                                for key, value in macros.items()), encoding='utf-8')

    summaries = planning_rows(data, pop, read_json, confusion_rates, weights)
    with (out/'spectral_planning.tsv').open('w', encoding='utf-8', newline='') as handle:
        w = csv.writer(handle, delimiter='\t', lineterminator='\n')
        w.writerow(['Historical proxy', 'Historical n', 'SD of paired interaction (pp)',
                    'Nominal 95% normal half-width at n=55 (pp)',
                    'Nominal 95% normal half-width at n=255 (pp)',
                    'n at 90% per-source power if true I=-2.50 and delta=1.00 pp'])
        z95, z90 = NormalDist().inv_cdf(.975), NormalDist().inv_cdf(.90)
        for label, n, sd in (*summaries, ('25% inflation of largest SD', '', 1.25*max(x[2] for x in summaries))):
            half_width = [z95*sd/sqrt(m) for m in (55, 255)]
            n_goal = ceil(((z95 + z90)*sd/(2.50 - 1.00))**2)
            w.writerow([label, n, f'{sd:.3f}', *[f'{v:.3f}' for v in half_width], n_goal])
