"""Vector figures for the population analysis in the revised paper."""
import numpy as np

from figures import (plt, INK, BLUE, TEAL, GOLD, GRID, PALE, ENCODER, ENCODER_EDGE,
                     LABEL, LABEL_EDGE, box, arrow, marker, point, save)


def design_figure(path):
    fig, ax = plt.subplots(figsize=(6.66, 3.40))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 12), ylim=(0, 7.3))
    ax.axis('off')
    ax.text(.15, 7, 'a   Four recipes on FIT16 waveforms', weight='bold', fontsize=10.5)
    for text, explanation, y, color in [
        ('$A$', 'Masked latent prediction in every arm', 6.39, BLUE),
        ('$P$', 'Masked log band-power prediction', 5.79, TEAL),
        ('$B$', 'Cross-epoch recipe with measured changes', 5.19, GOLD),
    ]:
        ax.text(.2, y, text, fontsize=10, weight='bold', color=color)
        ax.text(.64, y, explanation, fontsize=8.9, color=INK)
    centers = (6.56, 7.70, 8.85, 10.0, 11.14)
    ax.text(8.85, 6.86, r'$B$ pair window, relative epoch starts', ha='center', fontsize=8.6)
    for i, x in enumerate(centers):
        face, edge = (ENCODER, ENCODER_EDGE) if i in (0, 4) else (PALE, GRID)
        box(ax, x-.48, 6.05, .96, .48, f'{30*i} s', face, edge, fontsize=8.4)
    ax.text(8.85, 5.75, 'All five epochs supply target descriptors', ha='center', fontsize=8.4)
    box(ax, 7.56, 4.65, 2.58, .52, 'Pair head', ENCODER, ENCODER_EDGE, fontsize=8.5)
    for x, end in ((centers[0], 7.6), (centers[-1], 10.10)):
        ax.plot([x, x], [6.02, 5.20], lw=.95, color=BLUE)
        arrow(ax, (x, 5.20), (end, 4.98), BLUE)
    ax.text(8.85, 4.38, 'Only endpoints enter the pair head', ha='center', fontsize=8.4, color=BLUE)
    for x, name in zip((.78, 2.18, 3.58, 4.98), ('$A$', '$A+P$', '$A+B$', '$A+P+B$')):
        box(ax, x-.60, 4.43, 1.20, .47, name, PALE, GRID, fontsize=9)
    ax.plot([.15, 11.83], [3.96, 3.96], color=GRID, lw=.9)
    ax.text(.15, 3.58, 'b   Population staging', weight='bold', fontsize=10.5)
    box(ax, 3.48, 2.68, 5.20, .59, 'FIT16 labels select and fit the ridge readout', LABEL, LABEL_EDGE, fontsize=8.7)
    ax.text(8.20, 2.37, 'fixed weights', fontsize=7.9, color=TEAL)
    arrow(ax, (7.98, 2.63), (7.98, 2.12), TEAL, linestyle='dashed')
    stages = [(0.18, 2.43, 'One 30 s EEG epoch', PALE, GRID),
              (3.11, 2.30, 'Frozen encoder', ENCODER, ENCODER_EDGE),
              (6.00, 2.35, 'Source-only ridge', PALE, GRID),
              (8.89, 2.91, 'W, N1, N2, N3 or REM', PALE, GRID)]
    for x, width, text, face, edge in stages:
        box(ax, x, 1.43, width, .63, text, face, edge, fontsize=8.6)
    for a, b in zip(stages, stages[1:]):
        arrow(ax, (a[0] + a[1] + .03, 1.74), (b[0] - .04, 1.74))
    ax.text(.2, .99, 'Score fixed predictions against manual stages', fontsize=8.6, weight='bold')
    ax.text(.2, .59, 'Focal grids   OA scorer 1 and HMC  •  Reference sensitivity   OA scorer 2 on the same queries',
            fontsize=8.5)
    save(fig, path)


def effect_figure(path, grids, results):
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(6.66, 2.14),
                                      gridspec_kw={'width_ratios': (1.20, 1)})
    fig.subplots_adjust(left=.151, right=.978, bottom=.25, top=.76, wspace=.22)
    for ax, bounds, ticks in [(left, (-.3, 8), np.arange(0, 9, 2)),
                               (right, (-5.8, .5), np.arange(-5, 1, 1))]:
        ax.set(ylim=(-.55, 2.55), xlim=bounds, xticks=ticks, yticks=(2, 1, 0))
        ax.axhspan(-.48, .48, color=PALE, lw=0, zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x', alpha=.65, color=GRID, lw=.6)
        ax.axvline(0, color='#6e7e87', lw=.9, zorder=2)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.tick_params(axis='y', length=0, pad=5, labelsize=8.3)
        ax.tick_params(axis='x', length=3, color=GRID, labelsize=8.2)
    left.set_yticklabels([*grids.values()])
    right.tick_params(labelleft=False)
    left.set_title(r'a   Increment from adding recipe $B$', loc='left', fontsize=9.6, weight='bold', pad=16)
    right.set_title(r'b   Direct interaction $I_B$', loc='left', fontsize=9.6, weight='bold', pad=16)
    for y, grid in zip((2, 1, 0), grids):
        stats = results[grid]['metrics']['BA']
        point(left, stats['without'], y+.13, BLUE, 'o', filled=False)
        point(left, stats['with'], y-.13, TEAL, 's')
        point(right, stats['interaction'], y, INK, 'D', filled=grid != 'scorer2_common')
    left.legend(handles=[marker(BLUE, False), marker(TEAL, True, 's')],
                labels=[r'without $P$', r'with $P$'], loc='upper left', ncol=2,
                bbox_to_anchor=(-.01, 1.12), frameon=False, fontsize=8.1,
                borderpad=0, handletextpad=.25, columnspacing=1.0)
    fig.text(.553, .055, 'Difference in balanced accuracy (percentage points)', ha='center', fontsize=9.2)
    save(fig, path)
