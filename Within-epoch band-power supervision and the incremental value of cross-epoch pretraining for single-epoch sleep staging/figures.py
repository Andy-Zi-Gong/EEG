"""Vector figures for the repeat-night pretraining study."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK = '#182631'
BLUE = '#2166a0'
TEAL = '#007a67'
GOLD = '#aa571a'
GRID = '#cad6de'
PALE = '#f3f6f8'
ENCODER = '#e8f3fb'
ENCODER_EDGE = '#83acc7'
LABEL = '#eaf5ee'
LABEL_EDGE = '#87af98'
MARGIN = '#dceae5'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'pdf.fonttype': 42, 'axes.unicode_minus': True})

COHORTS = ('sc29', 'gx36m', 'clock0', 'clock30')
ROWS = ('SC29 (29)', 'GX36M (15)', 'AMRI, first sample\n(13, exploratory)',
        'AMRI, +30 s\n(same 13 people)')
SUPPORT = ('1%', '0%')
OFFSET = .13
SPAN = (-2.0, 6.12)
TICKS = tuple(range(-2, 7))


def save(fig, path):
    fig.savefig(path, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def box(ax, x, y, w, h, text, face=PALE, edge=GRID, **kwargs):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.035,rounding_size=0.10',
                                facecolor=face, edgecolor=edge, linewidth=.9))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', **kwargs)


def arrow(ax, start, end, color=INK, **style):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=10,
                                linewidth=1.0, color=color, **style))


def geometry(path):
    fig, ax = plt.subplots(figsize=(7.05, 4.25))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 12), ylim=(0, 8.05))
    ax.axis('off')

    ax.text(.23, 7.69, 'a   Pretraining with paired epochs', weight='bold', fontsize=10)
    ax.text(3.45, 7.18, 'Epoch starts from left endpoint', ha='center', fontsize=8.3)
    centers = (.86, 2.16, 3.46, 4.76, 6.06)
    for idx, center in enumerate(centers):
        endpoint = idx in (0, 4)
        face, edge = (ENCODER, ENCODER_EDGE) if endpoint else (LABEL, LABEL_EDGE)
        box(ax, center-.53, 6.38, 1.06, .56, f'{idx*30} s', face, edge, fontsize=8.7)
    ax.text(3.46, 6.10, 'Only the two endpoints enter the encoder', color=BLUE, ha='center',
            fontsize=8.2)
    for center in (centers[0], centers[-1]):
        arrow(ax, (center, 6.34), (center, 5.79), BLUE)
        box(ax, center-.66, 5.10, 1.32, .62, 'EEG\nencoder', ENCODER, ENCODER_EDGE, fontsize=8.2)
    ax.text(3.46, 5.42, 'Shared weights', color=BLUE, ha='center', fontsize=8.2)
    box(ax, 2.33, 4.12, 2.26, .63, 'Pair prediction head', fontsize=8.3)
    for x in (centers[0], centers[-1]):
        xend = 2.31 if x < 3.46 else 4.61
        arrow(ax, (x, 5.07), (xend, 4.42), BLUE)
    box(ax, 7.31, 4.12, 4.46, 2.82, '', '#eff7f2', LABEL_EDGE)
    ax.text(7.52, 6.60, 'Targets computed from EEG', weight='bold', fontsize=8.7)
    for y, text, desc in ((6.15, '$B$   Measured changes', 'Descriptors at all five positions'),
                          (5.39, '$E$   Endpoint-derived changes', 'Ordered difference of endpoints'),
                          (4.63, '$L$   Endpoint levels', 'One descriptor vector per endpoint')):
        ax.text(7.52, y, text, fontsize=8.25)
        ax.text(7.84, y-.28, desc, fontsize=7.7)
    arrow(ax, (7.28, 4.43), (4.66, 4.43), TEAL, linestyle='dashed')
    ax.text(5.95, 4.20, 'Training loss', ha='center', fontsize=7.6, color=TEAL)
    ax.text(.28, 3.82, 'The pair task adds two full-epoch encoder passes to $A+P$. $E$ and $L$ share these passes.',
            fontsize=8.2)
    ax.text(.28, 3.59, '$A$ and $P$ predict masked latents and patch band powers from single epochs.', fontsize=8.2)

    ax.plot([.23, 11.77], [3.35, 3.35], color=GRID, lw=.8)
    ax.text(.23, 3.04, 'b   Personal fit and staging on another night', weight='bold', fontsize=10)
    box(ax, .30, 2.04, 3.25, .67, 'Fully scored source night', LABEL, LABEL_EDGE, fontsize=8.4)
    box(ax, 4.18, 2.04, 3.41, .67, 'Optional target labels\nsampled across the night', LABEL, LABEL_EDGE, fontsize=8.0)
    box(ax, 8.45, 2.04, 3.30, .67, 'Fit personal readout offline', LABEL, LABEL_EDGE, fontsize=8.4)
    arrow(ax, (3.56, 2.59), (8.43, 2.59), TEAL, connectionstyle='arc3,rad=-0.115')
    arrow(ax, (7.6, 2.33), (8.41, 2.33), TEAL)
    ax.text(10.10, 1.76, 'Fitted weights', ha='center', fontsize=7.7, color=TEAL)
    ax.plot([9.43, 9.43, 7.54], [2, 1.48, 1.48], lw=1, color=TEAL, ls='--')
    arrow(ax, (7.54, 1.48), (7.54, 1.20), TEAL, linestyle='dashed')
    lower = [(0.30, 2.32, 'Current 30 s EEG', PALE, GRID),
             (3.19, 2.37, 'Frozen encoder', ENCODER, ENCODER_EDGE),
             (6.16, 2.75, 'Personal readout', PALE, GRID),
             (9.51, 2.24, 'Sleep stage', PALE, GRID)]
    for x, w, text, face, edge in lower:
        box(ax, x, .47, w, .66, text, face, edge, fontsize=8.5)
    for left, right in zip(lower, lower[1:]):
        arrow(ax, (left[0]+left[1]+.05, .80), (right[0]-.06, .80))
    ax.text(.30, .15, 'Each decision uses a single 30 s query waveform.', fontsize=8.2)
    save(fig, path)


def point(ax, result, y, color, marker, filled=True, label=None):
    mean = result['mean']
    lo, hi = result['ci95']
    ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt=marker, color=color,
                markerfacecolor=color if filled else 'white', markeredgecolor=color,
                markeredgewidth=1.1, markersize=4.7, capsize=2.6, linewidth=1.15,
                elinewidth=1.15, zorder=4, label=label)


def forest_axis(ax, labels):
    positions = tuple(reversed(range(len(labels))))
    ax.set(ylim=(-.52, positions[0]+.52), xlim=SPAN, yticks=positions, yticklabels=labels,
           xticks=TICKS)
    for y in positions:
        ax.axhline(y-.50, color='#eef2f4', linewidth=.7, zorder=0)
    ax.axvline(0, color='#667b86', lw=.9, zorder=2)
    ax.grid(axis='x', color='#e7edf1', lw=.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(axis='y', length=0, pad=7, labelsize=8.0)
    ax.tick_params(axis='x', color=GRID, length=3, labelsize=8.6)
    ax.get_yticklabels()[0].set_fontweight('bold')
    return positions


def marker(color, filled, marker='o'):
    return Line2D([], [], color=color, marker=marker, linestyle='none', markersize=4.7,
                  markerfacecolor=color if filled else 'white', markeredgewidth=1.1)


def repeat_effects(path, matched):
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(6.69, 5.15), sharex=True,
                                       gridspec_kw={'height_ratios': [1, 1]})
    positions = forest_axis(upper, ('SC29 (29)\nPrimary at ≈1%', *ROWS[1:]))
    for name, position in zip(COHORTS, positions):
        point(upper, matched[name][SUPPORT[0]]['contrasts']['E_minus_L'], position+OFFSET, TEAL, 'o')
        point(upper, matched[name][SUPPORT[1]]['contrasts']['E_minus_L'], position-OFFSET, TEAL, 'o',
              filled=False)
    upper.add_patch(Rectangle((-.50, positions[0]+OFFSET-.11), 1.00, .22, facecolor=MARGIN,
                              edgecolor='none', zorder=1))
    upper.text(.60, positions[0]+OFFSET, r'$\pm0.50$ pp margin', va='center', fontsize=7.6, color=TEAL,
               zorder=5)
    upper.legend(handles=[marker(TEAL, True), marker(TEAL, False)],
                 labels=['sparse support (≈1%)', 'source labels alone (0%)'],
                 loc='upper right', bbox_to_anchor=(1.00, 1.045), borderaxespad=0, frameon=False,
                 ncol=2, fontsize=8.0, handletextpad=.3, columnspacing=1.1)
    upper.set_title('a   Matched change-minus-level difference ($E-L$)', loc='left', fontweight='bold',
                    fontsize=9.4, pad=9)

    positions = forest_axis(lower, ROWS)
    for name, position in zip(COHORTS, positions):
        point(lower, matched[name][SUPPORT[0]]['contrasts']['E_minus_AP'], position+OFFSET, GOLD, 's')
        point(lower, matched[name][SUPPORT[0]]['contrasts']['L_minus_AP'], position-OFFSET, BLUE, 'o')
    lower.legend(handles=[marker(GOLD, True, 's'), marker(BLUE, True, 'o')],
                 labels=['$E-(A+P)$', '$L-(A+P)$'], loc='upper right', bbox_to_anchor=(1.00, 1.045),
                 borderaxespad=0, frameon=False, ncol=2, fontsize=8.0, handletextpad=.3,
                 columnspacing=1.1)
    lower.set_title('b   Change and level increments over $A+P$ with sparse support', loc='left',
                    fontweight='bold', fontsize=9.4, pad=9)
    lower.set_xlabel('Difference in balanced accuracy (percentage points)', fontsize=9)
    fig.subplots_adjust(left=.205, right=.982, bottom=.108, top=.902, hspace=.40)
    save(fig, path)
