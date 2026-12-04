"""Render the cross-architecture tables and delay plot from aggregate replay."""
import argparse
import json
from pathlib import Path

import numpy as np

MODEL = {'waveform_cnn': 'Waveform CNN', 'cnn_gru': 'CNN--GRU', 'spectral_attention': 'Spectral attention'}
REF = ('MGH verification', 'ISRUC-I R1', 'ISRUC-I R2')
SCORES = ('destination', 'exact_untyped', 'exact_ordered', 'symmetric_untyped', 'symmetric_ordered', 'deadline_ordered')
MODELS = tuple(MODEL)


def number(x):
    return f'{x:.2f}'


def pair(values):
    return ' / '.join(number(x) for x in values)


def interval(values):
    return r'\est{%s}{%s}{%s}' % tuple(number(v) for v in values)


def tabular(columns, heading, rows):
    return '\n'.join([r'\begin{tabular}{' + columns + '}', r'\toprule', heading + r' \\', r'\midrule',
                      *rows, r'\bottomrule', r'\end{tabular}', ''])


def grouped_rows(panels, n_columns, format_row):
    rows = []
    for index, ref in enumerate(REF):
        if index:
            rows.append(r'\midrule')
        rows.append(r'\multicolumn{%d}{@{}l}{\textit{%s}} \\' % (n_columns, ref))
        for key in MODELS:
            data = panels[ref][key]
            rows.append(' & '.join((MODEL[key], *format_row(data))) + r' \\')
    return rows


def main_table(panels):
    def row(data):
        comp = np.asarray(data['decomposition'])
        contrast = data['layout_contrast']['table2']
        return (pair(comp[:, 4, 0]), interval(contrast[4]), interval(contrast[5]),
                pair(np.asarray(data['deadline_delay_loss'])[:, 1, 1, 0, 0]))
    return tabular('@{}lrrrr@{}', r'Model & Sym. minus deadline & $(A-D)_{\mathrm{sym}}$ & $(A-D)_{60}$ & Delay loss',
                   grouped_rows(panels, 5, row))


def score_table(panels):
    def row(data):
        return tuple(pair(np.asarray(data['scores'][metric])[:, 0]) for metric in SCORES)
    return tabular('@{}lrrrrrr@{}', 'Model & Onset acc. & Exact U & Exact O & Sym. U & Sym. O & Deadline O',
                   grouped_rows(panels, 7, row))


def decomposition_table(panels):
    def row(data):
        components = np.asarray(data['decomposition'])
        return tuple(pair(components[:, i, 0]) for i in range(components.shape[1]))
    return tabular('@{}lrrrrr@{}', 'Model & $-30$ s & $0$ s & $+90$ s & Rematch gain & Net difference',
                   grouped_rows(panels, 6, row))


def delays_table(panels):
    def row(data):
        rates = np.asarray(data['deadlines'])
        loss = np.asarray(data['deadline_delay_loss'])
        difference = np.asarray(data['delivery_minus_post_input'])
        return (pair(rates[:, 0, 1, 0, 0, 0]), pair(loss[:, 1, 1, 0, 0]), pair(loss[:, 1, 1, 1, 0]),
                pair(loss[:, 1, 1, 2, 0]), pair(difference[:, 0, 1, 0, 0]), pair(difference[:, 1, 1, 0, 0]))
    return tabular('@{}lrrrrrr@{}', r'Model & $R_{60}$ at zero & $\Delta R_{60}$ & $\Delta P_{60}$ & $\Delta F1_{60}$ & Delivery gap$_{30}$ & Delivery gap$_{60}$',
                   grouped_rows(panels, 7, row))


def plot_delay(panels, file):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.85), sharey=True)
    data = np.asarray(panels[REF[0]]['waveform_cnn']['deadlines'])
    positions, delay_idx = np.arange(3), [0, 1, 6]
    colors = ('#176899', '#B24632')
    modes = (('Post-boundary input', '-', 'o'), ('Delivery only', '--', 's'))
    offsets = (-.13, -.04, .04, .13)
    for deadline, ax in enumerate(axes):
        for arm, color in enumerate(colors):
            for window, (_, ls, marker) in enumerate(modes):
                val, lo, hi = data[arm, window, deadline, delay_idx, 0, :].T
                ax.errorbar(positions + offsets[arm*2+window], val, yerr=[val-lo, hi-val], color=color, lw=1.25,
                            ms=4.5, linestyle=ls, marker=marker, markerfacecolor='white' if window else color, capsize=2)
        ax.set_title(f'({chr(97+deadline)}) {30*(deadline+1)}-s deadline', loc='left', fontsize=10, fontweight='bold')
        ax.set_xticks(positions, ['0', r'$0<\delta\leq30$', '30.001'])
        ax.set_xlabel(r'Added delivery delay, $\delta$ (s)')
        ax.set_ylim(-1.8, 38)
        ax.set_xlim(-.35, 2.35)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dfe3e8', lw=.7)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Ordered recall (%)')
    handles = [Line2D([0], [0], color=color, lw=2, label=f'Layout {arm}') for arm, color in zip(('A', 'D'), colors)]
    handles += [Line2D([0], [0], color='#333333', linestyle=ls, marker=marker, label=label, lw=1.25, ms=4)
                for label, ls, marker in modes]
    fig.legend(handles=handles, ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(.53, .99))
    fig.subplots_adjust(left=.09, right=.985, bottom=.20, top=.77, wspace=.12)
    fig.savefig(file)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    panels = json.loads(args.report.read_text(encoding='utf-8'))['panels']['nine_lag']
    args.out.mkdir(parents=True, exist_ok=False)
    for fname, make in (('Transition_transfer_main.tex', main_table), ('Transition_transfer_scores.tex', score_table),
                        ('Transition_transfer_decomposition.tex', decomposition_table),
                        ('Transition_transfer_delays.tex', delays_table)):
        (args.out/fname).write_text(make(panels), encoding='utf-8')
    plot_delay(panels, args.out/'Figure_S4_delivery_delay.pdf')


if __name__ == '__main__':
    main()
