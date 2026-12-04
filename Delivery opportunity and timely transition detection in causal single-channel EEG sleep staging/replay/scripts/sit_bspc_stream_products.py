"""Generate the manuscript's clock tables and timing figure from S5 aggregates."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import sit_bspc_transition_transfer_products as fmt


def clock_table(report):
    panels = report['nine_lag']
    def level_row(entry):
        points = np.asarray(entry['levels'])[..., 0]
        return tuple(fmt.pair(points[:, clock, metric]) for clock, metric in np.ndindex(2, 4))

    levels = fmt.tabular('@{}l*{8}{r}@{}',
        r'& \multicolumn{4}{c}{Symmetric $\pm60$~s} & \multicolumn{4}{c}{Post-boundary input by 60~s} \\ '
        r'\cmidrule(lr){2-5}\cmidrule(lr){6-9} Model & Recall & Prec. & F1 & $U$/h & Recall & Prec. & F1 & $U$/h',
        fmt.grouped_rows(panels, 9, level_row))

    def contrast_row(entry):
        return tuple(fmt.interval(interval) for interval in (
            *entry['A_minus_D'], entry['deadline_minus_symmetric_A_minus_D']))

    contrasts = fmt.tabular('@{}lrrr@{}',
        r'Model & $(A-D)_{\mathrm{sym}}$ & $(A-D)_{60}$ & $(A-D)_{60}-(A-D)_{\mathrm{sym}}$',
        fmt.grouped_rows(panels, 4, contrast_row))
    return levels, contrasts


def strata_table(report):
    rows = []
    strata = report['scorer_strata']
    for ref, stratum, label in ((fmt.REF[1], 0, 'Exact agreement (R1 and R2)'),
                               (fmt.REF[1], 1, 'Other R1 changes'), (fmt.REF[2], 1, 'Other R2 changes')):
        data = strata[ref]
        recall = np.asarray(data['recall'])[:, stratum]
        diff = np.asarray(data['symmetric_minus_deadline'])[:, stratum]
        for arm in range(2):
            cells = (label if arm == 0 else '', str('AD'[arm]),
                     f"{data['reference_changes'][stratum]:,}" if arm == 0 else '',
                     str(data['supporting_psgs'][stratum]) if arm == 0 else '',
                     fmt.number(recall[arm, 0, 0]), fmt.number(recall[arm, 1, 0]), fmt.interval(diff[arm]))
            rows.append(' & '.join(cells) + r' \\')
    return fmt.tabular('@{}llrrrrr@{}', 'Reference subset & Layout & Changes & PSGs & Sym. & Deadline & Paired gap (pp)', rows)


LABELS = {'A_30s': '$A$, 30~s', 'D_30s': '$D$, 30~s', 'A_15s': '$A$, 15~s'}


def timing_table(report):
    rows = []
    for run, label in LABELS.items():
        data = report['streams'][run]
        n = f"{data['measured_deliveries']:,}"
        latency = ' / '.join(fmt.number(t) for t in data['latency_ms'])
        for limit in (30000, 60000):
            k = report['deadlines_ms'].index(limit)
            rows.append(' & '.join((label if limit == 30000 else '', n if limit == 30000 else '',
                       latency if limit == 30000 else '', str(limit//1000),
                       fmt.number(data['levels'][0][0][k][0][0]), fmt.number(data['levels'][1][0][k][0][0]),
                       fmt.interval(data['measured_minus_nominal'][0][k][0]))) + r' \\')
    return fmt.tabular('@{}lrlrrrr@{}', r'Layout, hop & Calls & p50/p95/p99/max (ms) & $L$ (s) & Nominal & Measured & Paired change (pp)', rows)


def timing_appendix(report):
    rows = []
    for k, label in LABELS.items():
        data = report['streams'][k]
        rows.append(r'\multicolumn{7}{@{}l}{\textit{%s, %s predicted changes}} \\' % (label, f"{data['predicted_edges']:,}"))
        for limit in (30000, 60000):
            idx = report['deadlines_ms'].index(limit)
            for w, window in enumerate(('Post-boundary input', 'Delivery only')):
                values = np.asarray(data['levels'])[:, w, idx, :, 0]
                metrics = tuple(fmt.pair(values[:, m]) for m in range(4))
                rows.append(' & '.join((str(limit//1000), window, *metrics,
                            fmt.interval(data['measured_minus_nominal'][w][idx][0]))) + r' \\')
    return fmt.tabular('@{}rlrrrrr@{}', r'$L$ (s) & Window & Recall & Precision & F1 & $U$/h & Paired recall change (pp)', rows)


def plot(report, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 4.35), sharex=True, sharey=True)
    deadlines = np.asarray(report['deadlines_ms'])
    colors = ('#176899', '#A34D23', '#267545')
    styles = ('o', 's', '^')
    labels = ('Adjacent, 30-s hop', 'Displaced, 30-s hop', 'Adjacent, 15-s hop')
    for (window, col), ax in np.ndenumerate(axes):
        limit = (30000, 60000)[col]
        select = np.abs(deadlines-limit) <= 2000
        x = deadlines[select] - limit
        for name, color, marker in zip(LABELS, colors, styles):
            rates = np.asarray(report['streams'][name]['levels'])[:, window, select, 0, 0]
            ax.plot(x, rates[1], color=color, linewidth=1.3, marker=marker, markersize=3.2, clip_on=False)
            ax.scatter([0], rates[0, x == 0], edgecolors=color, facecolors='white', marker=marker, s=35,
                       linewidths=1.2, zorder=4, clip_on=False)
        ax.set_xscale('symlog', linthresh=1)
        ax.axvline(0, linestyle=':', color='#84909A', linewidth=.95, zorder=0)
        ax.grid(axis='y', color='#dfe3e8', linewidth=.7)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xticks([-1000, -10, 0, 10, 100, 1000], ['−1000', '−10', '0', '10', '100', '1000'])
        ax.set_xlim(-1500, 2600)
        term = ('Post-boundary input', 'Delivery only')[window]
        ax.set_title(f'({chr(97+2*window+col)}) {term}, {limit//1000} s', loc='left', fontsize=9, fontweight='bold')
        if col == 0:
            ax.set_ylabel('Ordered recall (%)')
        if window == 1:
            ax.set_xlabel(f'Deadline relative to {limit//1000} s (ms)')
    handles = [Line2D([0], [0], marker=m, ms=5, color=c, lw=1.3, label=l) for m, c, l in zip(styles, colors, labels)]
    handles.append(Line2D([0], [0], marker='o', ms=5, color='#333333', mfc='white', lw=0, label='Zero overhead at deadline'))
    fig.legend(handles=handles, ncol=4, loc='upper center', frameon=False, fontsize=8.2)
    fig.subplots_adjust(left=.078, right=.985, bottom=.11, top=.86, wspace=.12, hspace=.36)
    fig.savefig(path, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clocks', default=Path('aggregate/clock_metrics.json'), type=Path)
    parser.add_argument('--timing', default=Path('aggregate/stream_timing.json'), type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    clocks = json.loads(args.clocks.read_bytes())
    timing = json.loads(args.timing.read_bytes())
    args.out.mkdir(parents=True, exist_ok=False)
    levels, contrasts = clock_table(clocks)
    files = dict(Ordered_clock_levels=levels, Transition_transfer_main=contrasts, ISRUC_reference_strata=strata_table(clocks),
                 Streaming_main=timing_table(timing), Streaming_appendix=timing_appendix(timing))
    for name, contents in files.items():
        with (args.out/(name+'.tex')).open('w', encoding='utf-8', newline='\n') as f:
            f.write(contents)
    plot(timing, args.out/'Figure_deadline_neighborhoods.pdf')


if __name__ == '__main__':
    main()
