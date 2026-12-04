"""Render the notification task comparison and total-workload operating points."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from scripts.sit_bspc_notification_products import MODELS, REFS, interval, pair, row, table

FIGURE_CAPTION = (
    'Confirmed ordered recall at actual notification workloads for the 81 waveform offsets per layout. '
    'Saturated markers meet the balanced-accuracy floor (65\\% on MGH verification, 55\\% on ISRUC-I). '
    'Shading shows the overlap of workload ranges at those floors. Diamonds show the distinct rules '
    'selected on MGH initial under total workload caps from 20 to 32 per scored edge-hour. Filled diamonds '
    'attain the BA floor and at least one of the caps for which they were selected. Hollow diamonds show '
    'selected rules with no such attainment. The two ISRUC-I references score the same recordings.'
)


def annotation(value, digits=2):
    return '--' if value is None else f'{value:.{digits}f}'


def rate_interval(levels):
    return '--' if levels[0] is None else interval(levels)


def destination_tables(report):
    rows, stages = [], []
    for grid in ('nine_lag', 'original'):
        tag = 'Nine-lag' if grid == 'nine_lag' else 'Original'
        for ref in REFS:
            for name, panel in report['default'][grid][ref].items():
                levels = panel['recall']
                delta = panel['destination_minus_ordered']
                rows.append(row(ref, tag, MODELS[name], annotation(panel['clock_opportunity'][0][0]),
                                pair(*(arm[0][0][0][0] for arm in levels)), pair(*(arm[0][1][0][0] for arm in levels)),
                                rate_interval(delta[0][0][0]), rate_interval(delta[1][0][0])))
    for ref in REFS:
        panel = report['default']['original'][ref]['waveform_cnn']
        levels, delta = panel['recall'], panel['destination_minus_ordered']
        for i, stage in enumerate(report['stages'][1:], 1):
            stages.append(row(ref, stage, f"{panel['references'][i]:,}", f"{panel['clock_eligible'][i]:,}",
                              pair(*(arm[0][0][i][0] for arm in levels)), pair(*(arm[0][1][i][0] for arm in levels)),
                              rate_interval(delta[0][0][i]), rate_interval(delta[1][0][i])))
    panel = report['default']['nine_lag']['MGH verification']['waveform_cnn']
    added = [arm[1][1][0][0] for arm in panel['recall']]
    gains = [arm[1][0][0] for models in report['default']['nine_lag'].values() for model in models.values()
             for arm in model['destination_minus_ordered']]
    intro = r'''\clearpage
\section*{S26. Destination-only and ordered notification scores}
Both endpoints match the same predicted changes on the same physical grid. The destination-only endpoint requires the predicted new stage to match the reference destination. Ordered credit also requires the correct previous stage. Both use the nominal 60-s deadline with post-boundary input and delivery before the documented end of that same destination episode. At nominal 30-s closes, the only eligible slots are the boundary epoch and the next epoch. Their calls arrive at 30 and 60~s, respectively. Confirming the first slot takes two consecutive known target epochs and confirming the second takes three. The 1-ms overhead analysis retains the first slot under the same criteria. Eligible windows for different reference events lie inside distinct episodes. Thus, on this clock, counting at most one notification per reference episode gives the one-to-one match count for either endpoint. Both rates include every scored reference change in the denominator.

The clock opportunity is the fraction of reference changes with at least one eligible slot, irrespective of the predicted stages. The total reference and eligible event columns count each stage entry once. Rates average across seeds within PSG and then across PSGs. For a given target stage, the PSG average uses recordings with that reference target. Differences are in percentage points with paired marginal 95\% intervals from 10,000 PSG draws. The two ISRUC-I references use the same draws.

'''
    intro += (f'With 1-ms overhead, confirmed destination recall in the nine-lag MGH waveform panel was '
              f'{added[0]:.2f}\\% for $A$ and {added[1]:.2f}\\% for $D$. The destination-only gain over ordered '
              f'recall ranged from {min(gains):.2f} to {max(gains):.2f}~pp across nine panels and both layouts. '
              'File S5 supplies the complete sensitivity.\n\n')
    return intro + table('Confirmed recall on the same default notifications. Recall and clock opportunity use PSG-macro percentages. '
                         'The last two columns give destination-only minus ordered recall in percentage points.',
                         'tab:destination_defaults', 'lllrrrrr',
                         ('Reference', 'Grid', 'Model', r'Clock (\%)', 'Ordered A/D', 'Destination A/D', r'$\Delta A$', r'$\Delta D$'), rows) + '\n' + table(
                         'Confirmed recall by target stage on the original waveform grid. Ref. and Slots are counts of reference entries and entries with an eligible slot. The last two columns give the task difference in percentage points.',
                         'tab:destination_stages', 'llrrrrrr',
                         ('Reference', 'Target', 'Ref.', 'Slots', 'Ordered A/D', 'Destination A/D', r'$\Delta A$', r'$\Delta D$'), stages)


def cap_cells(report, role, ref_index, cap):
    config = report['caps'][str(cap)]
    result = config['evaluation'][role]['reselected']
    metrics = result['layouts']['interval'][ref_index]
    return config, result, metrics


def workload_tables(report):
    support_rows, rules = [], []
    for ref, panel in report['candidates'].items():
        values = panel['nearby_pairs']
        delta = [v[3] for v in values]
        span = lambda interval: '--' if interval is None else f'{interval[0]:.2f}--{interval[1]:.2f}'
        ranges = [span(s) for s in panel['total_ranges']]
        support_rows.append(row(ref, panel['ba_floor'], *panel['BA_qualified'], *ranges, span(panel['overlap']), len(delta),
                                '--' if not delta else f'{min(delta):+.2f} to {max(delta):+.2f}',
                                '--' if not delta else '/'.join(str(sum(fn(x) for x in delta)) for fn in
                                                               (lambda x: x>0, lambda x: x==0, lambda x: x<0))))
    for role, refs in (('holdout', REFS[:1]), ('isruc', REFS[1:])):
        for i, ref in enumerate(refs):
            for cap in report['caps']:
                config, result, metrics = cap_cells(report, role, i, cap)
                diff = result['A_minus_D']['interval'][i][0]
                defined = result['A_minus_D']['defined_draws'][i][0]
                rules.append(row(ref, cap, '/'.join('--' if k < 0 else str(k) for k in config['offset']),
                                 pair(*(x[4][0] for x in metrics)), pair(*(x[5][0] for x in metrics)),
                                 pair(*(x[0][0] for x in metrics)), rate_interval(diff), defined,
                                 ('yes' if result['joint_attainment'][i] else 'no') + f" / {result['joint_attainment_draws'][i]}"))
    intro = r'''\clearpage
\section*{S27. Confirmed ordered recovery under total workload caps}
The candidate bank uses the same 81 score offsets and four frozen waveform fits per layout. We normalize each epoch's five logits by subtracting their minimum and dividing by their range, using zeros at zero range. The offsets are the zero vector, each of eight signed offsets applied to one class at a time ($\pm0.125$, $\pm0.25$, $\pm0.5$, $\pm1$), and the four signed combinations of $\pm0.25$ on each pair of classes. Each epoch receives the first stage with maximal adjusted score in W, N1, N2, N3, R order.

The nonzero offsets are replayed on authorized waveforms with the issued weights. The replay reproduces the signed zero-offset labels and the previously archived stage, edge and ordinary deadline counts at every offset. The total rate is the number of emitted changes per scored edge-hour, averaged within PSG over the four seeds and then across PSGs. It uses the same assessed support for the two layouts and is independent of match assignment. We use the BA floors of the corresponding cohort in the earlier operating-point analyses. The minimum and maximum totals and their range intersection describe the tested offsets. For the near-load comparison we consider all pairs within the shared range and within 0.5 changes/h of one another. The cap envelopes at integer rates within that overlap, the candidate-level rates and the actual workload differences for these pairs are in File S5. These descriptive comparisons use the labels in the evaluation cohort.

For transfer, we maximize confirmed ordered recall independently over each layout's calibration candidates with BA at least 65\% and total workload within the illustrative cap. Ties prefer lower workload, higher BA and then the lower zero-based index. The rules freeze before application to evaluation splits. We independently resample initial and evaluation PSGs 1,000 times and reselect from the initial-set draw. The interval for $A-D$ uses paired draws with both selections and a defined recall difference. The attainment counts use all draws. File S5 gives fixed-rule intervals, marginal attainment, calibration feasible draws and all scores. Both ISRUC-I references use the same PSG resamples and the same calibration choices.
'''
    return intro + table('Workload support and near-load comparison among BA-qualified tested offsets. '
                         'The last column counts positive, zero and negative $A-D$ confirmed recall differences (pp) among near-load pairs.',
                         'tab:total_ranges', 'lrrrrrrrrr',
                         ('Reference', 'BA', 'A rules', 'D rules', 'A total/h', 'D total/h', 'Overlap/h', 'Pairs', 'Diff. range', '$+$/0/$-$'), support_rows) + '\n' + table(
                         'Held-out evaluation of MGH-selected rules under total change caps. The paired interval includes rule reselection. '
                         'Draws counts defined paired contrasts. Joint shows point attainment and the count in 1,000 draws.',
                         'tab:total_cap_transfer', 'lrrrrrrrr',
                         ('Reference', 'Cap/h', 'Offset A/D', 'Total A/D', 'BA A/D', 'Recall A/D', '$A-D$ (pp)', 'Draws', 'Joint'), rules)


def plot(report, output):
    colors = ('#006f98', '#af4b13')
    markers = ('o', '^')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.0, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7})
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(7.2, 3.0))
    fig.subplots_adjust(left=.095, right=.985, bottom=.245, top=.88, wspace=.15)
    for i, (ref, ax) in enumerate(zip(REFS, axes)):
        role, ref_index = ('holdout', 0) if i == 0 else ('isruc', i-1)
        panel = report['candidates'][ref]
        levels = np.asarray(panel['levels'], dtype=float)
        if panel['overlap'] is not None:
            ax.axvspan(*panel['overlap'], facecolor='#edf1f4', zorder=0)
        for a, (color, marker) in enumerate(zip(colors, markers)):
            x, y = levels[a, :, 4], levels[a, :, 0]
            use = levels[a, :, 5] >= panel['ba_floor']
            ax.scatter(x[~use], y[~use], s=12, alpha=.21, marker=marker, color=color, linewidths=0, zorder=1)
            ax.scatter(x[use], y[use], s=17, alpha=.68, marker=marker, color=color, linewidths=0, zorder=2)
            selected = {}
            for cap in report['caps']:
                config, result, _ = cap_cells(report, role, ref_index, cap)
                index = config['offset'][a]
                if index >= 0:
                    qualifies = result['attainment'][ref_index][a]
                    selected[index] = selected.get(index, False) or qualifies
            for index, qualifies in selected.items():
                ax.scatter(x[index], y[index], s=31, marker='D', facecolor=color if qualifies else 'white',
                           edgecolor=color, linewidths=.8, zorder=3)
        ax.set_title(f'({chr(97+i)})  {ref}', fontsize=8.3, loc='left', fontweight='bold', pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(axis='y', color='#d7dee4', linewidth=.5, alpha=.8, zorder=0)
        ax.tick_params(axis='both', width=.6, length=2.8)
        ax.margins(x=.08, y=.08)
    axes[0].set_ylabel('Confirmed ordered recall (%)', labelpad=5)
    fig.supxlabel('Total predicted changes per scored edge-hour', fontsize=8.2, y=.126)
    handles = [Line2D([], [], color=color, marker=marker, linestyle='none', label=label, markersize=4.5)
               for color, marker, label in zip(colors, markers, ('A  Adjacent', 'D  Displaced'))]
    handles.extend((Line2D([], [], color='#4f555c', marker='D', linestyle='none', label='Selected, attained', markersize=4.3),
                    Line2D([], [], color='#4f555c', marker='D', markerfacecolor='white', linestyle='none',
                           label='Selected, unattained', markersize=4.3)))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, .01), ncol=4, frameon=False,
               fontsize=7.2, columnspacing=1.3, handletextpad=.3)
    fig.savefig(output, metadata={'Title': 'Confirmed ordered recall versus total notification workload',
                                 'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def generate(source, output):
    report = json.loads(source.read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    plot(report, output/'Figure_3.pdf')
    with (output/'Destination_workload_results.tex').open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(destination_tables(report) + '\n' + workload_tables(report) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('aggregate/destination_workload.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    generate(args.report, args.out)


if __name__ == '__main__':
    main()
