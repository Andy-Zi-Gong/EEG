"""Render the data plots from Supplementary File S2 and the S5 aggregate reports.

Matplotlib 3.7.2. Use --directed-transitions to include the direction heatmap.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np


WIDTH = 6.66
INK = '#222a32'
MUTED = '#5a6571'
RULE = '#d9dfe4'
NAVY = '#24547c'
RUST = '#9c492d'
GREEN = '#2a6f5e'
GREY = '#7a8794'
WHITE = '#ffffff'
MGH = 'MGH verification'
REFS = (MGH, 'ISRUC-I R1', 'ISRUC-I R2')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.1, 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6,
    'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'axes.labelsize': 8.0,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelsize': 7.35,
    'ytick.labelsize': 7.35, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4,
    'xtick.major.width': .6, 'ytick.major.width': .6,
    'text.color': INK, 'grid.color': RULE, 'grid.linewidth': .53,
    'axes.axisbelow': True, 'legend.frameon': False, 'hatch.linewidth': .5,
})


def read(aggregate, name):
    return json.loads((aggregate / (name + '.json')).read_bytes())


def save(fig, out, number, title):
    path = out / f'Figure_{number}.pdf'
    fig.savefig(path, metadata={'Title': title, 'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    print(path.name, title)


def title(fig, x, y, label, text):
    fig.text(x, y, label, weight='bold', fontsize=9.5, va='top')
    fig.text(x + .031, y, text, weight='bold', fontsize=9.1, va='top')


def transition_heatmap(source, out):
    stages = ('W', 'N1', 'N2', 'N3', 'R')
    directions = {f'{a}->{b}' for a in stages for b in stages if a != b}
    panels = {reference: {} for reference in REFS}
    with source.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            reference = row['reference']
            if reference not in panels or row['model'] != 'wave' or row['outcome'] != 'correct_directed_pair':
                continue
            direction = row['direction']
            if direction in panels[reference]:
                raise ValueError(f'Duplicate row for {reference}, {direction}')
            n = int(row['n_edges'])
            delta = None
            if n > 0:
                delta = float(row['delta'])
                difference = float(row['adjacent']) - float(row['displaced'])
                if not math.isclose(delta, difference, abs_tol=1e-6):
                    raise ValueError(f'Invalid A−D difference for {reference}, {direction}')
            panels[reference][direction] = (delta, n)
    for reference, panel in panels.items():
        if panel.keys() != directions:
            raise ValueError(f'Expected all 20 directed transitions for {reference}')

    palette = LinearSegmentedColormap.from_list(
        'delta', ['#a04a2f', '#d99c79', '#f8f7f4', '#82b0cc', '#24547c'])
    supported = [abs(delta) for panel in panels.values() for delta, n in panel.values() if n >= 50]
    bound = max(5, 5 * math.ceil(max(supported) / 5))
    norm = Normalize(-bound, bound)
    rare_color = '#f0f2f4'
    diagonal = '#e0e5ea'
    highlighted = {'W->N1', 'N3->N2', 'N2->R'}
    fig = plt.figure(figsize=(WIDTH, 2.80))
    for idx, reference in enumerate(REFS):
        left = (.091, .408, .725)[idx]
        title(fig, left, .974, chr(97 + idx), reference)
        ax = fig.add_axes([left, .263, .246, .600])
        for i, previous in enumerate(stages):
            for j, destination in enumerate(stages):
                direction = f'{previous}->{destination}'
                if i == j:
                    ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=diagonal,
                                           edgecolor=WHITE, linewidth=.85))
                    ax.text(j, i, '—', va='center', ha='center', color=MUTED, fontsize=8)
                    continue
                delta, n = panels[reference][direction]
                fill = rare_color if n < 50 else palette(norm(delta))
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=fill,
                                       edgecolor=WHITE, linewidth=.85))
                if n < 50:
                    ax.text(j, i, f'n={n}', va='center', ha='center', color=MUTED, fontsize=7)
                    continue
                text = f'{delta:+.1f}'.replace('-', '−')
                if text in ('+0.0', '−0.0'):
                    text = '0.0'
                large = abs(delta) / bound > .8
                ax.text(j, i - .168, text, va='center', ha='center', color=WHITE if large else INK,
                        fontsize=7.65 if len(text) > 4 else 8.25, weight='bold')
                ax.text(j, i + .225, f'{n:,}', va='center', ha='center', color=WHITE if large else MUTED,
                        fontsize=6.8)
                if direction in highlighted:
                    ax.add_patch(Rectangle((j - .461, i - .461), .922, .922, facecolor='none',
                                           edgecolor=INK, linewidth=.95))
        ax.set(xlim=(-.5, 4.5), ylim=(4.5, -.5), aspect='equal')
        ax.set_xticks(range(5), stages)
        ax.set_yticks(range(5), stages)
        ax.tick_params(axis='both', length=0, pad=2.8)
        ax.set_frame_on(False)
        if idx == 0:
            ax.set_ylabel('Reference source', labelpad=4)
    fig.supxlabel('Reference destination', va='center', y=.141, fontsize=8.2)
    scale = fig.add_axes([.149, .069, .388, .029])
    ticks = (-bound, -10, -5, 0, 5, 10, bound) if bound == 15 else np.linspace(-bound, bound, 5)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=palette), cax=scale,
                            orientation='horizontal')
    colorbar.set_ticks(ticks, labels=[f'{x:+g}'.replace('-', '−') if x else '0' for x in ticks])
    colorbar.solids.set_rasterized(False)
    colorbar.outline.set_visible(False)
    scale.tick_params(length=2, pad=1.8, labelsize=7)
    fig.text(.135, .084, 'A − D (pp)', fontsize=7.6, ha='right', va='center')
    fig.legend(handles=[
        Patch(facecolor=rare_color, edgecolor=RULE, label='Count only ($n<50$)'),
        Patch(facecolor='none', edgecolor=INK, label='Discussed directions'),
    ], loc='center left', bbox_to_anchor=(.62, .077), borderaxespad=0,
        fontsize=7.35, handlelength=1.05, handletextpad=.55, labelspacing=.44)
    save(fig, out, 3, 'Exact directed transition recovery by reference direction')


def fixed_predictions(clocks, frozen, out):
    nominal = frozen['conditions'].index([60_000, 0])
    ordered = frozen['endpoints'].index('ordered')
    metrics = {metric: i for i, metric in enumerate(frozen['endpoint_metrics'])}
    opportunity = []
    conditional = []
    confirmed = []
    assert frozen['layouts'] == ['A', 'D']
    for reference in REFS:
        documented = frozen['default']['nine_lag'][reference]['waveform_cnn']
        levels = np.asarray(documented['levels'])[:, nominal, ordered, :, 0]
        opportunity.append(documented['opportunity'][0])
        conditional.append(levels[:, metrics['eligible_recall']])
        confirmed.append(levels[:, metrics['recall']])
    recall = np.asarray(clocks['nine_lag'][MGH]['waveform_cnn']['levels'])[:, :, 0, 0]
    recall = np.column_stack((recall, confirmed[0]))

    fig = plt.figure(figsize=(WIDTH, 2.94))
    fig.text(.012, .975, 'Default waveform CNN  ·  nine-lag grid  ·  nominal delivery',
             va='top', fontsize=8.2, color=MUTED)
    fig.add_artist(Line2D([.012, .983], [.882, .882], color=RULE, lw=.7))
    title(fig, .012, .849, 'a', 'Scoring the same MGH calls')
    title(fig, .469, .849, 'b', 'Opportunity and recall across references')
    fig.add_artist(Line2D([.448, .448], [.145, .841], color=RULE, lw=.7))
    ax = fig.add_axes([.012, .166, .406, .524])
    layouts = ((NAVY, 'o', 'Adjacent (A)'), (RUST, '^', 'Displaced (D)'))
    labels = ('Symmetric ±60 s', 'Post-boundary input, by 60 s', 'Also before target exit')
    for j, (y, label) in enumerate(zip((2.60, 1.34, .08), labels)):
        ax.text(.2, y + .62, label, ha='left', va='center', fontsize=8.0)
        for k, ((color, marker, _), offset) in enumerate(zip(layouts, (.20, -.13))):
            point = recall[k, j]
            ax.hlines(y + offset, 0, point, color=color, alpha=.78, lw=1.15)
            ax.plot(point, y + offset, color=color, marker=marker, ms=4.1, linestyle='none')
            ax.text(point + .85, y + offset, f'{point:.2f}', color=color, fontsize=7.6, va='center')
    ax.set(xlim=(0, 53), ylim=(-.33, 3.38), xticks=(0, 10, 20, 30, 40, 50), yticks=())
    ax.grid(axis='x')
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Ordered recall over all entries (%)', labelpad=3)
    fig.legend(handles=[Line2D([], [], color=color, marker=marker, lw=1.15, ms=4, label=label)
                        for color, marker, label in layouts], loc='center left',
               bbox_to_anchor=(.012, .742), ncol=2, fontsize=7.35,
               handlelength=1.15, columnspacing=.95, handletextpad=.38, borderaxespad=0)

    columns = (.678, .797, .932)
    fig.text(.470, .750, 'PSG-macro percentages', fontsize=7.65, color=MUTED, va='center')
    fig.text(.470, .632, 'Reference', fontsize=8, weight='bold', va='center')
    for x, label, ratio in zip(columns, ('Opportunity', 'Conditional', 'Overall'), ('$Q/R$', '$m/Q$', '$m/R$')):
        fig.text(x, .671, label, fontsize=7.9, weight='bold', va='center', ha='center')
        fig.text(x, .602, ratio, fontsize=8.4, color=MUTED, va='center', ha='center')
    fig.add_artist(Rectangle((.632, .208), .093, .344, facecolor='#ebf4f1', edgecolor='none', zorder=-1))
    for y in (.552, .437, .322, .207):
        fig.add_artist(Line2D([.470, .989], [y, y], color=RULE, lw=.6))
    for i, (label, y) in enumerate(zip(('MGH verification', 'ISRUC-I R1', 'ISRUC-I R2'), (.496, .381, .266))):
        fig.text(.470, y, label, fontsize=8.15, weight='bold', va='center')
        fig.text(columns[0], y, f'{opportunity[i]:.2f}', fontsize=8.8, weight='bold', color=GREEN,
                 ha='center', va='center')
        for x, values in zip(columns[1:], (conditional[i], confirmed[i])):
            fig.text(x - .009, y, f'{values[0]:.2f}', fontsize=8.3, color=NAVY, ha='right', va='center')
            fig.text(x, y, '/', fontsize=7.6, color=MUTED, ha='center', va='center')
            fig.text(x + .009, y, f'{values[1]:.2f}', fontsize=8.3, color=RUST, ha='left', va='center')
    fig.text(.470, .145, 'Recall columns show A / D. R1 and R2 score the same 97 PSGs.',
             fontsize=7.2, color=MUTED, va='center')
    save(fig, out, 4, 'Delivery opportunity and confirmed recall across scoring references')


def cadence_comparison(report, out):
    indices = {name: j for j, name in enumerate(report['metrics'])}
    clock = report['clocks'].index('measured_delivery')
    deadline = report['deadlines_ms'].index(60_000)
    streams = ('A_15s_decimated', 'A_15s')
    levels = np.array([report['streams'][key]['levels'][clock][deadline] for key in streams])
    diff = np.array(report['contrasts']['fine_minus_decimated'][clock][deadline])
    metric_names = ('opportunity', 'recall', 'predicted_per_hour')
    headers = ('Eligible slot', 'Confirmed recall', 'Notifications')
    colors = (GREY, GREEN)
    axes_left = (.205, .458, .710)
    widths = (.206, .206, .273)
    fig = plt.figure(figsize=(WIDTH, 2.46))
    fig.text(.012, .974, f'{report["psgs"]} MGH verification PSGs  ·  one adjacent fit  ·  shared delivery times',
             fontsize=8.2, color=MUTED, va='top')
    fig.add_artist(Line2D([.012, .983], [.890, .890], color=RULE, lw=.65))

    for j, (left, width, name, header) in enumerate(zip(axes_left, widths, metric_names, headers)):
        title(fig, left, .851, chr(97 + j), header)
        ax = fig.add_axes([left, .398, width, .364])
        metric = indices[name]
        points = levels[:, metric, 0]
        positions = (1, 0)
        limit = (102, 30, 38)[j]
        ticks = ((0, 50, 100), (0, 10, 20, 30), (0, 10, 20, 30))[j]
        for row, (y, color, point) in enumerate(zip(positions, colors, points)):
            if j == 2:
                unmatched = levels[row, indices['unmatched_per_hour'], 0]
                matched = point - unmatched
                ax.barh(y, matched, height=.29, color=color, zorder=2)
                ax.barh(y, unmatched, left=matched, height=.29, color=color, alpha=.28, zorder=2)
            else:
                ax.barh(y, point, height=.29, color=color, zorder=2)
            ax.annotate(f'{point:.2f}'.removesuffix('.00'), (point, y + .16),
                        ha='right', va='bottom', fontsize=8.5, weight='bold', color=color)
        ax.set(xlim=(0, limit), ylim=(-.29, 1.62), xticks=ticks, yticks=())
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x')
        ax.set_xlabel('% of reference entries' if j < 2 else 'Changes per scored edge-hour',
                      labelpad=2, fontsize=7.45)
        if j == 0:
            for y, text, color in zip(positions, ('Alternate calls\nwithheld', 'All 15-s calls\nretained'), colors):
                ax.annotate(text, (0, y), xytext=(-8, 0), textcoords='offset points',
                            ha='right', va='center', color=color, fontsize=7.8, weight='bold')
        estimate, low, high = diff[metric]
        change = f'+{estimate:.2f} pp' if j < 2 else f'Total +{estimate:.2f}/h'
        fig.text(left + width/2, .190, change, va='center', ha='center', color=GREEN, fontsize=9.0, weight='bold')
        if j < 2:
            fig.text(left + width/2, .110, f'[{low:.2f}, {high:.2f}]', va='center',
                     ha='center', color=MUTED, fontsize=7.45)
        else:
            without_match = diff[indices['unmatched_per_hour'], 0]
            fig.text(left + width/2, .106, f'Without confirmed match +{without_match:.2f}/h',
                     va='center', ha='center', fontsize=7.6)
    fig.legend(handles=[Patch(facecolor=GREY, label='Confirmed match'),
                        Patch(facecolor=GREY, alpha=.28, label='Without confirmed match')],
               loc='lower right', bbox_to_anchor=(.983, .005), borderaxespad=0,
               ncol=2, handlelength=1.0, handletextpad=.48, columnspacing=1.2, fontsize=7.3)
    save(fig, out, 5, 'Same-stream cadence at the 60-s deadline')


def deadline_neighborhoods(report, out):
    deadlines = np.asarray(report['deadlines_ms'])
    streams = ('A_30s', 'D_30s', 'A_15s')
    colors = (NAVY, RUST, GREEN)
    markers = ('o', '^', 's')
    styles = ('-', '--', '-.')
    labels = ('Adjacent, 30-s hop', 'Displaced, 30-s hop', 'Adjacent, 15-s hop')
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.08), sharey=True)
    fig.subplots_adjust(left=.108, right=.983, bottom=.206, top=.827, wspace=.148, hspace=.305)
    for col, seconds in enumerate((30, 60)):
        left = axes[0, col].get_position().x0
        fig.text(left, .971, f'Near the {seconds}-s deadline', fontsize=9.4, weight='bold', va='top')
        fig.text(left, .899, f'Extension admits calls closing at +{seconds} s',
                 fontsize=7.65, color=MUTED, va='top')
    for (window, col), ax in np.ndenumerate(axes):
        limit = (30_000, 60_000)[col]
        select = np.abs(deadlines - limit) <= 2_000
        x = deadlines[select] - limit
        for name, color, marker, style in zip(streams, colors, markers, styles):
            recall = np.asarray(report['streams'][name]['levels'])[:, window, select, 0, 0]
            ax.plot(x, recall[1], color=color, ls=style, lw=1.05, marker=marker, ms=2.55)
            ax.scatter([0], recall[0, x == 0], edgecolors=color, facecolors=WHITE,
                       marker=marker, s=30, linewidths=1.05, zorder=5)
        ax.set_xscale('symlog', linthresh=1)
        ax.axvline(0, color=GREY, lw=.8, dashes=(2, 2), zorder=0)
        ax.set(xlim=(-1_200, 2_600), ylim=(-2, 42), yticks=(0, 10, 20, 30, 40))
        ax.set_xticks([-1_000, -10, 0, 10, 100, 1_000], ['−1000', '−10', '0', '10', '100', '1000'])
        ax.grid(axis='y')
        if window == 0:
            ax.tick_params(axis='x', labelbottom=False)
        else:
            ax.set_xlabel(f'Relative to {limit//1000} s (ms)', labelpad=3)
        if col == 0:
            endpoint = ('Post-boundary input', 'Delivery only')[window]
            ax.set_ylabel(endpoint + '\nOrdered recall (%)', labelpad=6)
    handles = [Line2D([], [], color=c, marker=m, ls=s, lw=1.05, ms=3.4, label=l)
               for c, m, s, l in zip(colors, markers, styles, labels)]
    handles.append(Line2D([], [], color=INK, marker='o', ms=4.1, mfc=WHITE, ls='none', label='Cutoff-time score'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.522, .007), ncol=4,
               handlelength=1.6, fontsize=7.4, columnspacing=1.15, handletextpad=.37)
    save(fig, out, 6, 'Ordered recall around two delivery deadlines')


def operating_points(report, frozen, out):
    colors = (NAVY, RUST)
    markers = ('o', '^')
    indices = {metric: i for i, metric in enumerate(report['metrics'])}
    delay = frozen['conditions'].index([60_000, 1])
    frozen_cap = 22
    pair = frozen['caps'][str(frozen_cap)]
    assert pair['offset'] == report['caps'][str(frozen_cap)]['offset']
    assert frozen['workload_metrics'] == report['metrics']
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(WIDTH, 3.72))
    fig.subplots_adjust(left=.094, right=.983, bottom=.480, top=.821, wspace=.15)
    fig.text(.012, .979, 'Nominal delivery (0 ms)  ·  diamonds selected by confirmed recall',
             fontsize=9.3, weight='bold', va='top')
    verification = []
    for i, (reference, ax) in enumerate(zip(REFS, axes)):
        source = report['candidates'][reference]
        levels = np.asarray(source['levels'], dtype=float)
        role, ref_index = ('holdout', 0) if i == 0 else ('isruc', i - 1)
        assert frozen['reference_panels'][role][ref_index] == reference
        fixed = pair['evaluation'][role]['fixed']
        delayed = np.asarray(fixed['layouts']['interval'])[ref_index, :, delay, :, 0]
        verification.append((delayed, fixed['attainment'][ref_index], source['ba_floor']))
        if source['overlap'] is not None:
            ax.axvspan(*source['overlap'], color='#dfeaee', zorder=0)
        ax.axvline(frozen_cap, color=MUTED, lw=.9, dashes=(3, 2), zorder=1.5)
        ax.text(frozen_cap, 1.018, '22/h cap', transform=ax.get_xaxis_transform(), va='bottom',
                ha='center', color=MUTED, fontsize=7.3)
        for arm, (color, marker) in enumerate(zip(colors, markers)):
            workload = levels[arm, :, indices['total_per_hour']]
            recall = levels[arm, :, indices['ordered_recall']]
            meets_ba = levels[arm, :, indices['balanced_accuracy']] >= source['ba_floor']
            ax.scatter(workload[~meets_ba], recall[~meets_ba], s=11, c=color, marker=marker,
                       alpha=.21, linewidths=0, zorder=1)
            ax.scatter(workload[meets_ba], recall[meets_ba], s=15, c=color, marker=marker,
                       alpha=.73, linewidths=0, zorder=2)
            selected = {}
            for cap in report['caps']:
                entry = report['caps'][str(cap)]
                offset = entry['offset'][arm]
                if offset >= 0:
                    reaches = entry['evaluation'][role]['reselected']['attainment'][ref_index][arm]
                    selected[offset] = selected.get(offset, False) or reaches
            for offset, reaches in selected.items():
                ax.scatter(workload[offset], recall[offset], s=27, edgecolors=color,
                           facecolors=color if reaches else WHITE, marker='D', linewidths=.85, zorder=3)
            offset = pair['offset'][arm]
            ax.scatter(workload[offset], recall[offset], s=88, edgecolors=color,
                       facecolors='none', linewidths=.9, zorder=4)
        ax.set_title(f'{chr(97+i)}   {reference}', loc='left', fontweight='bold', fontsize=9.2, pad=15)
        ax.text(0, 1.018, f'BA floor {source["ba_floor"]:.0f}%', transform=ax.transAxes,
                va='bottom', ha='left', color=MUTED, fontsize=7.3)
        ax.set(xlim=(0, 43), ylim=(-.8, 23), xticks=(0, 10, 20, 30, 40), yticks=(0, 5, 10, 15, 20))
        ax.grid(axis='y')
    axes[0].set_ylabel('Confirmed ordered recall (%)', labelpad=5)
    fig.supxlabel('Total notifications per scored edge-hour', y=.369, fontsize=8.15)
    handles = [Line2D([], [], color=c, marker=m, ms=4.1, ls='none', label=label)
               for c, m, label in zip(colors, markers, ('Adjacent (A)', 'Displaced (D)'))]
    handles += [Line2D([], [], color=INK, marker='D', ls='none', ms=3.9, label='Selected, attained'),
                Line2D([], [], color=INK, marker='D', mfc=WHITE, ls='none', ms=3.9, label='Selected, unattained'),
                Line2D([], [], color=INK, marker='o', mfc='none', ls='none', ms=5.6, label='22/h pair')]
    fig.legend(handles=handles, loc='center', ncol=5, bbox_to_anchor=(.532, .329),
               columnspacing=1.12, fontsize=7.25, handletextpad=.4, handlelength=1.05, borderaxespad=0)

    fig.add_artist(Line2D([.012, .983], [.287, .287], color=RULE, lw=.75))
    title(fig, .012, .258, 'd', 'Same frozen 22/h pair at +1 ms')
    fig.text(.983, .243, f'Offsets A={pair["offset"][0]} and D={pair["offset"][1]}',
             ha='right', va='center', color=MUTED, fontsize=7.4)
    for ax, (levels, attainment, floor) in zip(axes, verification):
        x = ax.get_position().x0
        rates = levels[:, indices['total_per_hour']]
        accuracy = levels[:, indices['balanced_accuracy']]
        assert list((rates <= frozen_cap) & (accuracy >= floor)) == attainment
        for y, label, values in ((.181, 'Recall (%)', levels[:, indices['ordered_recall']]),
                                  (.133, 'Total/h', rates), (.085, 'BA (%)', accuracy)):
            fig.text(x, y, label, fontsize=7.65, va='center')
            fig.text(x + .135, y, f'{values[0]:.2f}', fontsize=8.3, color=NAVY, ha='right', va='center')
            fig.text(x + .154, y, '/', fontsize=7.65, color=MUTED, ha='center', va='center')
            fig.text(x + .173, y, f'{values[1]:.2f}', fontsize=8.3, color=RUST, va='center')
        if all(attainment):
            status, color = 'Both meet cap and BA', GREEN
        elif all(rates > frozen_cap) and all(accuracy < floor):
            status, color = 'Both miss cap and BA', RUST
        else:
            status, color = 'Joint limits unmet', MUTED
        fig.text(x, .038, status, color=color, weight='bold', fontsize=7.65, va='center')
    save(fig, out, 7, 'Nominal offset sensitivity and frozen 22/h rules at 1 ms')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregate', type=Path, required=True, help='S5 aggregate directory')
    parser.add_argument('--directed-transitions', type=Path, help='Supplementary File S2 CSV for Fig. 3')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.directed_transitions is not None:
        transition_heatmap(args.directed_transitions, args.out)
    frozen = read(args.aggregate, 'frozen_workload_clock')
    fixed_predictions(read(args.aggregate, 'clock_metrics'), frozen, args.out)
    cadence_comparison(read(args.aggregate, 'cadence_recheck'), args.out)
    deadline_neighborhoods(read(args.aggregate, 'stream_timing'), args.out)
    operating_points(read(args.aggregate, 'destination_workload'), frozen, args.out)


if __name__ == '__main__':
    main()
