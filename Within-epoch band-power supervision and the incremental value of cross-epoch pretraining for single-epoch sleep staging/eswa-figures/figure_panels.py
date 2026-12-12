"""Publication figures for the fixed, four-arm sleep-staging study.

Inputs are aggregate estimates already in the numerical companion. No epoch
records, sample waveforms, trained models, or simulated results are used.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np

OA1, HMC, OA2 = 'oa_scorer1_common', 'hmc', 'oa_scorer2_common'
FOCAL = (OA1, HMC)
EXTERNAL = (*FOCAL, OA2)
INK, MUTED = '#182b40', '#405268'
BLUE, ORANGE, TEAL, PURPLE = '#2b6095', '#a6501b', '#177967', '#655290'
GRID, LIGHT, EDGE = '#e4eaf0', '#f5f8fb', '#c3ceda'
BAND, CHANGE, LATENT = '#e6f3ef', '#fcf0e5', '#e8f0fa'
COHORT = {OA1: ('OA1', BLUE, 'o'), HMC: ('HMC', ORANGE, 'D'), OA2: ('OA2', TEAL, 's')}
ARMS = ('A', 'A_B', 'A_P', 'A_P_B')
A_LABELS = [r'$A$', r'$A+B$', r'$A+P$', r'$A+P+B$']
NAMES = ('fig01_matched_design', 'current_factorial', 'fig03_stage_attribution',
         'fig04_pair_correction', 'fig05_pair_decomposition', 'figs01_decision_and_blocks',
         'figs02_archived_comparators')
STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 8.7, 'axes.labelsize': 8.9,
    'axes.titlesize': 9.5, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': EDGE,
    'axes.linewidth': 0.75, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.major.width': 0.65, 'ytick.major.width': 0.65, 'pdf.fonttype': 42,
    'svg.fonttype': 'path', 'svg.hashsalt': 'eswa-matched-figures', 'mathtext.fontset': 'dejavusans',
    'savefig.facecolor': 'white',
}


def panel(ax, label, title):
    ax.set_title(f'{label}  {title}', loc='left', fontweight='bold', pad=8.5)


def decorate(ax, direction='x', zero=False):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, linewidth=.7)
    ax.tick_params(length=3, pad=4)
    if direction == 'x':
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        if zero:
            ax.axvline(0, color=MUTED, linewidth=.8, zorder=1)
    elif zero:
        ax.axhline(0, color=MUTED, linewidth=.8, zorder=1)


def error(ax, at, value, *, color, marker='o', open_=False, direction='x', size=5):
    mid, (lo, hi) = value['mean'], value['ci95']
    assert np.isfinite([mid, lo, hi]).all() and lo <= mid <= hi, (mid, lo, hi)
    x, y, k = (mid, at, 'xerr') if direction == 'x' else (at, mid, 'yerr')
    ax.errorbar(x, y, **{k: [[mid - lo], [hi - mid]]}, fmt=marker, markersize=size,
                color=color, markerfacecolor='white' if open_ else color, markeredgewidth=1,
                linewidth=1.25, capsize=2.5, zorder=4)


def cohort_points(ax, g, pos, val, direction='x'):
    _, color, marker = COHORT[g]
    error(ax, pos, val, color=color, marker=marker, open_=g != OA1, direction=direction)


def cohort_legend(fig, grids=FOCAL, y=.015):
    handles = [Line2D([], [], marker=m, color=c, markerfacecolor=c if g == OA1 else 'white',
                      markersize=5.1, linewidth=1.1, label=l) for g in grids for l, c, m in [COHORT[g]]]
    fig.legend(handles=handles, ncol=len(handles), loc='lower center', bbox_to_anchor=(.52, y), frameon=False,
               borderaxespad=0, handlelength=1.7)


def export(fig, name, directory, gallery):
    fig.savefig(directory / f'{name}.pdf', metadata={'Creator': 'ESWA figure generator',
                                                    'CreationDate': None, 'ModDate': None})
    if gallery:
        gallery.mkdir(parents=True, exist_ok=True)
        fig.savefig(gallery / f'{name}.svg', metadata={'Creator': 'ESWA figure generator', 'Date': None})
        fig.savefig(gallery / f'{name}.png', dpi=220, metadata={'Software': 'ESWA figure generator'})
    plt.close(fig)


def design():
    fig, ax = plt.subplots(figsize=(6.8, 4.28))
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.99)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis('off')

    def text(x, y, s, **kwargs):
        ax.text(x, y, s, va='center', **kwargs)

    def box(x, y, w, h, fc=LIGHT, ec=EDGE):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.24,rounding_size=1.2',
                               edgecolor=ec, facecolor=fc, linewidth=.78, zorder=1)
        ax.add_patch(patch)

    def card(x, y, w, h, head, body, fc=LIGHT, ec=EDGE):
        box(x, y, w, h, fc, ec)
        text(x+1.6, y+h-3.5, head, weight='bold', fontsize=8.9)
        text(x+1.6, y+h*.35-1.1, body, fontsize=8.0, color=MUTED, linespacing=1.17)

    def arrow(x, y, xx, yy, **kwargs):
        ax.add_patch(FancyArrowPatch((x, y), (xx, yy), color=kwargs.pop('color', MUTED),
                                    arrowstyle='-|>', mutation_scale=8.2, linewidth=.8,
                                    connectionstyle='arc3', **kwargs))

    text(1, 96, 'a  Training paths and their targets', fontsize=10.1, weight='bold')
    text(1, 90.5, 'Identical masked waveform inputs for all arms', fontsize=8.0, color=MUTED)
    text(1, 85, 'Triplet  |  three consecutive epochs', fontsize=7.9, color=MUTED)
    for i, p in enumerate((-1, 0, 1)):
        x = 1+9.25*i
        box(x, 75.2, 7.7, 6.6)
        text(x+3.85, 78.5, [r'$t-1$', r'$t$', r'$t+1$'][i], ha='center', fontsize=9)
    text(1, 68.4, 'Five-epoch target window', fontsize=7.9, color=MUTED)
    for i, s in enumerate((r'$c-2$', '', '', '', r'$c+2$')):
        x = 1 + 5.65*i
        if s:
            box(x, 58.8, 4.95, 6.6, CHANGE)
            text(x+2.475, 62.1, s, ha='center', fontsize=8)
        else:
            ax.add_patch(Rectangle((x, 58.8), 4.95, 6.6, facecolor='white', edgecolor=EDGE,
                                   linewidth=.72, linestyle=(0, (2, 1))))
            text(x+2.475, 62.1, '·', ha='center', color=MUTED)
    text(1, 54.4, 'Only the two endpoints enter this path', fontsize=7.5, color=MUTED)
    card(33.4, 61, 23.4, 24, 'Shared EEG encoder', 'Masked patch tokens\nOne pass per epoch\nMatched exposure', LATENT, '#7798bb')
    arrow(28.4, 78.5, 33.2, 78.5)
    arrow(28.8, 62.1, 33.2, 66.7)
    card(62.8, 79.5, 36.0, 13.3, '$A$   Masked latent prediction', 'Teacher targets on both paths', LIGHT)
    card(62.8, 63.8, 36.0, 13.3, '$P$   Patch band-power prediction', 'Five log powers on the triplet path', BAND, '#75ac9f')
    card(62.8, 48.1, 36.0, 13.3, '$B$   Signed slow-activity changes', 'Ordered endpoint features; 30/60/90 s', CHANGE, '#c59a75')
    arrow(57.0, 78.5, 62.6, 83.5)
    arrow(57.0, 72.6, 62.6, 71.0, color=TEAL)
    arrow(57.0, 64.2, 62.6, 55.0, color=ORANGE)
    ax.plot([1, 99], [44, 44], color=EDGE, linewidth=.75)
    text(1, 39, 'b  Four matched recipes', fontsize=10.1, weight='bold')
    text(15, 31.7, 'No power target', ha='center', fontsize=7.9, color=MUTED)
    text(39, 31.7, 'With power target', ha='center', fontsize=7.9, color=MUTED)
    for i, (x, y, s, fc) in enumerate(((3.8, 20.7, '$A$', LIGHT), (27.8, 20.7, '$A+P$', BAND),
                                      (3.8, 8.5, '$A+B$', CHANGE), (27.8, 8.5, '$A+P+B$', '#f0eee1'))):
        box(x, y, 21.8, 8.5, fc)
        text(x+10.9, y+4.25, s, ha='center', fontsize=10)
    arrow(14.75, 20.4, 14.75, 17.3, color=ORANGE)
    arrow(38.75, 20.4, 38.75, 17.3, color=ORANGE)
    text(51.1, 18.8, 'Add $B$', color=ORANGE, fontsize=8.1)
    text(3.8, 4.5, '$A$ is present in all four recipes', fontsize=7.7, color=MUTED)
    ax.plot([61.3, 61.3], [3, 41], color=EDGE, linewidth=.75)
    text(64, 39, 'c  Single-epoch scoring', fontsize=10.1, weight='bold')
    for y, s, fc in ((28, 'Current 30 s EEG, one derivation', LIGHT),
                     (17.5, 'Frozen encoder, mean pooling', LATENT),
                     (7, 'Source-fitted ridge, five stages', LIGHT)):
        box(64.1, y, 34.5, 7.1, fc)
        text(81.35, y+3.55, s, ha='center', fontsize=8.25)
    arrow(81.35, 27.8, 81.35, 24.85)
    arrow(81.35, 17.3, 81.35, 14.35)
    text(64.1, 3.0, 'No neighbouring epoch at scoring', fontsize=7.7, color=MUTED)
    return fig


def factorial(orig):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.91), gridspec_kw={'width_ratios': [1.02, 1]})
    for i, g in enumerate(FOCAL):
        arm = [orig[g]['arms'][a]['ba'] for a in ARMS]
        con = [orig[g]['contrasts'][k]['ba'] for k in ('gain_s', 'gain_c', 'c_minus_s_increment')]
        for offset, value in enumerate(arm):
            cohort_points(left, g, offset+(-.13 if i == 0 else .13), value, direction='y')
        for j, val in enumerate(con):
            cohort_points(right, g, 2-j+(.125 if i == 0 else -.125), val)
    panel(left, 'a', 'Absolute staging scores')
    panel(right, 'b', 'Gains from adding $B$')
    decorate(left, 'y')
    decorate(right, zero=True)
    left.set(ylabel='Balanced accuracy (%)', xlim=(-.44, 3.44), ylim=(33, 57), xticks=range(4), xticklabels=A_LABELS)
    left.yaxis.set_major_locator(MultipleLocator(5))
    right.set(xlabel='Balanced accuracy difference (pp)', ylim=(-.51, 2.5), xlim=(-9.4, 10.5),
              yticks=[2, 1, 0], yticklabels=['Without $P$', 'With $P$', 'Interaction'])
    right.xaxis.set_major_locator(MultipleLocator(5))
    right.axhspan(-.43, .43, facecolor=LIGHT, zorder=0)
    cohort_legend(fig)
    fig.subplots_adjust(left=.103, right=.98, top=.86, bottom=.26, wspace=.51)
    return fig


def negate(value):
    return {'mean': -value['mean'], 'ci95': [-value['ci95'][1], -value['ci95'][0]]}


def attribution(orig, r5):
    fig, (l, r) = plt.subplots(1, 2, figsize=(6.8, 3.13), gridspec_kw={'width_ratios': [1, .98]})
    stages = ('W', 'N1', 'N2', 'N3', 'REM')
    for i, g in enumerate(FOCAL):
        stage = r5['staging'][g]['stage_contributions']['interaction']
        con = [orig[g]['contrasts'][k]['ba'] for k in ('c_minus_s_corrections', 'c_minus_s_new_errors', 'c_minus_s_increment')]
        np.testing.assert_allclose(sum(stage[k]['mean'] for k in stages), con[-1]['mean'], rtol=0, atol=1e-10)
        np.testing.assert_allclose(con[0]['mean'] - con[1]['mean'], con[-1]['mean'], rtol=0, atol=1e-10)
        shift = .14 if i == 0 else -.14
        for j, k in enumerate(stages):
            cohort_points(l, g, 4-j+shift, stage[k])
        for j, v in enumerate((con[0], negate(con[1]), con[-1])):
            cohort_points(r, g, 4-2*j+shift, v)
    panel(l, 'a', 'Contribution by reference stage')
    panel(r, 'b', 'Corrections and new errors')
    for ax in (l, r):
        decorate(ax, zero=True)
        ax.set(xlim=(-8.35, 2.0), ylim=(-.55, 4.57), xlabel='Contribution to interaction (BA pp)')
        ax.xaxis.set_major_locator(MultipleLocator(2))
    l.axhspan(-.5, .5, facecolor=LIGHT, zorder=0)
    r.axhspan(-.53, .53, facecolor=LIGHT, zorder=0)
    l.set(yticks=np.arange(4, -1, -1), yticklabels=stages)
    r.set(yticks=[4, 2, 0], yticklabels=['Corrections', 'New-error\npenalty', 'Net'])
    cohort_legend(fig)
    fig.subplots_adjust(left=.077, right=.985, top=.86, bottom=.25, wspace=.49)
    return fig


def pair_rows(rank):
    for j, g in enumerate(FOCAL):
        for i, h in enumerate(('ridge', 'mlp')):
            yield 3.8 - 2.45*j - i, g, h, rank['grids'][g]['readouts'][h]


def pairs(rank):
    fig, (l, r) = plt.subplots(1, 2, figsize=(6.8, 2.88), gridspec_kw={'width_ratios': [1, 1.08]})
    pos, labels = [], []
    for y, g, h, v in pair_rows(rank):
        pos.append(y)
        labels.append(COHORT[g][0]+' · '+('Ridge' if h == 'ridge' else 'MLP'))
        cohort_points(l, g, y, v['metrics']['p_already_correct'])
        cohort_points(r, g, y, v['metrics']['common_delta'])
    for ax in (l, r):
        decorate(ax)
        ax.set_ylim(-.2, 4.42)
        ax.axhline(2.07, color=GRID, linewidth=.7, zorder=0)
    panel(l, 'a', 'Overlap on pairs $B$ corrected')
    panel(r, 'b', 'Pairs both baselines misranked')
    l.set(xlim=(46, 98), xticks=[50, 60, 70, 80, 90], xlabel=r'Already ranked correctly by $A+P$ (%)',
          yticks=pos, yticklabels=labels)
    r.set(xlim=(-24.5, 9.0), xticks=[-20, -10, 0], xlabel=r'$A+P+B$ minus $A+B$ (conditional-rate pp)',
          yticks=pos, yticklabels=[''] * len(pos))
    l.axvline(50, color=MUTED, linewidth=.8, linestyle='--', zorder=1)
    r.axvline(0, color=MUTED, linewidth=.8, zorder=1)
    r.axvline(-1, color=PURPLE, linewidth=.8, linestyle='--', zorder=1)
    fig.subplots_adjust(left=.164, right=.983, top=.83, bottom=.205, wspace=.20)
    return fig


def decomposition(rank):
    fig, ax = plt.subplots(figsize=(6.8, 3.21))
    barstyles = [('Pre-empted credit', BLUE, None), ('Joint credit lost', '#89a8c1', '////'),
                 ('Common-error cell', ORANGE, None), ('Other cells (net)', TEAL, None)]
    positions, labels = [], []
    for y, g, h, v in pair_rows(rank):
        m, s = v['metrics'], v['states']
        vals = [-m['preempted_credit']['mean'], -m['joint_lost_credit']['mean'],
                s['00']['interaction']['mean'], sum(z['interaction']['mean'] for k, z in s.items() if k not in ('00','02'))]
        np.testing.assert_allclose(sum(vals), m['interaction']['mean'], atol=1e-10, rtol=0)
        positions.append(y)
        labels.append(COHORT[g][0]+' · '+('Ridge' if h == 'ridge' else 'MLP'))
        low = high = 0
        for w, (_, c, hatch) in zip(vals, barstyles):
            ax.barh(y, w, height=.44, left=low if w < 0 else high, color=c,
                    edgecolor='white' if hatch else c, linewidth=.37, hatch=hatch, zorder=2)
            if w < 0:
                low += w
            else:
                high += w
        error(ax, y-.345, m['interaction'], color=INK, marker='D', size=4.7)
    ax.set_title('Prediction-level accounting of the REM–N2 AUC interaction', loc='left', fontweight='bold', pad=8.5)
    ax.axhline(2.1, color=GRID, linewidth=.7, zorder=0)
    decorate(ax, zero=True)
    ax.set(xlim=(-25, 18), ylim=(-.17, 4.32), xticks=[-24, -18, -12, -6, 0, 6, 12, 18],
           yticks=positions, yticklabels=labels, xlabel='Contribution to AUC interaction (pp)')
    handles = [Rectangle((0,0),1,1, color=c, hatch=h, ec='white' if h else c, linewidth=.5) for _, c, h in barstyles]
    handles.append(Line2D([], [], marker='D', color=INK, markersize=4.7, linewidth=1.0))
    fig.legend(handles, [x[0] for x in barstyles]+['Net (95% interval)'], loc='lower center', ncol=3,
               bbox_to_anchor=(.535, .009), frameon=False, handlelength=1.55, columnspacing=1.0)
    fig.subplots_adjust(left=.17, right=.978, top=.86, bottom=.315)
    return fig


def diagnostics(rem, block):
    fig, (l, r) = plt.subplots(1, 2, figsize=(6.8, 3.48), gridspec_kw={'width_ratios': [.95, 1.05]})
    panel(l, 'a', 'REM offset vs native rule')
    panel(r, 'b', 'Ordered vs repeated mean')
    for ax in (l,r):
        decorate(ax, zero=True)
    rows, labels = [], []
    for j, g in enumerate(FOCAL):
        for i, h in enumerate(('ridge', 'mlp')):
            y = 3.8 - j*2.45 - i
            rows.append(y)
            labels.append(COHORT[g][0]+' · '+('Ridge' if h == 'ridge' else 'MLP'))
            e = rem['grids'][g]['ba'][h]['locked_minus_native']['interaction']
            cohort_points(l, g, y, e)
    l.axhline(2.08, color=GRID, linewidth=.7, zorder=0)
    l.set(yticks=rows, yticklabels=labels, xlabel='Change in BA interaction (pp)', xlim=(-.61,.61), ylim=(-.18,4.43))
    l.xaxis.set_major_locator(MultipleLocator(.25))
    for i,g in enumerate(FOCAL):
        b = block['grids'][g]
        a = b['auc']['differences']['ordered_vs_mean']
        loc = b['locked']['ba']['differences']['ordered_vs_mean']
        rr = b['locked']['recall']['REM']['differences']['ordered_vs_mean']
        for y, e in zip([3.85, 2.9, 1.35, .4], [a['arms']['A_P_B'], a['deltaP'], loc['arms']['A_P_B'], rr['arms']['A_P_B']]):
            cohort_points(r, g, y+(.13 if i == 0 else -.13), e)
    r.axhline(2.12, color=GRID, linewidth=.75, zorder=0)
    r.set(yticks=[3.85,2.9,1.35,.4], yticklabels=['Joint AUC', 'AUC $g_P$', 'Locked joint BA', 'Locked joint\nREM recall'],
          xlabel='Difference (pp)', xlim=(-4.55, 3.3), ylim=(-.2,4.42))
    r.xaxis.set_major_locator(MultipleLocator(2))
    cohort_legend(fig)
    fig.subplots_adjust(left=.164, right=.984, top=.87, bottom=.235, wspace=.62)
    return fig


def comparators(bench):
    fig, ax = plt.subplots(figsize=(6.8, 3.25))
    options = [('Rich46Ridge', 'Rich46 ridge'), ('IITNet50_direct', 'IITNet classifier'),
               ('IITNet50_ridge', 'IITNet feature ridge'), ('SupervisedMSCNN', 'Supervised multiscale CNN')]
    for j, (model, _) in enumerate(options):
        for i, g in enumerate(EXTERNAL):
            e = bench[g]['comparators'].get(model)
            if e is not None:
                cohort_points(ax, g, 3-j + (.235, 0, -.235)[i], e['joint_minus_comparator'])
    ax.set_title('Original joint model versus archived baselines', loc='left', fontweight='bold', pad=8.5)
    decorate(ax, zero=True)
    ax.axhspan(2.595, 3.4, facecolor=LIGHT, zorder=0)
    ax.set(xlim=(-4.0, 11.0), ylim=(-.5, 3.5), xlabel='Joint minus comparator balanced accuracy (pp)',
           yticks=[3,2,1,0], yticklabels=[lab for _, lab in options])
    ax.xaxis.set_major_locator(MultipleLocator(2))
    cohort_legend(fig, EXTERNAL)
    fig.subplots_adjust(left=.29, right=.98, top=.87, bottom=.24)
    return fig


def plot_suite(output, orig, r5, rem, block, rank, bench, gallery=None):
    with plt.rc_context(STYLE):
        functions = ((design, ()), (factorial, (orig,)), (attribution, (orig, r5)), (pairs, (rank,)),
                     (decomposition, (rank,)), (diagnostics, (rem,block)), (comparators, (bench,)))
        for name, (plot, args) in zip(NAMES, functions):
            export(plot(*args), name, Path(output), Path(gallery) if gallery else None)


def compact_inputs(orig, r5, rem, block, rank, bench):
    """Keep only the aggregate point and interval coordinates used in the figures."""
    def estimate(v):
        return {'mean': v['mean'], 'ci95': v['ci95']}

    def estimates(d, keys):
        return {k: estimate(d[k]) for k in keys}

    def block_diff(d):
        return {'differences': {'ordered_vs_mean': d}}

    scores, stage, offset, blocks, pairs_, refs = {}, {}, {}, {}, {}, {}
    for g in FOCAL:
        a = orig[g]
        scores[g] = {'arms': {k: {'ba': estimate(a['arms'][k]['ba'])} for k in ARMS},
                     'contrasts': {k: {'ba': estimate(a['contrasts'][k]['ba'])} for k in
                                   ('gain_s', 'gain_c', 'c_minus_s_increment', 'c_minus_s_corrections', 'c_minus_s_new_errors')}}
        stage[g] = {'stage_contributions': {'interaction': estimates(r5['staging'][g]['stage_contributions']['interaction'],
                                                                       ('W', 'N1', 'N2', 'N3', 'REM'))}}
        pairs_[g], offset[g] = {'readouts': {}}, {'ba': {}}
        for h in ('ridge', 'mlp'):
            p = rank['grids'][g]['readouts'][h]
            pairs_[g]['readouts'][h] = {
                'metrics': estimates(p['metrics'], ('p_already_correct', 'common_delta', 'preempted_credit',
                                                    'joint_lost_credit', 'interaction')),
                'states': {cell: {'interaction': estimate(p['states'][cell]['interaction'])} for cell in
                           ('00', '01', '02', '10', '11', '12', '20', '21', '22')},
            }
            offset[g]['ba'][h] = {'locked_minus_native': {'interaction': estimate(
                rem['grids'][g]['ba'][h]['locked_minus_native']['interaction'])}}
        b = block['grids'][g]
        auc = b['auc']['differences']['ordered_vs_mean']
        ba = b['locked']['ba']['differences']['ordered_vs_mean']
        recall = b['locked']['recall']['REM']['differences']['ordered_vs_mean']
        blocks[g] = {'auc': block_diff({'arms': estimates(auc['arms'], ('A_P_B',)), 'deltaP': estimate(auc['deltaP'])}),
                     'locked': {'ba': block_diff({'arms': estimates(ba['arms'], ('A_P_B',))}),
                                'recall': {'REM': block_diff({'arms': estimates(recall['arms'], ('A_P_B',))})}}}
    for g in EXTERNAL:
        c = bench[g]['comparators']
        refs[g] = {'comparators': {k: {'joint_minus_comparator': estimate(c[k]['joint_minus_comparator'])}
                                   for k in ('Rich46Ridge', 'IITNet50_direct', 'IITNet50_ridge', 'SupervisedMSCNN') if k in c}}
    return {'orig': scores, 'r5': {'staging': stage}, 'rem': {'grids': offset}, 'block': {'grids': blocks},
            'rank': {'grids': pairs_}, 'bench': refs}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='write PDF, SVG and PNG figures here')
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    plot_suite(options.output, **json.loads(options.data.read_text(encoding='utf-8')), gallery=options.output)
    print('Seven figures regenerated from aggregate estimates.')
