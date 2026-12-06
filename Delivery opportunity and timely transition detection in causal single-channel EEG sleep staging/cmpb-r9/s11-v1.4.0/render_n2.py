"""Render editable-code vector figures from synthetic geometry and published aggregates."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.ticker import MultipleLocator

from release_data import COHORTS, LABELS, RESERVES

INK = '#1c2b39'
SLATE = '#495d6d'
GRID = '#d2dde4'
BLUE = '#26577d'
ORANGE = '#9c4a26'
TEAL = '#1d685a'
ARM = ((30, 75, BLUE, 'o', '-'), (15, 165, ORANGE, '^', '--'))
NAMES = ('MGH timed verification', 'ISRUC-I R1 transfer', 'ISRUC-I R1 local holdout', 'Tsukuba HSL (affine)')


def init():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.7, 'pdf.fonttype': 42,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': GRID,
                         'xtick.color': SLATE, 'ytick.color': SLATE, 'pdf.compression': 9})


def save(fig, path, title):
    fig.savefig(path, metadata={'Title': title, 'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def draw_design(path):
    fig = plt.figure(figsize=(7.2, 2.69))
    fig.text(.022, .952, 'a   Replay inputs and outputs', weight='bold', fontsize=10)
    ax = fig.add_axes((.022, .545, .956, .368), xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    cards = (('Scheduled cutoffs', 'EEG readiness\n15 and 30 s grids'),
             ('Stager output', 'Label and receipt\nMissing calls retained'),
             ('Notification rule', 'Destination change\nRefractory gate'),
             ('Offline scorer', 'Opportunity, recall\nAlert workload'))
    for i, (title, body) in enumerate(cards):
        x = .004 + i * .254
        ax.add_patch(FancyBboxPatch((x, .33), .225, .57, boxstyle='round,pad=.008,rounding_size=.014',
                                    facecolor='#eef4f8' if i < 2 else '#edf5f2', edgecolor=GRID, lw=.7))
        ax.text(x+.012, .733, title, weight='bold', fontsize=8.6, va='center')
        ax.text(x+.012, .48, body, fontsize=7.9, color=SLATE, va='center')
        if i != 3:
            ax.annotate('', xy=(x+.248,.60), xytext=(x+.232,.60),
                        arrowprops={'arrowstyle': '->', 'color': SLATE, 'lw': .75})
    ax.text(.015, .135, 'Thinning preserves the prediction and receipt at each retained cutoff.', color=SLATE, fontsize=8.15)
    ax.text(.872, .098, 'Scored stage episodes', ha='center', color=SLATE, fontsize=8.2)
    ax.annotate('', xy=(.873,.320), xytext=(.873,.223), arrowprops={'arrowstyle': '->', 'color': SLATE, 'lw': .75})
    fig.text(.022, .50, 'b   One scored N2 epoch', weight='bold', fontsize=10)
    ax = fig.add_axes((.022, .063, .956, .383), xlim=(-26, 56), ylim=(-.4, 2.6))
    ax.axis('off')
    ax.add_patch(Rectangle((0, 2), 30, .48, facecolor='#edf5f2', edgecolor='none'))
    ax.add_patch(Rectangle((30, 2), 26, .48, facecolor='#eef4f8', edgecolor='none'))
    ax.text(-25.5, 2.24, 'Reference', weight='bold', va='center')
    ax.text(15, 2.24, 'Documented N2', color=TEAL, weight='bold', ha='center', va='center')
    ax.text(43, 2.24, 'Next stage', color=SLATE, ha='center', va='center')
    ax.vlines((0, 30), .32, 2.48, colors=[SLATE, ORANGE], linestyles='--', lw=.8)
    for y, hop, status, color in ((1.43,30,'Receipt after exit',ORANGE), (.65,15,'Receipt before exit',TEAL)):
        ax.hlines(y, -2, 56, color=GRID, lw=.65)
        ax.text(-25.5, y, f'{hop}-s schedule', weight='bold', va='center')
        ax.plot(0, y, marker='x', color=SLATE, ms=4)
        ax.plot(hop, y, marker='|', color=color, ms=6.5, mew=1.2)
        ax.annotate('', xy=(hop+4.35,y), xytext=(hop+.5,y),
                    arrowprops={'arrowstyle':'->', 'color':color, 'lw':.85, 'shrinkA':0, 'shrinkB':0})
        ax.plot(hop+4.5, y, 'o', color=color, ms=3)
        ax.text(hop, y+.13, '$e$', color=color, ha='center', va='bottom')
        ax.text(hop+4.5, y+.13, '$a$', color=color, ha='center', va='bottom')
        ax.text(37, y, status, color=color, va='center', bbox={'facecolor':'white', 'edgecolor':'none', 'pad':1.2})
    ax.text(0, .23, 'Entry $b$ (0 s)', ha='center', va='top', fontsize=8)
    ax.text(15, .23, '+15 s', ha='center', va='top', fontsize=8, color=SLATE)
    ax.text(30, .23, 'Exit $d$ (+30 s)', ha='center', va='top', fontsize=8, color=ORANGE)
    fig.text(.02, .014, '$e$ is EEG cutoff and $a$ is consumer receipt. Illustrative delays are enlarged.', color=SLATE, fontsize=7.6)
    save(fig, path, 'Scheduled and realized sleep-stage notification replay')


def decorate(ax, ticks):
    ax.spines[['top','right','left']].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.tick_params(axis='x', labelsize=8, length=3, pad=2)
    ax.axvline(0, color=SLATE, dashes=(2.5,2.5), lw=.8)


def draw_primary(data, path):
    fig = plt.figure(figsize=(7.2, 2.43))
    fig.text(.022, .95, 'Exact 60.000 s   |   Gates selected at the 6/h calibration ceiling', weight='bold', fontsize=9.6)
    ax = fig.add_axes((.349, .218, .392, .53), xlim=(-.55, 7), ylim=(3.64, -.55))
    decorate(ax, (0, 2, 4, 6))
    ax.set_xlabel('15 s minus 30 s recall (percentage points)', labelpad=7, fontsize=8.4)
    fig.text(.022, .80, 'Cohort', weight='bold', fontsize=8.3)
    fig.text(.774, .80, 'Difference [95% CI]', weight='bold', fontsize=8.3)
    for row, (key, label) in enumerate(zip(COHORTS, NAMES)):
        group = data['groups'][key]
        v = group['analyses']['60000']['measured']['contrast_pp']
        y = .218 + .53 * (3.64 - row) / 4.19
        col = BLUE if row < 2 else SLATE
        ax.errorbar(v['mean'], row, xerr=[[v['mean']-v['low']], [v['high']-v['mean']]], fmt='o',
                    color=col, mfc=col if row < 2 else 'white', capsize=2.5, lw=1.35, ms=5.6)
        fig.text(.022, y+.017, label, weight='bold' if row < 2 else 'normal', fontsize=8.55, va='center')
        tag = ('24 PSGs', '97 clinical PSGs', '49 PSGs, overlapping', '30 nights, 15 adults')[row]
        fig.text(.022, y-.035, tag, fontsize=7.5, color=SLATE, va='center')
        nums = f"{v['mean']:+.2f} [{v['low']:.2f}, {v['high']:.2f}]"
        fig.text(.774, y, nums, fontsize=8.45, va='center', color=col)
    save(fig, path, 'N2 recall contrast at the exact 60.000-s deadline')


def arm_legend(fig):
    fig.legend(handles=[Line2D([0],[0], color=c, marker=m, lw=1.25, ms=4.1, ls=ls, label=f'{h}-s calls')
                        for h, _, c, m, ls in ARM], loc='upper center', bbox_to_anchor=(.54,1.01),
               ncol=2, frameon=False, fontsize=8.6)


def style_grid(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(pad=2, length=2.7, labelsize=7.9)


def draw_workload(rows, deadline, path):
    fig, axs = plt.subplots(1, 3, figsize=(7.2,2.55), sharex=True, sharey=True)
    fig.subplots_adjust(top=.73, bottom=.233, left=.106, right=.991, wspace=.15)
    for ax, key, title, n in zip(axs, ('mgh','isruc','hsl'), (NAMES[0], NAMES[1], NAMES[3]), ('24 PSGs','97 clinical PSGs','30 nights, 15 adults')):
        for hop, marker_gate, color, marker, ls in ARM:
            cells = sorted((r for r in rows if r['cohort']==key and r['deadline_ms']==deadline
                            and int(r['cadence_s'])==hop), key=lambda r: int(r['gate_s']), reverse=True)
            assert [int(r['gate_s']) for r in cells] == list(range(1200,-1,-15))
            x = [float(r['achieved_mean_per_h']) for r in cells]
            y = [float(r['recall_pct']) for r in cells]
            assert all(a<=b for a,b in zip(x,x[1:]))
            idx = (1200-marker_gate)//15
            ax.plot(x, y, color=color, ls=ls, marker=marker, ms=1.8, lw=1, alpha=.85)
            ax.plot(x[idx],y[idx], marker=marker, color=color, mec='white', mew=.65, ms=6.5, zorder=4)
        ax.text(.5, 1.16, title, transform=ax.transAxes, ha='center', weight='bold', fontsize=8.3)
        ax.text(.5, 1.04, n, transform=ax.transAxes, ha='center', color=SLATE, fontsize=7.7)
        ax.axvline(5, color=SLATE, dashes=(2,2), lw=.7)
        ax.set(xlim=(1.,11.6), ylim=(0,36))
        ax.set_yticks((0,10,20,30))
        ax.xaxis.set_major_locator(MultipleLocator(2))
        style_grid(ax)
    arm_legend(fig)
    fig.text(.02,.467,'Confirmed N2 recall (%)', va='center', rotation=90, fontsize=8.8)
    fig.text(.546,.052,'Achieved mean alerts per scored edge-hour', ha='center', fontsize=8.7)
    save(fig, path, f'Full N2 gate grid at {int(deadline)/1000:.3f} s')


def draw_reserve(data, path):
    fig, axs = plt.subplots(1,2, figsize=(7.2,2.7), sharex=True, sharey=True)
    fig.subplots_adjust(top=.745,bottom=.242,left=.103,right=.984,wspace=.18)
    for ax, key in zip(axs, ('mgh','isruc')):
        cells = data['groups'][key]['analyses']['60000']['reserve_s']
        vals = [int(r) for r in RESERVES]
        for i, (_,_,color,marker,ls) in enumerate(ARM):
            y = [cells[r]['recall_pct_30_15'][i]['mean'] for r in RESERVES]
            assert all(a >= b for a, b in zip(y, y[1:]))
            ax.plot(vals, y, ls=ls, color=color, marker=marker, lw=1.35, ms=4.6)
        ax.set_title(LABELS[key], weight='bold', fontsize=9.1, pad=7)
        ax.set_xticks(vals)
        ax.set(xlim=(-2.5,62.5), ylim=(0,23))
        ax.yaxis.set_major_locator(MultipleLocator(5))
        style_grid(ax)
    arm_legend(fig)
    fig.text(.019,.494,'Confirmed N2 recall (%)',rotation=90,va='center',fontsize=8.7)
    fig.text(.535,.058,'Minimum documented N2 remaining at receipt (s)',ha='center',fontsize=8.7)
    save(fig,path,'N2 recall by required time remaining before documented exit')


def draw_sensitivity(data, path):
    fig = plt.figure(figsize=(7.2,3.30))
    fig.text(.024,.946,'Calibration and deadline sensitivity',weight='bold',fontsize=10)
    colors = {'60000': BLUE, '60024': SLATE}
    marks = {'60000': 'o', '60024': 's'}
    fig.legend(handles=[Line2D([0],[0],color=colors[d],marker=marks[d],label=f'{int(d)/1000:.3f} s',
                               mfc=colors[d] if d=='60000' else 'white',lw=1.1) for d in ('60000','60024')],
               loc='upper center', bbox_to_anchor=(.63,.93), ncol=2, frameon=False, fontsize=8.4)
    for i, ceiling in enumerate((5,6,7)):
        left, bottom, width, height = .260+i*.242,.195,.224,.53
        ax=fig.add_axes((left,bottom,width,height),xlim=(-4.2,9.3),ylim=(3.6,-.6))
        decorate(ax,(-4,0,4,8))
        fig.text(left+width/2,.784,f'{ceiling}/h calibration',ha='center',weight='bold',fontsize=8.8)
        for row, name in enumerate(('MGH verification','ISRUC-I R1 transfer','ISRUC-I R1 holdout','Tsukuba HSL')):
            if i==0:
                fig.text(.024,bottom+height*(3.6-row)/4.2,name,va='center',fontsize=8.4)
            for d, off in (('60000',-.15),('60024',.15)):
                hit, = [h for h in data['other_ceilings'] if h['cohort']==name and h['deadline_ms']==d
                        and int(h['ceiling_per_h'])==ceiling]
                m,l,u=(float(hit[f'recall_{k}_pp']) for k in ('delta','low','high'))
                ax.errorbar(m,row+off,xerr=[[m-l],[u-m]],fmt=marks[d],color=colors[d],
                            mfc=colors[d] if d=='60000' else 'white',ms=4.2,lw=1,capsize=2)
    fig.text(.614,.076,'15 s minus 30 s confirmed N2 recall (percentage points)',ha='center',fontsize=8.4)
    save(fig,path,'Supplementary N2 contrasts by calibration ceiling and deadline')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--grid', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = json.loads(a.data.read_bytes())
    with a.grid.open(encoding='utf-8',newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 972
    init()
    draw_design(a.out/'Fig01.pdf')
    draw_primary(data,a.out/'Fig02.pdf')
    draw_workload(rows,'60000',a.out/'Fig03.pdf')
    draw_reserve(data,a.out/'Fig04.pdf')
    draw_sensitivity(data,a.out/'FigS7.pdf')
    draw_workload(rows,'60024',a.out/'FigS8.pdf')


if __name__ == '__main__':
    main()
