"""Build the manuscript tables, layout diagram and full numerical exports."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from scripts import sit_bspc_round7_core as c
from scripts import sit_bspc_round7_frontier as f

io = c.io
PREFIX = 'SIT_BSPC_round7_'
DATE = '_20261201'
COLORS = ('#315c8b', '#bb5928', '#377d70')
NAMES = ('MGH initial','MGH verification','ISRUC-I R1','ISRUC-I R2')
LABELS = ('Same stable stage','Same directed change','Different stable stages','R1 changes only',
          'R2 changes only','Different directed changes')


def output(dest, name, ext):
    return dest/f'{PREFIX}{name}{DATE}.{ext}'


def fmt(value, digits=2):
    return '--' if value is None else f'{value:.{digits}f}'


def interval(triple):
    return '--' if triple[0] is None else r'\est{%s}{%s}{%s}' % tuple(fmt(x) for x in triple)


def table(dest, name, alignment, headings, rows):
    body = [r'\begin{tabular}{'+alignment+'}', r'\toprule', ' & '.join(headings)+r' \\', r'\midrule']
    body.extend(' & '.join(map(str,row))+r' \\' for row in rows)
    body.extend([r'\bottomrule', r'\end{tabular}', ''])
    output(dest,name,'tex').write_text('\n'.join(body), encoding='utf-8')


def panels(score):
    entries = (panel for role in score['roles'] for panel in score['cohorts'][role]['references'])
    return list(zip(NAMES,entries))


def tables(score, wave_score, dest):
    rows = []
    wave_panels = [wave_score['cohorts']['holdout']['references'][0], *wave_score['cohorts']['isruc']['references']]
    for name, panel in zip(NAMES[1:], wave_panels):
        wave = panel['wave']
        rates, delta = wave['rates'], wave['delta']
        rows.append([name, *[f'{fmt(rates[0][k][0])} / {fmt(rates[1][k][0])}' for k in (1,2,3,4)],
                     interval(delta[3]), interval(delta[4])])
    table(dest,'wave_partition','lrrrrrr', ['Panel','Misses','Wrong pair','Correct pair','Typed F1',
          r'Correct $\Delta$',r'Typed F1 $\Delta$'], rows)

    rows = []
    for name, panel in panels(score)[1:]:
        q = panel['nominal']['contrasts']
        full = q['adjacent_minus_displaced']['marginal']
        equal = q['equal_reuse']['stricter']
        rows.append([name, interval(full[0]), interval(full[1]), interval(equal[0]), interval(equal[1])])
    table(dest,'reuse_main','lrrrr', ['Panel', r'$A-D$ false cuts', r'$A-D$ misses', r'$G-D$ false cuts', r'$G-D$ misses'], rows)

    rows = []
    for name, panel in panels(score)[1:]:
        for j, cap in enumerate(c.CAPS):
            within, tr = panel['within'], panel['transport']
            rates = [fmt(arm[j][0][0]) for arm in tr['levels'][2][0]]
            rows.append([name if j == 0 else '', f'{cap:g}', interval(within['delta'][2][0][j][1]),
                         interval(within['delta'][2][1][j][2]), ' / '.join(rates), interval(tr['delta'][2][0][j][1]),
                         fmt(100*tr['joint_cap_fraction'][2][0][j],1)])
    table(dest,'frontier_main','lrrrrrr', ['Panel','Cap',r'Within: $\Delta$ miss',r'Within: $\Delta$ correct',
          'Transport: cuts',r'Transport: $\Delta$ miss','Both pass'],rows)

    q = score['cohorts']['isruc']['expert_agreement']
    rows = []
    for group, label in enumerate(LABELS):
        support = sum(q['support'][0][group])
        use = (0,) if group < 3 else (0,1)
        for i, ref in enumerate(use):
            metric = q['delta'][ref][group]
            rows.append([label if i == 0 else '', f'{support:,}' if i == 0 else '', 'Both' if len(use)==1 or group<3 else f'R{ref+1}',
                         *map(interval,metric)])
    table(dest,'agreement_main','lrlrrrr', ['Expert labels at the edge','$n$','Ref.','False cuts','Exact misses','Wrong pair','Correct pair'],rows)

    rows = []
    for name, panel in panels(score):
        summary = panel['nominal']
        for k, layout in enumerate(c.LAYOUTS):
            v = summary['levels'][k]
            rows.append([name if k==0 else '', str(layout), *[fmt(v[j][0]) for j in (6,0,1,2,3,4,8,9)]])
    table(dest,'nominal_supp','llrrrrrrrr', ['Panel','Lags','BA','False cuts','Misses','Wrong pair','Correct pair',
          'Typed F1 0 s','30 s','60 s'],rows)


def csv_output(dest, name, header, rows):
    with output(dest,name,'csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def export(score,dest):
    pick_rows, frontier_rows, curve_rows, nominal_rows = [], [], [], []
    for name,panel in panels(score):
        for layout, vals in zip(c.LAYOUTS,panel['nominal']['levels']):
            for metric, triple in zip(c.r6.METRICS, vals):
                nominal_rows.append([name, ' '.join(map(str,layout)), metric, *triple])
        for arm, values in enumerate(panel['policies']):
            for index, row in enumerate(values):
                curve_rows.append([name, ('adjacent','displaced')[arm], index, *row])
        for analysis in ('within','transport'):
            if analysis not in panel:
                continue
            info = panel[analysis]
            for i, family in enumerate(c.FAMILIES):
                for j, objective in enumerate(f.OBJECTIVES):
                    for k,cap in enumerate(c.CAPS):
                        key = [name,analysis,family,objective,cap]
                        both = info['joint_available_fraction'][i][j][k]
                        cap_ok = info['joint_cap_fraction'][i][j][k]
                        for arm,label in enumerate(('adjacent','displaced')):
                            ix = info['selected']['indices'][i][j][arm][k]
                            p = info['selected']['upper_probability'][i][j][arm][k]
                            pick_rows.append([*key,label,*ix,p, info['point_cap_satisfied'][i][j][arm][k],
                                round(c.BOOTSTRAP*info['available_fraction'][i][j][arm][k]),
                                round(c.BOOTSTRAP*both), cap_ok])
                        for metric, token in enumerate(c.FRONTIER_METRICS):
                            for arm, label in enumerate(('adjacent','displaced','adjacent_minus_displaced')):
                                field = 'levels' if arm<2 else 'delta'
                                index = (i,j,arm,k,metric) if arm<2 else (i,j,k,metric)
                                levels = np.array(info[field],dtype=float)[index]
                                fixed = np.array(info['fixed_calibration_'+field],dtype=float)[index][1:]
                                frontier_rows.append([*key,label,token,*levels,*fixed])
    csv_output(dest,'default_levels', ['panel','lags','metric','estimate','lo95','hi95'],nominal_rows)
    csv_output(dest,'nominal_policies', ['panel','layout','policy_index',*c.FRONTIER_METRICS],curve_rows)
    csv_output(dest,'policy_choices',['panel','analysis','family','objective','cap_pct','layout', 'low_index','high_index',
        'high_probability','point_cap_satisfied','available_draws','joint_available_draws','joint_cap_fraction_conditional'],pick_rows)
    csv_output(dest,'frontier_results',['panel','analysis','family','objective','cap_pct','layout','metric','estimate','lo95','hi95',
        'fixed_choice_lo95','fixed_choice_hi95'],frontier_rows)
    summary = score['cohorts']['isruc']['expert_agreement']['directed']
    rows = []
    for i,direction in enumerate(score['directions']):
        for j,kind in enumerate(('exact_miss','wrong_pair','correct_pair')):
            rows.append([direction, summary['support'][i], summary['recordings'][i], kind,
                         summary['levels'][0][i][j][0],summary['levels'][1][i][j][0],*summary['delta'][i][j]])
    csv_output(dest,'agreed_directions',['direction','n_edges','n_psgs','outcome','adjacent_pct','displaced_pct',
        'delta_pp','lo95','hi95'],rows)


def layout_figure(dest):
    fig, axs = plt.subplots(3,1, figsize=(8.3,3.12),sharex=True,layout='constrained')
    base = '#355c7d'
    history = '#e9b477'
    for ax, name, layout in zip(axs, ('A   Adjacent','G   Near, gapped','D   Displaced'),
                                 (c.LAYOUTS[0],c.LAYOUTS[1],c.LAYOUTS[3])):
        cells = [{-offset-lag for lag in layout} for offset in (1,0)]
        shared = cells[0] & cells[1]
        for row, slots in enumerate(cells):
            offset = 1-row
            for t in range(-7,1):
                shade = (base if t==-offset else history) if t in slots else '#f3f4f5'
                ax.add_patch(Rectangle((t-.47, row-.30),.94,.60, facecolor=shade, edgecolor='#d7dce0',lw=.6))
                if t in shared:
                    ax.plot([t-.37,t+.37], [row+.24,row+.24],color='#182737',lw=1.9,solid_capstyle='butt')
        ax.set_yticks((0,1), ('Prior call','Current call'), fontsize=9)
        ax.set_ylim(1.43,-.43)
        ax.set_xlim(-7.54,.54)
        ax.set_title(name,loc='left',fontsize=10,pad=2,fontweight='bold')
        ax.set_title(f'{len(shared)} shared physical '+('cell' if len(shared)==1 else 'cells'),loc='right',fontsize=9,pad=2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axs[-1].set_xticks(np.arange(-7,1),[f'{30*x:d}' for x in range(-7,1)],fontsize=9)
    axs[-1].set_xlabel('Physical epoch endpoint relative to current decision (s)',fontsize=10)
    fig.savefig(output(dest,'reuse','pdf'), metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None})
    plt.close(fig)


def frontier_figure(score,dest):
    fig, axs = plt.subplots(2,3,figsize=(10.2,5.0),sharex='row',layout='constrained')
    for j, ((name,panel), color) in enumerate(zip(panels(score)[1:],COLORS)):
        a, b = axs[:,j]
        x = np.array(c.CAPS)
        for k, family in enumerate(c.FAMILIES):
            est = np.asarray(panel['within']['delta'][k][0],dtype=float)[:,1]
            off = .30*(k-1)
            a.errorbar(x+off,est[:,0], yerr=(est[:,0]-est[:,1],est[:,2]-est[:,0]),
                       color=(('#6d7278','#a36f4b',color)[k]),marker=('o','s','D')[k],ms=(3,3,4)[k],
                       capsize=2.2,lw=(.8,.8,1.35)[k],label=family.capitalize())
        info = panel['transport']
        for k,style in enumerate(('-', '--')):
            rates = np.asarray(info['levels'][2][0][k])[:,0,:]
            b.plot(x,rates[:,0]-x,ls=style,color=color,marker=('o','s')[k],ms=4,lw=1.3,
                   label=('Adjacent','Displaced')[k])
        a.set_title(name,fontweight='semibold',fontsize=11)
        for ax in (a,b):
            ax.axhline(0,color='.45',lw=.75)
            ax.set_xticks(x)
            ax.spines[['right','top']].set_visible(False)
            ax.grid(axis='y',color='.88',lw=.5)
            ax.set_axisbelow(True)
        b.set_ylim(-1.45,2.65)
        b.set_xlabel('False-cut cap (%)')
    axs[0,0].set_ylabel('Within cohort\n$\\Delta$ exact misses (pp)')
    axs[1,0].set_ylabel('Transported cuts\nminus cap (pp)')
    axs[0,0].legend(loc='lower right',fontsize=8,frameon=False)
    axs[1,0].legend(loc='upper left',fontsize=8,frameon=False)
    fig.savefig(output(dest,'frontiers','pdf'), metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--wave-score', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    score = io.json_checked(args.score,args.sha256)
    c.verify(score)
    wave_score = io.json_checked(args.wave_score, '1145c3456ad697e36321ed49bb8e223b76808ce95e767b52188270cc16c75931')
    c.r6.verify(wave_score)
    args.out.mkdir(parents=True,exist_ok=False)
    tables(score,wave_score,args.out)
    export(score,args.out)
    layout_figure(args.out)
    frontier_figure(score,args.out)
    print(f'Wrote {len(list(args.out.iterdir()))} products to {args.out}')


if __name__ == '__main__':
    main()
