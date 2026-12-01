"""Generate the current-control and timing tables from the frozen score receipt."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.sit_bspc_round7_products import fmt, interval
from scripts import sit_bspc_round8_core as c
from scripts import sit_bspc_round8_score as s

TIMING_PANELS = {**s.PANEL_NAMES, 'isruc': (*s.PANEL_NAMES['isruc'], 'ISRUC-I agreed')}
DISPLAY = ('Raw current', 'Fitted current', 'Adjacent', 'Displaced')
WAVE = ('adjacent', 'displaced')


def output(dest, name, suffix):
    return dest/f'SIT_BSPC_round8_{name}_20261201.{suffix}'


def write_table(dest, name, spec, header, rows):
    lines = [r'\begin{tabular}{'+spec+'}', r'\toprule', ' & '.join(header)+r' \\', r'\midrule']
    lines.extend(' & '.join(str(value) for value in row)+r' \\' for row in rows)
    lines.extend((r'\bottomrule', r'\end{tabular}', ''))
    with output(dest,name,'tex').open('w',encoding='utf-8',newline='\n') as file:
        file.write('\n'.join(lines))


def write_csv(dest, name, header, rows):
    with output(dest,name,'csv').open('w',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def test_panels(score):
    return [p for role in ('holdout','isruc') for p in score['cohorts'][role]['panels']]


def tables(score, dest):
    rows = []
    for panel in test_panels(score):
        for i, arm in enumerate(DISPLAY):
            level = panel['nominal']['levels'][i]
            rows.append([panel['name'] if i==0 else '', arm, *[fmt(level[j][0]) for j in (7,6,0,1,3,4)]])
    write_table(dest,'nominal_main','llrrrrrr',['Panel','Model','Accuracy','BA','False cuts','Exact misses','Correct pair','Typed F1'],rows)

    rows = []
    for panel in test_panels(score):
        within = panel['within']
        for i in (2,3):
            pair = f'{c.ARMS[i]}_minus_current'
            rates = within['levels']
            stats = within['paired'][pair]['delta']
            reached = panel['transport']['levels'][0]
            exact = [fmt(rates[j][i][0][0][0])+' / '+fmt(rates[j][1][0][0][0]) for j in (0,1)]
            actual = fmt(reached[i][0][0][0])+' / '+fmt(reached[1][0][0][0])
            rows.append([panel['name'] if i==2 else '', DISPLAY[i], exact[0], interval(stats[0][0][1]), exact[1],
                         interval(stats[1][0][2]), actual])
    write_table(dest,'cap_main','llrrrrr',['Panel','History','Miss: cuts',r'$\Delta$ miss','Correct: cuts',r'$\Delta$ correct',
        'Transport: cuts'],rows)

    rows = []
    for role in ('holdout','isruc'):
        timing = score['cohorts'][role]['timing']
        for k, name in enumerate(TIMING_PANELS[role]):
            for t, kind in enumerate(('Untyped','Typed')):
                remaining = ' / '.join(fmt(timing['levels'][k][i][t][2][3][0]) for i in (0,1))
                rows.append([name if t==0 else '', f"{timing['support'][k]:,}" if t==0 else '', kind,
                    *[interval(timing['delta'][k][t][j][4]) for j in (0,1,2)], remaining])
    write_table(dest,'timing_main','lrlrrrr',['Panel','$n$','Match','Exact',r'$\pm30$ s',r'$\pm60$ s','Unmatched at 60 s'],rows)


def export(score, dest):
    nominal_rows, timing_rows, gains, curves, mixture_rows, comparison_rows = [], [], [], [], [], []
    for role, cohort in score['cohorts'].items():
        for panel in cohort['panels']:
            name = panel['name']
            nominal = panel['nominal']
            levels_by_arm = dict(zip(c.ARMS, nominal['levels']))
            for key, values in (levels_by_arm | nominal['contrasts']).items():
                for metric, limits in zip(score['nominal_metrics'],values):
                    nominal_rows.append((name,key,metric,*limits))
            for arm, levels in zip(c.ARMS,panel['policy_curve']):
                for i, (intercept, rates) in enumerate(zip(score['intercepts'],levels)):
                    curves.append((name, arm, i, *intercept, *rates))
            for mode in ('within','transport'):
                if mode not in panel:
                    continue
                data = panel[mode]
                for j, objective in enumerate(score['objectives']):
                    for k, cap in enumerate(score['caps']):
                        prefix = (name,mode,objective,cap)
                        for i,arm in enumerate(c.ARMS):
                            pick = data['chosen']['indices'][j][i][k]
                            weight = data['chosen']['upper_probability'][j][i][k]
                            mixture_rows.append((*prefix,arm,*pick,weight,data['point_cap_satisfied'][j][i][k],
                                                 data['feasibility'][j][i][k],data['cap_fraction'][j][i][k]))
                            for q, metric in enumerate(score['policy_metrics']):
                                comparison_rows.append((*prefix,arm,metric,*data['levels'][j][i][k][q],
                                    *data['fixed_mixture_levels'][j][i][k][q][1:],None,None))
                        for key, pair in data['paired'].items():
                            for q, metric in enumerate(score['policy_metrics']):
                                comparison_rows.append((*prefix,key,metric,*pair['delta'][j][k][q],
                                     *pair['fixed_mixture_delta'][j][k][q][1:],pair['joint_feasibility'][j][k],
                                     pair['joint_cap_fraction'][j][k]))
        time = cohort['timing']
        for k, name in enumerate(TIMING_PANELS[role]):
            for t, kind in enumerate(score['timing_types']):
                groups = zip((*WAVE, 'adjacent_minus_displaced'), (*time['levels'][k], time['delta'][k]),
                             (*time['exact_to_60_gain'][k], time['gain_delta'][k]))
                for key, values, gain in groups:
                    gains.append((name,time['support'][k],kind,key,*gain[t]))
                    for j,tol in enumerate(score['tolerances_s']):
                        for metric, limits in zip(score['timing_metrics'],values[t][j]):
                            timing_rows.append((name,time['support'][k],time['recordings'][k],key,kind,tol,metric,*limits))
    interval_columns = ('estimate','lower95','upper95')
    write_csv(dest,'nominal',['panel','arm_or_difference','metric',*interval_columns],nominal_rows)
    write_csv(dest,'timing',['panel','reference_changes','psgs','arm_or_difference','match','tolerance_s','metric',*interval_columns],timing_rows)
    write_csv(dest,'timing_gain',['panel','reference_changes','match','arm_or_difference',*interval_columns],gains)
    write_csv(dest,'policy_curves',['panel','arm','index','add_W','add_N1','add_N2','add_N3','add_R',*score['policy_metrics']],curves)
    prefix = ('panel','analysis','objective','cap_pct','arm_or_difference')
    write_csv(dest,'policy_choices',[*prefix,'low_index','high_index','high_probability','point_cap_satisfied',
        'valid_fraction','cap_fraction_given_valid'],mixture_rows)
    write_csv(dest,'policy_results',[*prefix,'metric',*interval_columns,'fixed_choice_lo95','fixed_choice_hi95',
        'joint_valid_fraction','joint_cap_fraction_given_valid'],comparison_rows)


def plot_offsets(score, dest):
    plt.rcParams.update({'font.size': 9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(8.2,3.7),layout='constrained')
    labels, values, group_breaks = [], [], []
    for role in ('holdout','isruc'):
        time = np.asarray(score['cohorts'][role]['timing']['levels'],dtype=float)
        for name, panel in zip(TIMING_PANELS[role],time):
            base = len(labels)
            labels.extend(f'{name}  {x}' for x in ('A','D'))
            values.extend(panel[:,0,2,:4,0])
            group_breaks.append(base+1.5)
    shown = np.asarray(values)
    x = np.arange(len(labels))
    edges = np.zeros(len(labels))
    for column,color,label in zip(shown.T,('#dcaa61','#355c7d','#409184','#e8eaeb'),('Earlier','Exact','Later','Unmatched')):
        ax.barh(x,column,left=edges,height=.73,color=color,edgecolor='white',linewidth=.4,label=label)
        edges += column
    for y in group_breaks[:-1]:
        ax.axhline(y,color='.78',linewidth=.55)
    ax.set(yticks=x,yticklabels=labels,xlim=(0,100),xlabel='Reference changes (%)')
    ax.invert_yaxis()
    ax.tick_params(axis='y',length=0,pad=5)
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
    fig.savefig(output(dest,'offsets','pdf'))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score',type=Path,required=True)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    score = c.io.json_checked(args.score,args.sha256)
    c.verify(score)
    args.out.mkdir(parents=True,exist_ok=False)
    tables(score,args.out)
    export(score,args.out)
    plot_offsets(score,args.out)
    print(f'Wrote {len(list(args.out.iterdir()))} products to {args.out}')


if __name__ == '__main__':
    main()
