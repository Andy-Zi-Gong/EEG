"""Export the manuscript tables, figures and complete numerical results."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts import sit_bspc_round10_score as score

io = score.io
PANELS = ('MGH verification', 'ISRUC-I R1', 'ISRUC-I R2')
SHORT = ('MGH-V', 'ISRUC R1', 'ISRUC R2')
ARMS = {'raw_current':'Raw current', 'fitted_current':'Fitted current', 'adjacent':'Learned $A$',
        'displaced':'Learned $D$', 'smooth_a':'Smooth-$A$', 'smooth_d':'Smooth-$D$', 'ema':'EMA',
        'hysteresis_current':'Hysteresis current', 'hysteresis_a':'Hysteresis $A$', 'hysteresis_d':'Hysteresis $D$'}
PRIMARY = ('fitted_current', 'adjacent', 'smooth_a', 'displaced', 'smooth_d')
PREFIX = 'SIT_BSPC_round10_'
SUFFIX = '_20261201'


def clean(text):
    return text.replace('_', r'\_').replace('%', r'\%').replace('->', r'$\to$')


def num(value, n=2):
    if value is None:
        return '--'
    if abs(value) < .5*10**(-n):
        value = 0.
    return f'{value:.{n}f}'


def est(value, n=2):
    return '--' if value[0] is None else r'\est{%s}{%s}{%s}' % tuple(num(x,n) for x in value)


def pct_tuple(values):
    return '--' if any(v is None for v in values) else '/'.join(num(v) for v in values)


def table(out, name, align, headers, rows):
    content = [r'\begin{tabular}{'+align+'}', r'\toprule', ' & '.join(headers)+r' \\', r'\midrule']
    content += [r'\addlinespace[2pt]' if row is None else ' & '.join(row)+r' \\' for row in rows]
    content += [r'\bottomrule', r'\end{tabular}']
    (out/f'{PREFIX}{name}{SUFFIX}.tex').write_text('\n'.join(content)+'\n',encoding='utf-8')


def chosen(arm, cap=18., bound='rel2', obj='min_miss', mode='mix', family='normalized'):
    return next(row for row in arm[family] if row['cap']==cap and row['mode']==mode and row['bound']==bound and row['objective']==obj)


def primary_tables(out, policies, validation):
    rows, differences, absolute, stateful = [], [], [], []
    for short, panel in zip(SHORT,PANELS):
        board = policies['panels'][panel]
        arms = board['arms']
        floor = validation['panels'][panel]['absolute']['ba_floor']
        for j, arm in enumerate(PRIMARY):
            band = arms[arm]
            joint = board['bootstrap']['joint'][arm]
            rule = chosen(band,mode='rule')
            mix = chosen(band)
            # Every order is FC / exact misses / correct pair / BA.
            rows.append((short if j==0 else '', ARMS[arm], pct_tuple(band['default']),
                         pct_tuple(rule['metrics']), pct_tuple(mix['metrics']),
                         '/'.join(str(v) for v in joint['feasible_draws'])))
            eq_rule = chosen(band,bound=f'abs{int(floor)}',mode='rule')
            eq_mix = chosen(band,bound=f'abs{int(floor)}')
            ba_max = chosen(band,bound='none',obj='max_ba')
            absolute.append((f'{short} ($\\mathrm{{BA}}\\ge {int(floor)}$)' if j==0 else '',ARMS[arm],
                             num(ba_max['metrics'][3]),pct_tuple(eq_rule['metrics']),pct_tuple(eq_mix['metrics'])))
        diffs = board['bootstrap']['joint_contrasts']
        for j,(a,b) in enumerate(score.MAIN_CONTRASTS):
            k = f'{a}-{b}'
            contrasts = diffs[k]['intervals']
            differences.append((short if j==0 else '',ARMS[a]+' $-$ '+ARMS[b],est(contrasts[0][1]),
                                est(contrasts[1][1]),est(contrasts[1][2]),
                                '/'.join(str(v) for v in diffs[k]['feasible_draws'])))
        for j,arm in enumerate(('ema','hysteresis_current','hysteresis_a','hysteresis_d')):
            stateful.append((short if j==0 else '',ARMS[arm],pct_tuple(chosen(arms[arm],mode='rule')['metrics']),
                             pct_tuple(chosen(arms[arm])['metrics'])))
        for target in (rows,differences,absolute,stateful):
            target.append(None)
    table(out,'primary','llrrrr',('Reference','Arm','Default','One rule','Mixture','Feasible draws'),rows[:-1])
    table(out,'comparisons','llrrrr',('Reference','Contrast','Rule miss','Mix miss','Mix correct pair','Joint draws'),differences[:-1])
    table(out,'absolute','llrrr',('Reference and floor','Arm','Max BA','One rule','Mixture'),absolute[:-1])
    table(out,'stateful','llrr',('Reference','Arm','One rule','Mixture'),stateful[:-1])
    seed_rows = []
    for short,panel in zip(SHORT,PANELS):
        bank = validation['panels'][panel]['fixed']['seed']
        values = [pct_tuple([None if x[1] is None or y[1] is None else x[1]-y[1] for x,y in zip(
                    bank['adjacent']['joint'][mode],bank['smooth_a']['joint'][mode])]) for mode in score.MODES]
        seed_rows.append((short, *values))
    table(out,'seed','lrr',('Reference','One rule','Mixture'),seed_rows)


def calibration_tables(out, policies, validation):
    rows, fold_rows = [], []
    for short, panel in zip(SHORT,PANELS):
        p = validation['panels'][panel]['fixed']
        for group in ('transport','local'):
            if not p[group]:
                continue
            label = 'MGH fit' if group=='transport' else 'Local R1 fit'
            for arm in ('adjacent','smooth_a','displaced','hysteresis_current'):
                for k in (0,2,3,5) if group=='transport' else (0,1,3):
                    item = p[group][arm][k]
                    rates = [x[0] for x in item['estimates']]
                    rows.append((short, label, ARMS[arm], str(int(item['cap'])), 'Rule' if item['mode']=='rule' else 'Mix',
                                 *(num(x) for x in rates), num(None if item['joint_constraint_fraction'] is None
                                                               else 100*item['joint_constraint_fraction'],1),
                                 str(item.get('coverage','--'))))
    for arm, crossfit in policies['isruc_crossfit']['arms'].items():
        for row in crossfit:
            for fold in row['fold_choices']:
                fitted = fold['calibration']
                rules = ' | '.join(f"{p['rule']} [{p['probability']:.12f}]" for p in fitted['policies'])
                held_out = [v for reference in fold['held_out'] for v in (*reference['metrics'], reference['ba_change'])]
                fold_rows.append((arm, row['calibration_cap'], row['mode'], fold['fold']+1,
                                  fold['train'], fold['test'], fitted['available'], rules,
                                  *fitted['metrics'], *held_out))
    table(out,'transfer','lllrlrrrrrrr',('Reference','Fit','Arm','Cap','Mode','FC','Miss','Pair','BA','$\Delta$BA','Pass \%','Covered'),rows)
    # A compact main-text calibration table for the central and guarded points.
    main=[]
    for short,panel in zip(SHORT,PANELS):
        p = validation['panels'][panel]['fixed']
        for group, positions in (('transport',(1,2,3,5)),('local',(0,1,2,3))):
            if not p[group]:
                continue
            for k in positions:
                a, smooth = (p[group][arm][k] for arm in ('adjacent','smooth_a'))
                values = [pct_tuple([m[i][0] for i in (0,1,3,4)]) for m in (a['estimates'],smooth['estimates'])]
                main.append((short, 'MGH fit' if group=='transport' else 'Local R1 fit', str(int(a['cap'])),
                             'Rule' if a['mode']=='rule' else 'Mix', *values))
        main.append(None)
    table(out,'calibration','llrlrr',('Reference','Policy selection','Cap','Mode','Learned $A$','Smooth-$A$'),main[:-1])
    with (out/f'{PREFIX}heldout_folds{SUFFIX}.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.writer(file)
        metrics = ['FC', 'miss', 'correct_pair', 'BA', 'BA_change']
        writer.writerow(('arm','nominal_cap','mode','fold','calibration_PSGs','heldout_PSGs','available','policies',
                         *('fit_'+metric for metric in metrics[:-1]),
                         *(ref+'_'+metric for ref in ('R1','R2') for metric in metrics)))
        writer.writerows(fold_rows)


def design_tables(out, layout):
    rows, pairs, architecture, timing, qc, directions = [], [], [], [], [], []
    for short, panel in zip(SHORT,PANELS):
        record = layout['panels'][panel]
        for j, name in enumerate(layout['layouts_names']):
            lags = layout['layouts'][j]
            metrics = record['layouts'][j]
            stability = record['stability'][j]
            rows.append((short if j==0 else '', '$'+name+'$', str(tuple(lags)), num(np.mean(lags[:2]),1),
                         str(lags[0]-lags[1]), str(score.c.overlap(lags)),
                         pct_tuple([metrics[k][0] for k in (0,1,3,6)]), num(stability[0][0],3), num(stability[2][0])))
        for j,k in enumerate(('G-D','E-C','B-G','A-G')):
            m, st = record['contrasts'][k], record['stability_contrasts'][k]
            pairs.append((short if j==0 else '', '$'+k+'$',est(m[0]),est(m[1]),est(st[0],3),est(st[2])))
        for j,(name, a, contrast) in enumerate(zip(('Waveform CNN','CNN--GRU','Spectral attention'),record['architecture'],record['architecture_delta'])):
            architecture.append((short if j==0 else '',name,pct_tuple([a[0][k][0] for k in (6,7,4)]),
                                 pct_tuple([a[1][k][0] for k in (6,7,4)]),est(contrast[0]),est(contrast[1])))
        for j,budget in enumerate(record['qc']):
            qc.append((short if j==0 else '',('Full cells','Original grid','Nine-lag grid')[j],f'{budget[0]:,}',
                       f'{sum(budget[1:6]):,}',f'{budget[-2]:,}',f'{budget[-1]:,}'))
        for j, kind in enumerate(('Untyped','Directed')):
            for k,tol in enumerate((0,30,60)):
                t = record['timing']
                timing.append((short if j==0 and k==0 else '',kind if k==0 else '',str(tol),
                               pct_tuple([x[0] for x in t[0][j][k]]),pct_tuple([x[0] for x in t[1][j][k]])))
        for j,key in enumerate(('W->N1','N2->N3','N3->N2','N2->R')):
            i=layout['directions'].index(key)
            directions.append((short if j==0 else '',clean(key),str(record['directed_support'][i]),
                               str(record['directed_n'][i]),est(record['directed_delta'][i][2])))
        for target in (rows,pairs,architecture,timing,qc,directions):
            target.append(None)
    table(out,'layouts','llrrrrrrr',('Reference','Layout','Lags','Mean lag','Spacing','Reuse','FC/Miss/Pair/BA','RMS','Run'), rows[:-1])
    table(out,'layout_contrasts','llrrrr',('Reference','Contrast','False cuts','Misses','Logit RMS','Run length'), pairs[:-1])
    table(out,'architecture','llrrrr',('Reference','Model','A (BA/Acc/F1)','D (BA/Acc/F1)','$A-D$ false cuts','$A-D$ misses'),architecture[:-1])
    table(out,'coverage','llrrrr',('Reference','Grid','Cells','Scored','Stable edges','Changes'),qc[:-1])
    table(out,'timing','llrrr',('Reference','Pair match','Tolerance (s)','$A$ prec./rec./F1','$D$ prec./rec./F1'),timing[:-1])
    table(out,'directions','llrrr',('Reference','Direction','Edges','PSGs','$A-D$ correct pair'),directions[:-1])


def frontier_figure(out, policies):
    palette = {'fitted_current':'#56585d','adjacent':'#125b8c','smooth_a':'#c05218',
               'displaced':'#118174','smooth_d':'#9b5e91'}
    labels = ('Minimum exact misses (%)','Maximum correct-pair recall (%)','Maximum BA (%)')
    captions = ('min_miss','max_correct','max_ba')
    plt.rcParams.update({'font.size':8.4, 'font.family':'DejaVu Sans', 'axes.spines.top':False,
                         'axes.spines.right':False, 'pdf.fonttype':42, 'axes.labelsize':8.6})
    fig, axes = plt.subplots(3,3,figsize=(8,6.42),sharex=True,layout='constrained')
    for j, label in enumerate(PANELS):
        for i, (metric, objective, ylabel) in enumerate(zip((1,2,3),captions,labels)):
            ax = axes[i,j]
            seq = policies['panels'][label]['arms']
            ax.axvline(18., c='#a2a8ac',lw=.9,zorder=1)
            for arm in PRIMARY:
                sense = 'none' if i==2 else 'rel2'
                z = seq[arm]['frontier'][f'{sense}/{objective}/mix']
                passed = np.asarray(z,dtype=float)[:,metric]
                ax.plot(policies['envelope_caps'], passed, lw=1.6, color=palette[arm],
                        label=ARMS[arm], zorder=2)
                entry = chosen(seq[arm],bound=sense,obj=objective,mode='rule')
                if entry['available']:
                    ax.scatter([18.],[entry['metrics'][metric]],marker='o',s=17,
                               facecolors='white',edgecolors=palette[arm],linewidths=1,zorder=3)
            if i==0:
                ax.set_title(label,fontsize=9,weight='medium')
            if j==0:
                ax.set_ylabel(ylabel)
            if i==2:
                ax.set_xlabel('False-cut cap (%)')
            ax.grid(axis='y',color='#e0e2e5',lw=.5)
            ax.set_xlim(5,40)
            ax.set_xticks((5,10,18,25,32,40))
            ax.set_ylim((40.,85.) if i==0 else (0,32) if i==1 else (24,78))
    handles, text = axes[0,0].get_legend_handles_labels()
    fig.supxlabel(' ',fontsize=19)
    fig.legend(handles,text,loc='lower center',bbox_to_anchor=(.5,.004),ncol=5,frameon=False,fontsize=8.5)
    fig.savefig(out/f'{PREFIX}frontiers{SUFFIX}.pdf',metadata={'Title':'Causal decision envelopes','Creator':'Matplotlib'})
    plt.close(fig)


def export_grid(out, policies):
    with (out/f'{PREFIX}policy_grid{SUFFIX}.csv').open('w',encoding='utf-8',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('reference','arm','family','nominal_FC','BA_condition','BA_floor','objective','mode',
                         'available','FC','miss','correct_pair','BA','BA_change','rules_and_weights'))
        for label, panel in policies['panels'].items():
            for arm, result in panel['arms'].items():
                for family in ('normalized','legacy'):
                    for row in result.get(family,[]):
                        rules = ' | '.join(f"{r['rule']} [{r['probability']:.12f}]" for r in row['policies'])
                        writer.writerow((label,arm,family,row['cap'],row['bound'],row['fitting_ba_floor'],row['objective'],
                                         row['mode'],row['available'],*row['metrics'],row['ba_change'],rules))


def run(args):
    signed = {}
    for key in ('policy','layout','validation'):
        signed[key] = io.json_checked(getattr(args,key),getattr(args,key+'_sha256'))
        io.require(signed[key]['protocol_sha256']==score.c.PIN,'Same results design')
    policy, layout, validation = (signed[k] for k in ('policy','layout','validation'))
    io.require(validation['score_sha256']==args.policy_sha256, 'Validation bound to policy score')
    args.out.mkdir(parents=True,exist_ok=False)
    primary_tables(args.out,policy,validation)
    calibration_tables(args.out,policy,validation)
    design_tables(args.out,layout)
    frontier_figure(args.out,policy)
    export_grid(args.out,policy)
    receipt = dict(inputs={key:getattr(args,key+'_sha256') for key in signed},
                   products={p.name:io.file_sha(p) for p in sorted(args.out.iterdir())},
                   code_sha256=io.file_sha(Path(__file__)))
    print('ROUND10_PRODUCTS_SHA256='+io.json_atomic(args.out/'products.json',receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('policy','layout','validation'):
        parser.add_argument('--'+key,type=Path,required=True)
        parser.add_argument('--'+key+'-sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
