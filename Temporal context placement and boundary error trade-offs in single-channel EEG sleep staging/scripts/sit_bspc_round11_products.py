"""Generate Round 11 tables and the calibration uncertainty figure."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.sit_bspc_round10_products import est, num, pct_tuple
from scripts import sit_bspc_round11_core as c

io = c.io
PREFIX, SUFFIX = 'SIT_BSPC_round11_', '_20261202'
PANELS = ('MGH verification','ISRUC-I R1','ISRUC-I R2')
ARM_LABELS = dict(raw_current='Raw Current', fitted_current='Fitted Current', adjacent='MLP $A$', displaced='MLP $D$',
                  smooth_a='Average $A$',smooth_d='Average $D$',markov_a='Markov $A$',markov_d='Markov $D$',
                  linear_a='Affine $A$',linear_d='Affine $D$')
A_ARMS = ('adjacent','smooth_a','markov_a','linear_a')
D_ARMS = ('displaced','smooth_d','markov_d','linear_d')
DISPLAY = (*A_ARMS, *D_ARMS, 'raw_current','fitted_current')


def table(out, name, align, headers, rows):
    content = [r'\begin{tabular}{'+align+'}', r'\toprule', ' & '.join(headers)+r' \\', r'\midrule']
    content += [r'\addlinespace[2pt]' if row is None else ' & '.join(row)+r' \\' for row in rows]
    content += [r'\bottomrule', r'\end{tabular}']
    (out/f'{PREFIX}{name}{SUFFIX}.tex').write_bytes(('\n'.join(content)+'\n').encode('utf-8'))


def point(estimate, indices):
    return pct_tuple([estimate[i][0] for i in indices])


def within(root, score):
    rows = []
    for arm in DISPLAY:
        details = [score['arms'][arm]['within'][panel] for panel in PANELS]
        rows.append((ARM_LABELS[arm],*(point(x['estimates'],range(4)) for x in details),
                     '/'.join(str(q['qualifying_draws']) for q in details)))
    table(root,'within','lrrrr',('Arm','MGH verification','ISRUC-I R1','ISRUC-I R2','Feasible draws'),rows)
    rows = []
    for a,b in c.CONTRASTS[:7]:
        details = [score['contrasts']['within'][panel][f'{a}-{b}'] for panel in PANELS]
        label = f'{ARM_LABELS[a]} $-$ {ARM_LABELS[b]}'
        rows.append((label,*(est(x['contrasts'][1]) for x in details),
                     '/'.join(str(q['qualifying_draws']) for q in details)))
    table(root,'within_contrasts','lrrrr',('Contrast','MGH verification','ISRUC-I R1','ISRUC-I R2','Joint draws'),rows)


def local(root, score):
    board = {arm:score['arms'][arm]['local']['16/common'] for arm in DISPLAY}
    rows = []
    for arm,item in board.items():
        rows.append((ARM_LABELS[arm],str(item['coverage']),*(point(x,range(4)) for x in item['estimates']),
                     '/'.join(map(str,item['qualifying_draws'])), '/'.join(map(str,item['compliant_draws']))))
    table(root,'local','lrrrrr',('Arm','PSGs','R1 attained','R2 attained','Feasible R1/R2','Compliant R1/R2'),rows)
    deltas, typed, stages, directions = [], [], [], []
    for j, ref in enumerate(('R1','R2')):
        for i, arm in enumerate(A_ARMS[1:]):
            item = score['contrasts']['local']['16/common'][f'adjacent-{arm}']
            q = item['contrasts'][j]
            deltas.append((ref if i==0 else '', ARM_LABELS[arm],*(est(q[m]) for m in (0,1,2,4,3)),
                            str(item['qualifying_draws'][j])))
        for i, arm in enumerate(A_ARMS):
            q = board[arm]['estimates'][j]
            prefix = (ref if i==0 else '',ARM_LABELS[arm])
            typed.append((*prefix,*(num(q[k][0]) for k in (1,2,4,5,6))))
            stages.append((*prefix,*(point(q,(k,k+5)) for k in range(7,12))))
            directions.append((*prefix,*(est(q[k]) for k in range(17,21))))
        if j==0:
            for rows in (deltas,typed,stages,directions):
                rows.append(None)
    table(root,'local_contrasts','llrrrrrr',('Ref.','Baseline','FC','Miss','Correct pair','Wrong pair','BA','Draws'),deltas)
    table(root,'typed','llrrrrr',('Ref.','Arm','Miss','Correct pair','Wrong pair','Typed precision','Typed F1'),typed)
    table(root,'stage','llrrrrr',('Ref.','Arm',*c.STAGES),stages)
    table(root,'directions','llrrrr',('Ref.','Arm',r'W$\to$N1',r'N2$\to$N3',r'N3$\to$N2',r'N2$\to$R'),directions)


def transport(root, score, cap):
    rows = []
    for arm in DISPLAY:
        by_role = [score['arms'][arm]['transport'][f'{role}/{cap}'] for role in ('holdout','isruc')]
        estimates = [value for role in by_role for value in role['estimates']]
        draw = [v for role in by_role for v in role['compliant_draws']]
        rows.append((ARM_LABELS[arm], *(point(x,range(4)) for x in estimates),
                     str(by_role[0]['qualifying_draws'][0]), '/'.join(map(str,draw))))
    table(root,'transport_'+cap,'lrrrrr',('Arm','MGH verification','ISRUC-I R1','ISRUC-I R2','Feasible','Joint compliance'),rows)


def calibration_figure(root, score):
    methods = ['16/common','18/common']
    fig, axes = plt.subplots(1,2, figsize=(9,3.85), sharey=True, layout='constrained')
    colors = ('#236E9F','#A34218')
    for reference,ax in enumerate(axes):
        for setting,color,offset in zip(methods,colors,(.19,-.19)):
            for index,arm in enumerate(A_ARMS):
                item = score['arms'][arm]['local'][setting]
                y = len(A_ARMS)-index+offset
                center,lo,hi = item['estimates'][reference][0]
                if any(x is None for x in (center,lo,hi)):
                    continue
                flo,fhi = item['fixed_intervals'][reference][0][1:]
                if flo is not None and fhi is not None:
                    ax.plot([flo,fhi],[y,y], lw=5.5, alpha=.23, color=color, solid_capstyle='round')
                ax.hlines(y, lo, hi, lw=1.25, color=color)
                ax.scatter(center,y,s=20,color=color,zorder=3)
        ax.axvline(18,color='.38',lw=.9,ls='--')
        ax.set_yticks(np.arange(1,5), [ARM_LABELS[arm] for arm in reversed(A_ARMS)])
        ax.grid(axis='x', alpha=.27)
        ax.set_title(f'ISRUC-I R{reference+1}')
        ax.set_xlabel('Held-out false cuts (%)')
        ax.set_ylim(.4,4.6)
    h = [axes[0].plot([],[],marker='o',color=color,label=f'Nominal {cap}%')[0] for color,cap in zip(colors,(16,18))]
    axes[1].legend(handles=h, loc='lower right',frameon=False, fontsize=9)
    fig.savefig(root/f'{PREFIX}calibration{SUFFIX}.pdf', metadata={'Title':'Held-out false-cut intervals with repeated policy selection'})
    plt.close(fig)


def exports(root, score):
    with (root/f'{PREFIX}sensitivity{SUFFIX}.csv').open('w', encoding='utf-8', newline='') as dst:
        writer = csv.writer(dst)
        writer.writerow(('arm','reference','cap','floor','absolute_floor','mode','id',*c.PANELS[:4]))
        for arm,detail in score['arms'].items():
            for reference,within in detail['within'].items():
                for item in within['sensitivity']:
                    writer.writerow((arm,reference,*(item[k] for k in ('cap','floor','absolute_floor','mode','id')),*item['rates']))
    with (root/f'{PREFIX}held_out_folds{SUFFIX}.csv').open('w', encoding='utf-8', newline='') as dst:
        writer = csv.writer(dst)
        writer.writerow(('arm','setting','fold','reference','test_psgs','rule_id',*('selection_'+k for k in c.PANELS[:4]),*c.PANELS))
        for arm,detail in score['arms'].items():
            for setting,value in detail['local'].items():
                for fold in value['folds']:
                    rule = fold['rule']
                    for j,held in enumerate(fold['held']):
                        writer.writerow((arm,setting,fold['fold'],j+1,fold['test'],None if rule is None else rule['id'],
                                         *fold['calibration'],*held))


def run(args):
    score = io.json_checked(args.score,args.score_sha256)
    io.require(score['protocol_sha256'] == c.PIN, 'Round 11 score certificate')
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    within(root,score)
    local(root,score)
    transport(root,score,'16')
    transport(root,score,'18')
    calibration_figure(root,score)
    exports(root,score)
    hashes = {path.name:io.file_sha(path) for path in sorted(root.iterdir())}
    receipt = dict(c.binding(), score_sha256=args.score_sha256, products=hashes,
                   generator_sha256=io.file_sha(Path(__file__)), matplotlib=matplotlib.__version__)
    print('ROUND11_PRODUCTS_SHA256='+io.json_atomic(root/'products.json', receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score', type=Path, required=True)
    parser.add_argument('--score-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
