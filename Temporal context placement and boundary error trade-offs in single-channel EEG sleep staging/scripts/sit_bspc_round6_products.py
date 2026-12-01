"""Create the Round 6 manuscript tables, operating curves and numerical outputs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts import sit_bspc_round6_core as c

PREFIX, SUFFIX = 'SIT_BSPC_round6_', '_20261201'


def number(x, digits=2):
    return '--' if x is None else f'{x:.{digits}f}'


def interval(x):
    return '--' if x[0] is None else r'\est' + ''.join('{'+number(v)+'}' for v in x)


def write(out, name, text):
    with (out/f'{PREFIX}{name}{SUFFIX}.tex').open('w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def tabular(columns, header, rows):
    def line(row):
        return ' & '.join(str(val) for val in row)+r' \\'+'\n'
    return (r'\begin{tabular}{'+columns+'}\n\\toprule\n'+line(header)+'\\midrule\n'+
            ''.join(line(row) for row in rows)+'\\bottomrule\n\\end{tabular}\n')


def panels(score):
    groups = score['cohorts']
    for role, label in (('discovery','MGH initial'), ('holdout','MGH verification'), ('isruc','ISRUC-I')):
        for i, row in enumerate(groups[role]['references']):
            yield f'{label} {"R"+str(i+1) if role == "isruc" else ""}'.strip(), row


def main_tables(score, out):
    groups = score['cohorts']
    mgh = groups['holdout']['references'][0]
    isruc_a, isruc_b = groups['isruc']['references']
    core = (('MGH verification', mgh), ('ISRUC-I R1', isruc_a), ('ISRUC-I R2', isruc_b))
    rows = []
    for label, panel in core:
        rates, delta = panel['wave']['rates'], panel['wave']['delta']
        cells = ([f'{number(rates[0][m][0])} / {number(rates[1][m][0])}', interval(delta[m])] for m in (0,1))
        rows.append([label, f"{panel['support']['stable']:,}", f"{panel['support']['changes']:,}", *sum(cells, [])])
    write(out,'site_waveform',tabular('lrrrrrr', ('Reference','Stable','Changing','False cuts','Difference',
                                              'Exact misses','Difference'), rows))
    rows = []
    for label, panel in core:
        for family, title in (('wave', 'Waveform'), ('nominal', 'Shared score')):
            data = panel[family]
            rows.append([label, title, *[f'{number(data["rates"][0][m][0])} / {number(data["rates"][1][m][0])}'
                                      for m in (1,2,3,4)], interval(data['delta'][3]), interval(data['delta'][4])])
    write(out,'error_partition',tabular('llrrrrrr',('Reference','Model','Exact miss','Wrong pair','Correct pair',
                                                 'Typed F1','Correct pair $\Delta$','Typed F1 $\Delta$'),rows))
    rows = []
    for label, panel in panels(score):
        item = panel['matches'][0]
        rows.append([label,'Within cohort','18.00 / 18.00',interval(item['delta'][1]),interval(item['delta'][4]),
                     f'{100*item["both_supported"]:.2f}'])
        if 'transport' in item:
            tr = item['transport']
            rows.append([label,'Transport',f"{number(tr['rates'][0][0][0])} / {number(tr['rates'][1][0][0])}",
                     interval(tr['delta'][1]),interval(tr['delta'][4]),f'{100*tr["both_supported"]:.2f}'])
    write(out,'policy_main',tabular('llrrrr',('Reference','Analysis','False cuts','Miss $\Delta$','Typed F1 $\Delta$',
                                         'Valid draws (\%)'), rows))
    rows = []
    for i, label in enumerate(score['directions']):
        if label in ('W->N1','N1->N2','N2->N1','N2->N3','N3->N2','N2->R'):
            row = [label.replace('->',r'$\to$')]
            for panel in (mgh,isruc_a):
                counts = panel['wave']['direction']
                row.extend([f'{counts["support"][i]:,}', interval(counts['delta'][i][0]), interval(counts['delta'][i][2])])
            rows.append(row)
    write(out, 'direction_main', tabular('lrrrrrr', ('Reference pair','MGH $n$','Miss $\Delta$','Correct $\Delta$',
                                            'ISRUC-I R1 $n$','Miss $\Delta$','Correct $\Delta$'), rows))


def supplemental_table(score, out):
    rows = []
    for label, panel in panels(score):
        for match in sorted(panel['matches'], key=lambda x:x['target']):
            row = [label, f'{match["target"]:g}', f'{100*match["both_supported"]:.2f}',
                   interval(match['delta'][1]), interval(match['delta'][4])]
            tr = match.get('transport')
            row.extend(['--']*3 if tr is None else [interval(tr['delta'][i]) for i in (0,1,4)])
            rows.append(row)
    write(out,'sensitivity',tabular('lrrrrrrr',('Reference','Target','Valid (\%)','Matched miss','Matched typed F1',
                                  'Transport cuts','Transport miss','Transport typed F1'),rows))


def operating_curve(score, out):
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'axes.labelsize': 9})
    fig, axes = plt.subplots(1, 2, figsize=(8.15, 2.75), layout='constrained', sharex=True, sharey=True)
    labels = ('MGH verification', 'ISRUC-I, reference 1')
    for ax, role, label in zip(axes, ('holdout','isruc'), labels):
        panel = score['cohorts'][role]['references'][0]
        curve = np.asarray(panel['curve'])
        match = panel['matches'][0]
        for i, (col, arm) in enumerate(zip(('#0072B2','#D55E00'), ('Adjacent', 'Displaced'))):
            ax.plot(curve[i,:,0,0],curve[i,:,1,0], color=col, label=arm, lw=1.5)
            x, y = (panel['nominal']['rates'][i][k][0] for k in (0,1))
            ax.plot(x,y,'o',color=col,mfc='white',ms=5,zorder=3)
            for p, marker in ((match, 's'), (match['transport'], '^')):
                levels = p['rates'][i]
                ax.plot(levels[0][0],levels[1][0],marker,color=col,ms=5,zorder=4)
        ax.axvline(18, linewidth=.8, ls=':', color='0.4')
        ax.grid(alpha=.14, linewidth=.6)
        ax.set_title(label, loc='left', fontsize=10)
        ax.set_xlabel('False cuts (%)')
        ax.set_xlim(12, 26)
        ax.set_ylim(40, 72)
    axes[0].set_ylabel('Exact misses (%)')
    axes[0].legend(frameon=False, loc='upper right')
    fig.savefig(out/f'{PREFIX}policy_curve{SUFFIX}.pdf', metadata={'CreationDate':None, 'ModDate':None})
    plt.close(fig)


def numeric_csv(score,out):
    path = out/f'{PREFIX}by_direction{SUFFIX}.csv'
    with path.open('w',encoding='utf-8',newline='') as file:
        wr = csv.writer(file,lineterminator='\n')
        wr.writerow(('reference','model','direction','n_edges','n_records','outcome','adjacent','adjacent_lower',
                     'adjacent_upper','displaced','displaced_lower','displaced_upper','delta','delta_lower','delta_upper'))
        for label, panel in panels(score):
            for model in ('wave','nominal'):
                count = panel[model]['direction']
                for i, direction in enumerate(score['directions']):
                    for j, name in enumerate(('no_change','incorrect_directed_pair','correct_directed_pair')):
                        wr.writerow([label,model,direction,count['support'][i],count['recordings'][i],name,
                                     *count['rates'][0][i][j],*count['rates'][1][i][j],*count['delta'][i][j]])


def run(args):
    score = c.io.json_checked(args.score, args.score_sha256)
    c.verify(score)
    c.io.require(score['metrics'] == list(c.METRICS), 'Prespecified metric order')
    args.out.mkdir(parents=True, exist_ok=False)
    main_tables(score,args.out)
    supplemental_table(score,args.out)
    numeric_csv(score,args.out)
    operating_curve(score,args.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--score', type=Path, required=True)
    p.add_argument('--score-sha256', required=True)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())
