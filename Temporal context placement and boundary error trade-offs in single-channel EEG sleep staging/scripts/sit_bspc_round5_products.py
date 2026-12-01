"""Generate bounded-fusion numeric inputs, supplementary data and operating-point figure."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts import sit_bspc_round4_products as old
from scripts import sit_bspc_round5_core as c

PREFIX = 'SIT_BSPC_round5_'
DATE = '_20261201'
LAYOUTS = ('adjacent', 'displaced')
DISPLAY = ('False-cut rate', 'Exact-miss rate', 'Typed F1, exact', 'Typed F1, $\\pm30$ s', 'Typed F1, $\\pm60$ s',
           'Untyped F1, exact', 'Untyped F1, $\\pm30$ s', 'Untyped F1, $\\pm60$ s', 'Balanced accuracy',
           'Accuracy', 'Macro F1', 'Wrong-old rate')


def dest(out, key, ext):
    return out/f'{PREFIX}{key}{DATE}.{ext}'


def csv_table(out, key, columns, rows):
    with dest(out,key,'csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)


def tex_table(out, key, layout, header, rows):
    txt = [r'\begin{tabular}{'+layout+'}', r'\toprule', ' & '.join(header)+r' \\', r'\midrule']
    txt.extend(' & '.join(row)+r' \\' for row in rows)
    txt.extend((r'\bottomrule',r'\end{tabular}'))
    dest(out,key,'tex').write_bytes(('\n'.join(txt)+'\n').encode())


def main_tables(q, out):
    a = q['cohorts']['holdout']['adjacent']
    b = q['cohorts']['holdout']['displaced']
    p, r = a['matches']
    match = p['waveform_minus_fusion']
    transport = p['transported']['waveform_minus_fusion']
    reverse = r['waveform_minus_fusion']
    point = lambda x, k: old.number(x[k][0])
    span = old.interval
    variables = dict(FMiss=span(match[1]), FTyped=span(match[2]), FTypedLower=span([-match[2][j] for j in (0,2,1)]),
        FBAdv=span(match[8]), FReverse=span(reverse[0]), FTransportFalse=span(transport[0],3),
        FTransportMiss=span(transport[1]), FTransportTyped=span(transport[2]),
        FAnchor=point(a['waveform'],0), FWaveMiss=point(a['waveform'],1), FMatchedMiss=point(p['rates'],1),
        FNomNearFalse=point(a['nominal'],0), FNomNearMiss=point(a['nominal'],1),
        FNomFarFalse=point(b['nominal'],0), FNomFarMiss=point(b['nominal'],1),
        FNomFalseDelta=span(a['nominal_contrast'][0],3), FNomMissDelta=span(a['nominal_contrast'][1]),
        FNomTypedDelta=span(a['nominal_contrast'][2]),
        FDisplMiss=span(b['matches'][0]['waveform_minus_fusion'][1]),
        FDisplTyped=span(b['matches'][0]['waveform_minus_fusion'][2]))
    dest(out,'numbers','tex').write_bytes(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in variables.items()).encode())
    tex_table(out, 'adjacent_main', 'lrrrr',
              ['Endpoint', 'Waveform', 'Fusion, $\\gamma=0$', '$\\Delta$ matched', '$\\Delta$ transported'],
              [(DISPLAY[k], point(a['waveform'],k), point(a['nominal'],k), span(match[k]) if k else '0 (fixed)', span(transport[k]))
               for k in (0,1,2,5,8)])


def supplementary(q, out):
    summary, matches, grid, seeds, rows = [], [], [], [], []
    for key, name in (('discovery','Initial'),('holdout','Verification')):
        for layout in LAYOUTS:
            arm = q['cohorts'][key][layout]
            for i, g in enumerate(q['gamma']):
                grid.extend((key,layout,g,m,*v) for m,v in zip(c.METRICS,arm['grid'][i]))
            configurations = [(k, arm[k]) for k in ('waveform','nominal','nominal_contrast')]
            for t in arm['matches']:
                ax, (lo,hi) = t['axis'], t['achievable_range']
                if 'rates' in t:
                    configurations.extend((ax+'_'+k, t[k]) for k in ('rates','waveform_minus_fusion'))
                    for sid, v in zip(c.SEEDS,t['by_seed']):
                        seeds.extend((key,layout,ax,sid,m,d) for m,d in zip(c.METRICS,v))
                    other = 1 if ax == 'false_cut' else 0
                    f = t['waveform_minus_fusion']
                    rows.append((name,layout,ax.replace('_',' '),old.number(t['waveform_rate']),old.interval(f[other]),
                                 old.interval(f[2]),old.interval(f[8])))
                matches.append((key,layout,ax,'matched',t['waveform_rate'],lo,hi,*(t.get('gamma') or [None,None]),
                                t['upper_probability'],t['matched_draw_fraction']))
                if 'transported' in t:
                    tr = t['transported']
                    configurations.extend((ax+'_transported_'+k, tr[k]) for k in ('rates','waveform_minus_fusion'))
                    matches.append((key,layout,ax,'transported_from_initial',t['waveform_rate'],lo,hi,*tr['gamma'],
                                    tr['upper_probability'],None))
            for k, entries in configurations:
                summary.extend((key,layout,k,m,*v) for m,v in zip(c.METRICS,entries))
    interval_columns = ('estimate','lower_95','upper_95')
    csv_table(out,'metrics',('cohort','layout','comparison','metric',*interval_columns),summary)
    csv_table(out,'curve',('cohort','layout','gamma','metric',*interval_columns),grid)
    csv_table(out,'matching',('cohort','layout','axis','policy','waveform_rate','fusion_min','fusion_max','gamma_lo','gamma_hi',
                              'probability_hi','fraction_bracketed'),matches)
    csv_table(out,'by_seed',('cohort','layout','axis','seed','metric','waveform_minus_fusion_at_joint_mixture'),seeds)
    tex_table(out,'fusion_matches','lllrrrr', ['Cohort','Layout','Match axis','Target (\%)','Other edge rate','Typed F1, exact','BA'],rows)
    adj = q['cohorts']['holdout']['adjacent']
    tex_table(out,'tolerance','lrrrr', ['Endpoint', 'Waveform', 'Nominal fusion', '$\\Delta$ matched', '$\\Delta$ transported'],
              [(DISPLAY[k], old.number(adj['waveform'][k][0]), old.number(adj['nominal'][k][0]),
               old.interval(adj['matches'][0]['waveform_minus_fusion'][k]),
               old.interval(adj['matches'][0]['transported']['waveform_minus_fusion'][k])) for k in range(12)])


def plot(q, prev, out):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig, ax = plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
    roles = q['cohorts']['holdout']
    color = ('#165c84', '#a35423')
    for j,p in enumerate(ax):
        p.grid(alpha=.22, lw=.6)
        p.set(xlabel='False cuts (%)',ylabel='Exact misses (%)')
        p.plot(*prev.T,lw=1.3,ls='--',color='#777777',label='Fixed probability average',zorder=2)
        for i,k in enumerate(LAYOUTS if j == 0 else LAYOUTS[:1]):
            a = roles[k]; pts = np.array(a['grid'])[:,:2,0]
            p.plot(*pts.T,lw=1.5,color=color[i],label=f'Learned fusion, {k}')
            if j == 0:
                p.plot(*pts[[0,-1]].T,ls='',marker='.',color=color[i],ms=4)
                p.plot(*pts[c.ZERO],ls='',marker='o',ms=4,mfc='white',mec=color[i],zorder=4)
            w = np.array(a['waveform'])[:2,0]
            p.plot(*w,ls='',marker='^',ms=6,color=color[i],zorder=5,label='Waveform CNN' if i == 0 else None)
        p.set_title(('A   Full policy sweep','B   Fixed adjacent false-cut rate')[j],loc='left',fontweight='bold',fontsize=10,pad=8)
    ax[0].legend(loc='lower left',fontsize=7.1,framealpha=.95)
    a = roles['adjacent']; w = np.array(a['waveform'])[:2,0]
    f = np.array(a['matches'][0]['rates'])[:2,0]
    ax[1].plot([w[0],w[0]],[f[1],w[1]],color=color[0],lw=1,ls=':',zorder=3)
    ax[1].plot(*f,marker='o',ls='',color=color[0],ms=5,zorder=6)
    below = np.flatnonzero((prev[:-1,0]-w[0])*(prev[1:,0]-w[0]) <= 0.)[0]
    u, v = prev[below:below+2]
    anchor = u+(v-u)*((w[0]-u[0])/(v[0]-u[0]))
    ax[1].plot(*anchor,marker='s',ls='',color='#777777',ms=4,zorder=6)
    ax[1].set(xlim=(w[0]-1.25,w[0]+1.25),ylim=(w[1]-3.2,w[1]+4.2))
    ax[1].annotate('Waveform',w,xytext=(8,5),textcoords='offset points',fontsize=8)
    ax[1].annotate('Matched fusion',f,xytext=(-8,-9),ha='right',textcoords='offset points',fontsize=8)
    ax[1].annotate('Matched fixed average',anchor,xytext=(9,7),textcoords='offset points',fontsize=8)
    fig.savefig(dest(out,'fusion','pdf'),metadata={'Creator':'Score-fusion analysis','Title':'Boundary operating points'})
    plt.close(fig)


def run(score, score_pin, smoother, out):
    q = c.io.json_checked(score, score_pin)
    c.verify_binding(q)
    c.io.require(q['metrics']==list(c.METRICS) and q['gamma']==c.GAMMA.tolist(), 'Identical metrics and policies')
    with smoother.open(encoding='utf-8',newline='') as f:
        prev = np.array([[float(r[k+'_estimate']) for k in c.METRICS[:2]]
                         for r in csv.DictReader(f) if r['cohort']=='holdout'])
    c.io.require(prev.shape==(51,2), 'Complete archived fixed probability curve')
    out.mkdir(parents=True,exist_ok=True)
    main_tables(q,out)
    supplementary(q,out)
    plot(q,prev,out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--score',type=Path,required=True)
    p.add_argument('--score-sha256',required=True)
    p.add_argument('--smoother',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    run(a.score,a.score_sha256,a.smoother,a.out)
