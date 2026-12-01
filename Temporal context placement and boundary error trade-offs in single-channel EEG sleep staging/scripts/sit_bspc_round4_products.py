"""Render paper tables, figures and machine-readable summaries of revision analyses."""
import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
import numpy as np

from scripts import sit_bspc_round4_counts as counts
from scripts import sit_bspc_round4_score as score

PREFIX = 'SIT_BSPC_round4_'
DATE = '_20261201'
ROLES = {'discovery':'Initial MGH','holdout':'Verification MGH','hmc':'HMC target'}
LAYOUTS = ('Adjacent','Intermediate','Displaced','Far')
PROJECTIONS = tuple('Projection '+x.lower() for x in LAYOUTS)
FROZEN = tuple('Frozen '+x.lower() for x in LAYOUTS)
LABELS = (*PROJECTIONS,*FROZEN,'Attention adjacent','Attention displaced','Adjacent head, displaced input',
          'Displaced head, adjacent input')
SIGNAL = ('Log power 0.5--4','Log power 4--8','Log power 8--12','Log power 12--16','Log power 16--30',
          'Relative 0.5--4','Relative 4--8','Relative 8--12','Relative 12--16','Relative 16--30','Hellinger','Cosine')
COMPOSITION = ('Old--old','Contains new','Old--other','Other--other','Unknown')
COLORS = ('#17659c','#a45126','#356958','#7b556d')


def file(out,key,ext):
    return out/(PREFIX+key+DATE+'.'+ext)


def number(n,precision=2):
    return '--' if n is None else f'{n:.{precision}f}'


def interval(row,precision=2):
    return '--' if row[0] is None else r'\est'+''.join('{'+number(x,precision)+'}' for x in row)


def asint(n):
    return f'{n:,}'


def tex_table(out,key,cols,header,rows):
    text = [r'\begin{tabular}{'+cols+'}',r'\toprule',' & '.join(header)+r' \\',r'\midrule']
    text.extend(' & '.join(str(x) for x in row)+r' \\' for row in rows)
    text.extend([r'\bottomrule',r'\end{tabular}'])
    file(out,key,'tex').write_text('\n'.join(text)+'\n',encoding='utf-8')


def csv_table(out,key,header,rows):
    with file(out,key,'csv').open('w',encoding='utf-8',newline='') as dest:
        writer = csv.writer(dest,lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def write_numbers(q,out):
    holdout = q['holdout']['legacy']
    revised = q['holdout']['revision']
    second = q['hmc']['legacy']
    matched, reverse = holdout['smoother']['matches'][0]
    transported = matched['transported']['wave_minus_smooth']
    exact = holdout['exact_run'][0]['old_old']
    cost = holdout['cost'][0]
    distance, slope = (revised['signal']['all'][k] for k in ('distance','slope_pp_per_unit'))
    variables = dict(
        RCorrectNew=interval(holdout['paired'][0]['first'][0]), RWrongOther=interval(holdout['paired'][0]['first'][2]),
        ROldTwo=asint(exact['events'][0]), ROldThree=asint(exact['events'][1]), ROldSix=asint(exact['events'][4]),
        ROldTwoEffect=interval(exact['contrast'][0]), RNineFirst=asint(holdout['nine_grid_pair']['first_events']),
        RNineCnn=interval(holdout['nine_grid_pair']['first'][0][1]), RNineCells=asint(sum(revised['stage_counts'])),
        RNaturalRange=asint(min(revised['natural']['cells']))+'--'+asint(max(revised['natural']['cells'])),
        RProjFirst=interval(revised['paired'][4]['first'][1]), RProjFalse=interval(revised['paired'][4]['edges'][0]),
        RProjMiss=interval(revised['paired'][4]['edges'][1]), RFrozenFirst=interval(revised['paired'][9]['first'][1]),
        RAdjHead=interval(revised['paired'][11]['first'][1]), RDispHead=interval(revised['paired'][12]['first'][1]),
        RAttentionFirst=interval(revised['paired'][10]['first'][1]),
        RAttentionBA=interval(revised['attention_vs_original_cnn'][0][1]),
        RAttentionBADisplaced=interval(revised['attention_vs_original_cnn'][1][1]),
        RPersistence=interval(holdout['persistence']['contrast'][0]),
        RPersistSupport=asint(min(holdout['persistence']['support'][0]))+'--'+asint(max(holdout['persistence']['support'][0])),
        RUntypedExact=interval(holdout['boundary']['contrasts'][0][0][0][1][2]),
        RUntypedWide=interval(holdout['boundary']['contrasts'][0][0][2][1][2]),
        RTypedExact=interval(holdout['boundary']['contrasts'][0][1][0][1][2]),
        RMatchedMiss=interval(matched['wave_minus_smooth'][1]), RMatchedBA=interval(matched['wave_minus_smooth'][2]),
        RReverseFalse=interval(reverse['wave_minus_smooth'][0]), RTransportFalse=interval(transported[0]),
        RTransportMiss=interval(transported[1]), RTransportBA=interval(transported[2]),
        RSavedCuts=number(-cost['difference_counts'][0][0]), RAddedMisses=number(cost['difference_counts'][1][0]),
        RCostRatio=interval(cost['break_even_ratio']), RHmcWrongOld=interval(second['paired'][0]['first'][1]),
        RHmcSwitches=asint(second['switches']), RHmcFalse=interval(second['paired'][0]['edges'][0]),
        RHmcMiss=interval(second['paired'][0]['edges'][1]), RHmcBA=number(second['stage'][1][1][0]),
        RHellinger=interval(distance[-2],3), RCosine=interval(distance[-1],3),
        RHellingerSlope=interval([x*.1 for x in slope[-2]]), RCosineSlope=interval([x*.1 for x in slope[-1]]))
    text = ['\\newcommand{\\'+key+'}{'+value+'}' for key,value in variables.items()]
    file(out,'numbers','tex').write_text('\n'.join(text)+'\n',encoding='utf-8')


def papers(q,out):
    h = q['holdout']['legacy']
    rows = []
    for k in ('discovery','holdout'):
        leg = q[k]['legacy']
        for family,x in zip(('CNN','CNN--GRU'),leg['exact_run']):
            f = x['fixed_weights']
            rows.append((ROLES[k],family,asint(f['records']),asint(f['pairs']),interval(f['unrestricted']['contrast']),
                         interval(f['old_old']['contrast']),interval(f['change'])))
    tex_table(out,'fixed_weights','llrrrrr',['Cohort','Model','PSGs','Directions$^a$','All histories','Old--old','Change'],rows)
    rows = []
    for typed,tname in enumerate(('Untyped','Typed')):
        for tol in range(3):
            for i,arm in enumerate(('Adjacent','Displaced')):
                a = h['boundary']['scores'][i][typed][tol][1]
                offset = h['boundary']['mean_median_s'][i][typed][tol][1][0]
                rows.append((tname,str(tol*30),arm,*(interval(x,1) for x in a),interval(offset,1)))
    tex_table(out,'boundary_main','lrlrrrr',['Boundary','Tolerance (s)','CNN','Precision','Recall','F1','Mean offset (s)'],rows)
    rows = []
    for k in ('discovery','holdout'):
        d = q[k]['legacy']
        for i,label in enumerate(counts.ORIGINAL[:4]):
            for j,axis in enumerate(('False cut','Exact miss')):
                a = d['smoother']['matches'][i][j]
                vals = [a['wave_minus_smooth'][2],a['wave_minus_smooth'][1-j]]
                row = [ROLES[k],label,axis,number(a['alpha'],3),number(100*a['bootstrap_matched'],1),
                       *(interval(x,2) for x in vals)]
                rows.append(row)
    tex_table(out,'matched_smoother','lllrrrr',['Cohort','Model','Matched rate','Mean $\\alpha$','Valid draws (\\%)',
              '$\\Delta$ BA (pp)','$\\Delta$ other edge rate (pp)'],rows)
    rows = []
    for k in ('discovery','holdout','hmc'):
        d = q[k]['legacy']
        for model,a in zip(('CNN','CNN--GRU'),d['cost']):
            rows.append([ROLES[k],model,*(number(x[0],1) for x in a['cost_per_record']),interval(a['break_even_ratio'])])
    tex_table(out,'cost_table','llrrrrrrr',['Cohort','Model','0','1','2','3','5','10','Break-even ratio'],rows)
    rows = []
    for k in ('discovery','holdout'):
        d = q[k]['legacy']
        for i,name in enumerate(('All physical','Admitted EEG','Five-lag common','Nine-lag common',*LAYOUTS)):
            stage = d['support']['stages'][i]
            switch = d['support']['switches'][i]
            rows.append((ROLES[k],name,asint(sum(stage[1:])),*(asint(n) for n in stage[1:]),asint(sum(switch))))
    tex_table(out,'qc','llrrrrrrr',['Cohort','Support','Scored','Wake','N1','N2','N3','REM','First switches'],rows)
    rows = []
    for k in ('discovery','holdout'):
        d = q[k]['legacy']
        for dur,a in zip(score.DURATION_LABELS,d['exact_run'][0]['by_composition']):
            rows.append((ROLES[k],dur,*(asint(n) for n in a),asint(sum(a))))
    tex_table(out,'exact_support','llrrrrrr',['Cohort','Old run',*COMPOSITION,'All'],rows)
    if 'revision' not in q['holdout']:
        return
    rows = []
    for name,d in zip(LABELS,q['holdout']['revision']['stage']):
        i = LABELS.index(name)
        new = q['holdout']['revision']
        rows.append((name,interval(d[1],1),number(d[2][0],1),number(new['pooled_staging']['metrics'][i][1][2],1),
                     *(number(x[0],1) for x in new['edges'][i]),number(new['first'][i][1][0],1)))
    tex_table(out,'new_staging','lrrrrrr',['Model','BA','Macro F1','N1 F1$^a$','False cuts','Exact misses','Wrong-old'],rows)
    rows = []
    for k in ('discovery','holdout'):
        a = q[k]['revision']['signal']['all']
        for i,description in enumerate(SIGNAL):
            scale = 1 if i<5 else .1
            rows.append((ROLES[k],description,interval(a['distance'][i],3),number(scale,1),
                         interval([x*scale if x is not None else None for x in a['slope_pp_per_unit'][i]])))
    tex_table(out,'signal_table','llrrr',['Cohort','Distance','Adjacent minus displaced','Slope unit','$\\Delta$ wrong-old (pp)'],rows)
    for k, name in (('discovery','initial'),('holdout','verification')):
        r = q[k]['revision']
        rows = []
        for (a,b),p in zip(r['pair_index'],r['paired']):
            rows.append((LABELS[a]+' / '+LABELS[b],interval(p['first'][1]),*(interval(e) for e in p['edges']),
                         interval(p['stage'][1])))
        tex_table(out,'placement_'+name,'lrrrr',['First arm / second arm','Wrong-old','False cut','Exact miss','BA'],rows)
    rows = []
    for k in ('discovery','holdout','hmc'):
        v = q[k]['legacy']
        arms = ('CNN adj.','CNN disp.') if k=='hmc' else ('CNN adj.','CNN disp.','GRU adj.','GRU disp.')
        for arm, a in zip(arms,v['sustained']['levels']):
            rows.append((ROLES[k],arm,asint(v['sustained']['events']),*(interval(x,1) for x in a)))
    tex_table(out,'wait','llrrrrr',['Cohort','Original layout','Switches','0 s','30 s','60 s','Timeout'],rows)
    write_numbers(q,out)
    write_diagnostics(q,out)


def write_diagnostics(q,out):
    bridge, natural, exact, paths = [], [], [], []
    for key in ('discovery','holdout'):
        l, r = (q[key][v] for v in ('legacy','revision'))
        n = l['nine_grid_pair']
        for i,model in enumerate(('CNN','CNN--GRU')):
            entries = [('Five lags',l['switches'],l['paired'][i]['first'][1],l['paired'][i]['duration']['contrast']),
                       ('Nine lags',n['first_events'],n['first'][i][1],n['duration'][i]['contrast'])]
            for grid,events,first,mod in entries:
                bridge.append((ROLES[key],model,grid,asint(events),interval(first),interval(mod)))
        for i,model in enumerate(LABELS[:10]):
            v = r['natural']
            natural.append((ROLES[key],model,asint(v['cells'][i]),asint(v['switches'][i]),number(v['stage'][i][1][0]),
                            number(v['first'][i][1][0]),*(number(e[0]) for e in v['edges'][i])))
        all_hist, same = (l['exact_run'][0][v] for v in ('all','old_old'))
        for i,run in enumerate(score.DURATION_LABELS):
            exact.append((ROLES[key],run,asint(all_hist['events'][i]),interval(all_hist['contrast'][i]),
                          asint(same['events'][i]),asint(same['records'][i]),interval(same['contrast'][i])))
    for i,(a,b) in enumerate(zip(*(q[k]['legacy']['support']['short_old_old_paths'] for k in ('discovery','holdout')))):
        if a or b:
            path = '-'.join('ABO?'[int(x)] for x in np.base_repr(i,base=4).zfill(4))
            paths.append((path,asint(a),asint(b)))
    tex_table(out,'bridge','llrrrr',['Cohort','Model','Support','Switches','Wrong-old (pp)','Moderation (pp)'],bridge)
    tex_table(out,'natural','llrrrrrr',['Cohort','Model','Epochs','Switches','BA','Wrong-old','False cuts','Exact misses'],natural)
    tex_table(out,'exact_contrast','llrrrrr',['Cohort','Run','All $n$','All (pp)','Old--old $n$','Old--old PSGs','Old--old (pp)'],exact)
    tex_table(out,'paths','lrr',['Intervening labels','Initial MGH','Verification MGH'],paths)
    b = q['holdout']['legacy']['boundary']
    rows = []
    for y,name in enumerate(('Untyped','Typed')):
        for i,arm in enumerate(('Adjacent','Displaced')):
            for j,rule in enumerate(('Earliest','Min. offset')):
                hist = b['pooled_seed_summed_counts'][i][y][2][j]
                ref, pred = (b['support_by_arm'][k][i] for k in ('reference','predictions'))
                mean, median = b['mean_median_s'][i][y][2][j]
                rows.append((name,arm,rule,*(asint(v) for v in hist),asint(ref-sum(hist)),asint(pred-sum(hist)),
                             number(mean[0],1),number(median[0],1)))
    tex_table(out,'offsets','lllrrrrrrrrr',['Type','CNN','Rule','$-60$','$-30$','0','$+30$','$+60$',
              'Ref. unmatch.','Pred. unmatch.','Mean','Median'],rows)


def table_data(q,root,out):
    boundaries,metrics,stages,exact,signal,smooth,policy,cost,qc = ([] for _ in range(9))
    for role,cohort in q.items():
        for version,result in cohort.items():
            arms = LABELS if version=='revision' else counts.ORIGINAL
            if role=='hmc':
                arms = ('Sleep-EDF Current','Sleep-EDF CNN near','Sleep-EDF CNN displaced','Sleep-EDF Vote')
            b = result['boundary']
            for i,s in enumerate(arms):
                for j,k in enumerate(score.METRICS):
                    metrics.append((role,version,s,k,*result['stage'][i][j]))
                for j,k in enumerate(('false_cut','exact_miss')):
                    metrics.append((role,version,s,k,*result['edges'][i][j]))
                for j,k in enumerate(counts.core.FIRST):
                    metrics.append((role,version,s,'first_'+k,*result['first'][i][j]))
                for j,n in enumerate(score.STAGES):
                    stages.append((role,version,s,n,*result['pooled_staging']['metrics'][i][j],
                                   *result['pooled_staging']['confusion'][i][j]))
                for y,name in enumerate(('untyped','typed')):
                    for tol in range(3):
                        for mode,rule in enumerate(('earliest','minimum_offset')):
                            scores = b['scores'][i][y][tol][mode]
                            times = b['mean_median_s'][i][y][tol][mode]
                            hist = b['pooled_seed_summed_counts'][i][y][tol][mode]
                            boundaries.append((role,version,s,name,tol*30,rule,
                                b['support_by_arm']['predictions'][i],b['support_by_arm']['reference'][i],sum(hist),
                                b['support_by_arm']['precision_psgs'][i],b['support_by_arm']['recall_psgs'][i],
                                *hist,*(v for a in [*scores,*times] for v in a)))
            raw,_ = score.load(root,version+'_'+role)
            x = raw['switch']
            for i,arm in enumerate(arms):
                support = (x[:,i,0].sum(axis=-1)>0).sum(axis=0)
                pooled = x[:,i].sum(axis=(0,1))
                levels = score.average_seed(score.first_values(x[:,i:i+1]))[:,0]
                for r,d,g in zip(*np.nonzero(support)):
                    means = np.nanmean(levels[:,r,d,g],axis=0)
                    exact.append((role,version,arm,score.DURATION_LABELS[r],score.STAGES[d//5],score.STAGES[d%5],
                                  COMPOSITION[g],int(support[r,d,g]),int(pooled[r,d,g].sum()),
                                  *pooled[r,d,g],*means))
            if version=='revision':
                for i,arm in enumerate(arms[:10]):
                    n = result['natural']
                    for key, names in [('stage',score.METRICS),('edges',('false_cut','exact_miss')),('first',counts.core.FIRST)]:
                        for name,vals in zip(names,n[key][i]):
                            metrics.append((role,'natural',arm,name,*vals))
                for direction,a in result['signal'].items():
                    for name,s1,s2 in zip(SIGNAL,a['distance'],a['slope_pp_per_unit']):
                        signal.append((role,direction,name,a['events'],*s1,*s2))
            if 'smoother' in result:
                s = result['smoother']
                for i,x in enumerate(s['grid']):
                    smooth.append((role,i/50,i in s['three_objective_nondominated'],*(v for row in x for v in row)))
                for i,a in enumerate(s['matches']):
                    for j,m in enumerate(a):
                        comparisons = [('within',m)]
                        if 'transported' in m:
                            comparisons.append(('transported',m['transported']))
                        for label,z in comparisons:
                            policy.append((role,arms[i],('false_cut','exact_miss')[j],label,z['index'],z['fraction'],z['alpha'],
                                           m['bootstrap_matched'] if label=='within' else None,*z['match'],
                                           *(v for row in z['wave_minus_smooth'] for v in row)))
                for i,name in enumerate(('all','valid EEG','legacy','common nine',*LAYOUTS)):
                    for j,n in enumerate(score.STAGES):
                        qc.append((role,name,n,result['support']['stages'][i][j+1]))
            if 'cost' in result:
                for i,a in enumerate(result['cost']):
                    for ratio,estimate in zip(a['ratios'],a['cost_per_record']):
                        cost.append((role,('CNN','CNN--GRU')[i],ratio,*estimate,*a['break_even_ratio']))
    limits = ('estimate','lower','upper')
    csv_table(out,'boundaries',('cohort','grid','model','boundary','tolerance_s','matching','predicted_seed_sum','reference_seed_sum',
        'matched_seed_sum','precision_psgs','recall_psgs',*(f'offset_count_{s:+}' for s in score.SYM),
        *(f'{m}_{s}' for m in ('precision_pct','recall_pct','f1_pct','mean_offset_s','median_offset_s') for s in limits)),boundaries)
    csv_table(out,'metrics',('cohort','grid','model','metric',*limits),metrics)
    csv_table(out,'classification',('cohort','grid','model','reference','precision_pct','recall_pct','f1_pct',
        *('predicted_'+s for s in score.STAGES)),stages)
    csv_table(out,'exact_strata',('cohort','grid','model','run','old','new','displaced_history','PSG_count','seed_summed_events',
        'seed_summed_correct_new','seed_summed_wrong_old','seed_summed_wrong_other','correct_new_pct','wrong_old_pct','wrong_other_pct'),exact)
    csv_table(out,'signal',('cohort','direction_code','feature','events',*('distance_'+s for s in limits),
        *('slope_pp_per_unit_'+s for s in limits)),signal)
    csv_table(out,'smoothing',('cohort','alpha','nondominated',*(f'{m}_{s}' for m in ('false_cut','exact_miss','ba') for s in limits)),smooth)
    csv_table(out,'operating_points',('cohort','model','axis','scope','lower_index','upper_probability','expected_alpha',
        'fraction_valid_bootstrap','matched_false_cut','matched_exact_miss','matched_ba',
        *(f'difference_{m}_{s}' for m in ('false_cut','exact_miss','ba') for s in limits)),policy)
    csv_table(out,'cost',('cohort','model','miss_cost','difference_per_psg','lower','upper','break_even','break_even_lower','break_even_upper'),cost)
    csv_table(out,'qc',('cohort','support','stage','scored_epochs'),qc)


def plot_layout(out):
    fig,ax = plt.subplots(figsize=(7.2,2.25),layout='constrained')
    for i,lags in enumerate(counts.core.LAGS):
        for t in range(-8,1):
            present = -t in lags
            ax.add_patch(Rectangle((t-.47,3-i-.3),.94,.6,facecolor=COLORS[0] if t==0 else COLORS[1] if present else '#edf1f6',
                                   edgecolor='none'))
    ax.set(xlim=(-8.6,.9),ylim=(-.55,3.55),xticks=range(-8,1),yticks=range(4),
           yticklabels=list(reversed(LAYOUTS)),xlabel='Physical epoch relative to the current epoch')
    ax.set_xticklabels([str(t) if t else '0' for t in range(-8,1)])
    ax.axvline(.5,color='#303238',lw=1.1,ls='--')
    ax.annotate('Decision cutoff',(.5,3.45),xytext=(.5,3.83),ha='right',va='bottom',annotation_clip=False,fontsize=8,
                arrowprops=dict(arrowstyle='-',color='.3',lw=.8))
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(file(out,'layout','pdf'))
    plt.close(fig)


def plot_gradients(q,out):
    if 'revision' not in q['holdout']:
        return
    fig,axes = plt.subplots(2,3,figsize=(8.0,4.25),sharex=True,layout='constrained')
    for j,role in enumerate(('discovery','holdout')):
        v = q[role]['revision']
        for i,(key,m,title) in enumerate((('first',1,'Wrong-old (%)'),('edges',0,'False cuts (%)'),('edges',1,'Exact misses (%)'))):
            ax = axes[j,i]
            for ind,color,marker,label in ((list(range(4)),COLORS[0],'o','Projection adapted'),
                                           (list(range(4,8)),COLORS[1],'s','Encoder frozen'),
                                           ([8,9],COLORS[2],'^','Spectral attention')):
                y = np.asarray(v[key])[ind,m]
                x = np.asarray((30,90,150,210) if len(ind)==4 else (30,150))
                ax.errorbar(x,y[:,0],yerr=np.column_stack((y[:,0]-y[:,1],y[:,2]-y[:,0])).T,
                            color=color,label=label,marker=marker,markersize=3.6,linestyle='-' if len(ind)==4 else '--',
                            capsize=2.2,linewidth=1)
            ax.grid(alpha=.28,linewidth=.55)
            ax.set_xticks((30,90,150,210))
            ax.set_ylabel(title)
            if i==1:
                ax.set_title(ROLES[role],fontsize=9,weight='bold')
    axes[1,1].set_xlabel('Newest historical epoch lag (s)')
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.get_layout_engine().set(rect=(0,.06,1,.94))
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=8)
    fig.savefig(file(out,'gradient','pdf'))
    plt.close(fig)


def ellipse(ax, center, covariance, color):
    evals, evec = np.linalg.eigh(np.array(covariance)[:2,:2])
    angle = np.degrees(np.arctan2(evec[1,1],evec[0,1]))
    sizes = 2*np.sqrt(5.991*np.maximum(evals,0))
    ax.add_patch(Ellipse(center[:2],sizes[1],sizes[0],angle=angle,facecolor=color,alpha=.14,edgecolor=color,lw=.7))


def plot_smooth(q,out):
    fig,axes = plt.subplots(1,2,figsize=(7.6,3.0),layout='constrained')
    d = q['holdout']['legacy']['smoother']
    pts = np.array(d['grid'])[:,:,0]
    ax,bx = axes
    ax.plot(pts[:,0],pts[:,1],'.-',color='.39',ms=3,lw=.9,label='Fixed probability mixtures')
    frontier = [i for i in d['three_objective_nondominated'] if i<len(pts)]
    ax.scatter(pts[frontier,0],pts[frontier,1],s=16,facecolors='white',edgecolors='.35',lw=.65,zorder=3)
    for alpha in (0,.2,.4,.6,.8,1):
        i = int(alpha*50)
        ax.annotate(number(alpha,1),pts[i,:2],xytext=(4,2),textcoords='offset points',fontsize=7)
    for i,row in enumerate(np.array(d['wave'])[:,:,0]):
        color = COLORS[i%2]
        mark = 's' if i<2 else '^'
        ax.scatter(*row[:2],s=26,marker=mark,color=color,zorder=4,label=counts.ORIGINAL[i])
        ellipse(ax,row,d['wave_covariance'][i],color)
    a = np.arange(51)/50
    curve = np.asarray(d['grid'])[:,2]
    bx.fill_between(a,curve[:,1],curve[:,2],color='.65',alpha=.23)
    bx.plot(a,curve[:,0],'.-',color='.35',ms=3)
    for i,row in enumerate(d['wave']):
        bx.axhline(row[2][0],color=COLORS[i%2],linestyle='-' if i<2 else '--',lw=.8)
    ax.set(xlabel='False cuts on stable edges (%)',ylabel='Exact misses on true edges (%)')
    ax.legend(loc='upper right',fontsize=6.9,frameon=False)
    bx.set(xlabel=r'Historical probability weight $\alpha$',ylabel='Balanced accuracy (%)')
    for p in axes:
        p.grid(alpha=.24,lw=.45)
    fig.savefig(file(out,'smoothing','pdf'))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for dest in ('score','counts','out'):
        ap.add_argument('--'+dest,type=Path,required=True)
    ap.add_argument('--score-sha256',required=True)
    args = ap.parse_args()
    q = counts.io.json_checked(args.score,args.score_sha256)['cohorts']
    args.out.mkdir(parents=True,exist_ok=True)
    os.environ['SOURCE_DATE_EPOCH'] = '1796083200'
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                               'axes.spines.top':False,'axes.spines.right':False})
    papers(q,args.out)
    table_data(q,args.counts,args.out)
    plot_layout(args.out)
    plot_gradients(q,args.out)
    plot_smooth(q,args.out)
    print('Rendered revision tables, CSVs and vector figures.',flush=True)


if __name__=='__main__':
    main()
