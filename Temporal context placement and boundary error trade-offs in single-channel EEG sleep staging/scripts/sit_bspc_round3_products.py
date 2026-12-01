"""Generate manuscript numbers, vector figures and data tables from the sealed score."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts import sit_bspc_round3_score as score
from scripts import sit_bspc_round3_counts as counts
from scripts import sit_bspc_round3_core as core


io, require = score.io, score.require
PREFIX = 'SIT_BSPC_round3_'
DATE = '_20261201'
FAMILIES = {'original': 'Sleep-EDF CNN (initial)', 'refit': 'Sleep-EDF CNN (refits)',
            'hmc_cnn': 'HMC CNN', 'hmc_gru': 'HMC CNN--GRU'}
STAGES = ('Wake','N1','N2','N3','REM')
NEAR, FAR, CURRENT, VOTE = '#206a8d', '#9e431f', '#555555', '#644a86'


def filename(root, stem, ext):
    return root/(PREFIX+stem+DATE+'.'+ext)


def tick(value, digits=2):
    if value is None:
        return 'NA'
    return f'{value:.{digits}f}'


def est(values, digits=2):
    x, lo, hi = values
    if x is None:
        return 'NA'
    if lo is None:
        return '$'+tick(x,digits)+'$'
    return r'\est{'+tick(x,digits)+'}{'+tick(lo,digits)+'}{'+tick(hi,digits)+'}'


def num(x):
    return f'{x:,}'


def short_table(out, stem, alignment, header, rows, grouped_header=()):
    latex = [r'\begin{tabular}{'+alignment+'}', r'\toprule', *grouped_header, ' & '.join(header)+r' \\', r'\midrule']
    latex.extend(' & '.join(row)+r' \\' for row in rows)
    latex.extend((r'\bottomrule',r'\end{tabular}'))
    filename(out,stem,'tex').write_text('\n'.join(latex)+'\n',encoding='utf-8')


def add_macro(macros, key, x):
    macros.append(rf'\newcommand{{\{key}}}{{{x}}}')


def paired(q, model, selection='moderation', interval='record'):
    return q['models'][model][selection]['psg'][interval][0]


def pairing_table(q, out):
    for role, cohort in q.items():
        rows = []
        for model, label in FAMILIES.items():
            m = cohort['models'][model]
            n = m['moderation']['support']['records']
            interval = 'record' if role == 'holdout' and model == 'hmc_cnn' else 'crossed'
            s = m['sequence']
            rows.append((label, str(len(counts.SEEDS[model])), str(n), est(paired(cohort, model, interval=interval)),
                         est(s['false_cuts']['effect'][interval][0]), est(s['exact_misses']['effect'][interval][0])))
        short_table(out,role+'_paired','lrrrrr',('Model','Seeds','PSGs','Matched long $-$ short',r'$\Delta$ false cuts',r'$\Delta$ exact misses'),rows)


def principal_rows(cohort):
    models = cohort['models']
    for key, index, label in (('control', 0, 'Current'),('control',1,'Vote'),('hmc_cnn',0,'CNN adjacent'),
                              ('hmc_cnn',1,'CNN displaced'),('hmc_gru',0,'CNN--GRU adjacent'),
                              ('hmc_gru',1,'CNN--GRU displaced')):
        yield label, models[key], index


def stage_tables(q, out):
    for role, d in q.items():
        tab = []
        for name, model, index in principal_rows(d):
            m = model['staging']
            n1 = m['class_intervals'][index][1][-1]
            tab.append((name, *[est(v,1) for v in m['metric'][index]],est(n1,1)))
        short_table(out,role+'_performance','lrrrrr',('HMC-trained model','Accuracy','BA',r'$100\kappa$','Macro F1','N1 F1'),tab)


def lab(key):
    return {'2-3':'2--3', '4-6':'4--6', '>=7':r'$\geq7$', 'censored':'Censored'}[key]


def detail_tables(q, out):
    base = q['discovery']
    table = []
    m = base['models']['hmc_cnn']
    for i, key in enumerate(core.RUN):
        v = m['run'][key]
        table.append((lab(key),num(v['events']),str(v['records']),*[num(x) for x in m['run_composition_counts'][i]],
                      est(v['effect']['crossed'][1])))
    short_table(out,'composition_counts','lrrrrrrrr',('Prior run','Switches','PSGs','Old--old','Contains new','Old--other',
               'Other--other','Unknown',r'$\Delta$ old (pp)'),table)
    if 'holdout' in q:
        h = q['holdout']
        table = []
        for name, model, i in principal_rows(h):
            s = model['sequence']
            table.append((name, *[tick(s[e]['levels'][i][0][0]) for e in score.EDGE_METRICS],
                          tick(model['timing']['levels'][i][-1][0])))
        short_table(out,'holdout_sequences','lrrrrrrr',('HMC-trained model','False cuts','Exact misses',
                    'Early','On time','Late','Unmatched','Timeout'),table)
    table = []
    for role, d in q.items():
        for k, title in FAMILIES.items():
            m = d['models'][k]
            a = m['moderation_old_old']
            b = m['moderation_short23_old_old']
            table.append((role.title(), title,est(m['moderation']['event_weighted']['crossed'][0]),
                          est(a['psg']['crossed'][0]),est(b['psg']['crossed'][0]),
                          str(a['support']['records']),num(a['support']['pairs']),num(a['support']['long_events']),
                          num(a['support']['short_events'])))
    short_table(out,'overlap','llrrrrrrr',('Cohort','Model','Event weighted','Old--old','Old--old 2--3 only',
                'PSGs','Pairs','Long','Short'),table)


def supplement_tables(q, out):
    support_labels = ('Unknown', *STAGES, *(lab(x) for x in core.RUN))
    support_rows = [[label] for label in support_labels]
    grouped = ['']
    rules = []
    for i, (role, d) in enumerate(q.items()):
        quality = np.column_stack((d['stages'], d['runs'])).T
        for row, values in zip(support_rows, quality):
            row.extend((*map(num, values), f'{100*values[-1]/values[0]:.1f}' if values[0] else 'NA'))
        title = 'Initial MGH' if role == 'discovery' else 'Verification MGH'
        grouped.append(r'\multicolumn{4}{c}{'+title+'}')
        rules.append(rf'\cmidrule(lr){{{2+4*i}-{5+4*i}}}')
    short_table(out, 'quality', 'l'+'rrrr'*len(q),
                ('Stage or prior run', *(('Reference','Current QC','Common','Retained (\\%)')*len(q))),
                support_rows, (' & '.join(grouped)+r' \\', ''.join(rules)))
    for role, d in q.items():
        sm = d['models']['control']
        labels = ('Current','Hard vote',*(f'$\\alpha={j/10:.1f}$' for j in range(1,11)))
        control_rows = []
        for i,label in enumerate(labels):
            fc = sm['sequence']['false_cuts']['levels'][i][0]
            em = sm['sequence']['exact_misses']['levels'][i][0]
            b = sm['staging']['metric'][i][1]
            control_rows.append((label,est(b),est(fc),est(em),*map(tick,(sm['first']['levels'][i][1][0],
                                                                       sm['timing']['levels'][i][-1][0]))))
        short_table(out,role+'_controls','lrrrrr',('Control','BA','False cuts','Exact misses','Wrong old','Timeout'),control_rows)
        first_rows = []
        for model,label in FAMILIES.items():
            m = d['models'][model]
            for i,hist in enumerate(('adjacent','displaced')):
                first_rows.append((label+' '+hist,*[tick(z[0]) for z in m['first']['levels'][i]],
                                   *[tick(z[0]) for z in m['timing']['levels'][i]]))
        short_table(out,role+'_allocation','lrrrrrrr',('Model and history','New','Old','Other','0 s','30 s','60 s','Timeout'),first_rows)
    rows = []
    for role,d in q.items():
        for k in ('all','2-3','4-6','>=7','old_old','contains_new','old_other','other_other','unknown'):
            v = d['spectrum'][k]
            label = lab(k) if k in core.RUN else k.replace('_',' ')
            rows.append((role.capitalize(),label,str(v['records']),num(v['events']),*[est(x,3) for x in v['metric']]))
    short_table(out,'spectra','llrrrrr',('Cohort','Switches','PSGs','Events','Adjacent','Displaced','Difference'),rows)


def macro_file(q, roster, fit, out):
    d = q['discovery']
    x = d['models']['hmc_cnn']
    commands = []
    put = lambda key, value: add_macro(commands,key,value)
    put('DAll',num(x['first']['events']))
    put('DStaged',num(x['staging']['cells']))
    for key,model in (('DCnn','hmc_cnn'),('DGru','hmc_gru'),('DRefit','refit')):
        c = d['models'][model]
        put(key+'Mod',est(paired(d,model,interval='crossed')))
        put(key+'Old',est(paired(d,model,'moderation_old_old','crossed')))
        put(key+'Assoc',est(c['similarity_association']['crossed'][0]))
        put(key+'First',est(c['first']['effect']['crossed'][1]))
    s = x['moderation_old_old']['support']
    for key,value in (('DOldShort',s['short_events']),('DOldLong',s['long_events']),('DOldPairs',s['pairs']),('DOldPSG',s['records'])):
        put(key,num(value))
    put('DSource',est(d['hmc_minus_fit16']['crossed'][0]))
    put('DCnnRunShort',est(x['run']['2-3']['effect']['crossed'][1]))
    put('DCnnRunLong',est(x['run']['>=7']['effect']['crossed'][1]))
    put('DSpectrum',est(d['spectrum']['all']['metric'][2],3))
    put('DOldSpectrum',est(d['spectrum']['old_old']['metric'][2],3))
    n1n2 = d['models']['refit']['direction']['7']['contains_new']
    put('DNtwoNew',est(n1n2['effect']['crossed'][1]))
    put('DNtwoNewCount',num(n1n2['events']))
    put('DNtwoNotNew',est(d['models']['refit']['n1n2_known_not_new']['effect']['crossed'][1]))
    put('DFitTime',tick(fit['wall_s'],1))
    put('HFemale',num(roster['female']))
    put('HAge',tick(roster['age_0_25_50_75_100'][2],1))
    put('HAgeRange','$'+str(int(roster['age_0_25_50_75_100'][0]))+'$--$'+str(int(roster['age_0_25_50_75_100'][-1]))+'$')
    if 'holdout' in q:
        h = q['holdout']
        put('HAll',num(h['models']['hmc_cnn']['first']['events']))
        put('HStaged',num(h['models']['hmc_cnn']['staging']['cells']))
        put('HRawStaged',num(sum(h['stages'][0][1:])))
        put('HExcluded',num(len(h['excluded'])))
        for k, model in [('HCnn','hmc_cnn'),('HGru','hmc_gru'),('HRefit','refit'),('HInitial','original')]:
            m = h['models'][model]
            v = m['moderation']['support']
            put(k+'PSG',num(v['records']))
            put(k+'Pairs',num(v['pairs']))
            put(k+'Long',num(v['long_events']))
            put(k+'Short',num(v['short_events']))
            put(k+'Mod',est(paired(h,model)))
            put(k+'ModCross',est(paired(h,model,interval='crossed')))
            put(k+'ModEvent',est(m['moderation']['event_weighted']['crossed'][0]))
            put(k+'Old',est(paired(h,model,'moderation_old_old','crossed')))
            put(k+'False',est(m['sequence']['false_cuts']['effect']['record'][0]))
            put(k+'Miss',est(m['sequence']['exact_misses']['effect']['record'][0]))
            put(k+'First',est(m['first']['effect']['crossed'][1]))
            put(k+'Time',num(m['timing']['events']))
        m = h['models']['hmc_cnn']
        put('HCnnBALeft',tick(m['staging']['metric'][0][1][0]))
        put('HCnnBARight',tick(m['staging']['metric'][1][1][0]))
        put('HStableEdges',num(m['sequence']['false_cuts']['events']))
        put('HTrueEdges',num(m['sequence']['exact_misses']['events']))
        for name in ('early','exact','late','unmatched'):
            put('HCnnTyped'+name.title(),est(m['sequence']['typed_'+name]['effect']['record'][0]))
        put('HSource',est(h['hmc_minus_fit16']['crossed'][0]))
        put('HFamily',est(h['gru_minus_cnn']['crossed'][0]))
    filename(out,'numbers','tex').write_text('\n'.join(commands)+'\n',encoding='utf-8')


def show_forest(q, out):
    roles = tuple(q)
    fig, axs = plt.subplots(1,len(roles),sharey=True,squeeze=False,figsize=(7.15,3.35),layout='constrained')
    mods = ('original','refit','hmc_cnn','hmc_gru')
    for ax, (role, cohort) in zip(axs[0], q.items()):
        ax.axvline(0,color='.55',lw=.9)
        for i,k in enumerate(mods):
            mode = 'record' if role == 'holdout' and k == 'hmc_cnn' else 'crossed'
            for j,(key,marker,color) in enumerate((('moderation','o',NEAR),('moderation_old_old','D',FAR))):
                est0, lo, hi = paired(cohort,k,key,mode if j == 0 else 'crossed')
                if lo is not None:
                    ax.errorbar(est0,3-i+(0.14 if not j else -.14), xerr=[[est0-lo],[hi-est0]], fmt=marker,
                                capsize=2.5,color=color, ms=4, label=('All compositions' if not j else 'Old–old only') if i == 0 else None)
        ax.set_title(role.capitalize()+' MGH')
        ax.set_xlabel('Direction-matched long − short (pp)')
        ax.set_ylim(-.46,3.5)
        ax.set_xticks(np.arange(-8,5,2))
        ax.grid(axis='x',lw=.4,alpha=.45)
    axs[0,0].set_yticks([3,2,1,0], [FAMILIES[k].replace('--','–') for k in mods])
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.get_layout_engine().set(rect=(0,.11,1,.89))
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=8)
    fig.savefig(filename(out,'moderation','pdf'))
    plt.close(fig)


def plot_controls(q, out):
    role = 'holdout' if 'holdout' in q else 'discovery'
    m = q[role]['models']
    d = m['control']
    get = lambda model, key, i: model['sequence'][key]['levels'][i][0][0]
    ids = [0,*range(2,len(counts.CONTROL))]
    fc = np.array([get(d,'false_cuts',i) for i in ids])
    ms = np.array([get(d,'exact_misses',i) for i in ids])
    ba = np.array([d['staging']['metric'][i][1] for i in ids])
    fig, (ax,bx) = plt.subplots(1,2,figsize=(7.6,3.55),layout='constrained',gridspec_kw=dict(width_ratios=(1.2,1)))
    ax.plot(fc,ms,'o-',c=CURRENT,ms=3.2,label='Current probability mixture')
    for i in (0,2,4,5,7,10):
        positions = {0:(-2,6),2:(7,1),4:(-4,-15),5:(-5,-14),7:(0,7),10:(0,5)}
        ax.annotate(f'{i/10:.1f}',(fc[i],ms[i]),xytext=positions[i],textcoords='offset points',fontsize=7.5)
    ax.scatter(get(d,'false_cuts',1),get(d,'exact_misses',1),marker='*',s=76,c=VOTE,label='Hard vote',zorder=3)
    bx.fill_between(core.SMOOTH,ba[:,1],ba[:,2],color='.76',alpha=.35,lw=0)
    bx.plot(core.SMOOTH,ba[:,0],'o-',c=CURRENT,ms=3.2)
    for name,shape,style in [('hmc_cnn','s','-'),('hmc_gru','^','--')]:
        for i,clr,p in ((0,NEAR,'adjacent'),(1,FAR,'displaced')):
            label = ('CNN' if name == 'hmc_cnn' else 'CNN–GRU')+' '+p
            ax.scatter(get(m[name],'false_cuts',i),get(m[name],'exact_misses',i), c=clr, marker=shape, s=34, label=label,zorder=3)
            bx.axhline(m[name]['staging']['metric'][i][1][0], color=clr, lw=1, ls=style)
    ax.set_xlabel('False cuts on stable edges (%)')
    ax.set_ylabel('Exact misses on true edges (%)')
    ax.legend(fontsize=7,frameon=False,loc='upper right')
    bx.set_xlabel(r'Past probability weight $\alpha$')
    bx.set_ylabel('Recording-weighted BA (%)')
    for a in (ax,bx):
        a.grid(lw=.4,alpha=.40)
    fig.savefig(filename(out,'smoothing','pdf'))
    plt.close(fig)


def plot_layout(out):
    from matplotlib.patches import Rectangle
    fig,ax = plt.subplots(figsize=(7.6,1.85),layout='constrained')
    ax.set_xlim(-1.95, 9.15)
    ax.set_ylim(-.75, 3.3)
    ax.axis('off')
    for y, name, lags, budget in ((2.30, 'Current', (0,), 30), (1.38, 'Adjacent', (-2,-1,0), 90),
                                  (.46, 'Displaced', (-6,-5,0), 90)):
        for j, t in enumerate(range(-6,2)):
            fill = '#243451' if t == 0 else NEAR if t in lags else '#e8eff3' if t == 1 else 'white'
            ax.add_patch(Rectangle((j,y-.27),.9,.54,facecolor=fill,edgecolor='#b4c2cb',lw=.85))
        ax.text(-.23,y,name,ha='right',va='center',fontsize=10)
        ax.text(8.60,y,str(budget),ha='center',va='center',fontsize=9)
    ax.text(8.6,3.02,'Observed\nEEG (s)',ha='center',va='center',fontsize=8)
    ax.axvline(6.95, ymin=.15, ymax=.87, color='#243451',ls='--',lw=.85)
    ax.text(6.95,3.02,'Decision cutoff',ha='center',va='center',fontsize=9,color='#243451')
    for j,t in enumerate(range(-6,2)):
        ax.text(j+.45,-.17,r'$t'+(f'{t:+d}' if t else '')+'$',ha='center',va='center',fontsize=10)
    fig.savefig(filename(out,'layout','pdf'))
    plt.close(fig)


def plot_architecture(out):
    fig,ax = plt.subplots(figsize=(7.6,2.5),layout='constrained')
    ax.set(xlim=(0,13.6),ylim=(0,4.2)); ax.axis('off')
    cards = ((.93,2.2,'30-s epoch\n3,000 samples'), (3.22,2.2,'Conv/pool blocks\n16×200 → 32×100\n→ 64×50 → 128×25'),
             (5.75,2.2,'Dense + LayerNorm\n64 per epoch'),(8.11,2.2,'Order 3 tokens\n3 × 64'),
             (10.63,3.15,'CNN readout\n192 → 128 → 128'),(10.63,1.25,'GRU, width 80\nlast state'),(12.91,2.2,'Five\nlogits'))
    boxes = []
    for x,y,title in cards:
        text = ax.text(x,y,title,ha='center',va='center',fontsize=9.1,
                       bbox=dict(boxstyle='round,pad=.33',facecolor='#f8fbfc',edgecolor='#587489'))
        boxes.append(text.get_bbox_patch())
    for i,j in ((0,1),(1,2),(2,3),(3,4),(3,5),(4,6),(5,6)):
        a,b = cards[i][:2],cards[j][:2]
        ax.annotate('',b,a,arrowprops=dict(arrowstyle='->',patchA=boxes[i],patchB=boxes[j],
                                          shrinkA=2,shrinkB=2,color='#46606d',lw=1.05))
    ax.text(3.62,.43,'Shared encoder design, independently fitted weights',ha='center',fontsize=8.5,color='.3')
    ax.text(10.5,.43,'GRU state reset for each decision',ha='center',fontsize=8.5,color='.3')
    fig.savefig(filename(out,'architecture','pdf'))
    plt.close(fig)


def loss_plot(fit_root, fit, base_root, out):
    base = io.json_checked(base_root/'fit.json',score.cohort.HMC_FIT)
    traces = {k:io.json_checked(fit_root/(k+'.json'),d) for k,d in fit['models'].items()}
    traces.update({k:io.json_checked(base_root/(k+'.json'),d) for k,d in base['models'].items()})
    fig,ax = plt.subplots(figsize=(6.7,3),layout='constrained')
    for k,c,s in (('CNN_current',CURRENT,':'),('CNN_near',NEAR,'-'),('CNN_displaced',FAR,'-'),
                  ('GRU_near',NEAR,'--'),('GRU_displaced',FAR,'--')):
        ls = np.array([v['training']['source_losses'] for name,v in traces.items() if name.startswith(k+'_')])
        x = np.arange(1,21)
        ax.fill_between(x,ls.min(0),ls.max(0),alpha=.09,color=c,lw=0)
        ax.plot(x,ls.mean(0),color=c,ls=s,label=k.replace('_',' ').replace('near','adjacent'))
    ax.legend(frameon=False,fontsize=8)
    ax.set(xlabel='Training epoch',ylabel='HMC weighted cross-entropy',xticks=[1,5,10,15,20]); ax.grid(alpha=.35)
    fig.savefig(filename(out,'training','pdf'))
    plt.close(fig)
    return traces


def temporal_plots(q, out):
    role = 'holdout' if 'holdout' in q else 'discovery'
    d = q[role]
    t = np.array(counts.OFFSETS)*30
    fig,axs = plt.subplots(1,2,sharey=True,figsize=(7.25,3.25),layout='constrained')
    for ax,k in zip(axs,('hmc_cnn','hmc_gru')):
        y = np.array(d['models'][k]['trajectory']['values'])
        for i,color,method in ((0,NEAR,'Adjacent'),(1,FAR,'Displaced')):
            for idx,s,category in ((0,'-','new'),(1,'--','old'),(2,':','other')):
                ax.plot(t,y[i,:,idx,0],'o',ls=s,color=color,ms=3,label=f'{method}, {category}')
                ax.fill_between(t,y[i,:,idx,1],y[i,:,idx,2],color=color,alpha=.075,lw=0)
        ax.axvline(0,color='.45',lw=.7)
        ax.set_title(FAMILIES[k].replace('--','–'))
        ax.set_xlabel('Seconds from reference switch'); ax.set_xticks(t); ax.grid(lw=.4,alpha=.35)
    axs[0].set_ylabel('Stage calls (%)')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.get_layout_engine().set(rect=(0,.16,1,.84))
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=7.5,frameon=False)
    fig.savefig(filename(out,'trajectory','pdf'))
    plt.close(fig)
    s = d['example']
    ref = np.array(s['reference']); k = s['switch']-s['cells'][0]
    models = [ref,*map(np.array,s['hmc_cnn']),*map(np.array,s['hmc_gru'])]
    fig,axs = plt.subplots(len(models),1,sharex=True,figsize=(7.25,4.65),layout='constrained')
    x = (np.arange(len(ref)+1)-k)/2
    for i,(ax,p,ylabel) in enumerate(zip(axs,models,('Reference','CNN adjacent','CNN displaced','GRU adjacent','GRU displaced'))):
        p = np.array(p)
        ax.stairs(p, x, baseline=None, lw=1.15, color='.23' if not i else NEAR if i%2 else FAR)
        if i:
            stable = ref[1:] == ref[:-1]; cut = p[1:] != p[:-1]
            false = np.flatnonzero(stable & cut)+1
            miss = np.flatnonzero(~stable & ~cut)+1
            ax.scatter(x[false],p[false],c='#257a42',marker='o',s=13,zorder=4,label='False cut')
            ax.scatter(x[miss],p[miss],c='#b22523',marker='x',s=25,zorder=4,label='Exact miss')
        ax.axvline(0,ls=':',lw=1,color='.35')
        ax.set_yticks(range(5),('W','N1','N2','N3','R'),fontsize=7)
        ax.set_ylabel(ylabel,fontsize=8); ax.grid(axis='x',lw=.4,alpha=.35)
    handles, labels = axs[-1].get_legend_handles_labels()
    fig.get_layout_engine().set(rect=(0,.08,1,.92))
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=7, frameon=False)
    axs[-1].set_xlabel(f"Minutes from selected long-run switch ({s['record']}, physical cell {s['switch']})")
    fig.savefig(filename(out,'hypnogram','pdf'))
    plt.close(fig)


def write_csvs(q, traces, out):
    tables = {
        'composition': [('cohort','model','direction','composition','events','PSGs','outcome','adjacent_pct','displaced_pct',
                         'delta_pp','record_lo','record_hi','crossed_lo','crossed_hi','event_pooled_delta_pp')],
        'metrics': [('cohort','model','arm','metric','unit','point','record_lo','record_hi','PSGs','denominator')],
        'classification': [('cohort','model','arm','stage',
                            *(f'{metric}_{stat}' for metric in ('precision','recall','f1') for stat in ('pct','lo','hi')),
                            *('predicted_'+s for s in STAGES))],
        'training': [('fit','params','updates','skips','epoch','source_loss')],
    }
    for name,v in traces.items():
        t = v['training']
        params = v.get('parameters',346677)
        tables['training'].extend((name,params,t['updates_attempted'],t['amp_skipped'],i,x) for i,x in enumerate(t['source_losses'],1))
    for role,c in q.items():
        for key,m in c['models'].items():
            arms = ('adjacent','displaced') if key != 'control' else counts.CONTROL
            if key != 'control':
                comp = {int(i):v for i,v in m['direction'].items()}
                comp[-1] = m['composition']
                for d,strata in comp.items():
                    direction = 'all' if d < 0 else STAGES[d//5]+' -> '+STAGES[d%5]
                    for stratum,v in strata.items():
                        for j,target in enumerate(score.OUTCOMES):
                            a,b,e,rl,rh,jl,jh,p = (['NA']*8 if v['effect'] is None else
                                [v['levels'][0][j],v['levels'][1][j],*v['effect']['record'][j],
                                 *v['effect']['crossed'][j][1:],v['pooled'][j]])
                            tables['composition'].append((role,key,direction,stratum,v['events'],v['records'],target,a,b,e,rl,rh,jl,jh,p))
            stage = m['staging']
            for i,arm in enumerate(arms):
                rows = tables['metrics']
                for metric,val in zip(score.STAGE_METRICS,stage['metric'][i]):
                    rows.append((role,key,arm,metric,'percent',*val,stage['records'],stage['cells']))
                for metric,s in m['sequence'].items():
                    rows.append((role,key,arm,metric,'percent',*s['levels'][i][0],s['records'],s['events']))
                for label,v in zip(score.WAIT,m['timing']['levels'][i]):
                    rows.append((role,key,arm,'wait_'+label,'percent',*v,m['timing']['records'],m['timing']['events']))
                for age,vals in zip(counts.OFFSETS,m['trajectory']['values'][i]):
                    for name,v in zip(score.OUTCOMES,vals):
                        rows.append((role,key,arm,f'switch_{age:+d}_{name}','percent',*v,m['trajectory']['records'],m['trajectory']['events']))
                class_intervals = stage['class_intervals'][i]
                for name, intervals, confusion in zip(STAGES, class_intervals, stage['confusion'][i]):
                    flat = [x for metric in intervals for x in metric]
                    tables['classification'].append((role,key,arm,name,*flat,*confusion))
    for name,rows in tables.items():
        with filename(out,name,'csv').open('w',newline='',encoding='utf-8') as f:
            csv.writer(f,lineterminator='\n').writerows([['NA' if x is None else x for x in row] for row in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('score','out','roster','fit','base-fit'):
        p.add_argument('--'+k, type=Path, required=True)
    for k in ('score-sha256','roster-sha256','fit-sha256'):
        p.add_argument('--'+k,required=True)
    a = p.parse_args()
    doc = io.json_checked(a.score,a.score_sha256)
    roster = io.json_checked(a.roster,a.roster_sha256)
    fit = io.json_checked(a.fit/'fit.json',a.fit_sha256)
    require(doc['protocol_sha256'] == roster['protocol_sha256'] == fit['binding']['protocol_sha256'] == score.cohort.protocol(),
            'pinned study inputs')
    a.out.mkdir(parents=True,exist_ok=True)
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,
                                'axes.spines.right':False,'pdf.compression':6})
    import os
    os.environ['SOURCE_DATE_EPOCH'] = '1796083200'
    c = doc['cohorts']
    pairing_table(c,a.out)
    stage_tables(c,a.out)
    detail_tables(c,a.out)
    supplement_tables(c,a.out)
    macro_file(c,roster,fit,a.out)
    show_forest(c,a.out)
    plot_controls(c,a.out)
    plot_layout(a.out)
    plot_architecture(a.out)
    traces = loss_plot(a.fit,fit,a.base_fit,a.out)
    temporal_plots(c,a.out)
    write_csvs(c,traces,a.out)
    print('Wrote matched cohort tables, figures, and data CSVs.', flush=True)


if __name__ == '__main__':
    main()
