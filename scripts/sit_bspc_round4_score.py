"""Estimate the BSPC revision contrasts with paired resampling of complete recordings."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_score as r3
from scripts import sit_bspc_round4_counts as data
from scripts import sit_bspc_round4_core as c
from scripts import sit_bspc_round4_source as source

BOOT = 10_000
BOOT_SEED = 20261219
COSTS = np.array((0,1,2,3,5,10))
DURATION_LABELS = tuple(c.RUNS)
STAGES = ('Wake','N1','N2','N3','REM')
METRICS = ('accuracy','ba','f1','f1_present','n1_f1','kappa')
SIGNALS = tuple([f'log_{i}' for i in range(5)]+[f'rel_{i}' for i in range(5)]+['hellinger','cosine'])
SYM = np.array((-60,-30,0,30,60))


def bootstrap(n):
    rng = np.random.default_rng(BOOT_SEED)
    return rng.multinomial(n,np.full(n,1/n),size=BOOT).astype(float)


def draws(values,weights):
    flat = values.reshape(len(values),-1)
    finite = np.isfinite(flat)
    v = np.where(finite,flat,0)
    center = c.divide(v.sum(axis=0),finite.sum(axis=0))
    sampled = c.divide(weights@v,weights@finite.astype(float))
    return center.reshape(values.shape[1:]),sampled.reshape(len(weights),*values.shape[1:])


def summarize(center, samples):
    shape = np.asarray(center).shape
    x = samples.reshape(len(samples),-1)
    estimate = np.full((x.shape[1],3),np.nan)
    estimate[:,0] = np.asarray(center).ravel()
    use = np.isfinite(x).any(axis=0)
    if use.any():
        estimate[use,1:] = np.nanpercentile(x[:,use],[2.5,97.5],axis=0).T
    return estimate.reshape(*shape,3)


def average_seed(a):
    finite = np.isfinite(a)
    return c.divide(np.where(finite,a,0.).sum(axis=2),finite.sum(axis=2))


def summarize_record(values,w):
    return summarize(*draws(values,w))


def differences(values, first, second, w):
    return summarize_record(values[:,first]-values[:,second],w)


def stage_values(matrix):
    n = matrix.sum(axis=-1)
    p = matrix.sum(axis=-2)
    hit = np.diagonal(matrix,axis1=-2,axis2=-1)
    f1 = c.divide(2*hit,n+p)
    accuracy = c.divide(hit.sum(axis=-1),n.sum(axis=-1))
    recalls = c.divide(hit,n)
    ba = c.divide(np.nansum(recalls,axis=-1),(n>0).sum(axis=-1))
    fixed = np.nan_to_num(f1).mean(axis=-1)
    present = c.divide(np.where(n>0,f1,0.).sum(axis=-1),(n>0).sum(axis=-1))
    total = n.sum(axis=-1)
    fixed = np.where(total>0,fixed,np.nan)
    chance = c.divide((n*p).sum(axis=-1),total**2)
    kappa = c.divide(accuracy-chance,1.-chance)
    return 100*np.stack((accuracy,ba,fixed,present,f1[...,1],kappa),axis=-1)


def edge_values(counts):
    stable, false, true, miss, _ = np.moveaxis(counts,-1,0)
    return 100*np.stack((c.divide(false,stable),c.divide(miss,true)),axis=-1)


def first_values(counts):
    return 100*c.divide(counts,counts.sum(axis=-1,keepdims=True))


def absolute_tabs(t,w):
    stages = average_seed(stage_values(t['stage']))
    edges = average_seed(edge_values(t['edges']))
    first = average_seed(first_values(t['switch'].sum(axis=(3,4,5))))
    return stages,edges,first,dict(stage=summarize_record(stages,w),edges=summarize_record(edges,w),
        first=summarize_record(first,w), stage_counts=t['stage'][:,0,0].sum(axis=(0,2)),
        true_edges=t['edges'][:,0,0].sum(axis=0)[[0,2]], switches=int(t['switch'][:,0,0].sum()))


def exact_run(counts,pair,w):
    # [record, arm, seed, run, direction, displaced composition, outcome]
    p = counts[:,pair]
    all_groups = p.sum(axis=(4,5))
    same_stage = p[...,0,:].sum(axis=4)
    per_run = []
    for x in (all_groups,same_stage):
        rates = first_values(x)[...,1]
        di = (rates[:,0]-rates[:,1]).mean(axis=1)
        events = x[:,0,0].sum(axis=-1)
        per_run.append(dict(events=events.sum(axis=0),records=(events>0).sum(axis=0),contrast=summarize_record(di,w)))
    comp = p[:,0,0].sum(axis=(0,2,4))
    # Compare exact 2-3 vs observed >=7; keep only record-direction cells with both old--old groups.
    a = p.sum(axis=5)
    oo = p[...,0,:]
    indices = ((0,1),(5,))
    def get(x):
        return [x[:,:,:,list(r)].sum(axis=3) for r in indices]
    combos = [get(x) for x in (a,oo)]
    nall, no = [[g[:,0,0].sum(axis=-1) for g in groups] for groups in combos]
    retained = (no[0]>0)&(no[1]>0)
    frozen_weights = np.where(retained,np.minimum(*nall),0)
    total = frozen_weights.sum(axis=1)
    within = []
    reports = []
    for groups,ns in zip(combos,(nall,no)):
        short,long = [(first_values(g)[:,0,...,1]-first_values(g)[:,1,...,1]) for g in groups]
        # A supported direction has both summaries in every armed fit.
        k = np.where(retained[:,None,:],long-short,0.)
        values = c.divide((k*frozen_weights[:,None,:]).sum(axis=-1),total[:,None])
        center = values.mean(axis=1)
        within.append(center)
        reports.append(dict(short=int(ns[0][retained].sum()),long=int(ns[1][retained].sum()),
                            contrast=summarize_record(center,w)))
    return dict(all=per_run[0],old_old=per_run[1],by_composition=comp,
                fixed_weights=dict(records=int((total>0).sum()),pairs=int(retained.sum()),weight=int(total.sum()),
                    unrestricted=reports[0],old_old=reports[1],change=summarize_record(within[1]-within[0],w)))


def duration_moderation(counts,pair,w):
    # The revision recodes every left-censored run separately (including long ones).
    z = counts[:,pair].sum(axis=5)
    shorter = z[:,:,:,:5].sum(axis=3)
    longer = z[:,:,:,5]
    n_short,n_long = [v[:,0,0].sum(axis=-1) for v in (shorter,longer)]
    weights = np.minimum(n_short,n_long)
    s,l = [first_values(x)[...,1] for x in (shorter,longer)]
    d = (l[:,0]-l[:,1])-(s[:,0]-s[:,1])
    per_seed = c.divide((np.where(weights[:,None,:]>0,d,0.)*weights[:,None,:]).sum(axis=-1),
                        weights.sum(axis=-1)[:,None])
    result = per_seed.mean(axis=1)
    return dict(records=int(np.isfinite(result).sum()),direction_pairs=int((weights>0).sum()),
                contrast=summarize_record(result,w),by_seed=np.nanmean(per_seed,axis=0))


def boundary_tables(counts,matches,w,pairs):
    n = matches.sum(axis=-1)
    pred = counts[...,4,None,None,None]
    ref = counts[...,2,None,None,None]
    scores = 100*np.stack((c.divide(n,pred),c.divide(n,ref),c.divide(2*n,pred+ref)),axis=-1)
    averages = average_seed(scores)
    levels = summarize_record(averages,w)
    contrasts = [summarize_record(averages[:,a]-averages[:,b],w) for a,b in pairs]
    offsets = matches.sum(axis=2)
    flat = offsets.reshape(len(offsets),-1)
    bins = (w@flat).reshape(len(w),*offsets.shape[1:])
    pooled = offsets.sum(axis=0)
    def timing(h):
        n = h.sum(axis=-1)
        middle = np.cumsum(h,axis=-1)
        low = (middle>=(n[...,None]+1)//2).argmax(axis=-1)
        high = (middle>=(n[...,None]+2)//2).argmax(axis=-1)
        median = np.where(n>0,(SYM[low]+SYM[high])/2,np.nan)
        return np.stack((c.divide(h@SYM,n),median),axis=-1)
    return dict(scores=levels,contrasts=contrasts,pooled_seed_summed_counts=pooled,
                mean_median_s=summarize(timing(pooled),timing(bins)),
                bootstrap_95_marginal=True,
                support_by_arm=dict(predictions=counts[...,4].sum(axis=(0,2)),reference=counts[...,2].sum(axis=(0,2)),
                                    precision_psgs=(counts[...,4]>0).any(axis=2).sum(axis=0),
                                    recall_psgs=(counts[...,2]>0).any(axis=2).sum(axis=0)))


def persist_values(tab,w):
    size, old, new, eligible = np.moveaxis(tab,-1,0)
    per_seed = 100*c.divide(old,size)
    diff = per_seed[...,0]-per_seed[...,1]
    return dict(support=size[...,0].sum(axis=0), eligible=eligible[...,0].sum(axis=0),
                old=summarize_record(average_seed(per_seed),w),
                new=summarize_record(average_seed(100*c.divide(new,size)),w),
                contrast=summarize_record(average_seed(diff),w))


def interpolated(curve,target,x=0):
    """First crossing of fixed alpha grid, including endpoints. No extrapolation."""
    vv = curve[...,x]-target[...,None,x]
    valid = np.isfinite(vv)
    hit = valid[...,:-1]&valid[...,1:]&((vv[...,:-1]*vv[...,1:])<=0)
    ok = hit.any(axis=-1)
    index = hit.argmax(axis=-1)
    before = np.take_along_axis(curve,index[...,None,None],axis=-2)[...,0,:]
    after = np.take_along_axis(curve,(index+1)[...,None,None],axis=-2)[...,0,:]
    delta = after[...,x]-before[...,x]
    frac = np.divide(target[...,x]-before[...,x],delta,out=np.zeros_like(delta),where=delta!=0)
    estimate = before+(after-before)*frac[...,None]
    return np.where(ok[...,None],estimate,np.nan),np.where(ok,index,-1),np.where(ok,frac,np.nan)


def empirical_frontier(values):
    keep = []
    oriented = values*np.array((1.,1.,-1.))
    for i,y in enumerate(oriented):
        dom = np.all(oriented<=y,axis=-1)&np.any(oriented<y,axis=-1)
        if np.isfinite(y).all() and not dom.any():
            keep.append(i)
    return keep


def smoother(stages,edges,t,w,external):
    smooth = np.concatenate((average_seed(edge_values(t['smoothing_edges'])),
                             average_seed(stage_values(t['smoothing_stage']))[...,1:2]),axis=-1)
    wave = np.concatenate((edges[:,:4],stages[:,:4,1:2]),axis=-1)
    targets, draws_targets = draws(wave,w)
    fixed_grid, draws_grid = draws(smooth,w)
    out = dict(metric_order=['false_cut','exact_miss','ba'],wave=summarize(targets,draws_targets),
               grid=summarize(fixed_grid,draws_grid),
               three_objective_nondominated=empirical_frontier(np.concatenate((fixed_grid,targets),axis=0)),matches=[])
    # Joint 95% ellipse in the display axes, conditional on the same fitted models.
    out['wave_covariance'] = [np.cov(x.T) for x in np.moveaxis(draws_targets,1,0)]
    out['grid_covariance'] = [np.cov(x.T) for x in np.moveaxis(draws_grid,1,0)]
    for i,target in enumerate(targets):
        arm=[]
        for axis in (0,1):
            fitted,index,fraction = interpolated(fixed_grid,target,axis)
            matched,_,_ = interpolated(draws_grid,draws_targets[:,i],axis)
            contrast = target-fitted
            sampled = draws_targets[:,i]-matched
            row = dict(index=int(index),fraction=float(fraction),alpha=(float(index)+float(fraction))/50,
                       match=fitted,wave_minus_smooth=summarize(contrast,sampled),
                       bootstrap_matched=float(np.isfinite(matched[:,axis]).mean()))
            if external is not None:
                defined = external[i][axis]
                lo,mix = defined['index'],defined['fraction']
                if lo>=0:
                    sm = (1-mix)*fixed_grid[lo]+mix*fixed_grid[lo+1]
                    sm_draw = (1-mix)*draws_grid[:,lo]+mix*draws_grid[:,lo+1]
                    row['transported'] = dict(index=lo,fraction=mix,alpha=(lo+mix)/50,
                        match=sm,wave_minus_smooth=summarize(target-sm,draws_targets[:,i]-sm_draw))
            arm.append(row)
        out['matches'].append(arm)
    return out


def cost_analysis(edges,w,pair):
    a,b = pair
    errors = edges[...,[1,3]].mean(axis=2)
    difference = errors[:,a]-errors[:,b]
    values = difference[:,0,None]+difference[:,1,None]*COSTS
    pt, sample = draws(difference,w)
    ratio = c.divide(-pt[0],pt[1])
    boot_ratio = c.divide(-sample[:,0],sample[:,1])
    return dict(ratios=COSTS,difference_counts=summarize(pt,sample),cost_per_record=summarize_record(values,w),
                break_even_ratio=summarize(ratio,boot_ratio),ratio_defined_bootstrap=float(np.isfinite(boot_ratio).mean()))


def signal_stats(t,w):
    def calc(a):
        n,s,x,xy = np.moveaxis(a,-2,0)
        return c.divide(s,n),100*c.divide(xy,x)
    out = {}
    for d in (None,*c.DIRECTIONS):
        m = t.sum(axis=1) if d is None else t[:,d]
        flat = m.reshape(len(m),-1)
        sampled = (w@flat).reshape(len(w),*m.shape[1:])
        center, slope = calc(m.sum(axis=0))
        dcenter, dslope = calc(sampled)
        out['all' if d is None else str(d)] = dict(events=int(m[:,0,0].sum()),distance=summarize(center,dcenter),
                                                  slope_pp_per_unit=summarize(slope,dslope))
    return out


def load(root,name):
    meta = data.io.json_checked(root/(name+'.json'))
    data.require(data.io.file_sha(root/(name+'.npz'))==meta['counts_sha256'] and
                 meta['protocol_sha256']==source.plans()['protocol_sha256'],'checked recording-level counts')
    with np.load(root/(name+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in z},meta


def compare(t,w,pairs):
    s,e,f,result = absolute_tabs(t,w)
    result['paired'] = [dict(stage=differences(s,a,b,w),edges=differences(e,a,b,w),first=differences(f,a,b,w),
                             first_by_seed=np.nanmean(first_values(t['switch'].sum(axis=(3,4,5)))[:,a]-
                                                      first_values(t['switch'].sum(axis=(3,4,5)))[:,b],axis=0),
                             duration=duration_moderation(t['switch'],(a,b),w)) for a,b in pairs]
    result['boundary'] = boundary_tables(t['edges'],t['matches'],w,pairs)
    pooled = t['stage'].sum(axis=(0,2))
    correct = np.diagonal(pooled,axis1=-2,axis2=-1)
    reference, predicted = pooled.sum(axis=-1), pooled.sum(axis=-2)
    result['pooled_staging'] = dict(confusion=pooled, metrics=100*np.stack((
        c.divide(correct,predicted), c.divide(correct,reference),
        c.divide(2*correct,reference+predicted)),axis=-1))
    result['persistence'] = persist_values(t['persist'],w)
    traj = first_values(t['trajectory'])
    result['trajectory'] = summarize_record(average_seed(traj),w)
    if 'wait' in t:
        result['sustained'] = dict(events=int(t['wait'][:,0,0].sum()),
                                  levels=summarize_record(average_seed(first_values(t['wait'])),w))
    return s,e,result


def run(root,out,legacy_only):
    result = dict(protocol=source.plans(),bootstrap=BOOT,seed=BOOT_SEED,cohorts={})
    old_smoother = None
    for cohort in ('discovery','holdout','hmc'):
        t,meta = load(root,'legacy_'+cohort)
        w = bootstrap(len(t['edges']))
        pairs = ((1,2),) if cohort=='hmc' else data.PAIRINGS
        s,e,stats = compare(t,w,pairs)
        stats['counts_sha256'] = meta['counts_sha256']
        stats['exact_run'] = [exact_run(t['switch'],pair,w) for pair in pairs]
        stats['cost'] = [cost_analysis(t['edges'],w,pair) for pair in pairs]
        role = dict(legacy=stats)
        result['cohorts'][cohort] = role
        if cohort=='hmc':
            continue
        dense = smoother(s,e,t,w,old_smoother)
        if cohort=='discovery':
            old_smoother = dense['matches']
        stats['smoother'] = dense
        stats['nine_grid_pair'] = dict(
            duration=[duration_moderation(t['on_nine_switch'],p,w) for p in pairs],
            stage=[differences(average_seed(stage_values(t['on_nine_stage'])),a,b,w) for a,b in pairs],
            edges=[differences(average_seed(edge_values(t['on_nine_edges'])),a,b,w) for a,b in pairs],
            first=[differences(average_seed(first_values(t['on_nine_switch'].sum(axis=(3,4,5)))),a,b,w) for a,b in pairs],
            first_events=int(t['on_nine_switch'][:,0,0].sum()))
        stats['support'] = dict(stages=t['qc_stage'].sum(axis=0),switches=t['qc_switch'].sum(axis=0),
                                short_old_old_paths=t['short_old_paths'].sum(axis=0))
        audits = [x['audit'] for x in meta['rows']]
        stats['annotation_audit'] = dict(records=len(audits), excluded=sum('exclusion' in a for a in audits),
             **{k:sum(a.get(k,0) for a in audits) for k in ('unaligned_disagreement_samples',
               'post_onset_disagreement_samples','trailing_samples','fully_scored','partly_scored','no_known_samples')})
        if legacy_only:
            continue
        tt,meta = load(root,'revision_'+cohort)
        require = data.require
        require([x['name'] for x in meta['rows']]==[x['name'] for x in load(root,'legacy_'+cohort)[1]['rows']],
                'identical record order between original and new counts')
        # Paired adjacent step, complete spread, both families, attention, and fixed-head crossover.
        combos = ((0,1),(1,2),(2,3),(0,2),(0,3),(4,5),(5,6),(6,7),(4,6),(4,7),(8,9),(4,10),(11,6))
        fitted_stage,_,q = compare(tt,w,combos)
        reference_stage = average_seed(stage_values(t['on_nine_stage']))
        q['attention_vs_original_cnn'] = summarize_record(fitted_stage[:,[8,9]]-reference_stage[:,:2],w)
        q['pair_index'] = combos
        q['counts_sha256'] = meta['counts_sha256']
        q['signal'] = signal_stats(tt['signal'],w)
        q['natural'] = dict(stage=summarize_record(average_seed(stage_values(tt['natural_stage'])),w),
             edges=summarize_record(average_seed(edge_values(tt['natural_edges'])),w),
             first=summarize_record(average_seed(first_values(tt['natural_switch'])),w),
             cells=tt['natural_stage'][:,:,0].sum(axis=(0,2,3)),switches=tt['natural_switch'][:,:,0].sum(axis=(0,2)))
        role['revision'] = q
    out.parent.mkdir(parents=True,exist_ok=True)
    print('SCORE_SHA256='+data.io.json_atomic(out,r3.finite(result)),flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--counts',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--legacy-only',action='store_true')
    args=ap.parse_args()
    run(args.counts,args.out,args.legacy_only)
