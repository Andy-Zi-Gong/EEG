"""Recount the original comparisons and the new revision predictions on physical timelines."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_mgh_primary_replay as grids
from scripts import sit_bspc_reviewer2_replay as hmc
from scripts import sit_bspc_round3_core as past_core
from scripts import sit_bspc_round3_counts as previous
from scripts import sit_bspc_round4_core as core
from scripts import sit_bspc_round4_source as source

io, require = previous.io, previous.require
R3 = dict(discovery='6288c41be4940f8b68301fd43de67486ff17e2d57a19ca5bfdb1bc3a7fb27ce9',
          holdout='2b954e2c7310370f7a1fac229b923f23bc3ce0f84cc498703a5b65d4be47b4e9')
ORIGINAL = ('CNN near','CNN displaced','GRU near','GRU displaced','Current','Vote')
REVISION = ('CNN near','CNN intermediate','CNN displaced','CNN far','Frozen near','Frozen intermediate',
            'Frozen displaced','Frozen far','Attention near','Attention displaced','Frozen near head displaced test',
            'Frozen displaced head near test')
ARM_LAGS = (0,1,2,3,0,1,2,3,0,2,2,0)
PAIRINGS = ((0,1),(2,3))


def digest(path):
    return io.file_sha(Path(path))


def old_views(axis, labels, models):
    switch, anchors, outcomes = core.switch_counts(axis, labels, models)
    e, b = core.boundaries(axis,labels,models)
    return dict(stage=core.stage_counts(axis,labels,models), switch=switch, edges=e, matches=b), anchors, outcomes


def timing(axis, labels, models, anchors):
    t,a,b,*_ = anchors
    use, ix = past_core.anchored_windows(axis,labels,t,(-2,-1,0,1,2,3))
    k = past_core.first_outcomes(models[...,ix],a[use,None],b[use,None])
    trajectory = np.stack([(k==j).sum(axis=-2) for j in range(3)],axis=-1).astype(np.int32)
    sustained, rows = past_core.anchored_windows(axis,labels,t,(0,1,2),sustained=True)
    wait = past_core.time_to_correct(models[...,rows],b[sustained])
    return trajectory, core.count_codes(wait,4)


def legacy_one(name, stamp, root, raw, sums):
    a = previous.load_row(root,name,stamp)
    labels, audit = previous.get_labels(raw,name,stamp,sums)
    ids, axis = a['ids'], a['axis']
    extended = grids.grid(ids,core.COMMON)
    natural = [grids.grid(ids,lag) for lag in core.LAGS]
    vote, _ = past_core.smoothing(a['probability'],core.physical_positions(ids,axis,core.LAGS[0]))
    cur = a['probability'][:, np.searchsorted(ids,axis)].argmax(axis=-1).astype(np.uint8)
    models = np.concatenate((a['hmc_cnn'],a['hmc_gru'],cur[None],vote[None]),axis=0)
    vals, anchors, _ = old_views(axis,labels,models)
    vals['persist'] = np.stack([core.persistence(axis,labels,models,pair,anchors) for pair in PAIRINGS])
    vals['trajectory'], vals['wait'] = timing(axis,labels,models[:4],anchors)
    subset = models[..., np.searchsorted(axis,extended)]
    vals['on_nine_stage'] = core.stage_counts(extended,labels,subset)
    vals['on_nine_edges'] = core.edges(extended,labels,subset)[0]
    vals['on_nine_switch'] = core.switch_counts(extended,labels,subset)[0]
    smoothed = core.dense_smoother(a['probability'],ids,axis)
    vals['smoothing_stage'] = core.stage_counts(axis,labels,smoothed)
    vals['smoothing_edges'] = core.edges(axis,labels,smoothed)[0]
    vals['qc_stage'], vals['qc_switch'] = core.coverage(ids,axis,extended,labels,natural)
    vals['short_old_paths'] = core.short_histories(labels,anchors)
    # The public alignment summary is cross-checked against the archived QC receipt.
    return vals, dict(name=name, audit=audit)


def hmc_one(name, clock, stamp, folder, raw, sums):
    require(clock['record'] == stamp['record'] == name and clock['n_full']==stamp['n_full'], 'HMC time grid')
    psg='recordings/'+name+'.edf'
    e,t = hmc.hmc.files_for(psg)[1:]
    require(sums[psg] == clock['signal_sha256'] == stamp['source_sha256'],'HMC waveform hash in seal')
    paths = [hmc.hmc.fetch(raw,k,sums[k]) for k in (e,t)]
    labels = hmc.hmc_reference((raw/e).read_bytes(),(raw/t).read_bytes(),datetime.fromisoformat(clock['start']),clock['n_full'])
    a = hmc.arrays(folder,name,stamp['artifact']['sha256'])
    ids, axis, p = hmc.common_hmc(a, len(labels))
    require(len(ids)==clock['waveform_valid'] and len(paths)==2,'unchanged HMC common support')
    vals, anchors, _ = old_views(axis,labels,p)
    vals['persist'] = core.persistence(axis,labels,p,(1,2),anchors)[None]
    vals['trajectory'], vals['wait'] = timing(axis,labels,p[[1,2]],anchors)
    return vals, dict(name=name, reference_sha256={e:sums[e],t:sums[t]})


def revision_one(name, stamp, root, prior_stamp, prior_root, raw, sums):
    a = previous.load_row(prior_root,name,prior_stamp)
    labels, audit = previous.get_labels(raw,name,prior_stamp,sums)
    f = root/(name+'.npz')
    require(io.file_sha(f)==stamp['sha256'],'immutable revision prediction')
    with np.load(f,allow_pickle=False) as q:
        ids, old_axis, axis, features = (q[k] for k in ('ids','old_axis','axis','features'))
        p = q['predictions']
        require(np.array_equal(ids,a['ids']) and np.array_equal(old_axis,a['axis']) and
                np.array_equal(axis,grids.grid(ids,core.COMMON)) and features.shape==(len(old_axis),12) and
                np.isfinite(features).all() and p.shape==(len(REVISION),len(source.SEEDS),len(axis)) and
                p.dtype==np.uint8 and (p<5).all(), 'complete matched predictions and aligned features')
        vals, anchors, outcomes = old_views(axis,labels,p)
        vals['persist'] = np.stack([core.persistence(axis,labels,p,pair,anchors) for pair in ((0,2),(4,6),(8,9))])
        vals['trajectory'], vals['wait'] = timing(axis,labels,p[[0,2,4,6,8,9]],anchors)
        # Natural-support results are operational coverage summaries with different eligible samples.
        z, edge, sw = [], [], []
        for i,j in enumerate(ARM_LAGS[:10]):
            domain = grids.grid(ids,core.LAGS[j])
            r = q[f'natural_{i}'][None]
            require(r.shape==(1,len(source.SEEDS),len(domain)) and r.dtype==np.uint8 and (r<5).all() and
                    np.array_equal(r[0][:,np.searchsorted(domain,axis)],p[i]), 'consistent natural predictions')
            z.append(core.stage_counts(domain,labels,r)[0])
            edge.append(core.edges(domain,labels,r)[0][0])
            sw.append(core.switch_counts(domain,labels,r)[0][0].sum(axis=(1,2,3)))
        vals.update(natural_stage=np.stack(z),natural_edges=np.stack(edge),natural_switch=np.stack(sw))
    original_models = a['hmc_cnn']
    _, old_anchors, kinds = core.switch_counts(old_axis,labels,original_models)
    vals['signal'] = core.spectral_moments(features[np.searchsorted(old_axis,old_anchors[0])],old_anchors,kinds,(0,1))
    return vals, dict(name=name,audit=audit)


def build(args):
    start = perf_counter()
    kind, cohort = args.kind,args.cohort
    args.out.mkdir(parents=True,exist_ok=True)
    prefix = f'{kind}_{cohort}'
    require(not (args.out/(prefix+'.json')).exists(),'immutable counts receipt')
    if cohort=='hmc':
        require(kind=='legacy','HMC is a second target for the archived Sleep-EDF fits')
        folder = args.evidence/'original/hmc/prediction'
        clock = io.json_checked(args.evidence/'hmc_population/sealed.json',hmc.HMC_CLOCK)['rows']
        prior_pin = hmc.HMC_POPULATION
        seal = io.json_checked(folder/'sealed.json',prior_pin)
        names, sums = hmc.hmc_catalog(args.raw)
        jobs = [(Path(n).stem,c,s,folder,args.raw,sums) for n,c,s in zip(names,clock,seal['rows'])]
        require(len(jobs)==len(clock)==len(seal['rows'])==151,'full second target')
        fn = hmc_one
    else:
        _, sums, _, _ = io.catalog(args.raw,fetch=True)
        folder = args.evidence/'round3'/cohort
        prior_pin = R3[cohort]
        prior = io.json_checked(folder/'sealed.json',prior_pin)
        require(prior['binding']['role']==cohort and len(prior['rows'])==192,'all registered MGH recordings')
        # Verify every prediction before any reference is opened in this pass.
        for n,r in prior['rows'].items():
            require(digest(folder/(n+'.npz'))==r['sha256'],'signed prior prediction')
        if kind=='legacy':
            jobs = [(n,r,folder,args.raw,sums) for n,r in prior['rows'].items()]
            fn = legacy_one
        else:
            require(args.prediction is not None and args.prediction_sha256,'signed revision predictions')
            seal = io.json_checked(args.prediction/'sealed.json',args.prediction_sha256)
            require(seal['prior_sha256']==prior_pin and
                    seal['protocol_sha256']==source.plans()['protocol_sha256'] and set(seal['rows'])==set(prior['rows']),
                    'matching revision cohort and protocol')
            for n,r in seal['rows'].items():
                require(digest(args.prediction/(n+'.npz'))==r['sha256'],'signed revision prediction')
            jobs = [(n,seal['rows'][n],args.prediction,r,folder,args.raw,sums) for n,r in prior['rows'].items()]
            fn = revision_one
    tabs, stamps = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i in range(0,len(jobs),args.workers):
            for items,stamp in pool.map(lambda j: fn(*j),jobs[i:i+args.workers]):
                tabs.append(items)
                stamps.append(stamp)
            if len(tabs)%24<args.workers or len(tabs)==len(jobs):
                print(f'{prefix} {len(tabs)}/{len(jobs)} records, {perf_counter()-start:.1f} s',flush=True)
    counts = io.npz_atomic(args.out/(prefix+'.npz'),**{k:np.stack([v[k] for v in tabs]) for k in tabs[0]})
    pin = io.json_atomic(args.out/(prefix+'.json'),dict(kind=kind,cohort=cohort,counts_sha256=counts,prior_sha256=prior_pin,
        protocol_sha256=source.plans()['protocol_sha256'],prediction_sha256=args.prediction_sha256,rows=stamps,
        code_sha256={p.name:digest(p) for p in (Path(__file__),Path(core.__file__),Path(previous.__file__))}))
    print(f'{prefix.upper()}_COUNTS_SHA256='+pin,flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind',choices=('legacy','revision'),required=True)
    ap.add_argument('--cohort',choices=('discovery','holdout','hmc'),required=True)
    for p in ('raw','evidence','out','prediction'):
        ap.add_argument('--'+p,type=Path,required=p!='prediction')
    ap.add_argument('--prediction-sha256')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    require(1<=args.workers<=8,'bounded readers')
    build(args)
