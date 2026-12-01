"""Apply source-only revision fits and capture waveform features on the signed MGH grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts import sit_bspc_round3_counts as prev
from scripts import sit_bspc_round3_predict as original
from scripts import sit_bspc_round4_core as core
from scripts import sit_bspc_round4_counts as counts
from scripts import sit_bspc_round4_fit as fit
from scripts import sit_bspc_round4_source as source
from scripts import sit_bspc_window_factorial as gpu

io, require = source.io, source.require


def waves_from_release(name, stamp, args, checksums, cache):
    h, s, _, _ = io.keys(name)
    header = io.read_header(io.signed_object(args.raw,h,checksums[h]),name)
    require(header == stamp['header'],'same MGH header and epoch clock')
    if 'reason' in header:
        return np.empty((0,3000),dtype=np.float32),np.empty(0,dtype=np.int64)
    if cache is not None:
        record = cache[name]
        key = args.discovery_cache/(name+'.npz')
        require(record['header']==header and record['mat_sha256']==checksums[s] and record['hea_sha256']==checksums[h] and
                io.file_sha(key)==record['npz_sha256'],'signed isolated discovery waveform cache')
        with np.load(key,allow_pickle=False) as archive:
            return archive['waves'],archive['ids']
    require((args.raw/s).is_file(), 'acquire the signed MGH waveform before inference')
    path = io.signed_object(args.raw,s,checksums[s],24+2*header['width']*header['n_samples'])
    return io.waveform_grid(io.decode_signal(path,header),header['gain'],header['baseline'])


@torch.inference_mode()
def cached_calls(model, z, positions):
    if not len(positions):
        return np.empty(0,dtype=np.uint8)
    idx = torch.as_tensor(positions,dtype=torch.long,device=z.device)
    with torch.cuda.amp.autocast():
        return torch.cat([model.temporal(z[ix]).argmax(dim=-1).to(torch.uint8) for ix in idx.split(2048)]).cpu().numpy()


@torch.inference_mode()
def enc(model,bank):
    if not len(bank):
        return torch.empty((0,64),dtype=torch.float16,device=bank.device)
    with torch.cuda.amp.autocast():
        return torch.cat([model.encode(x) for x in bank.split(512)])


def single(args,name,stamp,waves,ids,prior,device,models,currents,mean,std):
    assert np.array_equal(ids,prior['ids']) and len(waves)==len(ids)
    axis = counts.grids.grid(ids,core.COMMON)
    domains = [counts.grids.grid(ids,lags) for lags in core.LAGS]
    positions = [core.physical_positions(ids,x,l) for x,l in zip(domains,core.LAGS)]
    inside = [np.searchsorted(x,axis) for x in domains]
    wave = fit.cnn.waveform_bank(waves,fit.RMS,device)
    features = fit.spectral_bank(waves)
    spectral = torch.as_tensor(np.clip((features-mean)/std,-12,12),dtype=torch.float16,device=device)
    all_calls, natural, cos = [], [[] for _ in counts.REVISION[:10]], []
    configs = [(f,a,a) for f,arms in fit.FAMILIES.items() for a in arms]
    configs.extend([('frozen',0,2),('frozen',2,0)])
    for s in source.SEEDS:
        layer = fit.convolution_features(currents[s],wave)
        emb = fit.current_features(currents[s],layer)
        cos.append(F.normalize(emb.float(),p=2,dim=1,eps=1e-12).cpu().numpy())
        matched = []
        for i,(family,trained,test) in enumerate(configs):
            model = models[f'{family}_{trained}_{s}']
            bank = {'cnn':layer,'frozen':emb,'attention':spectral}[family]
            z = enc(model,bank)
            forecast = cached_calls(model,z,positions[test])
            matched.append(forecast[inside[test]])
            if i < len(natural):
                natural[i].append(forecast)
        all_calls.append(np.stack(matched))
    power = core.spectral_power(waves)
    distance = core.distance_features(ids,power,np.stack(cos),prior['axis']).astype(np.float32)
    values = {f'natural_{i}':np.stack(x) for i,x in enumerate(natural)}
    p = np.stack(all_calls,axis=1)
    require(p.shape==(len(counts.REVISION),4,len(axis)) and np.isfinite(distance).all(),'complete revision tensors')
    return dict(ids=ids,old_axis=prior['axis'],axis=axis,predictions=p,features=distance,**values)


def run(args):
    start = perf_counter()
    prior_dir = args.evidence/'round3'/args.cohort
    pin = counts.R3[args.cohort]
    prior = io.json_checked(prior_dir/'sealed.json',pin)
    _, sums, _, _ = io.catalog(args.raw,fetch=True)
    cache = None
    if args.discovery_cache:
        require(args.cohort=='discovery','cache role')
        _, all_rows, _ = original.discovery_rows(args.evidence)
        cache = {r['record']:r for r in all_rows}
    fit_doc, stamps = fit.checked_models(args.fit,args.fit_sha256)
    with np.load(args.fit/'spectral_scale.npz',allow_pickle=False) as npz:
        mean,std = npz['mean'],npz['std']
    require(mean.shape==std.shape==(fit.FEATURES,) and np.isfinite(mean).all() and (std>0).all(),'source spectral scaling')
    device = gpu.configure_device()
    models = {name:original.load_model(lambda: fit.factory(name.split('_')[0]),args.fit/(name+'.npz'),device)
              for name in stamps}
    current_dir = args.evidence/'round3/fits'
    fit.prior.validate(current_dir,fit.PRIOR_FIT)
    currents = {s:original.load_model(fit.cnn.CausalCNN,current_dir/f'CNN_current_{s}.npz',device) for s in source.SEEDS}
    args.out.mkdir(parents=True,exist_ok=True)
    require(not (args.out/'sealed.json').exists(),'immutable completed prediction seal')
    binding = dict(source.plans(),prior_sha256=pin,fit_sha256=args.fit_sha256,cohort=args.cohort,
                   target_previously_analyzed=True,target_reference_reads_this_command=0,target_optimization_updates=0,
                   code_sha256={p.name:io.file_sha(p) for p in (Path(__file__),Path(core.__file__),Path(fit.__file__))},
                   torch=str(torch.__version__),gpu=torch.cuda.get_device_name(device),arms=list(counts.REVISION))
    rows = {}
    todo = list(prior['rows'].items())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i in range(0,len(todo),args.workers):
            jobs = []
            for name,stamp in todo[i:i+args.workers]:
                path = args.out/(name+'.json')
                data = args.out/(name+'.npz')
                if path.exists():
                    info = io.json_checked(path)
                    require(info['binding']==binding and info['sha256']==io.file_sha(data),'exact prediction resume')
                    rows[name] = info
                else:
                    task = pool.submit(waves_from_release,name,stamp,args,sums,cache)
                    jobs.append((name,stamp,path,data,task))
            for name,stamp,path,data,task in jobs:
                waves,ids = task.result()
                old = prev.load_row(prior_dir,name,stamp)
                values = single(args,name,stamp,waves,ids,old,device,models,currents,mean,std)
                row = dict(binding=binding,sha256=io.npz_atomic(data,**values),n_waves=len(ids),n_common=len(values['axis']))
                io.json_atomic(path,row)
                rows[name] = row
            if len(rows)%16<args.workers or len(rows)==len(todo):
                print(f'{args.cohort}: {len(rows)}/{len(todo)} predictions; {perf_counter()-start:.1f} s',flush=True)
    label = dict(binding,rows={n:{k:v for k,v in rows[n].items() if k!='binding'} for n,_ in todo},
                 sealed_utc=datetime.now(timezone.utc).isoformat(),elapsed_s=perf_counter()-start)
    print('PREDICTION_SHA256='+io.json_atomic(args.out/'sealed.json',label),flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for p in ('raw','evidence','fit','out','discovery-cache'):
        ap.add_argument('--'+p,type=Path,required=p!='discovery-cache')
    ap.add_argument('--cohort',choices=('discovery','holdout'),required=True)
    ap.add_argument('--fit-sha256',required=True)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    require(1<=args.workers<=6,'bounded waveform reads')
    run(args)
