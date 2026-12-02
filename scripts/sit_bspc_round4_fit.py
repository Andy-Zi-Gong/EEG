"""Matched HMC projection transfer, frozen local encoders and spectral attention."""
import argparse
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import fft
import torch
from torch import nn
from torch.nn import functional as F

from scripts import sit_bspc_causal_cnn_model as cnn
from scripts import sit_bspc_round3_fit as prior
from scripts import sit_bspc_round3_predict as predict
from scripts import sit_bspc_round4_source as source
from scripts import sit_bspc_window_factorial as gpu

io, require = source.io, source.require
PRIOR_FIT = '8dea8695542b1496e7cbabe357f9757201473005b7be33e6499397d871a3838c'
RMS = 34.17661782331563
FAMILIES = {'cnn': range(4), 'frozen': range(4), 'attention': (0, 2)}
AMENDMENT = Path('decisions/SIT_BSPC_round4_compute_addendum_20261201.md')
SPECTRAL_EDGES = (.5,2,4,6,8,10,12,14,16,20,30,45)
SHORT_WINDOWS, FEATURES = 15, 26


def spectral_bank(waves):
    """One feature vector per non-overlapping 2-s window within each physical cell."""
    output = np.empty((len(waves),SHORT_WINDOWS,FEATURES),dtype=np.float32)
    f = fft.rfftfreq(200,.01)
    taper = np.hanning(201)[:-1].astype(np.float32)
    for start in range(0,len(waves),256):
        cells = np.asarray(waves[start:start+256],dtype=np.float32).reshape(-1,SHORT_WINDOWS,200)
        ac = cells-cells.mean(axis=-1,keepdims=True)
        sp = fft.rfft(ac*taper,axis=-1)
        psd = (sp.real**2+sp.imag**2)*(2/(100*np.square(taper).sum()))
        pow_abs = np.stack([.5*psd[..., (f>=a)&(f<b)].sum(axis=-1)+1e-8
                            for a,b in zip(SPECTRAL_EDGES,SPECTRAL_EDGES[1:])],axis=-1)
        pow_rel = pow_abs/pow_abs.sum(axis=-1,keepdims=True)
        rms = np.log1p(np.sqrt(np.mean(ac**2,axis=-1)))
        drms = np.log1p(np.sqrt(np.mean(np.diff(ac,axis=-1)**2,axis=-1)))
        span = np.log1p(np.ptp(ac,axis=-1))
        zeros = ((ac[...,1:] >= 0) != (ac[...,:-1] >= 0)).mean(axis=-1)
        output[start:start+len(cells)] = np.concatenate((np.log10(pow_abs),np.log10(pow_rel),
                                                        np.stack((rms,drms,span,zeros),axis=-1)),axis=-1)
    require(np.isfinite(output).all(),'finite short-time EEG features')
    return output


class PoolFixed(nn.Module):
    def forward(self, x):
        return x.reshape(x.shape[0],x.shape[1],3,5).mean(dim=-1)


class CurrentQuery(nn.Module):
    def __init__(self):
        super().__init__()
        self.slot = nn.Parameter(torch.zeros(1,3,64))
        self.q = nn.Linear(64,64)
        self.kv = nn.Linear(64,128)
        self.mix = nn.Linear(64,64)
        self.norm = nn.LayerNorm(64)
        self.ff = nn.Sequential(nn.Linear(64,128), nn.GELU(), nn.Dropout(.1), nn.Linear(128,64))
        self.norm2 = nn.LayerNorm(64)
        self.classifier = nn.Linear(64,5)

    def forward(self, tokens):
        z = tokens+self.slot.to(dtype=tokens.dtype)
        count = z.shape[0]
        q = self.q(z[:, -1]).reshape(count,4,1,16)
        k, v = self.kv(z).reshape(count,3,2,4,16).permute(2,0,3,1,4).unbind(0)
        a = ((q @ k.transpose(-2,-1))*.25).float().softmax(dim=-1).to(q.dtype)
        x = self.norm(z[:, -1]+self.mix((a @ v).reshape(count,64)))
        return self.classifier(self.norm2(x+self.ff(x)))


class SpectralAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv1d(FEATURES, 48, 3, padding=1), nn.GELU(),
                                   nn.Conv1d(48,64,5,padding=2), nn.GELU(), PoolFixed(),
                                   nn.Flatten(), nn.Linear(192,64), nn.LayerNorm(64), nn.GELU(),nn.Dropout(.05))
        self.temporal = CurrentQuery()

    def encode(self, features):
        return self.local(features.transpose(1,2).contiguous())

    def forward(self, features, rows):
        return self.temporal(self.encode(features)[rows])


class Transfer(nn.Module):
    def __init__(self, frozen):
        super().__init__()
        base = cnn.CausalCNN()
        self.local = nn.Identity() if frozen else base.local[5:]
        self.temporal = base.temporal

    def encode(self, features):
        return self.local(features)

    def forward(self, features, rows):
        return self.temporal(self.encode(features)[rows])


def factory(family):
    return SpectralAttention() if family == 'attention' else Transfer(family == 'frozen')


@torch.no_grad()
def convolution_features(model, bank):
    with torch.cuda.amp.autocast():
        blocks = model.local[:5]
        return (torch.cat([blocks(x.float()[:,None,None,:].contiguous(memory_format=torch.channels_last))
                           for x in bank.split(cnn.BATCH)]) if len(bank) else
                torch.empty((0,3200),dtype=torch.float16,device=bank.device))


@torch.no_grad()
def current_features(model, features):
    with torch.cuda.amp.autocast():
        tail = model.local[5:]
        return torch.cat([tail(x) for x in features.split(cnn.BATCH)]) if len(features) else features[:,:64]


def fit_one(family, model_seed, bank, windows, labels, current, progress):
    device = bank.device
    torch.manual_seed(model_seed)
    rng = np.random.default_rng(model_seed)
    model = factory(family).to(device).train()
    if family == 'cnn':
        model.local.load_state_dict(current.local[5:].state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.005, foreach=True)
    y = torch.as_tensor(labels,device=device)
    weights = torch.tensor(np.sqrt(len(labels)/(5*np.bincount(labels,minlength=5))),dtype=torch.float32,device=device)
    scaler = torch.cuda.amp.GradScaler(init_scale=1024.,growth_interval=1_000_000_000)
    trace, attempts, skipped, start = [], 0, 0, perf_counter()
    for epoch in range(20):
        optimizer.param_groups[0]['lr'] = .001*(.05+.95*(1+cos(pi*epoch/19))/2)
        losses = []
        for batch in cnn.batches(len(labels),rng):
            unique, inverse = np.unique(windows[batch],return_inverse=True)
            rows = torch.as_tensor(inverse.reshape(-1,3),dtype=torch.long,device=device)
            feature = bank[torch.as_tensor(unique,dtype=torch.long,device=device)]
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                labels_batch = y[torch.as_tensor(batch,dtype=torch.long,device=device)]
                loss = F.cross_entropy(model(feature,rows),labels_batch,weight=weights)
            scaler.scale(loss).backward()
            scale = scaler._get_scale_async().clone()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler._get_scale_async()<scale
            attempts += 1
            losses.append(loss.detach())
        trace.append(torch.stack(losses).mean().item())
        progress(epoch+1,trace[-1],perf_counter()-start)
    require(np.isfinite(trace).all(),'finite source fit loss')
    return model.eval(),dict(epochs=20,source_losses=trace,updates_attempted=attempts,amp_skipped=int(skipped),
                             elapsed_s=perf_counter()-start)


def keys():
    return {f'{family}_{arm}_{seed}' for family,arms in FAMILIES.items() for arm in arms for seed in source.SEEDS}


def checked_models(out,pin=None):
    doc = io.json_checked(out/'fit.json',pin)
    b = doc['binding']
    require(all(b[k]==v for k,v in source.plans().items()) and b['r3_fit_sha256']==PRIOR_FIT and
            b['fit_code_sha256']==io.file_sha(Path(__file__)) and b['amendment_sha256']==io.file_sha(AMENDMENT) and
            b['target_files_read']==0 and b['rms_uv']==RMS and set(doc['models'])==keys() and
            io.file_sha(out/'spectral_scale.npz')==b['spectral_scale_sha256'],'complete source fit bundle')
    models = {}
    for name,sha in doc['models'].items():
        s = io.json_checked(out/(name+'.json'),sha)
        t = s['trace']
        require(s['key']==name and s['binding']==b and io.file_sha(out/(name+'.npz'))==s['weights_sha256'] and
                t['epochs']==20 and t['updates_attempted']==20*((b['n_train']+511)//512) and
                0<=t['amp_skipped']<t['updates_attempted'] and len(t['source_losses'])==20 and
                np.isfinite(t['source_losses']).all(),'completed training receipt')
        models[name] = s
    return doc,models


def run(data,evidence,out,source_pin):
    start = perf_counter()
    inputs = io.json_checked(data/'source.json',source_pin)
    require(all(inputs[k]==v for k,v in source.plans().items()) and inputs['target_files_read']==0 and
            inputs['source_code_sha256']==io.file_sha(Path(source.__file__)) and
            io.file_sha(data/'waves.npy')==inputs['waves_sha256'] and io.file_sha(data/'index.npz')==inputs['index_sha256'],
            'sealed training inputs')
    prior_dir = evidence/'round3/fits'
    _, prior_models = prior.validate(prior_dir,PRIOR_FIT)
    with np.load(data/'index.npz',allow_pickle=False) as q:
        windows, labels = q['rows'],q['labels']
    waves = np.load(data/'waves.npy',mmap_mode='r',allow_pickle=False)
    require(windows.shape==(4,len(labels),3) and len(labels)==inputs['n_train'] and
            np.all(windows[:,:,-1]==windows[0,:,-1]) and windows.min()>=0 and windows.max()<len(waves) and
            waves.shape==(inputs['n_waves'],3000) and np.bincount(labels,minlength=5).tolist()==inputs['counts'],
            'same physical label axis for every layout')
    device = gpu.configure_device()
    out.mkdir(parents=True,exist_ok=True)
    require(not (out/'fit.json').exists(),'immutable completed fit bundle')
    raw_features = spectral_bank(waves)
    training = raw_features[windows[0,:,-1]]
    mean = training.mean(axis=(0,1),dtype=np.float64).astype(np.float32)
    std = np.maximum(training.std(axis=(0,1),dtype=np.float64),1e-4).astype(np.float32)
    del training
    spectral = torch.as_tensor(np.clip((raw_features-mean)/std,-12,12),device=device,dtype=torch.float16)
    del raw_features
    scale_pin = io.npz_atomic(out/'spectral_scale.npz',mean=mean,std=std)
    waveform = cnn.waveform_bank(waves,RMS,device)
    del waves
    binding = dict(source.plans(),source_sha256=source_pin,r3_fit_sha256=PRIOR_FIT,target_files_read=0,n_train=len(labels),
                   rms_uv=RMS,recipe=cnn.FIT,torch=str(torch.__version__),cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(device),
                   fit_code_sha256=io.file_sha(Path(__file__)),amendment_sha256=io.file_sha(AMENDMENT),
                   spectral_scale_sha256=scale_pin)
    pins = {}
    for seed in source.SEEDS:
        base_key = f'CNN_current_{seed}'
        current = predict.load_model(cnn.CausalCNN,prior_dir/(base_key+'.npz'),device)
        layer = convolution_features(current,waveform)
        frozen = current_features(current,layer)
        for family,arms in FAMILIES.items():
            for arm in arms:
                name = f'{family}_{arm}_{seed}'
                record, weights = out/(name+'.json'),out/(name+'.npz')
                if record.exists():
                    old = io.json_checked(record)
                    require(old['binding']==binding and old['key']==name and old['weights_sha256']==io.file_sha(weights),
                            'only resume exact fitted recipe')
                    pins[name] = io.file_sha(record)
                    continue

                def progress(epoch,loss,elapsed):
                    if epoch in (1,10,20):
                        print(f'{name} {epoch:2d}/20 source loss {loss:.5f} ({elapsed:.1f} s)',flush=True)

                bank = {'cnn':layer,'frozen':frozen,'attention':spectral}[family]
                model,trace = fit_one(family,seed,bank,windows[arm],labels,current,progress)
                pins[name] = io.json_atomic(record,dict(key=name,binding=binding,trace=trace,
                    weights_sha256=io.npz_atomic(weights,**cnn.weights_cpu(model)),
                    encoder_weights_sha256=prior_models[base_key]['weights_sha256'] if family!='attention' else None,
                    trainable_parameters=sum(p.numel() for p in model.parameters())))
                del model
        del layer,frozen,bank,current
    pin = io.json_atomic(out/'fit.json',dict(binding=binding,models=pins,elapsed_s=perf_counter()-start,
                          peak_cuda_reserved_mib=int(torch.cuda.max_memory_reserved()/2**20)))
    checked_models(out,pin)
    print('FIT_SHA256='+pin,flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for p in ('source','evidence','out'):
        ap.add_argument('--'+p,type=Path,required=True)
    ap.add_argument('--source-sha256',required=True)
    args = ap.parse_args()
    run(args.source,args.evidence,args.out,args.source_sha256)
