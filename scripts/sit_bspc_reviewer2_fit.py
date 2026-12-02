"""Refit the original FIT16 windows with ten matched seeds on XDU."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts import sit_bspc_causal_cnn_model as cnn
from scripts import sit_bspc_mgh_release as receipt
from scripts import sit_bspc_window_factorial as source


PLAN = Path('decisions/SIT_BSPC_reviewer2_20261201.md')
PLAN_SHA = '5a2777fc7309f9099dd2c754a059becfb8a3266263ebd146d9d70971d06d6347'
SEEDS = (*cnn.SEEDS, *range(20261207, 20261215))
CODE = (Path(__file__), Path(cnn.__file__), Path(source.__file__))
require = receipt.require


def read_source(plan_path, raw, archived):
    from scripts import sit_jbhi_attnsleep_train as train
    import mne

    mne.set_log_level('ERROR')
    plan = train.load_plan(plan_path, source.FIT_PLAN_PIN)
    require(sorted(set(plan.train_subjects) | set(plan.val_subjects)) == archived['people'] and
            len(plan.nights) == len(archived['nights']) == 32, 'original FIT16 people and nights')
    waves = np.empty((sum(n.N for n in plan.nights), cnn.SAMPLES), dtype=np.float32)
    offset = 0
    windows, labels, nights = [], [], []
    for night, old in zip(plan.nights, archived['nights']):
        require((night.subject, night.night, night.source_sha256) ==
                (old['person'], old['night'], old['source_psg_sha256']), 'ordered public source nights')
        _, reference, native = train.verify_and_load_night(night, raw, load_signal=True)
        valid = source.qc_source(raw/night.psg, train.LEAD, night.N)
        axis, rows = source.physical_windows(valid, night.N, cnn.LAGS)
        known = reference[axis] >= 0
        picked = axis[known]
        require(len(picked) == old['labels'] and source.id_sha(picked) == old['label_ids_sha256'],
                'identical physical five-cell source grid')
        selected = native[valid]
        require(selected.shape == (len(valid), cnn.SAMPLES) and np.isfinite(selected).all(), 'finite native EEG')
        waves[offset:offset+len(valid)] = selected
        windows.append(np.stack([arm[known] + offset for arm in rows]))
        labels.append(reference[picked])
        nights.append(dict(old, hypnogram_sha256=night.hypnogram_sha256))
        print(f'FIT16 source {len(nights)}/32, {len(picked)} five-cell labels', flush=True)
        offset += len(valid)
    outcomes = np.concatenate(labels).astype(np.int64)
    require(len(outcomes) == archived['n_train'] == 85226 and
            np.bincount(outcomes, minlength=5).tolist() == archived['label_counts'], 'original class counts')
    return waves[:offset], np.concatenate(windows, axis=1), outcomes, nights


def expected_context():
    require(receipt.file_sha(PLAN) == PLAN_SHA, 'fixed Reviewer 2 protocol')
    return dict(protocol_sha256=PLAN_SHA, source_fit_sha256=source.FIT_PIN, plan_sha256=source.FIT_PLAN_PIN,
                code={p.name: receipt.file_sha(p) for p in CODE}, arms=list(cnn.ARMS), lags=[list(x) for x in cnn.LAGS],
                seeds=list(SEEDS), recipe=cnn.FIT, n_train=85226, target_files_read=0)


def checked_stamp(folder, key, pin, context):
    stamp = receipt.json_checked(folder/(key+'.json'), pin)
    fit = stamp['training']
    updates = cnn.FIT['epochs']*((context['n_train']+cnn.BATCH-1)//cnn.BATCH)
    require(stamp['source'] == context and stamp['key'] == key and
            receipt.file_sha(folder/(key+'.npz')) == stamp['weights_sha256'] and
            fit['epochs'] == cnn.FIT['epochs'] and fit['updates_attempted'] == updates and
            0 <= fit['amp_skipped'] < updates and len(fit['source_losses']) == cnn.FIT['epochs'] and
            np.isfinite(fit['source_losses']).all(), f'complete fit and parameters: {key}')
    return stamp


def validate_bundle(folder, document):
    context = document['source']
    require(all(context[k] == v for k, v in expected_context().items()) and
            len(context['nights']) == 32 and sum(n['labels'] for n in context['nights']) == context['n_train'] and
            sum(context['label_counts']) == context['n_train'] and abs(context['rms_uv'] - 24.36691224663451) < 1e-8 and
            set(document['models']) == {f'{arm}_{seed}' for seed in SEEDS for arm in cnn.ARMS},
            'complete ten-seed fit on the archived FIT16 budget')
    return {key: checked_stamp(folder, key, bind['sha256'], context) for key, bind in document['models'].items()}


def run(args):
    protocol = expected_context()
    archived = receipt.json_checked(args.prior_fit, source.FIT_PIN)
    start = perf_counter()
    device = source.configure_device()
    waves, rows, labels, nights = read_source(args.plan, args.raw, archived)
    scale = cnn.source_rms(waves, rows[0, :, -1])
    require(abs(scale - archived['rms_uv']) < 1e-8, 'reproduced original source RMS')
    bank = cnn.waveform_bank(waves, scale, device)
    del waves
    context = dict(protocol, label_counts=archived['label_counts'], rms_uv=scale, nights=nights,
                   torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   gpu=torch.cuda.get_device_name(device))
    args.out.mkdir(parents=True, exist_ok=True)
    models = {}
    for seed in SEEDS:
        for arm, indices in zip(cnn.ARMS, rows):
            key = f'{arm}_{seed}'
            path = args.out/(key+'.json')
            if path.exists():
                checked_stamp(args.out, key, None, context)
                models[key] = dict(sha256=receipt.file_sha(path))
                continue

            def progress(epoch, loss, elapsed):
                if epoch == 1 or epoch % 5 == 0:
                    print(f'{key} epoch {epoch:02d}/20, loss {loss:.5f}, {elapsed:.1f} s', flush=True)

            model, trace = cnn.fit_one(bank, indices, labels, seed, cnn.FIT, device, progress=progress)
            digest = receipt.npz_atomic(args.out/(key+'.npz'), **cnn.weights_cpu(model))
            models[key] = dict(sha256=receipt.json_atomic(path, dict(key=key, source=context,
                                                                   weights_sha256=digest, training=trace)))
            del model
    document = dict(source=context, models=models, wall_s=perf_counter()-start,
                    peak_cuda_reserved_mib=int(torch.cuda.max_memory_reserved()/2**20))
    validate_bundle(args.out, document)
    print('REVIEW2_FIT_SHA256='+receipt.json_atomic(args.out/'fit.json', document), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ('plan', 'raw', 'prior-fit', 'out'):
        parser.add_argument('--'+item, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
