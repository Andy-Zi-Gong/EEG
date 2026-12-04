"""FIT16-only factorial window training, portable to the XDU compute queue."""
import argparse
from pathlib import Path
import os
import socket
from time import perf_counter

import numpy as np
import torch

from scripts import sit_bspc_causal_cnn_model as cnn
from scripts import sit_bspc_mgh_release as receipt


ARMS = ('near_pair', 'near_gap', 'far_pair', 'far_gap')
LAGS = ((2, 1, 0), (3, 1, 0), (6, 5, 0), (7, 5, 0))
SEEDS = (20261203, 20261204, 20261205, 20261206)
FIT_PIN = '71a61cb0bc520e1841dd6ccf829167cb454ae532b15f868c9ed0e7c28381315b'
FIT_PLAN_PIN = 'b9848db6d486685622836dae913e8e10982ec654c3d669f3cbe95b2d5d4ecaec'
CNN_PIN = '15702adae1b4c20b8c9ed417f8bae3cc7e55a3bc8dc240da4bfcd730eb74e8dd'
require = receipt.require


def physical_windows(ids, n_full, lags, support=None):
    """Use physical positions and optionally require every cell on a larger matched grid."""
    require(ids.ndim == 1 and ids.dtype.kind in 'iu' and np.all(np.diff(ids) > 0) and
            (not len(ids) or 0 <= ids[0] <= ids[-1] < n_full), 'ordered physical EEG cells')
    support = sorted({lag for arm in lags for lag in arm} if support is None else set(support))
    require(support and not any(lag < 0 or lag not in support for arm in lags for lag in arm), 'right-edge causal support')
    lookup = np.full(n_full, -1, dtype=np.int64)
    lookup[ids] = np.arange(len(ids))
    choices = ids[ids >= max(support)]
    choices = choices[(lookup[choices[:, None]-support] >= 0).all(axis=1)]
    windows = tuple(lookup[choices[:, None]-lag] for lag in lags)
    require(all(np.array_equal(ids[rows], choices[:, None]-lag) for rows, lag in zip(windows, lags)), 'exact physical lag indices')
    return choices, windows


def id_sha(ids):
    return receipt.hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()


def configure_device():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    require(torch.cuda.is_available(), 'CUDA for pinned waveform precision and kernels')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.use_deterministic_algorithms(True)
    return torch.device('cuda:0')


def qc_source(path, lead, n_full):
    from scripts import sleep_edf_header_audit as edf

    with path.open('rb') as fd:
        header = fd.read(256)
        size = int(header[184:192])
        require(512 <= size <= edf.MAX_HEADER_BYTES, 'bounded EDF header')
        header += fd.read(size-256)
    info = edf.parse_header(header, role='psg')
    require(info.version_ok and info.format in ('EDF', 'EDF+C') and info.layout == edf.LAYOUT_FIELD_MAJOR and
            info.expected_file_size == path.stat().st_size and info.labels.count(lead) == 1,
            'released continuous EDF with native source lead')
    index = info.labels.index(lead)
    offsets = edf._field_major_offsets(info.n_signals)

    def field(name):
        pos = offsets[name] + 8*index
        return header[pos:pos+8].decode('ascii').strip()

    dmin, dmax = int(field('digital_min')), int(field('digital_max'))
    lo, hi = float(field('physical_min')), float(field('physical_max'))
    rate = info.samples_per_record[index]
    require(rate == 100*info.record_duration and field('dimension') == 'uV' and
            -32768 <= dmin < dmax <= 32767 and np.isfinite([lo, hi]).all() and lo < hi,
            'native calibrated source EDF')
    first = sum(info.samples_per_record[:index])
    frames = np.memmap(path, mode='r', dtype='<i2', offset=size,
                       shape=(info.n_records, sum(info.samples_per_record)))
    try:
        digital = frames[:, first:first+rate].copy().reshape(-1)
    finally:
        del frames
    require(len(digital)//cnn.SAMPLES == n_full, 'archived source waveform length')
    cells = digital[:n_full*cnn.SAMPLES].reshape(n_full, cnn.SAMPLES)
    ratio = (hi-lo)/(dmax-dmin)
    accepted = []
    for offset in range(0, n_full, 32):
        block = cells[offset:offset+32]
        values = (block.astype(np.float64)-dmin)*ratio+lo
        keep = (np.isfinite(values).all(axis=1) & (values.std(axis=1) >= .5) & (np.ptp(values, axis=1) <= 2000.) &
                (((block <= dmin) | (block >= dmax)).mean(axis=1) < .01) &
                ((block >= dmin) & (block <= dmax)).all(axis=1))
        accepted.append(keep)
    return np.flatnonzero(np.concatenate(accepted))


def source_arrays(plan_path, raw, original):
    from scripts import sit_jbhi_attnsleep_train as train
    import mne

    mne.set_log_level('ERROR')
    plan = train.load_plan(plan_path, FIT_PLAN_PIN)
    people = sorted(set(plan.train_subjects) | set(plan.val_subjects))
    require(people == original['people'] and len(people) == 16 and len(plan.nights) == len(original['nights']) == 32,
            'the frozen FIT16 people and public 32 nights')
    measures = []
    waves = np.empty((sum(p.N for p in plan.nights), cnn.SAMPLES), dtype=np.float32)
    offset = 0
    labels, windows, earlier_counts = [], [], []
    for p, archived in zip(plan.nights, original['nights']):
        require((p.subject, p.night, p.source_sha256) == (archived['person'], archived['night'], archived['source_psg_sha256']),
                'exact frozen source pairing and PSG bytes')
        _, y, native = train.verify_and_load_night(p, raw, load_signal=True)
        valid = qc_source(raw/p.psg, train.LEAD, p.N)
        old, _ = physical_windows(valid, p.N, cnn.LAGS)
        old = old[y[old] >= 0]
        require(archived['labels'] == len(old) and archived['label_ids_sha256'] == id_sha(old),
                'exact earlier source label support on the five-cell grid')
        given, rows = physical_windows(valid, p.N, LAGS)
        known = y[given] >= 0
        keep = given[known]
        require(np.isin(keep, old).all(), 'factorial source grid is a subset of the earlier CNN grid')
        waves[offset:offset+len(valid)] = native[valid]
        labels.append(y[keep].astype(np.int64))
        windows.append(np.stack([w[known]+offset for w in rows]))
        offset += len(valid)
        earlier_counts.append(np.bincount(y[old], minlength=5))
        measures.append(dict(labels=len(keep), id_sha256=id_sha(keep), prior_labels=len(old), prior_id_sha256=id_sha(old),
                             psg_sha256=p.source_sha256, hypnogram_sha256=p.hypnogram_sha256))
        print(f'FIT16 source night {len(measures)}/32, {len(keep)} matched labels', flush=True)
    counts = np.stack(earlier_counts).sum(axis=0)
    require(counts.tolist() == original['label_counts'] and int(counts.sum()) == 85226, 'archive source label budget reproduced')
    return waves[:offset], np.concatenate(windows, axis=1), np.concatenate(labels), measures


def validate_bundle(folder, document):
    expected = {f'{name}_{seed}' for name in ARMS for seed in SEEDS}
    context = document['source']
    require(context['protocol_sha256'] == receipt.PLAN_SHA and context['archived_fit_sha256'] == FIT_PIN and
            context['source_plan_sha256'] == FIT_PLAN_PIN and context['cnn_sha256'] == CNN_PIN and
            context['factorial_code_sha256'] == receipt.file_sha(Path(__file__)) and
            context['release_code_sha256'] == receipt.file_sha(Path(receipt.__file__)) and
            context['n_train'] > 0 and context['n_train'] == sum(context['label_counts']) and
            context['n_train'] == sum(row['labels'] for row in context['nights']) <= 85226 and
            len(context['nights']) == 32 and sum(r['prior_labels'] for r in context['nights']) == 85226 and
            context['arms'] == list(ARMS) and context['lags'] == [list(x) for x in LAGS] and context['seeds'] == list(SEEDS) and
            context['recipe'] == cnn.FIT and context['target_files_read'] == 0 and
            np.isfinite(context['rms_uv']) and context['rms_uv'] > 0 and
            set(document['models']) == expected, 'source-only factorial fit and complete model set')
    attempts = cnn.FIT['epochs']*((context['n_train']+cnn.BATCH-1)//cnn.BATCH)
    for key, item in document['models'].items():
        stamp = receipt.json_checked(folder/(key+'.json'), item['sha256'])
        check = stamp['training']
        require(stamp['source'] == context and stamp['key'] == key and
                receipt.file_sha(folder/(key+'.npz')) == stamp['weights_sha256'] and
                check['epochs'] == cnn.FIT['epochs'] and check['updates_attempted'] == attempts and
                0 <= check['amp_skipped'] < attempts and np.isfinite(check['source_losses']).all() and
                len(check['source_losses']) == cnn.FIT['epochs'], 'verified factorial update and weight receipt')
    return context


def train(args):
    require(receipt.file_sha(receipt.PLAN) == receipt.PLAN_SHA and receipt.file_sha(Path(cnn.__file__)) == CNN_PIN,
            'locked factorial plan and identical CNN implementation')
    require(not socket.gethostname().lower().startswith('login') and os.environ.get('SIT_XDU_JJOB') == '1',
            'training reserved for the XDU compute allocation')
    original = receipt.json_checked(args.prior_fit, FIT_PIN)
    device = configure_device()
    started = perf_counter()
    waves, indices, outcomes, nights = source_arrays(args.plan, args.raw, original)
    scale = cnn.source_rms(waves, indices[0, :, -1])
    bank = cnn.waveform_bank(waves, scale, device)
    del waves
    context = dict(protocol_sha256=receipt.PLAN_SHA, archived_fit_sha256=FIT_PIN, source_plan_sha256=FIT_PLAN_PIN,
                   cnn_sha256=CNN_PIN, factorial_code_sha256=receipt.file_sha(Path(__file__)),
                   release_code_sha256=receipt.file_sha(Path(receipt.__file__)), arms=list(ARMS), lags=[list(x) for x in LAGS],
                   seeds=list(SEEDS), recipe=cnn.FIT, n_train=len(outcomes),
                   label_counts=np.bincount(outcomes, minlength=5).tolist(), rms_uv=scale, nights=nights, target_files_read=0,
                   torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   gpu=torch.cuda.get_device_name(device))
    args.out.mkdir(parents=True, exist_ok=True)
    stamps = {}
    for j, seed in enumerate(SEEDS):
        for i, arm in enumerate(ARMS):
            key = f'{arm}_{seed}'
            stamp = args.out/(key+'.json')
            parameters = args.out/(key+'.npz')
            if stamp.exists():
                saved = receipt.json_checked(stamp)
                require(saved['source'] == context and saved['key'] == key and receipt.file_sha(parameters) == saved['weights_sha256'],
                        'same resume context for paired fit')
                stamps[key] = dict(sha256=receipt.file_sha(stamp))
                continue

            def progress(epoch, loss, elapsed):
                if epoch == 1 or epoch % 5 == 0:
                    print(f'{key} epoch {epoch:02d}/20, source loss {loss:.5f}, {elapsed:.1f} s', flush=True)

            model, fit = cnn.fit_one(bank, indices[i], outcomes, seed, cnn.FIT, device, progress=progress)
            digest = receipt.npz_atomic(parameters, **cnn.weights_cpu(model))
            stamps[key] = dict(sha256=receipt.json_atomic(stamp, dict(key=key, source=context, weights_sha256=digest, training=fit)))
            del model
    document = dict(source=context, models=stamps, wall_s=perf_counter()-started,
                    peak_cuda_reserved_mib=int(torch.cuda.max_memory_reserved()/2**20))
    validate_bundle(args.out, document)
    print('FACTORIAL_FIT_SHA256='+receipt.json_atomic(args.out/'fit.json', document), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ('raw', 'plan', 'prior-fit', 'out'):
        parser.add_argument('--'+role, type=Path, required=True)
    train(parser.parse_args())


if __name__ == '__main__':
    main()
