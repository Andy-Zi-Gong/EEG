"""Measure layout stability, architecture robustness and waveform boundary diagnostics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import softmax

from scripts import sit_bspc_round10_core as c
from scripts import sit_bspc_round10_counts as data
from scripts import sit_bspc_round10_score as score
from scripts import sit_bspc_round4_score as stats

io = c.io
LAYOUT_METRICS = ('false_cut', 'miss', 'wrong_pair', 'correct_pair', 'typed_f1', 'untyped_f1', 'ba', 'accuracy')
STABILITY = ('centered_logit_rms', 'posterior_cosine', 'fragment_epochs', 'stable_logit_rms', 'change_logit_rms')
ARCH_PAIRS = ((0, 1), (1, 3), (7, 6), (5, 1))
QC_NAMES = ('release_full', 'common_original', 'common_nine_lag')


def fit_heads(root, fit_pin):
    fit = io.json_checked(root/'fit.json', fit_pin)
    io.require(fit['protocol_sha256'] == c.PIN and fit['layouts'] == c.binding()['layouts'] and
               fit['target_files_read'] == 0 and fit['source_rows'] == 123489, 'Scoped HMC-only fit')
    heads = []
    for seed in c.r5.SEEDS:
        meta = fit['models'][str(seed)]
        path = root/f'shared_{seed}.npz'
        io.require(io.file_sha(path) == meta['weights_sha256'] and meta['parameters'] == c.r5.PARAMETERS and
                   meta['updates'] == 4840 and len(meta['source_losses']) == 20, 'Signed eight-layout fit')
        with np.load(path, allow_pickle=False) as archive:
            heads.append(dict(archive))
    return heads


def mean_restricted(values, mask):
    if not mask.any():
        return np.full(values.shape[:-1], np.nan)
    return values[..., mask].mean(axis=-1)


def stability(axis, labels, logits, calls):
    centered = logits - logits.mean(axis=-1, keepdims=True)
    probability = softmax(logits, axis=-1)
    unit = probability/np.linalg.norm(probability, axis=-1, keepdims=True)
    dx = np.sqrt(np.square(np.diff(centered, axis=-2)).mean(axis=-1))
    cosine = np.sum(unit[..., 1:, :] * unit[..., :-1, :], axis=-1)
    contiguous = np.diff(axis) == 1
    y = labels[axis]
    known = contiguous & (y[:-1] >= 0) & (y[1:] >= 0)
    stable = known & (y[:-1] == y[1:])
    changing = known & ~stable
    fragments = (calls[..., :-1][..., contiguous] != calls[..., 1:][..., contiguous]).sum(axis=-1) + 1 + (~contiguous).sum()
    return np.stack((mean_restricted(dx, contiguous), mean_restricted(cosine, contiguous), len(axis)/fragments,
                     mean_restricted(dx, stable), mean_restricted(dx, changing)), axis=-1)


def qc(axis, labels):
    _, _, _, changes, _, stages = c.count_context(axis, labels)
    return np.r_[len(axis), stages, (~changes).sum(), changes.sum()].astype(np.int32)


def waveform_diagnostics(axis, labels, calls):
    info = c.r6.exact_summary(axis, labels, calls, True)
    stable, false, change, miss, predicted = np.moveaxis(info['edges'], -1, 0)
    match = info['matches']
    precision = 100*c.r4.divide(match, predicted[..., None, None])
    recall = 100*c.r4.divide(match, change[..., None, None])
    f1 = 100*c.r4.divide(2*match, (predicted+change)[..., None, None])
    stage_delta = .5*(info['classes'].sum(axis=-2)-info['classes'].sum(axis=-1))
    false_per_hour = c.r4.divide(false*120, stable+change)
    return dict(directed=info['types'], timing=np.stack((precision, recall, f1), axis=-1),
                false_per_hour=false_per_hour, stage_delta_min=stage_delta)


def record(cohort, name, heads):
    labels, ids, axis, probability, _, architecture, wave_axis, original_calls = cohort.one(name, architecture=True)
    parts = [c.slots(ids, axis, probability, layout) for layout in c.LAYOUTS]
    layouts = np.stack([np.stack([c.r5.logits(p, head) for p, head in zip(batch, heads)]) for batch in parts])
    calls = layouts.argmax(axis=-1).astype(np.uint8)
    by_reference = []
    for ref in labels:
        modeled = c.r6.exact_summary(axis, ref, calls, False)
        alternative = c.r6.exact_summary(axis, ref, architecture, False)
        by_reference.append(dict(layouts=c.r6.metrics(modeled), architecture=c.r6.metrics(alternative),
          qc=np.stack([qc(grid, ref) for grid in (np.arange(len(ref)), wave_axis, axis)]),
          stability=stability(axis, ref, layouts, calls), **waveform_diagnostics(wave_axis, ref, original_calls)))
    return {k: np.stack([x[k] for x in by_reference]) for k in by_reference[0]}


def count_all(args):
    binding = c.binding()
    cohort = data.Cohort(args)
    heads = fit_heads(args.fit, args.fit_sha256)
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out/args.role
    io.require(not destination.with_suffix('.json').exists() and not destination.with_suffix('.npz').exists(), 'New analysis bank path')
    checked = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(lambda name:record(cohort, name, heads), cohort.names), 1):
            checked.append(row)
            if i % 48 == 0 or i == len(cohort.names):
                print(f'{args.role}: {i}/{len(cohort.names)} layout and architecture rows', flush=True)
    pin = io.npz_atomic(destination.with_suffix('.npz'), **{k:np.stack([row[k] for row in checked]) for k in checked[0]})
    receipt = dict(binding, **data.audit(cohort), fit_sha256=args.fit_sha256, layout_counts_sha256=pin,
                   layout_code_sha256=io.file_sha(Path(__file__)))
    print(args.role.upper()+'_LAYOUT_COUNTS_SHA256='+io.json_atomic(destination.with_suffix('.json'), receipt), flush=True)


def summarize(panel, w):
    def summary(values):
        return score.pack(stats.summarize_record(values, w))

    layout_seed = panel['layouts']
    architecture_seed = panel['architecture']
    layouts = score.average(layout_seed, -2)
    architecture = score.average(architecture_seed, -2)
    stability = score.average(panel['stability'], -2)
    edge = panel['directed']
    directed = c.r4.divide(edge, edge.sum(axis=-1, keepdims=True))*100
    directed_avg = score.average(directed, 2)
    return dict(layouts=summary(layouts), layout_seed=score.pack(score.average(layout_seed, 0)),
                contrasts={f'{c.LAYOUT_NAMES[i]}-{c.LAYOUT_NAMES[j]}':summary(layouts[:,i]-layouts[:,j]) for i,j in ARCH_PAIRS},
                architecture=summary(architecture), architecture_delta=summary(architecture[:,:,0]-architecture[:,:,1]),
                architecture_seed=score.pack(score.average(architecture_seed, 0)), stability=summary(stability),
                stability_contrasts={f'{c.LAYOUT_NAMES[i]}-{c.LAYOUT_NAMES[j]}':summary(stability[:,i]-stability[:,j]) for i,j in ARCH_PAIRS},
                qc=panel['qc'].sum(axis=0).tolist(), directed_support=edge[:,0,0].sum(axis=(0,2)).tolist(),
                directed_n=(edge[:,0,0].sum(axis=-1)>0).sum(axis=0).tolist(), directed_delta=summary(directed_avg[:,0]-directed_avg[:,1]),
                timing=summary(score.average(panel['timing'],2)), false_per_hour=summary(score.average(panel['false_per_hour'],2)),
                stage_delta_min=summary(score.average(panel['stage_delta_min'],2)),
                stage_absolute_delta_min=summary(score.average(np.abs(panel['stage_delta_min']),2)))


def score_all(args):
    io.require(not args.out.exists(), 'Preserve any previous result')
    out = dict(c.binding(), panels={}, input_counts={}, fit_sha256=args.fit_sha256, layouts_names=list(c.LAYOUT_NAMES),
        metrics=list(LAYOUT_METRICS), architectures=list(c.ARCHITECTURES), stability_metrics=list(STABILITY),
        qc_names=list(QC_NAMES), directions=[f'{c.r6.STAGES[i//5]}->{c.r6.STAGES[i%5]}' for i in c.r6.DIRECTIONS])
    for role in c.ROLES:
        path = args.counts/f'{role}.npz'
        slip = args.counts/f'{role}.json'
        receipt = io.json_checked(slip)
        io.require(receipt['role'] == role and receipt['protocol_sha256'] == c.PIN and
                   receipt['fit_sha256'] == args.fit_sha256 and io.file_sha(path) == receipt['layout_counts_sha256'], 'Matching bank and fit')
        with np.load(path, allow_pickle=False) as bank:
            arrays = dict(bank)
        out['input_counts'][role] = io.file_sha(slip)
        w = score.bootstrap_weights(len(receipt['scored']), score.BOOT_DEFAULT, 20261228)
        for ref, label in enumerate(score.PANELS[role]):
            out['panels'][label] = summarize({name:values[:,ref] for name,values in arrays.items()}, w)
    sha = io.json_atomic(args.out, out)
    print('ROUND10_LAYOUT_SCORE_SHA256='+sha, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='command', required=True)
    counter = modes.add_parser('count')
    data.cli(counter)
    counter.add_argument('--fit', type=Path, required=True)
    scorer = modes.add_parser('score')
    for arg in ('--counts', '--out'):
        scorer.add_argument(arg, type=Path, required=True)
    for p in (counter, scorer):
        p.add_argument('--fit-sha256', required=True)
    args = parser.parse_args()
    (count_all if args.command == 'count' else score_all)(args)
