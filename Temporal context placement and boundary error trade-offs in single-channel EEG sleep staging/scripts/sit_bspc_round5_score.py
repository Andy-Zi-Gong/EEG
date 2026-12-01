"""Compare paired waveform and source-trained score policies at fixed error rates."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_score as r3
from scripts import sit_bspc_round4_score as r4
from scripts import sit_bspc_round5_core as c

io, divide = c.io, c.r4.divide


def values(t, name):
    edges, matches, stages, old, size = (t[f'{name}_{n}'] for n in ('edges', 'matches', 'stage', 'old', 'switches'))
    n_ref, n_pred = edges[..., 2], edges[..., 4]
    f1 = 100*divide(2*matches, (n_ref+n_pred)[..., None, None])
    # Use known reference-change support independent of the model's calls.
    f1 = np.where((n_ref > 0)[..., None, None], f1, np.nan)
    levels = np.concatenate((r4.edge_values(edges), f1[..., 1, :], f1[..., 0, :],
                              r4.stage_values(stages)[..., [1, 0, 2]], (100*divide(old, size))[..., None]), axis=-1)
    assert levels.shape[-1] == len(c.METRICS)
    return levels


def average_seed(x):
    known = np.isfinite(x)
    return divide(np.where(known, x, 0.).sum(axis=-2), known.sum(axis=-2))


def mixture(f, i, q):
    return (1-q)*f[..., i, :]+q*f[..., i+1, :]


def record_summary(path, pin, role):
    meta = io.json_checked(path/(role+'.json'), pin)
    c.verify_binding(meta)
    p = path/(role+'.npz')
    io.require(meta['role'] == role and len(set(meta['rows'])) == meta['checked_original_records'] == 192 and
               io.file_sha(p) == meta['counts_sha256'] and meta['policies'] == c.GAMMA.tolist(), 'Sealed policy counts')
    with np.load(p, allow_pickle=False) as t:
        w, f = values(t, 'wave'), values(t, 'fusion')
        n_ref = t['wave_edges'][:, 0, 0, 2]
        panel = dict(epochs=int(t['wave_stage'][:, 0, 0].sum()), stable_edges=int(t['wave_edges'][:, 0, 0, 0].sum()),
                     reference_edges=int(n_ref.sum()), f1_records=int((n_ref > 0).sum()),
                     first_switches=int(t['wave_switches'][:, 0, 0].sum()))
    io.require(w.shape == (192, 2, 4, len(c.METRICS)) and f.shape == (192, 2, len(c.GAMMA), 4, len(c.METRICS)),
               'Fixed recordings, settings and seeds')
    io.require(np.all(np.isfinite(w)[:, :, None] == np.isfinite(f)), 'Identical endpoint support')
    return w, f, meta, panel


def one(w, f, draws, transported):
    # Per-record metric summaries average all four fixed seeds before any mixture.
    wp, wb = r4.draws(average_seed(w), draws)
    fp, fb = r4.draws(average_seed(f), draws)
    contrasts = []
    for ax in (0, 1):
        target, index, fraction = c.match(fp, wp, ax)
        fitted, sample_ix, _ = c.match(fb, wb, ax)
        ix, mix = int(index), float(fraction)
        ran = [float(np.min(fp[:, ax])), float(np.max(fp[:, ax]))]
        item = dict(axis=c.METRICS[ax], waveform_rate=float(wp[ax]), achievable_range=ran,
                    index=ix, upper_probability=mix, matched_draw_fraction=float((sample_ix >= 0).mean()))
        if ix >= 0:
            item.update(gamma=c.GAMMA[[ix, ix+1]], rates=r4.summarize(target, fitted),
                        waveform_minus_fusion=r4.summarize(wp-target, wb-fitted),
                        by_seed=divide(np.nansum(w-mixture(f.swapaxes(-3,-2),ix,mix),axis=0),
                                       np.isfinite(w).sum(axis=0)))
        if transported is not None and transported[ax]['index'] >= 0:
            i, q = (transported[ax][k] for k in ('index','upper_probability'))
            target, samples = mixture(fp, i, q), mixture(fb, i, q)
            item['transported'] = dict(index=i, upper_probability=q, gamma=c.GAMMA[[i,i+1]],
                rates=r4.summarize(target,samples), waveform_minus_fusion=r4.summarize(wp-target,wb-samples))
        contrasts.append(item)
    return dict(waveform=r4.summarize(wp,wb), nominal=r4.summarize(fp[c.ZERO],fb[:,c.ZERO]),
                nominal_contrast=r4.summarize(wp-fp[c.ZERO],wb-fb[:,c.ZERO]),
                grid=r4.summarize(fp,fb), matches=contrasts)


def run(root, pins, out):
    q = dict(c.protocol(), metrics=list(c.METRICS), gamma=c.GAMMA, bootstrap=r4.BOOT, bootstrap_seed=r4.BOOT_SEED,
             comparators=['matched-layout end-to-end waveform CNN', 'bounded learned score fusion'], cohorts={})
    transport = None
    keys = ('adjacent','displaced')
    for role, pin in zip(c.ROLES, pins):
        w, f, seal, panel = record_summary(root, pin, role)
        coarse = dict(count_receipt_sha256=pin, counts_sha256=seal['counts_sha256'],
                      fit_sha256=seal['fit_sha256'], prediction_sha256=seal['prediction_sha256'], support=panel)
        rng = r4.bootstrap(len(w))
        for i,k in enumerate(keys):
            coarse[k] = one(w[:,i], f[:,i], rng, None if transport is None else transport[k]['matches'])
        q['cohorts'][role] = coarse
        if transport is None:
            transport = coarse
    io.require(len({q['cohorts'][role]['fit_sha256'] for role in c.ROLES}) == 1, 'Same source fit in both cohorts')
    out.parent.mkdir(parents=True, exist_ok=True)
    io.require(not out.exists(), 'Do not overwrite a completed score')
    print('FUSION_SCORE_SHA256='+io.json_atomic(out, r3.finite(q)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--counts', type=Path, required=True)
    p.add_argument('--discovery-sha256', required=True)
    p.add_argument('--holdout-sha256', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    run(a.counts, (a.discovery_sha256, a.holdout_sha256), a.out)
