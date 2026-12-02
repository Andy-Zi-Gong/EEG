"""Analyze paired PSG totals and fixed fit bundles from the matched-grid study."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round2_score as previous
from scripts import sit_bspc_round3_cohort as cohort
from scripts import sit_bspc_round3_counts as data
from scripts import sit_bspc_round3_core as core


io, require = cohort.io, cohort.require
DIRECTIONS = tuple(i for i in range(25) if i % 6)
STAGE_METRICS = ('accuracy', 'balanced_accuracy', 'kappa', 'macro_f1')
EDGE_METRICS = ('false_cuts', 'exact_misses', 'typed_early', 'typed_exact', 'typed_late', 'typed_unmatched')
WAIT = ('0', '30', '60', '90_censored')
OUTCOMES = ('new', 'old', 'other')


def finite(x):
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [finite(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def interval(point, draws):
    return np.stack((point, *previous.pct(draws)), axis=-1)


def levels(values):
    """PSG bootstrap conditional on fixed weights, with a shared draw across arms."""
    n = len(values)
    shape = values.shape[1:]
    if not n:
        return np.full((*shape, 3), np.nan)
    data = values.reshape(n, -1)
    present = np.isfinite(data)
    normalized = np.where(present, data, 0.)
    boot = previous.boot(n)
    weights = boot @ present.astype(float)
    replicates = previous.r2.divide(boot @ normalized, weights)
    center = previous.r2.divide(normalized.sum(axis=0), present.sum(axis=0))
    return np.stack([center, *np.nanpercentile(replicates, [2.5,97.5], axis=0)], axis=-1).reshape(*shape, 3)


def staging(matrix):
    actual = matrix.sum(axis=-1)
    called = matrix.sum(axis=-2)
    diag = np.diagonal(matrix, axis1=-2, axis2=-1)
    total = actual.sum(axis=-1)
    shared = (total > 0).all(axis=(1,2))
    actual, called, diag, total = (x[shared].astype(float) for x in (actual, called, diag, total))
    div = previous.r2.divide
    accuracy = diag.sum(axis=-1)/total
    ba = np.nanmean(div(diag, actual), axis=-1)
    kappa_exp = (actual*called).sum(axis=-1)/np.square(total)
    kappa = div(accuracy-kappa_exp, 1-kappa_exp)
    f1 = div(2*diag, actual+called, missing=0.).mean(axis=-1)
    measure = 100*np.stack((accuracy, ba, kappa, f1), axis=-1)
    # Average kappas among defined seeds within each recording. All other rates share exact support.
    count = np.isfinite(measure).sum(axis=2)
    point_by_psg = div(np.nansum(measure, axis=2), count)
    pooled = matrix.sum(axis=(0,2))
    def class_rates(confusion):
        row, col = confusion.sum(axis=-1), confusion.sum(axis=-2)
        hits = np.diagonal(confusion, axis1=-2, axis2=-1)
        return 100*np.stack((div(hits,col), div(hits,row), div(2*hits,row+col)), axis=-1)

    class_values = class_rates(pooled)
    class_ci = np.full((*class_values.shape, 3), np.nan)
    class_ci[...,0] = class_values
    if shared.any():
        rows = matrix[shared].sum(axis=2)
        boot = previous.boot(len(rows))
        # Recompute pooled denominators within each draw and keep draws paired for every arm.
        for i in range(matrix.shape[1]):
            conf = (boot @ rows[:,i].reshape(len(rows),25)).reshape(len(boot),5,5)
            draws = class_rates(conf)
            defined = np.isfinite(draws).any(axis=0)
            class_ci[i,defined,1:] = np.nanpercentile(draws[:,defined], [2.5,97.5], axis=0).T
    return dict(records=int(shared.sum()), cells=int(matrix[:, 0,0].sum()), metric=levels(point_by_psg),
                kappa_defined_by_fit=np.isfinite(kappa).sum(axis=0), classes=class_values,
                class_intervals=class_ci, confusion=pooled, confusion_by_seed=matrix.sum(axis=0))


def endpoints(values, known, pair=False):
    rates = 100*values[known]
    result = dict(records=int(known.sum()), levels=levels(rates.mean(axis=2)))
    if pair:
        result['effect'] = previous.effects(rates[:, 0]-rates[:, 1])
    return result


def edges(tally, pair):
    stable, false, changed, exact, p, early, same, late, missed = np.moveaxis(tally, -1, 0)
    require(np.all(early+same+late+missed == changed) and np.all(same <= exact) and np.all(false+exact == p),
            'partition and nested edge counts')
    combos = [(false, stable), (changed-exact, changed), *[(n, changed) for n in (early, same, late, missed)]]
    out = {}
    for name, (x,n) in zip(EDGE_METRICS, combos):
        eligible = (n>0).all(axis=(1,2))
        out[name] = endpoints(previous.r2.divide(x, n)[...,None], eligible, pair)
        out[name].update(events=int(n[:, 0, 0].sum()), counts=x.sum(axis=0))
    return out


def proportions(tally, pair):
    n = previous.count_by_record(tally)
    return dict(endpoints(previous.r2.divide(tally, n[:, None,None,None]), n>0, pair), events=int(n.sum()),
                counts=tally.sum(axis=0))


def recovery(tally, pair):
    p = proportions(tally, pair)
    n = tally[:,0,0].sum(axis=-1)
    values = (tally*np.arange(4)*30).sum(axis=-1)
    return dict(p, mean_wait=levels(previous.r2.divide(values[n>0], n[n>0, None, None]).mean(axis=2)))


def trajectory(tally, pair):
    n = tally[:,0,0,0].sum(axis=-1)
    require(np.all(tally.sum(axis=-1) == n[:,None,None,None]), 'same trajectory cohort across offsets')
    vals = previous.r2.divide(tally[n>0], n[n>0,None,None,None,None])*100
    n_psg, _, seeds, offsets, outcomes = vals.shape
    result = dict(events=int(n.sum()), records=n_psg, values=levels(vals.mean(axis=2)))
    if pair:
        effect = previous.effects((vals[:,0]-vals[:,1]).reshape(n_psg, seeds, offsets*outcomes))
        result['contrast_record'] = effect['record'].reshape(offsets,outcomes,3)
    return result


def moderate(composition, old_old=False, short_run=(0,1)):
    # Per-PSG and per-direction counts are common to all scores and both lags.
    by_run = composition[:, :, :, 0] if old_old else composition.sum(axis=3)
    long, short = by_run[:,2], by_run[:,short_run].sum(axis=1)
    nl, ns = (t[:, :,0,0].sum(axis=-1) for t in (long, short))
    w = np.minimum(nl, ns)
    eligible = w.sum(axis=1)>0
    fl, fs = [previous.r2.divide(t[...,1], n[:,:,None,None], missing=0) for t,n in [(long,nl),(short,ns)]]
    change = 100*((fl[:,:,0]-fl[:,:,1])-(fs[:,:,0]-fs[:,:,1]))
    combined = (change*w[...,None]).sum(axis=1)[eligible]
    weight = w[eligible].sum(axis=1)
    values = (combined/weight[:,None])[:,:,None]
    psg = previous.effects(values)
    weighted = weighted_effect(combined, weight)
    supported = w>0
    support = dict(records=int(eligible.sum()), pairs=int(supported.sum()), long_events=int(nl[supported].sum()),
                   short_events=int(ns[supported].sum()), long_full=int(nl.sum()), short_full=int(ns.sum()),
                   long_records=int((nl.sum(axis=1)>0).sum()), short_records=int((ns.sum(axis=1)>0).sum()),
                   matched_directions={str(d): [int(supported[:,d].sum()), int(nl[supported[:,d],d].sum()),
                                                int(ns[supported[:,d],d].sum())] for d in DIRECTIONS})
    return dict(psg=psg, event_weighted=weighted, support=support), (eligible, values)


def weighted_effect(value, denom):
    if not len(denom):
        return dict(record=np.full((1,3), np.nan), crossed=np.full((1,3), np.nan))
    center = (value.sum(axis=0)/denom.sum()).mean()
    boot = previous.boot(len(denom))
    draw = (boot@value)/(boot@denom)[:,None]
    cross = (draw*previous.boot(value.shape[1], 1)).sum(axis=1)
    return dict(record=np.array([[center, *previous.pct(draw.mean(axis=1))]]),
                crossed=np.array([[center, *previous.pct(cross)]]))


def work_ratios(values, n):
    count = previous.count_by_record(values)
    use = count > 0
    if not use.any():
        return dict(events=0, records=0, levels=None, effect=None, pooled=None)
    rates = 100*values[use]/count[use,None,None,None]
    dif = rates[:,0]-rates[:,1]
    effect = previous.effects(dif, n)
    pooled_levels = values.sum(axis=0).mean(axis=1)*100/count.sum()
    return dict(events=int(count.sum()), records=int(use.sum()), levels=rates.mean(axis=(0,2)), effect=effect,
                pooled=pooled_levels[0]-pooled_levels[1], pooled_levels=pooled_levels)


def spectrum(spectral):
    views = (('all', spectral.sum(axis=(1,2))),
             *((group, spectral[:, k].sum(axis=1)) for k, group in enumerate(core.RUN)),
             *((group+'_old_old', spectral[:, k,0]) for k, group in enumerate(core.RUN)),
             *((comp, spectral[:, :,j].sum(axis=1)) for j, comp in enumerate(core.COMPOSITION)))
    out = {}
    for name, stat in views:
        ok = stat[:,0]>0
        raw = stat[ok,1:]/stat[ok,:1]
        values = np.column_stack((raw, raw[:,0]-raw[:,1]))
        out[name] = dict(records=int(ok.sum()), events=int(stat[:,0].sum()), metric=levels(values))
    return out


def association(stats):
    use = stats[:,2]>0
    # Per-record centered sufficient statistics pooled across all within-record strata.
    slope = weighted_effect(10*stats[use,3:], stats[use,2])
    return dict(slope, records=int(use.sum()), non_singleton_strata=int(stats[:,1].sum()))


def summarize(arrays, meta):
    result = dict(records=len(meta['records']), excluded={n:r['exclusion'] for n,r in meta['reference_audit'].items() if 'exclusion' in r},
                  stages=arrays['stages'].sum(axis=0), runs=arrays['runs'].sum(axis=0), example=meta['example'],
                  spectrum=spectrum(arrays['spectrum']), models={})
    matched = {}
    for k in (*data.SEEDS, 'control'):
        pair = k != 'control'
        get = lambda field: arrays[k+'__'+field]
        out = dict(staging=staging(get('epoch')), sequence=edges(get('edges'), pair),
                   first=proportions(get('first'), pair), timing=recovery(get('wait'), pair),
                   trajectory=trajectory(get('trajectory'), pair))
        if pair:
            x = get('composition')
            out['moderation'], matched[k] = moderate(x)
            out['moderation_old_old'], _ = moderate(x, True)
            out['moderation_short23_old_old'], _ = moderate(x, True, (0,))
            out['similarity_association'] = association(get('association'))
            out['run'] = {name: work_ratios(x[:,i].sum(axis=(1,2)), 20) for i,name in enumerate(core.RUN)}
            out['composition'] = {name: work_ratios(x[:,:,:,i].sum(axis=(1,2)), 20)
                                  for i,name in enumerate(core.COMPOSITION)}
            groups = x.sum(axis=(1,2))
            out['run_composition_counts'] = x[...,0,0,:].sum(axis=(0,2,4))
            out['direction'] = {str(d): {name: work_ratios(x[:,:,d,i].sum(axis=1),20)
                                for i,name in enumerate(core.COMPOSITION)} for d in DIRECTIONS}
            out['direction_all'] = {str(d): work_ratios(x[:,:,d].sum(axis=(1,2)),20) for d in DIRECTIONS}
            out['n1n2_known_not_new'] = work_ratios(x[:,:,7,[0,2,3]].sum(axis=(1,2)),20)
            total = previous.count_by_record(get('first'))
            require(np.all(groups[...,0,0,:].sum(axis=(1,2)) == total), 'complete composition support')
        result['models'][k] = out
    for name, left, right in (('hmc_minus_fit16','hmc_cnn','refit'), ('gru_minus_cnn','hmc_gru','hmc_cnn')):
        l, a = matched[left]
        r, b = matched[right]
        require(np.array_equal(l, r), 'same recordings and directions for independent-fit contrasts')
        result[name] = previous.independent(a,b) if len(a) else None
    if meta['role'] == 'holdout':
        p = result['models']['hmc_cnn']['moderation']['psg']
        result['prespecified'] = dict(criterion_met=bool(p['records']>=160 and p['record'][0,2]<0),
                                     primary='wrong-old, direction-matched long minus short',
                                     secondary=('false_cuts', 'exact_misses'), support_threshold=160)
    return result


def evaluate(root, role, digest):
    meta = io.json_checked(root/(role+'_input.json'), digest)
    filename = root/(role+'_counts.npz')
    require(meta['role'] == role and meta['protocol_sha256'] == cohort.protocol() and
            io.file_sha(filename) == meta['counts_sha256'], 'signed counts and protocol')
    with np.load(filename, allow_pickle=False) as p:
        return summarize({k:p[k] for k in p.files}, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--discovery-input-sha256', required=True)
    parser.add_argument('--holdout-input-sha256')
    a = parser.parse_args()
    require(not a.out.exists(), 'never overwrite a score seal')
    pins = {'discovery': a.discovery_input_sha256}
    if a.holdout_input_sha256:
        pins['holdout'] = a.holdout_input_sha256
    doc = dict(protocol_sha256=cohort.protocol(), input_pins=pins, code_sha256=io.file_sha(Path(__file__)),
               metrics=dict(staging=STAGE_METRICS, edges=EDGE_METRICS, recovery=WAIT, outcomes=OUTCOMES))
    doc['cohorts'] = {k:evaluate(a.counts,k,v) for k,v in pins.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    print('ROUND3_SCORE_SHA256='+io.json_atomic(a.out,finite(doc)), flush=True)


if __name__ == '__main__':
    main()
