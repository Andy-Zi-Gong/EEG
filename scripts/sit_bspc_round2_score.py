"""Summarize paired integer tables for the second-round revision."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round2_counts as data


io, r2, require = data.io, data.r2, data.require
DIRECTIONS = tuple(k for k in range(25) if k % 6)
SEQUENCE = ('false_cut', 'exact_miss', *(f'{x}_{m}' for m in ('exact_any', 'exact_typed', 'tol_any', 'tol_typed')
                                          for x in ('missed', 'unmatched', 'f1')))
boot = lru_cache(maxsize=10)(r2.bootstrap_weights)


def pct(key):
    return np.percentile(key, [2.5, 97.5], axis=0)


def effects(values, enough=1, crossed=True):
    """Record x matched seed x endpoint; point, two CIs and omission summaries."""
    n, s, outcomes = values.shape
    require(np.isfinite(values).all(), 'finite paired rates on eligible support')
    absent = np.full((2, outcomes), np.nan)
    center = values.mean(axis=0) if n else np.full((s, outcomes), np.nan)
    point = center.mean(axis=0)
    loo = (s*point-center)/(s-1) if s > 1 else np.full_like(center, np.nan)
    per_seed = np.full((2, s, outcomes), np.nan)
    conditional, joint = absent, absent
    if n >= enough:
        draw = (boot(n) @ values.reshape(n, -1)).reshape(r2.DRAW_COUNT, s, outcomes)
        conditional = pct(draw.mean(axis=1))
        per_seed = pct(draw)
        if crossed:
            joint = pct(np.einsum('ds,dso->do', boot(s, 1), draw))
    return dict(records=n, record=np.vstack((point, conditional)).T,
                crossed=np.vstack((point, joint)).T, seeds=center,
                seed_record=np.concatenate([center[None], per_seed], axis=0).transpose(1, 2, 0), loo=loo)


def contrast(name):
    if name.endswith('_factorial'):
        return {'spacing1': (1, 0, -1, 0), 'spacing2': (0, 1, 0, -1), 'mean': (.5, .5, -.5, -.5),
                'interaction': (1, -1, -1, 1)}
    return {'adj_disp': (1, -1) if name.endswith('hmc_source') else (0, 1, -1, 0)}


def main_vector(name):
    return np.array(contrast(name)['mean' if name.endswith('_factorial') else 'adj_disp'])


def count_by_record(tallies):
    denom = tallies[:, 0, 0].sum(axis=-1)
    require(np.all(tallies.sum(axis=-1) == denom[:, None, None]), 'paired denominator invariant')
    return denom


def rates(tallies):
    denom = count_by_record(tallies)
    ok = denom > 0
    return ok, 100*tallies[ok]/denom[ok, None, None, None]


def summarize_tally(tally, vectors, enough=1):
    ok, values = rates(tally)
    denominator = count_by_record(tally)
    levels = values.mean(axis=(0, 2)) if ok.any() else np.full((tally.shape[1], 3), np.nan)
    out = {'events': int(denominator.sum()), 'records': int(ok.sum()), 'levels': levels,
           'contrasts': {key: effects(np.einsum('a,raso->rso', v, values), enough) for key, v in vectors.items()}}
    return out


def independent(left, right, salt=2):
    """Same recording draws, independent seed draws for the two distinct fit bundles."""
    n, a, k = left.shape
    r, b, q = right.shape
    require(n == r and k == q and n > 0, 'paired records and endpoints')
    point = left.mean(axis=(0, 1))-right.mean(axis=(0, 1))
    d1 = (boot(n) @ left.reshape(n, -1)).reshape(-1, a, k)
    d2 = (boot(n) @ right.reshape(n, -1)).reshape(-1, b, k)
    conditional = pct(d1.mean(axis=1)-d2.mean(axis=1))
    combined = np.einsum('ds,dso->do', boot(a, 1), d1)-np.einsum('ds,dso->do', boot(b, salt), d2)
    return dict(records=n, record=np.vstack([point, conditional]).T, crossed=np.vstack([point, pct(combined)]).T)


def moderation(groups, vector):
    long = groups[:, 3].astype(float)
    short = groups[:, 1:3].sum(axis=1).astype(float)
    l_den, s_den = (x[:, :, 0, 0].sum(axis=-1) for x in (long, short))
    l_tot, s_tot = l_den.sum(axis=1), s_den.sum(axis=1)
    both = (l_tot > 0) & (s_tot > 0)
    weighted = np.minimum(l_den, s_den)
    covered = weighted.sum(axis=1) > 0
    both_groups = 100*(long[both].sum(axis=1)/l_tot[both, None, None, None]-
                       short[both].sum(axis=1)/s_tot[both, None, None, None])
    l_frac, s_frac = [r2.divide(x, u[:, :, None, None, None], missing=0.) for x, u in ((long, l_den), (short, s_den))]
    normalized = weighted[covered]/weighted[covered].sum(axis=1, keepdims=True)
    same_pairs = 100*np.einsum('rd,rdaso->raso', normalized, (l_frac-s_frac)[covered])
    raw, directional = [effects(np.einsum('a,raso->rso', vector, v)) for v in (both_groups, same_pairs)]
    raw.update(long_events=int(l_tot[both].sum()), short_events=int(s_tot[both].sum()))
    directional.update(pairs=int((weighted > 0).sum()), long_events=int(l_den[weighted > 0].sum()),
                       short_events=int(s_den[weighted > 0].sum()))
    return dict(within_record=raw, matched_direction=directional)


def sequence_summary(raw, vectors):
    x = raw.astype(float)
    stable, true, predicted, false, exact, *xs = np.moveaxis(x, -1, 0)
    denominators = (stable, true, *((true, predicted, true+predicted)*4))
    numerators = (false, true-exact, *(a for j in (exact, *xs) for a in (true-j, predicted-j, 2*j)))
    out = {}
    for key, n, denom in zip(SEQUENCE, numerators, denominators):
        ok = (denom > 0).all(axis=(1, 2))
        shared = 100*n[ok]/denom[ok]
        v = {k: effects(np.einsum('a,ras->rs', w, shared)[:, :, None]) for k, w in vectors.items()}
        out[key] = dict(records=int(ok.sum()), levels=shared.mean(axis=(0, 2)),
                        eligible_numerators=n[ok].astype(int).sum(axis=0),
                        eligible_denominators=denom[ok].astype(int).sum(axis=0), contrasts=v)
    return dict(metrics=out, raw_counts=raw.sum(axis=0))


def staging(raw):
    actual = raw.sum(axis=-1)
    calls = raw.sum(axis=-2)
    hits = np.diagonal(raw, axis1=-2, axis2=-1)
    require(np.all(actual.sum(axis=-1) > 0), 'scored stage denominator per recording')
    values = np.stack((np.nanmean(r2.divide(hits, actual), axis=-1),
                       r2.divide(2*hits, actual+calls, missing=0.).mean(axis=-1)), axis=-1)*100
    return values, r2.confusion(raw)


def per_view(arrays, view):
    groups = arrays[view+'__groups']
    matrix = arrays[view+'__matrices']
    vectors = contrast(view)
    v = main_vector(view)
    summaries, directions = {}, {}
    for g, label in enumerate(data.GROUPS):
        cur = groups[:, g]
        summaries[label] = summarize_tally(cur.sum(axis=1), vectors)
        if label not in ('far_both_old', *data.GROUPS[-3:]):
            directions[label] = {str(k): summarize_tally(cur[:, k], {'primary': v}, 20) for k in DIRECTIONS}
    total = groups[:, 0].sum(axis=1)
    removed = {str(d): summarize_tally(total-groups[:, 0, d], {'primary': v}) for d in DIRECTIONS}
    errors = total[:, :, :, 1:].sum(axis=-1)
    ok = (errors > 0).all(axis=(1, 2))
    wrong_old = 100*total[ok, :, :, 1]/errors[ok]
    error_comp = dict(records=int(ok.sum()), levels=wrong_old.mean(axis=(0, 2)),
                      effect=effects(np.einsum('a,ras->rs', v, wrong_old)[:, :, None]))
    _, conf = staging(matrix)
    output = dict(arms=data.SPEC[view][0], seeds=data.SPEC[view][1], groups=summaries, directions=directions,
                  omit=removed, moderation=moderation(groups, v), staging=conf, among_errors=error_comp)
    if view+'__sequence' in arrays:
        output['sequence'] = sequence_summary(arrays[view+'__sequence'], vectors)
    return output


def delta_rates(a, group, vector):
    n = count_by_record(a[:, group].sum(axis=1))
    vals = 100*r2.divide(a[:, group].sum(axis=1), n[:, None, None, None], missing=0.)
    return n, np.einsum('a,raso->rso', vector, vals)


def bridge(arrays):
    out = {}
    for cohort in ('mgh', 'hmc'):
        entry = {}
        for group in ('all', 'run7plus', 'run7plus_strict'):
            g = data.GROUPS.index(group)
            result = {}
            for k in ('original', 'refit') if cohort == 'mgh' else ('original',):
                a, b = [delta_rates(arrays[f'{cohort}_{k}{j}__groups'], g, r2.contrasts('original')['adjacent_displaced'])
                        for j in (5, 7)]
                ok = (a[0] > 0) & (b[0] > 0)
                result[k+'7minus5'] = effects((b[1]-a[1])[ok])
            n, original = delta_rates(arrays[cohort+'_original7__groups'], g, main_vector(cohort+'_original7'))
            ok = n > 0
            for k, v in contrast(cohort+'_factorial').items():
                if k == 'interaction':
                    continue
                n2, f = delta_rates(arrays[cohort+'_factorial__groups'], g, v)
                require(np.array_equal(n, n2), 'exact event support for full bridge')
                result['factorial_'+k+'_minus_original'] = independent(f[ok], original[ok])
            entry[group] = result
        out[cohort] = entry
    return out


def source_comparison(arrays):
    h, f = (staging(arrays[key+'__matrices'])[0] for key in ('mgh_hmc_source', 'mgh_refit5'))
    return {arm: independent(h[:, j], f[:, j+1]) for j, arm in enumerate(data.hfit.ARMS)}


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [json_value(x) for x in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def run(args):
    data.hfit.protocol()
    root = args.counts
    info = io.json_checked(root/'round2_input.json', args.input_sha256)
    path = root/'round2_counts.npz'
    require(info['protocol_sha256'] == data.hfit.PIN and info['groups'] == list(data.GROUPS) and
            info['sequence_fields'] == list(data.SEQUENCE_FIELDS) and info['count_code_sha256'] == io.file_sha(Path(data.__file__)) and
            io.file_sha(path) == info['counts_sha256'], 'locked source counts')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    names = [name for name in data.SPEC if name+'__groups' in arrays]
    require(len(names) in (len(data.SPEC), len(data.SPEC)-1), 'all existing fitted models')
    views = {}
    for name in names:
        views[name] = per_view(arrays, name)
        print('Summarized '+name, flush=True)
    result = dict(protocol_sha256=data.hfit.PIN, input_sha256=args.input_sha256, views=views,
                  bridge=bridge(arrays), source_comparison=source_comparison(arrays) if 'mgh_hmc_source' in views else {},
                  trace=info['trace'], sequence_fields=data.SEQUENCE_FIELDS)
    args.out.mkdir(parents=True, exist_ok=True)
    print('ROUND2_SCORE_SHA256='+io.json_atomic(args.out/'round2_score.json', json_value(result)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=Path, required=True)
    parser.add_argument('--input-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
