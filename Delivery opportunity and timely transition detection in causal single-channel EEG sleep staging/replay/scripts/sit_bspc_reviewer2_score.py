"""Count stage composition, directional errors, staging performance and timing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts import sit_bspc_mgh_primary_replay as primary
from scripts import sit_bspc_mgh_reference as reference
from scripts import sit_bspc_mgh_release as mgh


ROOT = Path('E:/data/EEG_pilot_runs/sit_bspc_reviewer2_v1')
PRIOR = ROOT.parent/'sit_bspc_external_windows_v1'
PLAN = Path('decisions/SIT_BSPC_reviewer2_20261201.md')
PLAN_SHA = '5a2777fc7309f9099dd2c754a059becfb8a3266263ebd146d9d70971d06d6347'
STAGES = ('Wake', 'N1', 'N2', 'N3', 'REM')
OUTCOMES = ('new', 'old', 'other')
COMPOSITION = ('old', 'new', 'other', 'unknown')
GROUPS = ('all', 'run2_3', 'run4_6', 'run7plus', 'censored', 'run7plus_strict', 'far_both_old')
ORIGINAL = ('CNN_current', 'CNN_near', 'CNN_displaced', 'vote3')
FACTORIAL = ('near_pair', 'near_gap', 'far_pair', 'far_gap')
OLD_SEEDS = (20261201, 20261202)
FACTOR_SEEDS = (20261203, 20261204, 20261205, 20261206)
REFIT_SEEDS = (*OLD_SEEDS, *range(20261207, 20261215))
LAGS = ((2, 1), (3, 1), (6, 5), (7, 5))
SPECS = {name: (FACTORIAL, FACTOR_SEEDS, LAGS) if name.endswith('_factorial') else
         (ORIGINAL, REFIT_SEEDS if name == 'mgh_refit' else OLD_SEEDS, ((0, 0), LAGS[0], LAGS[2], LAGS[0]))
         for name in ('mgh_common', 'hmc_common', 'mgh_factorial', 'hmc_factorial', 'mgh_continuous', 'mgh_refit')}
DRAW_COUNT, DRAW_SEED = 20000, 20261130
require = mgh.require


def divide(numerator, denominator, missing=np.nan):
    dims = np.broadcast_shapes(np.shape(numerator), np.shape(denominator))
    return np.divide(numerator, denominator, out=np.full(dims, missing, dtype=float), where=denominator != 0)


def label_vector(gold, size):
    y = np.full(size, -1, dtype=np.int8)
    y[gold['ids']] = gold['y']
    require(np.all((-1 <= y) & (y < 5)), 'known reference codes or unknown')
    return y


def set_membership(labels, at):
    old = labels[at-1]
    lookback = at[:, None]-np.arange(1, 8)[None, :]
    history = np.where(lookback >= 0, labels[lookback.clip(min=0)], -1)
    run = np.cumprod(history == old[:, None], axis=1).sum(axis=1)
    complete = (run == 7) | (history[np.arange(len(at)), np.minimum(run, 6)] >= 0)
    strict = (at+1 < len(labels)) & (labels[np.minimum(at+1, len(labels)-1)] == labels[at])
    far_both = np.all(history[:, [5, 4]] == old[:, None], axis=1)
    flags = np.stack((np.ones(len(at), dtype=bool), complete & (run < 4), complete & (run >= 4) & (run < 7),
                      run == 7, ~complete, (run == 7) & strict, far_both))
    require(np.all(run >= 2) and np.all(flags[1:5].sum(axis=0) == 1), 'exclusive preceding run categories')
    # Independent walk back along the reference clock, including unknown prefixes.
    for i, t in enumerate(at):
        first = t-1
        while first > 0 and t-first < 7 and labels[first-1] == labels[t-1]:
            first -= 1
        length = t-first
        i_group = (3 if length == 7 else 4 if first == 0 or labels[first-1] < 0 else 1 if length < 4 else 2)
        require(length == run[i] and flags[i_group, i], 'scalar and vector preceding run tallies')
    return flags


def bin_counts(codes, shape):
    return np.bincount(codes.ravel(), minlength=int(np.prod(shape))).reshape(shape)


def count_view(labels, axis, picks, lags):
    arms, seeds, n = picks.shape
    require(n == len(axis) and (axis >= 6).all(), 'physical matching axis')
    gold = labels[axis]
    known = gold >= 0
    matched = (labels[axis-2] == labels[axis-1]) & (labels[axis-1] >= 0) & known & (gold != labels[axis-1])
    at = axis[matched]
    before, after = labels[at-1], labels[at]
    predictions = picks[:, :, matched].transpose(2, 0, 1)
    kind = np.where(predictions == after[:, None, None], 0, np.where(predictions == before[:, None, None], 1, 2))
    direction = 5*before.astype(int)+after
    index = np.arange(arms*seeds).reshape(arms, seeds)
    code = (direction[:, None, None]*arms*seeds+index)*3+kind
    groups = np.stack([bin_counts(code[use], (5, 5, arms, seeds, 3)) for use in set_membership(labels, at)])
    require(np.array_equal(groups[0], groups[1:5].sum(axis=0)), 'partition of all first switches')
    comp = np.zeros((arms, 4, 4), dtype=np.int64)
    for arm, pair in enumerate(lags):
        if pair == (0, 0):
            continue
        past = labels[at[:, None]-pair]
        role = np.select([past == before[:, None], past == after[:, None], past < 0], [0, 1, 3], default=2)
        comp[arm] = bin_counts(4*role[:, 0]+role[:, 1], (4, 4))
    require(comp[0, 0, 0] == len(at) if arms == 4 and lags == LAGS else comp[1, 0, 0] == len(at),
            'adjacent always sees two preceding-stage labels')
    matrices = np.empty((arms, seeds, 5, 5), dtype=np.int64)
    for i, model in enumerate(picks[:, :, known]):
        for j, p in enumerate(model):
            matrices[i, j] = bin_counts(5*gold[known].astype(int)+p, (5, 5))
    valid = (at+2 < len(labels)) & (labels[np.minimum(at+1, len(labels)-1)] == after) & \
            (labels[np.minimum(at+2, len(labels)-1)] == after) & np.isin(at+1, axis) & np.isin(at+2, axis)
    observed = at[valid]
    time_picks = picks[:, :, np.searchsorted(axis, observed[:, None]+np.arange(3))]
    finds = time_picks == labels[observed][None, None, :, None]
    timing = np.where(finds.any(axis=-1), finds.argmax(axis=-1), 3)
    hist = np.stack([(timing == k).sum(axis=-1) for k in range(4)], axis=-1)
    require(np.all(hist.sum(axis=-1) == len(observed)), 'four timing levels exhaust sustained switches')
    return dict(groups=groups, comp=comp, matrices=matrices, timing=hist)


def per_record(labels, wave_ids, views):
    wave = np.zeros(len(labels), dtype=bool)
    wave[wave_ids] = True
    code = labels.astype(int)+1
    qc = np.stack([bin_counts(code[use], (6,)) for use in (np.ones(len(wave), dtype=bool), wave)])
    values = {name: count_view(labels, axis, predictions, SPECS[name][2]) for name, (axis, predictions) in views.items()}
    return values, qc


def freeze_arrays(args, base):
    # The earlier evaluator verifies its model, source and prediction receipts before target stages are opened.
    from scripts import sit_bspc_external_score as frozen

    p = base['prediction_sha256']
    store, folder, old_hmc, waves, sums, _ = frozen.check_seals(args.prior, args.mgh_data, p, base['factorial_fit_sha256'])
    new = {}
    pins = {}
    for name in ('continuous', 'refit'):
        pin = getattr(args, name+'_sha256')
        if pin is None:
            continue
        seal = mgh.json_checked(args.out/name/'sealed.json', pin)
        scope = seal['binding']
        model_pin = mgh.file_sha(args.out/'refit_fit'/'fit.json') if name == 'refit' else frozen.factorial.FIT_PIN
        require(scope['fit_sha256'] == model_pin and scope['protocol_sha256'] == PLAN_SHA and scope['role'] == name and
                scope['target_reference_reads'] == 0 and scope['source_score_sha256'] == primary.SCORE_SHA256 and
                scope['wave_sha256'] == base['wave_sha256'] and scope['arms'] == list(ORIGINAL) and
                scope['seeds'] == list(SPECS['mgh_'+name][1]) and
                scope['code_sha256'] == mgh.file_sha(Path(__file__).with_name('sit_bspc_reviewer2_predict.py')) and
                list(seal['rows']) == list(waves), 'frozen predictions for revision, same roster and source receipts')
        new[name] = {}
        for r, row in seal['rows'].items():
            source = waves[r]
            require(row['binding'] == dict(scope=scope, n_full=source['n_full'], header_sha256=source['hea_sha256'],
                                           signal_sha256=source['mat_sha256']), 'source hashes and physical axis retained')
            payload = frozen.predict.read_npz(args.out/name/(r+'.npz'), row['npz_sha256'], frozen.HAS_FACTORIAL_KEYS)
            original = store['mgh_original'][r]
            axis = original['common']
            pred = payload['predictions']
            require(np.array_equal(payload['grid'], axis) and np.array_equal(payload['wave_ids'], original['wave_ids']) and
                    pred.shape == (4, len(scope['seeds']), len(axis)) and pred.dtype == np.uint8 and np.all(pred < 5),
                    'same frozen supports and complete revision predictions')
            new[name][r] = axis, pred
        pins[name] = pin
    return frozen, store, folder, old_hmc, waves, sums, new, pins


def make_mgh_job(frozen, original, factor, revised):
    axis, methods = frozen.switch_views(original)['common']
    views = {'mgh_common': (axis, np.stack(list(methods.values()))),
             'mgh_factorial': (factor['grid'], factor['predictions']), **revised}
    return original['wave_ids'], views


def produce_counts(args, base):
    frozen, store, folder, old_hmc, waves, sums, new, pins = freeze_arrays(args, base)
    print('Seals and physical axes verified before reference scoring.', flush=True)
    original_store, factorial_store = store['mgh_original'], store['mgh_factorial']

    def read_mgh(name):
        header = waves[name]['header']
        gold, _ = reference.decode_record(args.mgh_data, name, sums, header)
        ids, views = make_mgh_job(frozen, original_store[name], factorial_store[name],
                                  {'mgh_'+k: d[name] for k, d in new.items()})
        values, qc = per_record(label_vector(gold, waves[name]['n_full']), ids, views)
        changes = {}
        base = views['mgh_common'][1]
        if 'continuous' in new:
            same = views['mgh_continuous'][1]
            require(np.array_equal(same[[0, 3]], base[[0, 3]]), 'unchanged current and vote under FIR sensitivity')
            changes['mgh_fir_changed'] = np.stack([(same != base).sum(axis=-1), np.full(base.shape[:2], base.shape[-1])])
        if 'refit' in new:
            same = views['mgh_refit'][1][:, :2]
            changes['mgh_nominal_seed_changed'] = np.stack([(same != base).sum(axis=-1), np.full(base.shape[:2], base.shape[-1])])
        return values, qc, changes

    def read_hmc(job):
        _, start, n_full, old, factor, edf, text = job
        release, hscore = frozen.original.release, frozen.archived.hscore
        gold, _ = hscore.reference(hscore.checked_reference(release.ROOT, *edf), datetime.fromisoformat(start), n_full,
                                   text=hscore.checked_reference(release.ROOT, *text))
        axis, methods = frozen.switch_views(old, hmc=True, n_full=n_full)['common']
        views = dict(hmc_common=(axis, np.stack(list(methods.values()))), hmc_factorial=(factor['grid'], factor['predictions']))
        values, qc = per_record(label_vector(gold, n_full), old['CNN_current_ids'], views)
        return values, qc, {}

    data = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for cohort, method, items in (('hmc', read_hmc, list(frozen.hmc_jobs(store, folder, old_hmc))),
                                      ('mgh', read_mgh, list(waves))):
            count, qc, changes = [], [], []
            for i, (views, selection, update) in enumerate(pool.map(method, items), 1):
                count.append(views)
                qc.append(selection)
                changes.append(update)
                if i % 32 == 0 or i == len(items):
                    print(f'{cohort}: {i}/{len(items)}', flush=True)
            data[cohort+'_qc'] = np.stack(qc)
            for name, v in count[0].items():
                for key in v:
                    data[name+'_'+key] = np.stack([row[name][key] for row in count]).astype(np.uint16)
            for key in changes[0]:
                data[key] = np.stack([row[key] for row in changes])
    return data, pins


def audit_counts(data, base):
    for name in ('mgh_common', 'hmc_common', 'mgh_factorial', 'hmc_factorial'):
        cohort, view = name.split('_', 1)
        old = base['outcomes'][cohort]
        coverage = old['coverage'][view]
        counts = data[name+'_groups'][:, 0]
        support = counts[:, :, :, 0, 0, :].sum(axis=-1)
        require(support.sum() == coverage['first'], 'reproduced paired first-switch count')
        require(data[name+'_timing'][:, 0, 0].sum() == coverage['sustained_observed'], 'reproduced sustained count')
        for i, arm in enumerate(SPECS[name][0]):
            earlier = old['grids'][view]['pooled'][arm]
            np.testing.assert_array_equal(counts[:, :, :, i].sum(axis=(1, 2)), old['first_switch_integer_audit'][view][arm])
            previous_pairs = np.asarray(earlier['switch_counts_by_seed'])[:, base['definition_order'].index('first')]
            np.testing.assert_array_equal(counts[:, :, :, i].sum(axis=0).transpose(2, 0, 1, 3), previous_pairs)
            np.testing.assert_array_equal(data[name+'_matrices'][:, i].sum(axis=0), earlier['matrices_by_seed'])
        qc = data[cohort+'_qc']
        require(qc[:, 0, 1:].sum() == old['coverage']['reference']['scored'] and
                qc[:, 1].sum() == old['valid_waveform'], 'reproduced complete reference and waveform support')
    print('Four frozen views match every archived original first-switch tally, directed count and confusion matrix.', flush=True)


@lru_cache(maxsize=8)
def bootstrap_weights(n, salt=0):
    draws = np.random.default_rng(DRAW_SEED+salt).integers(n, size=(DRAW_COUNT, n))
    offset = n*np.arange(DRAW_COUNT)[:, None]
    return np.bincount((draws+offset).ravel(), minlength=DRAW_COUNT*n).reshape(DRAW_COUNT, n)/n


def intervals(values, enough=1):
    n = len(values)
    if n == 0:
        return np.full((3, *values.shape[1:]), np.nan).tolist()
    mean = values.mean(axis=0)
    if n < enough:
        return np.stack([mean, np.full_like(mean, np.nan), np.full_like(mean, np.nan)]).tolist()
    draw = bootstrap_weights(n) @ values.reshape(n, -1)
    limits = np.percentile(draw, [2.5, 97.5], axis=0).reshape(2, *values.shape[1:])
    return np.concatenate([mean[None], limits]).tolist()


def contrasts(name):
    if name.endswith('_factorial'):
        return {'shift_pair': (1, 0, -1, 0), 'shift_gap': (0, 1, 0, -1), 'shift_average': (.5, .5, -.5, -.5),
                'spacing_near': (1, -1, 0, 0), 'spacing_far': (0, 0, 1, -1), 'interaction': (1, -1, -1, 1)}
    return {'adjacent_displaced': (0, 1, -1, 0), 'adjacent_current': (-1, 1, 0, 0), 'adjacent_vote': (0, 1, 0, -1)}


def rate_summary(tally, vectors, enough=1, level=True):
    support = tally[:, 0, 0, :].sum(axis=-1)
    require(np.all(tally.sum(axis=-1) == support[:, None, None]), 'same switch denominator by arm and seed')
    chosen = support > 0
    rates = 100*tally[chosen]/support[chosen, None, None, None]
    effects = np.einsum('ca,raso->rsco', np.array(list(vectors.values())), rates, optimize=True)
    stats = dict(zip(vectors, np.asarray(intervals(effects.mean(axis=1), enough)).transpose(1, 0, 2).tolist()))
    pooled = 100*divide(tally.sum(axis=(0, 2)), support.sum()*tally.shape[2])
    result = dict(events=int(support.sum()), records=int(chosen.sum()), effects=stats, pooled=pooled.tolist(),
                  levels=(rates.mean(axis=(0, 2)).tolist() if len(rates) else np.full_like(pooled, np.nan).tolist()))
    if level:
        result['seed_effects'] = effects.mean(axis=0).transpose(1, 0, 2).tolist() if len(rates) else []
    return result


def confusion(matrices):
    actual, assigned = matrices.sum(axis=-1), matrices.sum(axis=-2)
    hit = np.diagonal(matrices, axis1=-2, axis2=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        recall = divide(hit, actual)
        ba = np.nanmean(np.nanmean(recall, axis=-1), axis=(0, 2))*100
    f1 = divide(2*hit, actual+assigned, missing=0).mean(axis=-1).mean(axis=(0, 2))*100
    counts = matrices.sum(axis=0)
    pooled = counts.sum(axis=1)
    hit = np.diagonal(pooled, axis1=-2, axis2=-1)
    actual, assigned = pooled.sum(axis=-1), pooled.sum(axis=-2)
    return dict(matrices_by_seed=counts.tolist(), scored_by_stage=matrices[:, 0, 0].sum(axis=(0, 2)).tolist(),
                record_ba=ba.tolist(), record_macro_f1=f1.tolist(),
                pooled_precision=(100*divide(hit, assigned)).tolist(), pooled_recall=(100*divide(hit, actual)).tolist(),
                pooled_f1=(100*divide(2*hit, actual+assigned)).tolist())


def summarize_timing(hist, weights):
    denom = hist[:, 0, 0].sum(axis=-1)
    require(np.all(hist.sum(axis=-1) == denom[:, None, None]), 'paired sustained denominator by model and seed')
    ok = denom > 0
    rates = hist[ok] / denom[ok, None, None, None]
    distribution = rates.mean(axis=(0, 2))
    times = np.arange(4)*30
    pooled = hist.sum(axis=(0, 2))
    cdf = np.cumsum(pooled, axis=1)/pooled.sum(axis=1, keepdims=True)
    quantiles = [times[np.argmax(cdf >= q, axis=1)].tolist() for q in (.25, .5, .75)]
    e = np.einsum('ca,rak->rck', np.array(list(weights.values())), rates.mean(axis=2), optimize=True)
    endpoints = np.stack([e @ times, 100*e[:, :, 3]], axis=-1)
    return dict(events=int(denom.sum()), records=int(ok.sum()), per_record_distribution=distribution.tolist(),
                pooled_distribution=(pooled/pooled.sum(axis=1, keepdims=True)).tolist(), pooled_quartiles=quantiles,
                means=(distribution @ times).tolist(), effects=dict(zip(weights, np.asarray(intervals(endpoints)).transpose(1, 0, 2).tolist())))


def summarize_view(data, name):
    tally = data[name+'_groups']
    vectors = contrasts(name)
    groups = {k: rate_summary(tally[:, i].sum(axis=(1, 2)), vectors) for i, k in enumerate(GROUPS)}
    arms, seeds, _ = SPECS[name]
    total = tally[:, 0]
    long = tally[:, 3]
    directs = {}
    subset = dict(all=total, run7plus=long)
    shifts = {k: w for k, w in vectors.items() if k in ('adjacent_displaced', 'shift_pair', 'shift_gap', 'shift_average')}
    removed = {}
    scores = total[:, :, :, 0, 0].sum(axis=(1, 2, 3))
    for label, arrays in subset.items():
        directs[label] = []
        for old in range(5):
            for new in range(5):
                if old == new:
                    continue
                stats = rate_summary(arrays[:, old, new], shifts, enough=20, level=False)
                directs[label].append(dict(old=old, new=new, **stats))
                if label == 'all':
                    remaining = arrays.sum(axis=(1, 2))-arrays[:, old, new]
                    keep = {k: v for k, v in shifts.items() if k in ('adjacent_displaced', 'shift_average')}
                    removed[f'{old}_{new}'] = rate_summary(remaining, keep, level=False)
    long_raw = long.sum(axis=(1, 2))
    shorter = tally[:, [1, 2]].sum(axis=(1, 2, 3))
    n_long, n_short = (arr[:, 0, 0, :].sum(axis=1) for arr in (long_raw, shorter))
    both = (n_long > 0) & (n_short > 0)
    l_diff = 100*long_raw[both].mean(axis=2)/n_long[both, None, None].astype(float)
    s_diff = 100*shorter[both].mean(axis=2)/n_short[both, None, None].astype(float)
    moderation = np.einsum('ca,rao->rco', np.asarray(list(vectors.values())), l_diff-s_diff, optimize=True)
    mod = dict(records=int(both.sum()), effects=dict(zip(vectors, np.asarray(intervals(moderation)).transpose(1, 0, 2).tolist())))
    return dict(arms=arms, seeds=seeds, groups=groups, directed=directs, leave_one_direction_out=removed,
                composition_joint=data[name+'_comp'].sum(axis=0).tolist(), long_minus_short=mod,
                switches_per_record=np.percentile(scores, [0, 25, 50, 75, 100]).tolist(),
                staging=confusion(data[name+'_matrices']), timing=summarize_timing(data[name+'_timing'], vectors))


def seed_stats(counts):
    all_switches = counts[:, 0].sum(axis=(1, 2))
    support = all_switches[:, 0, 0].sum(axis=-1)
    ok = support > 0
    effects = 100*(all_switches[ok, 1, :, 1].astype(float)-all_switches[ok, 2, :, 1])/support[ok, None]
    record_resamples = bootstrap_weights(len(effects)) @ effects
    seed_resamples = bootstrap_weights(effects.shape[1], salt=1)
    paired = np.einsum('ds,ds->d', record_resamples, seed_resamples)
    per_seed = effects.mean(axis=0)
    return dict(seed_effects=per_seed.tolist(), sd=float(np.std(per_seed, ddof=1)),
                record_only=intervals(effects.mean(axis=1)), per_seed_record_interval=intervals(effects),
                crossed=[float(effects.mean()), *np.percentile(paired, [2.5, 97.5]).tolist()])


def compare_fir(data):
    old = data['mgh_common_groups'][:, 0].sum(axis=(1, 2))
    new = data['mgh_continuous_groups'][:, 0].sum(axis=(1, 2))
    support = old[:, 0, 0, :].sum(axis=-1)
    ok = support > 0
    difference = (new[ok].astype(float)-old[ok]).mean(axis=2)*100/support[ok, None, None]
    shift = difference[:, 1]-difference[:, 2]
    change = data['mgh_fir_changed'].sum(axis=0)
    return dict(change_percent_by_arm_seed=(100*change[0]/change[1]).tolist(), difference_in_contrast=intervals(shift))


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def compute(data, base):
    audit_counts(data, base)
    result = dict(stage_order=STAGES, outcome_order=OUTCOMES, composition_order=COMPOSITION,
                  qc={name: data[name+'_qc'].sum(axis=0).tolist() for name in ('mgh', 'hmc')},
                  views={name: summarize_view(data, name) for name in SPECS if name+'_groups' in data})
    if 'mgh_continuous_groups' in data:
        result['fir'] = compare_fir(data)
    if 'mgh_refit_groups' in data:
        result['training'] = seed_stats(data['mgh_refit_groups'])
        change = data['mgh_nominal_seed_changed'].sum(axis=0)
        result['training']['nominal_seed_prediction_changes'] = (100*change[0]/change[1]).tolist()
    primary_result = np.array(result['views']['mgh_common']['groups']['all']['effects']['adjacent_displaced'])[:, 1]
    key = base['decision']['primary']
    np.testing.assert_allclose(primary_result, [key['mean'], *key['ci95']], rtol=0, atol=1e-12)
    return clean(result)


def run(args):
    require(mgh.file_sha(PLAN) == PLAN_SHA, 'fixed review sensitivity protocol')
    base = mgh.json_checked(args.prior/'scored_aligned.json', primary.SCORE_SHA256)
    args.out.mkdir(parents=True, exist_ok=True)
    filename = args.name
    count_path = args.out/(filename+'_counts.npz')
    meta_path = args.out/(filename+'_input.json')
    output = args.out/(filename+'.json')
    if args.from_counts:
        provenance = mgh.json_checked(meta_path)
        require(mgh.file_sha(count_path) == provenance['counts_sha256'], 'integer score input SHA-256')
        with np.load(count_path, allow_pickle=False) as arrays:
            data = {k: arrays[k] for k in arrays.files}
    else:
        require(not output.exists(), 'choose a separate name for a fresh score')
        data, pins = produce_counts(args, base)
        provenance = dict(protocol_sha256=PLAN_SHA, base_sha256=primary.SCORE_SHA256, prediction_sha256=pins,
                          scorer_sha256=mgh.file_sha(Path(__file__)), counts_sha256=mgh.npz_atomic(count_path, **data))
        mgh.json_atomic(meta_path, provenance)
    document = dict(provenance=provenance, **compute(data, base))
    if args.from_counts:
        require(document == mgh.json_checked(output), 'complete independent integer-table replay')
        print('All reviewer sensitivity estimates reproduced from frozen per-record integer counts.', flush=True)
    else:
        print('REVIEW2_SCORE_SHA256='+mgh.json_atomic(output, document), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=PRIOR)
    parser.add_argument('--out', type=Path, default=ROOT)
    parser.add_argument('--mgh-data', type=Path, default=mgh.ROOT)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--name', default='review2_score')
    parser.add_argument('--continuous-sha256')
    parser.add_argument('--refit-sha256')
    parser.add_argument('--from-counts', action='store_true')
    args = parser.parse_args()
    require(1 <= args.workers <= 12 and args.name.isidentifier(), 'valid workers and score basename')
    run(args)


if __name__ == '__main__':
    main()
