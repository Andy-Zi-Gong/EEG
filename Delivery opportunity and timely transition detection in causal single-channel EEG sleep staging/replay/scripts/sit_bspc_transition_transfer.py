"""Replay the Table 2 metrics and delivery-delay sensitivity on frozen calls."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import score_ordered_transitions as scoring
from scripts import sit_bspc_round10_counts as archive
from scripts import sit_bspc_round6_score as original
from scripts import sit_bspc_round4_score as stats
from scripts.sit_bspc_round10_bundle import PINS
from scripts.sit_bspc_round7_counts import ROUND6_COUNTS

io = archive.io
PLAN = Path('decisions/SIT_BSPC_transferable_transition_scoring_20261203.md')
EPOCH = 30000
DEADLINES = (30000, 60000)
DELAYS = (0, 1, 1000, 5000, 15000, 30000, 30001)
WINDOWS = ('post_boundary_input', 'delivery_only')
METRICS = ('recall', 'precision', 'f1', 'unmatched_per_hour')
OFFSETS = (-30000, 0, 30000, 60000, 90000)
ARM_NAMES = ('A', 'D')
BOOT_SEED = 20261225
N_BOOT = 10000
PANELS = {'holdout': ('MGH verification',), 'isruc': ('ISRUC-I R1', 'ISRUC-I R2')}
ARCHITECTURES = archive.c.ARCHITECTURES
SCORES = ('destination', 'exact_untyped', 'exact_ordered', 'symmetric_untyped', 'symmetric_ordered', 'deadline_ordered')


def tally(axis, labels, calls):
    shape = calls.shape[:-1]
    support = np.empty((*shape, 8), dtype=np.int32)
    symmetric = np.empty((*shape, 2, len(OFFSETS)), dtype=np.int32)
    match = np.empty((*shape, 2, len(DEADLINES), len(DELAYS)), dtype=np.int32)
    inclusive = np.empty((*shape, len(DEADLINES)), dtype=np.int32)
    for idx in np.ndindex(shape):
        event = scoring.events(axis, labels[axis], calls[idx])
        support[idx] = astuple(event.counts)
        ordered = scoring.candidate_groups(event)
        untyped = scoring.candidate_groups(event, ordered=False)
        for j, groups in enumerate((untyped, ordered)):
            matched = scoring.symmetric_matches(groups, 2 * EPOCH)
            symmetric[idx + (j,)] = np.bincount(matched // EPOCH + 2, minlength=5)
        for d, deadline in enumerate(DEADLINES):
            inclusive[idx + (d,)] = len(scoring.deadline_matches(ordered, deadline, post_input=False, include_zero=True))
            for w, post_input in enumerate((True, False)):
                for j, delay in enumerate(DELAYS):
                    match[idx + (w, d, j)] = len(scoring.deadline_matches(ordered, deadline, delay, post_input=post_input))
    np.testing.assert_array_equal(match[..., 0, 0, 0], support[..., 7])
    np.testing.assert_array_equal(match[..., 0, :, 0], match[..., 1, :, 0])
    first = match[..., 0, 1, 0]
    ordered = symmetric[..., 1, :]
    io.require((first >= ordered[..., 2:4].sum(axis=-1)).all() and
               (first <= ordered.sum(axis=-1)).all(), 'Symmetric to deadline rematching identity')
    np.testing.assert_array_equal(match[..., 0, 1, 1:6], np.repeat(support[..., 7, None], 5, axis=-1))
    io.require(not match[..., 0, 0, 1:].any() and not match[..., 0, 1, -1].any(), 'Strict delay limits')
    io.require((match[..., 1, :, :] >= match[..., 0, :, :]).all(), 'Input-qualified subsets')
    return support, symmetric, match, inclusive


def assure(source, i, labels, axis, calls, old_axis, old_calls, nine, old, published):
    s, sym, match, _ = nine
    old_n, old_sym, old_match, _ = old
    archived = source.original
    reported = archive.c.r6
    for r, labels_r in enumerate(labels):
        nine_stage = reported.r4.stage_counts(axis, labels_r, calls)
        old_stage = reported.r4.stage_counts(old_axis, labels_r, old_calls)
        np.testing.assert_array_equal(old_stage, archived['wave_classes'][i, r])
        def verify_counts(counts, keys):
            _, stable, false, change, pred, _, cut, pair = np.moveaxis(counts, -1, 0)
            return dict(edges=np.stack((stable, false, change, change-cut, pred), axis=-1),
                        matches=np.stack((cut, pair), axis=-1)[..., None], classes=keys)
        new_counts = verify_counts(s[r], nine_stage)
        independent = reported.exact_summary(axis, labels_r, calls, False)
        for field in new_counts:
            np.testing.assert_array_equal(new_counts[field], independent[field])
        new_counts['types'] = independent['types']
        np.testing.assert_allclose(reported.metrics(new_counts), source.layout[i, r], atol=1e-12, rtol=0, equal_nan=True)
        np.testing.assert_array_equal(verify_counts(old_n[r], old_stage)['edges'], archived['wave_edges'][i, r])
        np.testing.assert_array_equal(old_n[r, ..., 7], archived['wave_types'][i, r, ..., 2].sum(axis=-1))
        if published is not None:
            np.testing.assert_array_equal(old_sym[r], published[i, r, ..., 2, :])
        np.testing.assert_array_equal(old_sym[r].sum(axis=-1), archived['wave_matches'][i, r, ..., 2])
        io.require((sym[r].sum(axis=-1) <= s[r, ..., 3, None]).all(), 'Maximum one match per reference')
        io.require((match[r] <= s[r, ..., 4, None, None, None]).all() and
                   (old_match[r] <= old_n[r, ..., 4, None, None, None]).all(), 'Maximum one match per prediction')


def panel_counts(cohort, i, name, published):
    labels, _, axis, _, _, calls, old_axis, old_calls = cohort.one(name, architecture=True)
    def panels(epoch, forecasts):
        tallies = [tally(epoch, ref, forecasts) for ref in labels]
        return tuple(np.stack(parts) for parts in zip(*tallies))
    nine = panels(axis, calls)
    old = panels(old_axis, old_calls)
    assure(cohort, i, labels, axis, calls, old_axis, old_calls, nine, old, published)
    return old, nine


def divide(x, y):
    return np.divide(x, y, out=np.full(np.broadcast_shapes(x.shape, y.shape), np.nan), where=y > 0)


def rate_array(support, matches):
    expand = (None,) * (matches.ndim - (support.ndim - 1))
    def field(i):
        return support[..., i][(...,) + expand]
    r, p, e = field(3), field(4), field(0)
    return np.stack((100 * divide(matches, r), np.where(r > 0, 100 * divide(matches, p), np.nan),
                     np.where(r > 0, 200 * divide(matches, r+p), np.nan), divide(120*(p-matches), e)), axis=-1)


def estimate(values, weights):
    size = np.isfinite(values).sum(axis=2)
    means = divide(np.nansum(values, axis=2), size)
    return stats.summarize_record(means, weights)


def summarize(support, symmetric, match, inclusive, weights):
    sym = symmetric.sum(axis=-1)
    bin_rates = rate_array(support, symmetric[..., 1, :])[..., 0]
    deadlines = rate_array(support, match)
    clock = deadlines[..., 0]
    post, window = clock[..., 0, 1, 0], clock[..., 1, 1, 0]
    sym_rates = rate_array(support, sym)
    exact = rate_array(support, support[..., [5, 6, 7]])[..., 0]
    match_recall = sym_rates[..., 1, 0]
    components = np.stack((bin_rates[..., 0], bin_rates[..., 1], bin_rates[..., 4],
                           post-bin_rates[..., 2:4].sum(axis=-1), match_recall-post), axis=-1)
    scores = np.concatenate((exact, sym_rates[..., 0], post[..., None]), axis=-1)
    np.testing.assert_array_equal(post, window)
    include_boundary = rate_array(support, inclusive)
    delivery = deadlines[..., 1, :, :, :]
    delivery_gap = delivery - deadlines[..., 0, :, :, :]
    post_loss = deadlines[..., 0, :, :1, :] - deadlines[..., 0, :, :, :]
    contrast = dict(table2=estimate((scores[:, 0]-scores[:, 1])[:, None], weights)[0],
                    deadline_minus_symmetric=estimate(((post[:, 0]-post[:, 1])-
                                                       (match_recall[:, 0]-match_recall[:, 1]))[:, None], weights)[0])
    def by_seed(values):
        return divide(np.nansum(values, axis=0), np.isfinite(values).sum(axis=0))
    return dict(scores=dict(zip(SCORES, np.moveaxis(estimate(scores, weights), 1, 0))),
                decomposition=estimate(components, weights), deadlines=estimate(deadlines, weights),
                inclusive_at_zero_delay=estimate(include_boundary, weights),
                deadline_delay_loss=estimate(post_loss, weights), delivery_minus_post_input=estimate(delivery_gap, weights),
                delivery_delay_change=estimate(delivery-delivery[..., :1, :], weights),
                layout_contrast=contrast,
                per_seed=dict(scores=by_seed(scores), decomposition=by_seed(components), deadlines=by_seed(deadlines)),
                support=dict(psgs=len(support), scored_edges=int(support[:, 0, 0, 0].sum()),
                             changes=int(support[:, 0, 0, 3].sum()),
                             psgs_with_changes=int(np.count_nonzero(support[:, 0, 0, 3])),
                             defined_precision_psgs=np.any((support[..., 3] > 0) & (support[..., 4] > 0), axis=2).sum(axis=0)))


def report_tables(panels, dest):
    with (dest/'metrics.csv').open('w', encoding='utf-8', newline='') as f:
        out = csv.writer(f)
        out.writerow(('grid', 'reference', 'model', 'layout', 'metric', 'estimate', 'ci95_low', 'ci95_high'))
        component_names = ('symmetric_delivered_minus30s_pp', 'symmetric_delivered_0s_pp',
                           'symmetric_delivered_plus90s_pp', 'rematching_gain_pp', 'symmetric_minus_deadline_pp')
        for grid, refs in panels.items():
            for ref, models in refs.items():
                for model, data in models.items():
                    for i, arm in enumerate(ARM_NAMES):
                        for key, values in data['scores'].items():
                            out.writerow((grid, ref, model, arm, key, *values[i]))
                        for key, values in zip(component_names, data['decomposition'][i]):
                            out.writerow((grid, ref, model, arm, key, *values))
                    for key, values in zip(data['scores'], data['layout_contrast']['table2']):
                        out.writerow((grid, ref, model, 'A-D', key, *values))
                    out.writerow((grid, ref, model, 'A-D', 'deadline_minus_symmetric_contrast_pp',
                                  *data['layout_contrast']['deadline_minus_symmetric']))
    with (dest/'delay_sensitivity.csv').open('w', encoding='utf-8', newline='') as f:
        out = csv.writer(f)
        out.writerow(('grid', 'reference', 'model', 'layout', 'window', 'deadline_ms', 'added_delay_ms',
                      'metric', 'estimate', 'ci95_low', 'ci95_high'))
        for grid, refs in panels.items():
            for ref, models in refs.items():
                for model, data in models.items():
                    for arm, win, d, l, j in np.ndindex(data['deadlines'].shape[:-1]):
                        scales = (grid, ref, model, ARM_NAMES[arm], WINDOWS[win], DEADLINES[d], DELAYS[l], METRICS[j])
                        out.writerow((*scales, *data['deadlines'][arm, win, d, l, j]))
                    for arm, d, j in np.ndindex(data['inclusive_at_zero_delay'].shape[:-1]):
                        scales = (grid, ref, model, ARM_NAMES[arm], 'delivery_including_boundary', DEADLINES[d], 0, METRICS[j])
                        out.writerow((*scales, *data['inclusive_at_zero_delay'][arm, d, j]))


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    panels = {'original': {}, 'nine_lag': {}}
    provenance = {}
    evidence = args.evidence
    rng = np.random.default_rng(BOOT_SEED)
    # Replay the resampling stream in the order used for the original Table 2.
    first, _ = original.load(evidence/'round6/counts', 'discovery', ROUND6_COUNTS['discovery'])
    rng.multinomial(len(first['scored']), np.full(len(first['scored']), 1/len(first['scored'])), size=N_BOOT)
    for role, raw in (('holdout', args.mgh_verification), ('isruc', args.isruc)):
        path = evidence/'round10/layout_counts'/f'{role}.json'
        stamp = io.json_checked(path, args.layout_pins[role])
        if role == 'holdout':
            _, checksums, _, _ = io.catalog(raw, fetch=False)
            for name in stamp['scored']:
                head, _, stage, wfdb = io.keys(name)
                for relative in (head, stage, wfdb):
                    io.require(io.file_sha(raw/relative) == checksums[relative], 'Use the local verified MGH inputs')
        cohort = archive.Cohort(SimpleNamespace(role=role, raw=raw, evidence=evidence,
                                  isruc_prediction=evidence/'round10/isruc_prediction',
                                  isruc_sha256=PINS['isruc_prediction/sealed.json']))
        slips, cohort.original = original.load(evidence/'round6/counts', role, ROUND6_COUNTS[role])
        np.testing.assert_array_equal(cohort.names, slips['scored'])
        io.require(stamp['scored'] == cohort.names and io.file_sha(path.with_suffix('.npz')) ==
                   stamp['layout_counts_sha256'], 'Issued architecture bank for the same records')
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as bank:
            cohort.layout = bank['architecture']
        published = cohort.prior['timing']
        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, results in enumerate(pool.map(lambda item: panel_counts(cohort, *item, published), enumerate(cohort.names)), 1):
                rows.append(results)
                if i % 32 == 0 or i == len(cohort.names):
                    print(f'{role}: {i}/{len(cohort.names)} PSGs', flush=True)
        weights = rng.multinomial(len(rows), np.full(len(rows), 1/len(rows)), size=N_BOOT).astype(float)
        provenance[role] = dict(architecture_bank=io.file_sha(path), original_count_bank=ROUND6_COUNTS[role],
                                output_seal=archive.c.previous.R6_PRED[role],
                                gru_input_seal=cohort.cells_pin,
                                spectral_input_seal=cohort.cells_pin if cohort.isruc else archive.R4_PRED[role],
                                original_symmetric_bins_verified=True, nine_lag_exact_metrics_verified=True)
        for g, (grid, names) in enumerate(zip(panels, (ARCHITECTURES[:1], ARCHITECTURES))):
            arrays = tuple(np.stack(parts) for parts in zip(*(row[g] for row in rows)))
            for p, ref in enumerate(PANELS[role]):
                panels[grid][ref] = {}
                for a, model in enumerate(names):
                    at = (slice(None), p, a) if g else (slice(None), p)
                    data = summarize(*(part[at] for part in arrays), weights)
                    panels[grid][ref][model] = data
                    print(grid, ref, model, np.round(data['decomposition'][:, -1, 0], 3).tolist(), flush=True)
    meta = dict(protocol_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)),
                scorer_sha256=io.file_sha(Path(scoring.__file__)), arms=list(ARM_NAMES), windows=list(WINDOWS),
                metrics=list(METRICS), score_order=list(SCORES), seeds=list(archive.c.r5.SEEDS),
                interval_order=['estimate', 'ci95_low', 'ci95_high'], deadlines_ms=list(DEADLINES), delays_ms=list(DELAYS),
                decomposition_order=['available_at_minus30s_pp', 'available_at_0s_pp', 'available_at_90s_pp',
                                     'rematching_gain_pp', 'symmetric_minus_deadline_pp'],
                bootstrap_seed=BOOT_SEED, bootstrap_draws=N_BOOT, provenance=provenance, panels=panels)
    report_tables(panels, args.out)
    print(f'Report SHA-256 {io.json_atomic(args.out/"transition_transfer.json", original.r3_score.finite(meta))}', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('evidence', 'mgh-verification', 'isruc', 'out'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--holdout-layout-pin', required=True)
    cli.add_argument('--isruc-layout-pin', required=True)
    cli.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    args = cli.parse_args()
    args.layout_pins = {'holdout': args.holdout_layout_pin, 'isruc': args.isruc_layout_pin}
    run(args)


if __name__ == '__main__':
    main()
