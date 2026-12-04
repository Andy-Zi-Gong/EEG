"""Recount current-stage notifications from the authenticated frozen prediction banks."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import sit_bspc_clock_components as clocks
from scripts import sit_bspc_stage_at_delivery as delivery
from scripts import sit_bspc_transition_transfer as base

io = base.io
PLAN = Path('decisions/SIT_BSPC_stage_at_delivery_20261203.md')
PLAN_PIN = 'ba59c0d4673f2659d75e8bf6405ee843a007babeb0133edd13b5c5c943bba207'
CONDITIONS = ((60000, 0), (60000, 1), (60001, 1))


def provenance():
    io.require(io.file_sha(PLAN) == PLAN_PIN, 'Frozen stage-at-delivery analysis protocol')
    return dict(protocol_sha256=PLAN_PIN, analysis_code_sha256=io.file_sha(Path(__file__)),
                delivery_code_sha256=io.file_sha(Path(delivery.__file__)),
                scorer_sha256=io.file_sha(Path(delivery.scoring.__file__)),
                metric_order=delivery.METRICS, endpoint_order=delivery.ENDPOINTS,
                stratum_order=delivery.STRATA, interval_order=('estimate', 'ci95_low', 'ci95_high'))


def summaries(values, weights):
    """Return rates summarized across seeds within PSG, then across PSGs."""
    return base.estimate(values, weights)


def result(section, output, filename, rows, header):
    output.mkdir(parents=True, exist_ok=False)
    with (output/f'{filename}.csv').open('w', encoding='utf-8', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        writer.writerows(rows)
    pin = io.json_atomic(output/f'{filename}.json', base.original.r3_score.finite(section))
    print(f'{filename}.json SHA-256 {pin}', flush=True)


def collect(labels, axis, calls):
    sizes = (len(labels), *calls.shape[:-1])
    counts = np.empty((*sizes, 4), dtype=np.int32)
    support = np.empty((*sizes, 3), dtype=np.int32)
    matched = np.empty((*sizes, len(CONDITIONS), 3, 3), dtype=np.int32)
    for r, labels_row in enumerate(labels):
        reference = labels_row[axis]
        for idx in np.ndindex(calls.shape[:-1]):
            counts[(r, *idx)], support[(r, *idx)], matched[(r, *idx)] = delivery.evaluate(
                axis, reference, calls[idx], CONDITIONS)
    return counts, support, matched


def record(cohort, name):
    labels, _, axis, _, _, calls, original_axis, original_calls = cohort.one(name, architecture=True)
    return (collect(labels, axis, calls), collect(labels, original_axis, original_calls[None]))


def panel(counts, support, matched, weights, previous):
    np.testing.assert_array_equal(support, np.broadcast_to(support[:, :1, :1], support.shape))
    total = matched.sum(axis=-1)
    np.testing.assert_array_equal(total[..., 0, 0], total[..., 2, 0])
    assert not matched[..., 1, 0].any()  # 30-s calls cannot confirm a completed one-epoch episode
    values = delivery.rates(counts, total, delivery.EPOCH)
    estimates = summaries(values, weights)
    expected = np.asarray(previous['deadlines'])[:, 0, 1, :2]
    np.testing.assert_allclose(estimates[:, :2, 0, :4], expected, rtol=0, atol=1e-10)
    symmetric = 100 * delivery.divide(counts[..., 3], counts[..., 1])
    shift = values[..., 0, 0, 0] - symmetric
    interaction = shift[:, 0] - shift[:, 1]
    seed_shifts = delivery.divide(np.nansum(interaction, axis=0), np.isfinite(interaction).sum(axis=0))
    np.testing.assert_allclose(seed_shifts.mean(), previous['layout_contrast']['deadline_minus_symmetric'][0],
                               rtol=0, atol=1e-10)
    total_support = counts[:, 0, 0, :2].sum(axis=0)
    assert list(total_support) == [previous['support'][k] for k in ('scored_edges', 'changes')]
    return dict(psgs=len(counts), scored_edges=int(total_support[0]), changes=int(total_support[1]),
                changes_by_stratum=support[:, 0, 0].sum(axis=0),
                psgs_by_stratum=(support[:, 0, 0] > 0).sum(axis=0),
                events_across_seed_replays=total.sum(axis=(0, 2)),
                matched_by_stratum_across_seed_replays=matched.sum(axis=(0, 2)),
                defined_precision_psgs=np.any((counts[..., 1] > 0) & (counts[..., 2] > 0), axis=2).sum(axis=0),
                levels=estimates, A_minus_D=summaries((values[:, 0] - values[:, 1])[:, None], weights)[0],
                strict_minus_confirmed=summaries(values[..., 0, :] - values[..., 1, :], weights),
                confirmed_recall_by_stratum=summaries(
                    100 * delivery.divide(matched[..., 1, :], support[..., None, :]), weights),
                matched_count_ratio_pct=100 * delivery.divide(total[..., 1].sum(axis=(0, 2)),
                                                              total[..., 0].sum(axis=(0, 2))),
                deadline_minus_symmetric_A_minus_D_by_seed=seed_shifts)


def rows(panels):
    for grid, refs in panels.items():
        for ref, architectures in refs.items():
            for model, values in architectures.items():
                for arm, layout in enumerate((*base.ARM_NAMES, 'A-D')):
                    levels = values['A_minus_D'] if arm == 2 else values['levels'][arm]
                    for i, (deadline, extra) in enumerate(CONDITIONS):
                        for j, endpoint in enumerate(delivery.ENDPOINTS):
                            for k, metric in enumerate(delivery.METRICS):
                                yield grid, ref, model, layout, deadline, extra, endpoint, metric, *levels[i, j, k]


def run(args):
    assert not args.out.exists(), 'Choose a fresh output directory'
    report = provenance()
    previous = io.json_checked(args.transfer_report, clocks.TRANSFER_PIN)
    rng = np.random.default_rng(base.BOOT_SEED)
    first, _ = base.original.load(args.evidence/'round6/counts', 'discovery', base.ROUND6_COUNTS['discovery'])
    n = len(first['scored'])
    rng.multinomial(n, np.full(n, 1/n), size=base.N_BOOT)
    panels = {'nine_lag': {}, 'original': {}}
    for role, raw in (('holdout', args.mgh_verification), ('isruc', args.isruc)):
        if role == 'holdout':
            stamp = io.json_checked(args.evidence/'round6/counts'/f'{role}.json', base.ROUND6_COUNTS[role])
            _, checksums, _, _ = io.catalog(raw, fetch=False)
            for name in stamp['scored']:
                head, _, stage, wfdb = io.keys(name)
                for path in (head, stage, wfdb):
                    assert io.file_sha(raw/path) == checksums[path], 'Use authorized local MGH references'
        cohort = base.archive.Cohort(SimpleNamespace(role=role, raw=raw, evidence=args.evidence,
                                     isruc_prediction=args.evidence/'round10/isruc_prediction',
                                     isruc_sha256=base.PINS['isruc_prediction/sealed.json']))
        n = len(cohort.names)
        weights = rng.multinomial(n, np.full(n, 1/n), size=base.N_BOOT).astype(float)
        records = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, row in enumerate(pool.map(lambda name: record(cohort, name), cohort.names), 1):
                records.append(row)
                if i % 32 == 0 or i == n:
                    print(f'{role}: {i}/{n} authenticated PSGs', flush=True)
        for g, grid in enumerate(panels):
            counts, support, matched = map(np.stack, zip(*(row[g] for row in records)))
            if grid == 'original':
                slots = cohort.prior['timing'][:, :counts.shape[1], ..., 1, 2, :]
                np.testing.assert_array_equal(counts[:, :, 0, ..., 3], slots.sum(axis=-1))
            for r, ref in enumerate(base.PANELS[role]):
                known = previous['panels'][grid][ref]
                panels[grid][ref] = {model: panel(counts[:, r, a], support[:, r, a], matched[:, r, a], weights, known[model])
                                     for a, model in enumerate(k for k in base.ARCHITECTURES if k in known)}
    report.update(conditions=CONDITIONS, layouts=base.ARM_NAMES, panels=panels,
                  seeds=base.archive.c.r5.SEEDS, bootstrap_seed=base.BOOT_SEED, bootstrap_draws=base.N_BOOT,
                  transfer_sha256=clocks.TRANSFER_PIN)
    result(report, args.out, 'stage_at_delivery', rows(panels),
           ('grid', 'reference', 'model', 'layout', 'deadline_ms', 'added_ms', 'endpoint', 'metric',
            'estimate', 'ci95_low', 'ci95_high'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('evidence', 'mgh-verification', 'isruc', 'transfer-report', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=2)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
