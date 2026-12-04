"""Rescore frozen stage changes across clock and window controls."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts import score_ordered_transitions as score
from scripts import sit_bspc_transition_transfer as base

io = base.io
PLAN = Path('decisions/SIT_BSPC_clock_and_budget_20261203.md')
TRANSFER_PIN = '1c938715a32b5517ef5b554596c5126b857fd0c471c1f80c0dff3f11a60e6585'
STEP = base.EPOCH


class Window(NamedTuple):
    name: str
    annotation: bool
    low_ms: int
    high_ms: int
    extra_ms: int = 0
    post_input: bool = False


# Integer endpoints encode openness in milliseconds.
WINDOWS = (
    Window('annotation_pm60', True, -60000, 60000),
    Window('delivery_pm60', False, -60000, 60000),
    Window('delivery_centered60', False, -29999, 30000),
    Window('delivery_positive60', False, 1, 60000),
    Window('post_input60', False, 1, 60000, post_input=True),
    Window('delivery_positive60_1ms', False, 1, 60000, 1),
    Window('post_input60_1ms', False, 1, 60000, 1, True),
    Window('delivery_centered60_open_right', False, -30000, 29999),
    Window('delivery_forward60_open_right', False, 0, 59999),
    Window('delivery_centered60_closed', False, -30000, 30000),
    Window('delivery_forward60_closed', False, 0, 60000),
)
COMPARISONS = tuple((i, i+1) for i in range(6)) + ((0, 4), (7, 8), (9, 10), (4, 6), (3, 6))
TIE_METRICS = ('early_pp', 'late_pp', 'rematched_pp', 'net_gap_pp', 'early_share_of_gross_pct')


def match_window(group, window):
    clock = group.offset if window.annotation else group.delay + window.extra_ms
    allowed = (window.low_ms <= clock) & (clock <= window.high_ms)
    if window.post_input:
        allowed &= group.after_boundary
    limit = max(abs(window.low_ms), abs(window.high_ms))
    return score.match_group(clock, allowed, limit)


def tie_assignments(group):
    """Find the early-count extremes among optimal symmetric assignments."""
    allowed = np.abs(group.offset) <= 2*STEP
    if not allowed.any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    cardinality = min(group.offset.shape)
    absolute = (cardinality+1)*np.abs(group.offset)
    impossible = (cardinality+1)*(2*STEP*(cardinality+1)+2)
    early = group.delay <= 0
    offsets = []
    for minimize_early in (True, False):
        penalty = early if minimize_early else ~early
        row, col = linear_sum_assignment(np.where(allowed, absolute+penalty, impossible))
        selected = allowed[row, col]
        offsets.append(group.offset[row[selected], col[selected]])
    assert len(offsets[0]) == len(offsets[1])
    assert np.abs(offsets[0]).sum() == np.abs(offsets[1]).sum()
    return tuple(offsets)


def tally(event):
    counts = np.zeros(len(WINDOWS), dtype=np.int32)
    tie = np.zeros((2, 4), dtype=np.int32)
    groups = score.candidate_groups(event)
    for group in groups:
        now = [len(match_window(group, window)) for window in WINDOWS]
        counts += now
        for bound, assignment in enumerate(tie_assignments(group)):
            retained = ((assignment >= 0) & (assignment <= STEP)).sum()
            assert len(assignment) == now[0] and now[4] >= retained
            tie[bound] += ((assignment <= -STEP).sum(), (assignment == 2*STEP).sum(),
                           now[4]-retained, now[0]-now[4])
    e, r, p = event.counts.edges, event.counts.changes, event.counts.predicted
    assert (counts <= min(r, p)).all()
    assert counts[0] == len(score.symmetric_matches(groups, 2*STEP))
    assert counts[3] == counts[4] == len(score.deadline_matches(groups, 2*STEP))
    assert counts[6] == event.counts.exact_pair == len(score.deadline_matches(groups, 2*STEP, delay_ms=1))
    assert counts[2] == counts[8] and counts[2] <= counts[1] and counts[4] <= counts[0]
    assert (tie[:, 0]+tie[:, 1]-tie[:, 2] == tie[:, 3]).all() and tie[0, 0] <= tie[1, 0]
    return np.r_[e, r, p, counts], tie


def record(cohort, name):
    labels, _, axis, _, _, calls, original_axis, original_calls = cohort.one(name, architecture=True)
    return tuple(grid_counts(labels, grid, outputs) for grid, outputs in
                 ((axis, calls), (original_axis, original_calls[None])))


def grid_counts(labels, axis, calls):
    shape = (len(labels), *calls.shape[:-1])
    counts = np.empty((*shape, 3+len(WINDOWS)), dtype=np.int32)
    ties = np.empty((*shape, 2, 4), dtype=np.int32)
    for r, reference in enumerate(labels):
        for index in np.ndindex(calls.shape[:-1]):
            values = tally(score.events(axis, reference[axis], calls[index]))
            counts[(r, *index)], ties[(r, *index)] = values
    return counts, ties


def estimate_rates(counts, ties, weights, known):
    edges, anchors, predictions = np.moveaxis(counts[..., :3], -1, 0)
    matches = counts[..., 3:]
    support = known['support']
    assert int(edges[:, 0, 0].sum()) == support['scored_edges']
    assert int(anchors[:, 0, 0].sum()) == support['changes']
    r, p, e = (value[..., None] for value in (anchors, predictions, edges))
    recall = 100*base.divide(matches, r)
    precision = np.where(r > 0, 100*base.divide(matches, p), np.nan)
    f1 = np.where(r > 0, 200*base.divide(matches, r+p), np.nan)
    unmatched = 120*base.divide(p-matches, e)
    levels = base.estimate(np.stack((recall, precision, f1, unmatched), axis=-1), weights)
    contrast = recall[:, 0]-recall[:, 1]
    layout = base.estimate(contrast[:, None], weights)[0]
    steps = np.stack([contrast[..., j]-contrast[..., i] for i, j in COMPARISONS], axis=-1)
    effects = base.estimate(steps[:, None], weights)[0]
    previous = np.asarray(known['deadlines'])
    close = np.testing.assert_allclose
    close(levels[:, 0, 0], known['scores']['symmetric_ordered'], atol=1e-10, rtol=0)
    for i, rule, delay in ((3, 1, 0), (4, 0, 0), (5, 1, 1), (6, 0, 1)):
        close(levels[:, i], previous[:, rule, 1, delay], atol=1e-10, rtol=0)
    close(levels[:, 10], np.asarray(known['inclusive_at_zero_delay'])[:, 1], atol=1e-10, rtol=0)
    close(layout[[0, 4]], known['layout_contrast']['table2'][4:6], atol=1e-10, rtol=0)
    close(effects[6], known['layout_contrast']['deadline_minus_symmetric'], atol=1e-10, rtol=0)
    ties_pp = 100*base.divide(ties, anchors[..., None, None])
    ties_levels = base.estimate(ties_pp, weights)
    # Ratio of the PSG-macro early and gross differences, as in the manuscript.
    early, late = ties_levels[:, :, :2, 0].transpose(2, 0, 1)
    shares = 100*base.divide(early, early+late)
    return dict(support=support, levels=levels, A_minus_D=layout, A_minus_D_interactions=effects,
                tie_levels=ties_levels, tie_counts=ties.sum(axis=(0, 2)),
                tie_early_share_of_gross_pct=shares)


def write_csv(report, output):
    names = [w.name for w in WINDOWS]
    interval = ('estimate', 'ci95_low', 'ci95_high')
    with (output/'clock_components.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('grid', 'reference', 'model', 'comparison', 'layout', 'metric', *interval))
        for grid, panels in report['grids'].items():
            for reference, models in panels.items():
                for model, value in models.items():
                    prefix = grid, reference, model
                    for a, w, m in np.ndindex(2, len(names), len(base.METRICS)):
                        writer.writerow((*prefix, names[w], base.ARM_NAMES[a], base.METRICS[m], *value['levels'][a,w,m]))
                    for w, name in enumerate(names):
                        writer.writerow((*prefix, name, 'A-D', 'recall_pp', *value['A_minus_D'][w]))
                    for k, (i, j) in enumerate(COMPARISONS):
                        writer.writerow((*prefix, f'{names[j]} minus {names[i]}', 'A-D', 'recall_pp',
                                         *value['A_minus_D_interactions'][k]))
                    for a, b in np.ndindex(2, 2):
                        name = ('min_early', 'max_early')[b]
                        for m, metric in enumerate(TIE_METRICS[:4]):
                            writer.writerow((*prefix, name, base.ARM_NAMES[a], metric, *value['tie_levels'][a,b,m]))
                            writer.writerow((*prefix, name, base.ARM_NAMES[a], metric.replace('_pp', '_count'),
                                             value['tie_counts'][a,b,m], '', ''))
                        writer.writerow((*prefix, name, base.ARM_NAMES[a], TIE_METRICS[-1],
                                         value['tie_early_share_of_gross_pct'][a,b], '', ''))


def run(args):
    assert not args.out.exists(), 'Choose a fresh output directory'
    prior = io.json_checked(args.transfer_report, TRANSFER_PIN)
    first, _ = base.original.load(args.evidence/'round6/counts', 'discovery', base.ROUND6_COUNTS['discovery'])
    rng = np.random.default_rng(base.BOOT_SEED)
    n = len(first['scored'])
    rng.multinomial(n, np.full(n, 1/n), size=base.N_BOOT)
    grids = {'nine_lag': {}, 'original': {}}
    for role, raw in (('holdout', args.mgh_verification), ('isruc', args.isruc)):
        if role == 'holdout':
            stamp = io.json_checked(args.evidence/'round6/counts'/f'{role}.json', base.ROUND6_COUNTS[role])
            _, checksums, _, _ = io.catalog(raw, fetch=False)
            for name in stamp['scored']:
                head, _, stage, wfdb = io.keys(name)
                for path in (head, stage, wfdb):
                    assert io.file_sha(raw/path) == checksums[path], 'Use the authorized local MGH references'
        cohort = base.archive.Cohort(SimpleNamespace(role=role, raw=raw, evidence=args.evidence,
                                    isruc_prediction=args.evidence/'round10/isruc_prediction',
                                    isruc_sha256=base.PINS['isruc_prediction/sealed.json']))
        n = len(cohort.names)
        weights = rng.multinomial(n, np.full(n, 1/n), size=base.N_BOOT).astype(float)
        records = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, row in enumerate(pool.map(lambda name: record(cohort, name), cohort.names), 1):
                records.append(row)
                if i % 48 == 0 or i == n:
                    print(f'{role}: {i}/{n} authenticated PSG tallies', flush=True)
        for grid_index, grid in enumerate(grids):
            counts, ties = map(np.stack, zip(*(row[grid_index] for row in records)))
            if grid == 'original':
                slots = cohort.prior['timing'][:, :counts.shape[1], ..., 1, 2, :]
                np.testing.assert_array_equal(counts[:, :, 0, ..., 3], slots.sum(axis=-1))
            for r, ref in enumerate(base.PANELS[role]):
                grids[grid][ref] = {}
                known = prior['panels'][grid][ref]
                for a, model in enumerate(known_key for known_key in base.ARCHITECTURES if known_key in known):
                    grids[grid][ref][model] = estimate_rates(counts[:,r,a], ties[:,r,a], weights, known[model])
    report = dict(protocol_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)),
                  scorer_sha256=io.file_sha(Path(score.__file__)), transfer_sha256=TRANSFER_PIN,
                  metrics=base.METRICS, layouts=base.ARM_NAMES, bootstrap_seed=base.BOOT_SEED,
                  bootstrap_draws=base.N_BOOT, windows=[w._asdict() for w in WINDOWS], comparisons=COMPARISONS,
                  tie_solutions=('min_early', 'max_early'), tie_metrics=TIE_METRICS, grids=grids)
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(report, args.out)
    print('Clock component report SHA-256 '+io.json_atomic(args.out/'clock_components.json',
          base.original.r3_score.finite(report)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('evidence', 'mgh-verification', 'isruc', 'transfer-report', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
