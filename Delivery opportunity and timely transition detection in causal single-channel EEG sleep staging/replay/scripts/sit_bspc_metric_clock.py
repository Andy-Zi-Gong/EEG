"""Compare transition metrics on the authenticated, frozen original-grid calls."""
import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts import sit_bspc_review_inputs as inputs
from scripts import sit_bspc_round8_score as timing_score
from scripts import sit_bspc_round9_stages as pins

io = inputs.io
PLAN = Path(__file__).resolve().parents[1]/'decisions'/'SIT_BSPC_metric_clock_20261203.md'
ROLES = ('holdout', 'isruc')
# Each window gives the limits on prediction-epoch index minus reference-epoch index.
WINDOWS = {'deadline_60': (0, 1), 'available_0_to_60': (-1, 1), 'symmetric_60': (-2, 2)}
BINS_S = (-30, 0, 30, 60, 90)
COUNT_NAMES = ('exact_change', 'onset', 'exact_pair', *WINDOWS)


def match_count(ref, pred, lo, hi):
    """Count a maximum matching of sorted clocks in the closed offset interval."""
    i = j = matches = 0
    while i < len(ref) and j < len(pred):
        offset = pred[j] - ref[i]
        if offset < lo:
            j += 1
        elif offset > hi:
            i += 1
        else:
            matches += 1
            i += 1
            j += 1
    return matches


def assignment_count(ref, pred, lo, hi):
    """Independent maximum-cardinality assignment for the same window."""
    offset = pred[None, :] - ref[:, None]
    outside = (offset < lo) | (offset > hi)
    row, col = linear_sum_assignment(outside.astype(np.int32))
    return int((~outside[row, col]).sum())


def panel_counts(axis, reference, predictions, second=None):
    """Compute exact and windowed numerators on contiguous scored blocks."""
    truth = reference[axis].astype(np.int16)
    right = np.flatnonzero((np.diff(axis) == 1) & (truth[:-1] >= 0) & (truth[1:] >= 0)) + 1
    before, after = truth[right-1], truth[right]
    changing = before != after
    anchors = changing.copy()
    if second is not None:
        other = second[axis]
        anchors &= (before == other[right-1]) & (after == other[right])
    edges, stable, changes = len(right), int((~changing).sum()), int(anchors.sum())
    count = np.zeros((*predictions.shape[:-1], len(COUNT_NAMES)), dtype=np.int32)
    predicted = np.zeros(predictions.shape[:-1], dtype=np.int32)
    false = np.zeros_like(predicted)
    symmetric_hist = np.zeros((*predictions.shape[:-1], len(BINS_S)), dtype=np.int32)
    true_pair = 5*before + after
    breaks = np.flatnonzero(np.diff(axis[right]) != 1) + 1
    blocks = np.split(np.arange(edges), breaks)
    for index in np.ndindex(predictions.shape[:-1]):
        calls = predictions[index].astype(np.int16)
        a, b = calls[right-1], calls[right]
        pred_pair = 5*a+b
        cut = a != b
        exact = anchors & (pred_pair == true_pair)
        predicted[index] = cut.sum()
        false[index] = (cut & ~changing).sum()
        count[index][:3] = (np.sum(anchors & cut), np.sum(anchors & (b == after)), exact.sum())
        late = anchors[:-1] & (np.diff(axis[right]) == 1) & (pred_pair[1:] == true_pair[:-1])
        for block in blocks:
            ref_edges = block[anchors[block]]
            pred_edges = block[cut[block]]
            if not (len(ref_edges) and len(pred_edges)):
                continue
            for kind in np.intersect1d(true_pair[ref_edges], pred_pair[pred_edges]):
                ref = axis[right[ref_edges[true_pair[ref_edges] == kind]]]
                pred = axis[right[pred_edges[pred_pair[pred_edges] == kind]]]
                for offset, (lo, hi) in enumerate(WINDOWS.values(), start=3):
                    value = match_count(ref, pred, lo, hi)
                    np.testing.assert_equal(value, assignment_count(ref, pred, lo, hi))
                    count[index][offset] += value
                assigned = inputs.timing.r4.signed_offsets(ref, pred, 2, min_offset=True)
                symmetric_hist[index] += np.bincount(assigned+2, minlength=len(BINS_S))
        np.testing.assert_equal(count[index][3], exact.sum() + late.sum())
    assert (count <= changes).all()
    assert (count[..., 2] <= count[..., 0]).all() and (count[..., 2] <= count[..., 1]).all()
    assert (np.diff(count[..., 2:], axis=-1) >= 0).all()
    assert (count[..., 3:] <= predicted[..., None]).all()
    np.testing.assert_array_equal(symmetric_hist.sum(axis=-1), count[..., -1])
    return count, predicted, false, symmetric_hist, (edges, stable, changes)


def recount(grid, index, name, timing):
    axis, predictions = grid.calls(name)
    references = grid.refs(name)
    panels = [(ref, None) for ref in references]
    if grid.isruc:
        panels.append(tuple(references))
    result = []
    for panel, (ref, second) in enumerate(panels):
        count, pred, false, symmetric_hist, support = panel_counts(axis, ref, predictions, second)
        old = timing['timing'][index, panel]
        untyped_symmetric = old[..., 0, 2, :].sum(axis=-1)
        np.testing.assert_equal(support[2], timing['timing_support'][index, panel])
        np.testing.assert_array_equal(count[..., 0], old[..., 0, 0, 2])
        np.testing.assert_array_equal(count[..., 2], old[..., 1, 0, 2])
        np.testing.assert_array_equal(symmetric_hist, old[..., 1, 2, :])
        if second is None:
            archived = grid.counts['wave_edges'][index, panel]
            np.testing.assert_array_equal(archived[..., 0], np.full_like(false, support[1]))
            np.testing.assert_array_equal(archived[..., 1], false)
            np.testing.assert_array_equal(archived[..., 2], np.full_like(false, support[2]))
            np.testing.assert_array_equal(archived[..., 2] - archived[..., 3], count[..., 0])
            np.testing.assert_array_equal(archived[..., 4], pred)
            archived_matches = grid.counts['wave_matches'][index, panel]
            np.testing.assert_array_equal(archived_matches[..., 1, 2], count[..., -1])
            np.testing.assert_array_equal(archived_matches[..., 0, 2], untyped_symmetric)
        result.append((count, pred, untyped_symmetric, symmetric_hist, support))
    return tuple(np.stack(items) for items in zip(*result))


def rates(count, pred, untyped, symmetric_hist, support):
    """Return PSG- and seed-level metric values with explicit denominators."""
    by_name = {name: count[..., j] for j, name in enumerate(COUNT_NAMES)}
    edges = support[..., 0, None, None]
    changes = support[..., 2, None, None]
    deadline = by_name['deadline_60']
    symmetric = by_name['symmetric_60']
    retained = symmetric_hist[..., 2:4].sum(axis=-1)
    rematch = deadline - retained
    excluded = symmetric_hist[..., [0, 1, 4]].sum(axis=-1)
    assert (rematch >= 0).all() and (symmetric <= untyped).all()
    np.testing.assert_array_equal(excluded-rematch, symmetric-deadline)
    div = inputs.timing.r4.divide
    r = {name: 100*div(m, changes) for name, m in by_name.items()}
    r.update({f'symmetric_at_{time}s': 100*div(symmetric_hist[..., j], changes)
              for j, time in enumerate(BINS_S)})
    r.update(wrong_exact_pair=100*div(by_name['exact_change']-by_name['exact_pair'], changes),
             untyped_symmetric_60=100*div(untyped, changes),
             symmetric_rematch=100*div(rematch, changes),
             at_boundary_gain=100*div(by_name['available_0_to_60']-deadline, changes),
             symmetric_minus_deadline=100*div(symmetric-deadline, changes),
             precision_deadline=np.where(changes > 0, 100*div(deadline, pred), np.nan),
             precision_symmetric=np.where(changes > 0, 100*div(symmetric, pred), np.nan),
             f1_deadline=np.where(changes > 0, 200*div(deadline, pred+changes), np.nan),
             f1_symmetric=np.where(changes > 0, 200*div(symmetric, pred+changes), np.nan),
             unmatched_deadline_h=120*div(pred-deadline, edges),
             unmatched_symmetric_h=120*div(pred-symmetric, edges),
             unmatched_extra_h=120*div(symmetric-deadline, edges))
    return r


def summarize(r, weights, labels):
    stats = timing_score.s
    div = inputs.timing.r4.divide
    columns = tuple(r)
    per_seed = np.stack([r[name] for name in columns], axis=-1)
    per_psg = div(np.nansum(per_seed, axis=3), np.isfinite(per_seed).sum(axis=3))
    point, boot = stats.draws(per_psg, weights)
    overall = stats.summarize(point, boot)
    contrast = stats.summarize(point[:, 0]-point[:, 1], boot[:, :, 0]-boot[:, :, 1])
    return {label: {name: {'A': overall[p, 0, m], 'D': overall[p, 1, m],
                           'A_minus_D': contrast[p, m]} for m, name in enumerate(columns)}
            for p, label in enumerate(labels)}


def run(args):
    io.require(not args.out.exists(), 'Choose a fresh result path')
    rng = np.random.default_rng(inputs.timing.BOOT_SEED)
    first, _ = inputs.original.load(args.evidence/'round6/counts', 'discovery',
                                    inputs.pins.ROUND6_COUNTS['discovery'])
    timing_score.draw_weights(len(first['scored']), rng)
    reports, source = {}, {}
    for role in ROLES:
        clock = perf_counter()
        grid = inputs.open_grid(args, role)
        issued_pin = pins.R8_COUNTS[role]
        receipt, timing = timing_score.load(args.evidence/'round8/counts', role, issued_pin)
        io.require(receipt['scored'] == grid.names and receipt['wave_prediction_sha256'] == inputs.timing.R6_PRED[role],
                   'Same original timing inputs')
        rows = []
        for index, name in enumerate(grid.names):
            rows.append(recount(grid, index, name, timing))
            if (index+1) % 48 == 0 or index+1 == len(grid.names):
                print(f'{role}: checked {index+1}/{len(grid.names)} PSGs ({perf_counter()-clock:.1f} s)', flush=True)
        count, pred, untyped, symmetric_hist, support = (np.stack(part) for part in zip(*rows))
        w = timing_score.draw_weights(len(grid.names), rng)
        labels = inputs.PANELS[role] + (('ISRUC-I expert-agreed',) if grid.isruc else ())
        reports[role] = dict(metrics=summarize(rates(count, pred, untyped, symmetric_hist, support), w, labels),
                             support={label: dict(eligible_edges=int(support[:, p, 0].sum()),
                                                 changes=int(support[:, p, 2].sum()),
                                                 psgs=int((support[:, p, 2] > 0).sum()))
                                      for p, label in enumerate(labels)})
        source[role] = dict(prediction_receipt=inputs.timing.R6_PRED[role],
                            reference_counts_receipt=inputs.pins.ROUND6_COUNTS[role],
                            symmetric_counts_receipt=issued_pin)
    payload = dict(protocol_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)),
                   inputs=source, bootstrap_seed=inputs.timing.BOOT_SEED, repeats=len(w),
                   interval_order=('estimate', 'percentile_2.5', 'percentile_97.5'),
                   windows_seconds={name: [30*(lo+1), 30*(hi+1)] for name, (lo,hi) in WINDOWS.items()},
                   checked_per_psg=('frozen supports, exact metrics, symmetric timing bins, '
                                    'independent maximum assignments, rematching identity'),
                   roles=reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('METRIC_CLOCK_SHA256='+io.json_atomic(args.out, timing_score.r3.finite(payload)), flush=True)


def self_test():
    # Exhaust all pairs of event sequences on a small grid for each window.
    lists = [np.asarray(v, dtype=int) for n in range(6) for v in combinations(range(5), n)]
    for ref in lists:
        for pred in lists:
            for lo, hi in WINDOWS.values():
                assert match_count(ref, pred, lo, hi) == assignment_count(ref, pred, lo, hi)
    ref = np.array([0,0,0,0,1,1,1,1,1], dtype=int)
    # The same W -> N1 prediction can be credited by symmetric matching at each timing extreme.
    for bin_index, transition_time in enumerate(range(2, 7)):
        pred = (np.arange(len(ref)) >= transition_time).astype(int)[None, None, :]
        row, _, _, hist, _ = panel_counts(np.arange(len(ref)), ref, pred)
        assert row[0, 0, 3] == (bin_index in (2, 3))
        assert row[0, 0, 4] == (bin_index in (1, 2, 3))
        assert row[0, 0, -1] == hist[0, 0, bin_index] == 1
    # Equal-offset candidates allow a boundary-time match to be replaced by a 60-s match.
    pred = np.array([0, 0, 0, 1, 0, 1, 1, 1, 1])[None, None, :]
    row, _, _, hist, _ = panel_counts(np.arange(len(ref)), ref, pred)
    assert hist[0, 0, 1] == 1 and not hist[0, 0, 2:4].any()
    assert row[0, 0, 3] == 1
    pred = np.array([2,2,2,2,1,1,1,1,1], dtype=int)[None, None, :]
    row, *_ = panel_counts(np.arange(len(ref)), ref, pred)
    assert row[0,0,:3].tolist() == [1,1,0] and row[0,0,-1] == 0
    grid = np.array([0,1,2,3,4,6,7,8])
    pred = (grid >= 6).astype(int)[None, None, :]
    row, *_ = panel_counts(grid, ref, pred)
    assert not row.any()
    print('Synthetic checks passed for maximum matching, timing, event type and scored gaps')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    score = modes.add_parser('score')
    inputs.configure_args(score)
    score.add_argument('--out', type=Path, required=True)
    modes.add_parser('demo')
    args = parser.parse_args()
    run(args) if args.mode == 'score' else self_test()
