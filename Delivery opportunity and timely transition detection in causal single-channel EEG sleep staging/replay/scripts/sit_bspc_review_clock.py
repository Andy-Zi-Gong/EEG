"""Match frozen waveform transitions on the causal label availability clock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts import sit_bspc_review_inputs as inputs
from scripts import sit_bspc_round8_score as timing_score
from scripts import sit_bspc_round9_stages as pins

io, original = inputs.io, inputs.timing
PLAN = Path('decisions/SIT_BSPC_review_clock_20261203.md')
ROLES = ('holdout', 'isruc')
METRICS = ('0 s', '30 s', '60 s', 'total')


def availability_bins(reference, predicted):
    """Maximize one-to-one matches, minimize delay, then maximize zero-delay matches."""
    if not len(reference) or not len(predicted):
        return np.zeros(3, dtype=np.int32)
    delay = predicted[None, :] - reference[:, None] + 1
    eligible = (delay >= 0) & (delay <= 2)
    n = min(len(reference), len(predicted))
    # These integer scales order the three objectives lexicographically.
    delay_scale = n + 1
    penalty = n * (2 * delay_scale + 1) + 1
    cost = np.where(eligible, delay_scale * delay + (delay > 0), penalty)
    row, column = linear_sum_assignment(cost)
    selected = delay[row, column][eligible[row, column]]
    return np.bincount(selected, minlength=3).astype(np.int32)


def match_panel(axis, labels, calls, second=None):
    edges, right, change = original.r4.edges(axis, labels, calls)
    truth = labels[axis].astype(np.int16)
    if second is not None:
        same = labels[axis] == second[axis]
        change &= same[right-1] & same[right]
    ref_pair = 5*truth[right-1] + truth[right]
    shape = (*calls.shape[:-1], 2, 3)
    result = np.zeros(shape, dtype=np.int32)
    breaks = np.flatnonzero(np.diff(axis[right]) != 1) + 1
    for block in np.split(np.arange(len(right)), breaks):
        ref = block[change[block]]
        if not len(ref):
            continue
        before = right[block] - 1
        after = right[block]
        ref_clock, ref_type = axis[right[ref]], ref_pair[ref]
        for index in np.ndindex(calls.shape[:-1]):
            prediction = calls[index].astype(np.int16)
            ordered = 5*prediction[before] + prediction[after]
            cut = prediction[before] != prediction[after]
            pred_clock, pred_type = axis[after[cut]], ordered[cut]
            result[index+(0,)] += availability_bins(ref_clock, pred_clock)
            for kind in np.intersect1d(ref_type, pred_type):
                result[index+(1,)] += availability_bins(ref_clock[ref_type == kind], pred_clock[pred_type == kind])
    total = result.sum(axis=-1)
    support = int(change.sum())
    io.require((total[..., 1] <= total[..., 0]).all() and (total <= support).all() and
               (total <= edges[..., 4, None]).all(), 'One-to-one matches on scored edges')
    return support, result


def measure(grid, index, name, anchors):
    axis, calls = grid.calls(name)
    refs = grid.refs(name)
    panels = [(ref, None) for ref in refs]
    if grid.isruc:
        panels.append(tuple(refs))
    bins, supports = [], []
    for panel, (reference, second) in enumerate(panels):
        support, hist = match_panel(axis, reference, calls, second)
        n_old, legacy = original.timing_counts(axis, reference, calls, agree=second)
        np.testing.assert_array_equal(legacy, anchors['timing'][index, panel])
        assert support == n_old == int(anchors['timing_support'][index, panel])
        np.testing.assert_array_equal(hist.sum(axis=-1), legacy[..., 1, :].sum(axis=-1))
        if panel < len(refs):
            np.testing.assert_array_equal(legacy.sum(axis=-1), grid.counts['wave_matches'][index, panel])
        bins.append(hist)
        supports.append(support)
    return np.stack(bins), np.asarray(supports, dtype=np.int32)


def summarize(counts, support, weights):
    bins = counts.mean(axis=3)
    metrics = np.concatenate((bins, bins.sum(axis=-1, keepdims=True)), axis=-1)
    rates = 100*original.r4.divide(metrics, support[..., None, None, None])
    stats = timing_score.s
    point, trials = stats.draws(rates, weights)
    return dict(rates=stats.summarize(point, trials),
                A_minus_D=stats.summarize(point[:, 0]-point[:, 1], trials[:, :, 0]-trials[:, :, 1]),
                support=support.sum(axis=0), psgs=(support > 0).sum(axis=0))


def run(args):
    io.require(not args.out.exists(), 'Preserve earlier clock summary')
    protocol_sha = io.file_sha(PLAN)
    rng = np.random.default_rng(original.BOOT_SEED)
    first, _ = inputs.original.load(args.evidence/'round6/counts', 'discovery', inputs.pins.ROUND6_COUNTS['discovery'])
    timing_score.draw_weights(len(first['scored']), rng)
    results, source_pins = {}, {}
    for role in ROLES:
        grid = inputs.open_grid(args, role)
        issued_pin = pins.R8_COUNTS[role]
        receipt, anchors = timing_score.load(args.evidence/'round8/counts', role, issued_pin)
        io.require(receipt['scored'] == grid.names and receipt['wave_prediction_sha256'] == original.R6_PRED[role],
                   'Identical original timing inputs')
        start = perf_counter()
        def one(row):
            return measure(grid, *row, anchors)
        counts, support = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, (bins, totals) in enumerate(pool.map(one, enumerate(grid.names)), 1):
                counts.append(bins)
                support.append(totals)
                if i % 32 == 0 or i == len(grid.names):
                    print(f'{role}: verified {i}/{len(grid.names)} clock rows ({perf_counter()-start:.1f} s)', flush=True)
        w = timing_score.draw_weights(len(grid.names), rng)
        results[role] = summarize(np.stack(counts), np.stack(support), w)
        source_pins[role] = dict(original_calls=original.R6_PRED[role], reference_counts=inputs.pins.ROUND6_COUNTS[role],
                                 symmetric_timing=issued_pin)
    observed = results['isruc']
    io.require(observed['support'][-1] == 5688 and observed['psgs'][-1] == 97, 'Original expert-agreed anchors')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    content = dict(protocol_sha256=protocol_sha, code_sha256=io.file_sha(Path(__file__)),
        input_code_sha256=io.file_sha(Path(inputs.__file__)), inputs=source_pins, repeats=original.r7.BOOTSTRAP,
        bootstrap_seed=original.BOOT_SEED, availability_window_s=(0, 60), roles=dict(holdout=inputs.PANELS['holdout'],
        isruc=(*inputs.PANELS['isruc'], 'ISRUC-I expert-agreed')), layouts=('A', 'D'), match_types=('untyped', 'typed'),
        metrics=METRICS, symmetric_counts_verified=True, symmetric_30s_cardinality_verified=True, results=results)
    print('DECISION_CLOCK_SHA256='+io.json_atomic(args.out, timing_score.r3.finite(content)), flush=True)


def self_test():
    from itertools import combinations, permutations

    # Exhaustively compare small signed clocks with all feasible match assignments.
    clocks = [np.asarray(x, dtype=np.int64) for length in range(4) for x in combinations(range(5), length)]
    for ref in clocks:
        for pred in clocks:
            best = (-1, 0, 0)
            expected = None
            for size in range(min(len(ref), len(pred))+1):
                for subset in combinations(ref, size):
                    for order in permutations(pred, size):
                        delays = np.asarray(order, dtype=np.int64)-np.asarray(subset, dtype=np.int64)+1
                        if ((delays >= 0) & (delays <= 2)).all():
                            objective = (size, -delays.sum(), (delays == 0).sum())
                            if objective > best:
                                best = objective
                                expected = np.bincount(delays, minlength=3)
            np.testing.assert_array_equal(availability_bins(ref, pred), expected)
    # Both predicted events are on co-scored support outside the agreed anchors.
    axis = np.arange(8)
    r1 = np.array([0, 0, 1, 1, -1, 0, 0, 0])
    r2 = np.array([1, 0, 1, 0, -1, 2, 2, 2])
    calls = np.array([[0, 1, 1, 1, 1, 1, 1, 2]])
    support, hist = match_panel(axis, r1, calls, r2)
    assert support == 1
    np.testing.assert_array_equal(hist, [[[1, 0, 0], [1, 0, 0]]])
    # Two eligible edges on either side of an unscored gap cannot share events.
    support, hist = match_panel(np.array([0, 1, 3, 4]), np.array([0, 1, -1, 0, 0]), np.array([[0, 0, 0, 1]]))
    assert support == 1 and not hist.any()
    print('Synthetic availability matching checks passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    evaluate = modes.add_parser('score')
    inputs.configure_args(evaluate)
    evaluate.add_argument('--out', type=Path, required=True)
    evaluate.add_argument('--workers', type=int, choices=range(1, 7), default=4)
    modes.add_parser('demo')
    args = parser.parse_args()
    run(args) if args.mode == 'score' else self_test()


if __name__ == '__main__':
    main()
