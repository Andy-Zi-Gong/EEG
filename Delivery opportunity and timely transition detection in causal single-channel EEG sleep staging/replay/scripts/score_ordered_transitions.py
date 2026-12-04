"""Score stage transitions on annotation and delivery clocks for one recording."""
import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Counts:
    edges: int
    stable: int
    false_cuts: int
    changes: int
    predicted: int
    destination_correct: int
    exact_cut: int
    exact_pair: int


@dataclass(frozen=True)
class Events:
    counts: Counts
    reference: np.ndarray
    reference_block: np.ndarray
    reference_kind: np.ndarray
    predicted: np.ndarray
    predicted_block: np.ndarray
    predicted_kind: np.ndarray
    input_end: np.ndarray
    delivered: np.ndarray


@dataclass(frozen=True)
class CandidateGroup:
    offset: np.ndarray
    delay: np.ndarray
    after_boundary: np.ndarray


def integer_vector(values, name):
    result = np.asarray(values)
    if result.ndim != 1 or (result.size and result.dtype.kind not in 'iu'):
        raise ValueError(f'{name} must be a vector of integers')
    return result.astype(np.int64, copy=False)


def events(epoch, reference, prediction, epoch_ms=30000, input_end_ms=None, delivered_ms=None):
    """Make transitions from aligned calls. Use -1 for unavailable labels."""
    epoch = integer_vector(epoch, 'epoch')
    reference = integer_vector(reference, 'reference')
    prediction = integer_vector(prediction, 'prediction')
    if not isinstance(epoch_ms, (int, np.integer)) or epoch_ms <= 0:
        raise ValueError('epoch_ms must be a positive integer')
    if epoch.shape != reference.shape or epoch.shape != prediction.shape:
        raise ValueError('Epochs, references and predictions must align')
    if np.any(epoch < 0) or np.any(np.diff(epoch) <= 0):
        raise ValueError('Epoch indices must be nonnegative and strictly increasing')
    if np.any(reference < -1) or np.any(prediction < -1):
        raise ValueError('Stage labels must be nonnegative or -1 for unavailable')
    onset = epoch * epoch_ms
    close = onset + epoch_ms
    cutoff = close if input_end_ms is None else integer_vector(input_end_ms, 'input_end_ms')
    delivery = close if delivered_ms is None else integer_vector(delivered_ms, 'delivered_ms')
    if cutoff.shape != epoch.shape or delivery.shape != epoch.shape:
        raise ValueError('Timestamp vectors must align with epochs')
    valid_call = prediction >= 0
    if np.any(valid_call & ((cutoff < 0) | (cutoff > close) | (delivery < cutoff))):
        raise ValueError('Each call needs a causal cutoff at or before its epoch close and its delivery')
    valid = (reference >= 0) & valid_call
    right = np.flatnonzero((np.diff(epoch) == 1) & valid[:-1] & valid[1:]) + 1
    left = right - 1
    boundary = onset[right]
    block = np.cumsum(np.r_[True, np.diff(epoch[right]) != 1])[:len(right)]
    change = reference[left] != reference[right]
    cut = prediction[left] != prediction[right]
    same_pair = (prediction[left] == reference[left]) & (prediction[right] == reference[right])
    counts = Counts(len(right), int((~change).sum()), int((cut & ~change).sum()),
                    int(change.sum()), int(cut.sum()), int((change & (prediction[right] == reference[right])).sum()),
                    int((change & cut).sum()), int((change & same_pair).sum()))
    return Events(counts, boundary[change], block[change], np.column_stack((reference[left], reference[right]))[change],
                  boundary[cut], block[cut], np.column_stack((prediction[left], prediction[right]))[cut],
                  cutoff[right[cut]], np.maximum(delivery[left[cut]], delivery[right[cut]]))


def candidate_groups(event, ordered=True):
    """Build candidate groups by scored block and, if ordered, stage pair."""
    def index(blocks, kinds):
        groups = {}
        for i, (block, (old, new)) in enumerate(zip(blocks, kinds)):
            key = (block, old, new) if ordered else block
            groups.setdefault(key, []).append(i)
        return groups

    reference = index(event.reference_block, event.reference_kind)
    predicted = index(event.predicted_block, event.predicted_kind)
    result = []
    for key, rows in reference.items():
        if key in predicted:
            cols = predicted[key]
            ref = event.reference[rows, None]
            result.append(CandidateGroup(event.predicted[cols] - ref, event.delivered[cols] - ref,
                                         event.input_end[cols] > ref))
    return result


def match_group(clock, allowed, limit):
    """Maximize matches then minimize total absolute time displacement."""
    if not allowed.any():
        return np.empty(0, dtype=np.int64)
    # A single infeasible assignment costs more than the sum of all feasible costs.
    impossible = (min(clock.shape) + 1) * (limit + 1)
    row, col = linear_sum_assignment(np.where(allowed, np.abs(clock), impossible))
    keep = allowed[row, col]
    return clock[row[keep], col[keep]]


def symmetric_matches(groups, tolerance_ms):
    """Return signed annotation-clock offsets of matched events."""
    if not isinstance(tolerance_ms, (int, np.integer)) or tolerance_ms < 0:
        raise ValueError('tolerance_ms must be a nonnegative integer')
    matches = [match_group(g.offset, np.abs(g.offset) <= tolerance_ms, tolerance_ms) for g in groups]
    return np.concatenate(matches) if matches else np.empty(0, dtype=np.int64)


def deadline_matches(groups, deadline_ms, delay_ms=0, post_input=True, include_zero=False):
    """Return matched pair delivery times relative to the reference boundaries."""
    if (not isinstance(deadline_ms, (int, np.integer)) or deadline_ms < 0 or
            not isinstance(delay_ms, (int, np.integer)) or delay_ms < 0):
        raise ValueError('Deadline and additional delay must be nonnegative integer milliseconds')
    lowest = 0 if include_zero else 1
    matches = []
    for group in groups:
        clock = group.delay + delay_ms
        allowed = (lowest <= clock) & (clock <= deadline_ms)
        if post_input:
            allowed &= group.after_boundary
        matches.append(match_group(clock, allowed, deadline_ms))
    return np.concatenate(matches) if matches else np.empty(0, dtype=np.int64)


def metrics(counts, matches, epoch_ms):
    """Event-level metrics per recording, with undefined ratios represented by None."""
    return dict(matches=matches,
                recall=matches / counts.changes if counts.changes else None,
                precision=matches / counts.predicted if counts.changes and counts.predicted else None,
                f1=2 * matches / (counts.changes + counts.predicted) if counts.changes else None,
                unmatched_per_hour=(counts.predicted - matches) * 3600000 / (counts.edges * epoch_ms)
                if counts.edges else None)


def load_csv(path):
    columns = ('epoch', 'reference', 'prediction')
    clocks = ('input_end_ms', 'delivered_ms')
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or ()
        if (any(name not in names for name in columns) or len(names) != len(set(names)) or
                set(names).difference((*columns, *clocks))):
            raise ValueError('Use epoch,reference,prediction and optionally input_end_ms and delivered_ms')
        rows = {key: [] for key in names}
        for row in reader:
            for key, values in rows.items():
                values.append(int(row[key]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calls', type=Path, help='Single-recording CSV with consecutive physical epoch indices')
    parser.add_argument('--epoch-ms', type=int, default=30000)
    parser.add_argument('--tolerance-ms', type=int, default=60000)
    parser.add_argument('--deadline-ms', nargs='+', type=int, default=[30000, 60000])
    parser.add_argument('--extra-delay-ms', type=int, default=0)
    args = parser.parse_args()
    event = events(**load_csv(args.calls), epoch_ms=args.epoch_ms)
    ordered = candidate_groups(event)
    u = candidate_groups(event, ordered=False)
    output = dict(counts=asdict(event.counts), epoch_ms=args.epoch_ms, extra_delay_ms=args.extra_delay_ms,
                  tolerance_ms=args.tolerance_ms)
    output['symmetric'] = {name: metrics(event.counts, len(symmetric_matches(g, args.tolerance_ms)), args.epoch_ms)
                           for name, g in (('ordered', ordered), ('untyped', u))}
    output['deadlines'] = {deadline: {
        name: metrics(event.counts, len(deadline_matches(ordered, deadline, args.extra_delay_ms, **options)), args.epoch_ms)
        for name, options in (('post_boundary_input', {}), ('delivery_only', {'post_input': False}),
                              ('delivery_including_boundary', {'post_input': False, 'include_zero': True}))}
        for deadline in args.deadline_ms}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
