"""Compare N2 notifications at 30 s and 15 s from one timed, supported call trace."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

import score_n2_budget as research


FINE_MS = 15_000
COARSE_MS = 30_000
FIELDS = ('cutoff_ms', 'received_ms', 'reference', 'prediction')
DEFAULT_TRACE = Path(__file__).resolve().parent / 'examples' / 'two_entries.csv'
GATES_DEFAULT = {30: 0, 15: 0}


def load_pair(path):
    """Load complete common-support blocks; fail rather than trim invalid input."""
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f'Expected the header {",".join(FIELDS)}')
        rows = []
        for row in reader:
            try:
                if None in row:
                    raise ValueError('extra fields')
                values = tuple(int(row[key]) for key in FIELDS)
            except (TypeError, ValueError) as error:
                raise ValueError(f'Line {reader.line_num}: expected exactly four integer fields') from error
            if max(abs(x) for x in values) >= 10**12:
                raise ValueError(f'Line {reader.line_num}: value outside the supported integer range')
            rows.append(values)
    if len(rows) < 3:
        raise ValueError('At least one block with three fine calls is needed')
    cutoff, receipt, ref, pred = np.array(rows, dtype=np.int64).T
    if (np.any(cutoff <= 0) or np.any(cutoff % FINE_MS) or np.any(np.diff(cutoff) <= 0)
            or np.any(receipt < cutoff) or np.any(np.diff(receipt) <= 0)):
        raise ValueError('Use increasing positive 15-s cutoffs and increasing receipts at or after cutoff')
    if np.any((ref < 0) | (ref > 4) | (pred < 0) | (pred > 4)):
        raise ValueError('Use stage codes 0..4, and omit unsupported calls in whole common blocks')
    boundary = np.r_[True, np.diff(cutoff) != FINE_MS, True]
    if np.any(cutoff[boundary[:-1]] % COARSE_MS) or np.any(cutoff[boundary[1:]] % COARSE_MS):
        raise ValueError('Each scored block must begin and end at a shared 30-s cutoff')
    shared = cutoff % COARSE_MS == 0
    half = np.flatnonzero(~shared)
    if np.any(ref[half] != ref[half + 1]):
        raise ValueError('The two 15-s halves of a 30-s annotation epoch must have the same reference')
    lag_ns = (receipt - cutoff) * 1_000_000
    fine = research.Stream(cutoff // FINE_MS - 1, ref, pred, lag_ns, FINE_MS)
    coarse = research.Stream(cutoff[shared] // COARSE_MS - 1, ref[shared], pred[shared],
                             lag_ns[shared], COARSE_MS)
    return {30: coarse, 15: fine}


def score(stream, episodes, deadline_ms, gate_s):
    """Use the study's destination-only scorer and expose an entry-level ledger."""
    summary = research.count_matches(stream, episodes, deadline_ms, gate_s)
    edge_mapping, receipt = research.eligible_edges(stream, episodes, deadline_ms)
    candidates = stream.candidate_edges
    sent = candidates[research.admitted(stream.ends[candidates], gate_s * 1000)]
    qualifying = sent[edge_mapping[sent] >= 0]
    received = {}
    for i in qualifying:
        entry = int(edge_mapping[i])
        received.setdefault(entry, (int(stream.ends[i]), int(max(receipt[i - 1], receipt[i]))))
    opportunity = set(map(int, edge_mapping[edge_mapping >= 0]))
    if len(received) != summary['matches'] or len(opportunity) != summary['eligible']:
        raise RuntimeError('Entry ledger and research scorer disagree')
    ledger = []
    for i, (start, end, observed) in enumerate(zip(episodes.start, episodes.end, episodes.exit_observed)):
        matched = received.get(i)
        ledger.append(dict(entry_ms=int(start), documented_end_ms=int(end), exit_observed=bool(observed),
                           eligible=i in opportunity, matched=matched is not None,
                           matched_cutoff_ms=matched[0] if matched is not None else None,
                           matched_receipt_ms=matched[1] if matched is not None else None,
                           documented_remaining_ms=int(end) - matched[1] if matched is not None else None))
    return dict(reference_entries=len(ledger), scored_edge_hours=episodes.edge_ms / 3_600_000,
                eligible=summary['eligible'], confirmed=summary['matches'], sent=summary['sent'],
                unmatched=summary['sent'] - summary['matches'], with_30s_reserve=summary['with_reserve'],
                rates={name: float(value) if np.isfinite(value) else None
                       for name, value in zip(research.METRICS, summary['rates'])},
                sent_cutoffs_ms=stream.ends[sent].tolist(), entries=ledger)


def evaluate(path, deadlines_ms=(60_000, 60_024), gates_s=None):
    """Return paired results using fixed gates; never select gates on this input."""
    gates = GATES_DEFAULT if gates_s is None else gates_s
    if set(gates) != {30, 15} or any(not isinstance(x, int) or not 0 <= x <= 10**8 for x in gates.values()):
        raise ValueError('Provide nonnegative integer gate intervals in seconds for both cadences')
    if not deadlines_ms or any(not isinstance(d, int) or not 0 < d <= 10**12 for d in deadlines_ms):
        raise ValueError('Deadlines must be positive integer milliseconds')
    if len(set(deadlines_ms)) != len(deadlines_ms):
        raise ValueError('Do not repeat a deadline')
    streams = load_pair(path)
    episodes = {hop: research.reference_episodes(stream) for hop, stream in streams.items()}
    coarse, fine = episodes[30], episodes[15]
    shared_fields = ('start', 'end', 'exit_observed')
    if (coarse.edge_ms <= 0 or coarse.edge_ms != fine.edge_ms or coarse.all_entries != fine.all_entries
            or any(not np.array_equal(getattr(coarse, name), getattr(fine, name)) for name in shared_fields)):
        raise ValueError('Replays must have identical reference entries and positive scored edge exposure')
    conditions = {}
    for deadline in deadlines_ms:
        results = {str(hop): score(stream, episodes[hop], deadline, gates[hop]) for hop, stream in streams.items()}
        classifications = {'both': 0, 'only_15s': 0, 'neither': 0}
        for a, b in zip(results['30']['entries'], results['15']['entries']):
            if a['eligible'] and not b['eligible']:
                raise RuntimeError('A shared slot is missing from the fine schedule')
            classifications['both' if a['eligible'] else 'only_15s' if b['eligible'] else 'neither'] += 1
        r30, r15 = (results[str(hop)]['rates']['confirmed_recall_pct'] for hop in (30, 15))
        conditions[str(deadline)] = dict(cadence_seconds=results, opportunity_strata=classifications,
                                         recall_difference_pp=None if r30 is None else r15 - r30)
    return dict(format_version=1, mode='N2 destination-only replay; not an online stager',
                trace_sha256=sha256(Path(path).read_bytes()).hexdigest(),
                refractory_seconds={str(hop): gates[hop] for hop in gates}, deadlines_ms=conditions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', nargs='?', default=DEFAULT_TRACE, type=Path, help='One recording CSV (default: synthetic trace)')
    parser.add_argument('--deadline-ms', type=int, nargs='+', default=[60_000, 60_024])
    parser.add_argument('--gate-30-s', type=int, default=0, help='Frozen refractory interval in seconds for 30-s calls')
    parser.add_argument('--gate-15-s', type=int, default=0, help='Frozen refractory interval in seconds for 15-s calls')
    parser.add_argument('--out', type=Path, help='Write JSON to a new file, rather than stdout')
    args = parser.parse_args()
    try:
        report = evaluate(args.trace, args.deadline_ms, {30: args.gate_30_s, 15: args.gate_15_s})
        text = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
        if args.out:
            with args.out.open('x', encoding='utf-8', newline='\n') as dst:
                dst.write(text + '\n')
        else:
            print(text)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
