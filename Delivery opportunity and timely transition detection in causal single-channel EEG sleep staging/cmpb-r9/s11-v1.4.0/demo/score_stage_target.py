"""Select a target stage for the paired, complete-block offline replay interface."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import replay_demo as demo
import score_n2_budget as base

STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
CODES = {name: code for code, name in enumerate(STAGES)}
EXAMPLE = Path(__file__).with_name('examples') / 'two_targets.csv'


@dataclass(frozen=True)
class TargetStream(base.Stream):
    """Change candidate selection, not the clock, admission or matching code."""
    target: int

    @property
    def candidate_edges(self):
        right = self.right
        return right[(self.calls[right - 1] != self.target) & (self.calls[right] == self.target)]


def select(stream, target):
    if target not in STAGES:
        raise ValueError(f'Target must be one of {STAGES}')
    return TargetStream(stream.axis, stream.reference, stream.calls, stream.elapsed_ns,
                        stream.step, CODES[target])


def reference_episodes(stream):
    event = base.scoring.events(stream.axis, stream.reference, stream.calls, stream.step)
    end, observed, _ = base.followup(stream.axis, stream.reference, stream.calls, event.reference, stream.step)
    entered = event.reference_kind[:, 1] == stream.target
    return base.Episodes(event.reference[entered], end[entered], observed[entered],
                         stream.step * event.counts.edges, event.counts.changes)


def configure_pair(pair, target):
    streams = tuple(select(s, target) for s in pair)
    episodes = tuple(reference_episodes(s) for s in streams)
    for key in ('start', 'end', 'exit_observed', 'edge_ms', 'all_entries'):
        if not np.array_equal(getattr(episodes[0], key), getattr(episodes[1], key)):
            raise ValueError(f'Both cadences must share the same reference support ({key})')
    return streams, episodes


def evaluate(trace, target, deadline, gates):
    if not isinstance(deadline, int) or not 0 < deadline <= 10**12:
        raise ValueError('Provide a positive integer deadline in milliseconds')
    if len(gates) != 2 or any(not isinstance(g, int) or not 0 <= g <= 10**8 for g in gates):
        raise ValueError('Provide integer refractory intervals in seconds for both cadences')
    raw = demo.load_pair(trace)
    streams, eps = configure_pair((raw[30], raw[15]), target)
    scored = [demo.score(s, e, deadline, gate) for s, e, gate in zip(streams, eps, gates)]
    strata = {'both': 0, 'only_15s': 0, 'only_30s': 0, 'neither': 0}
    for a, b in zip(*(row['entries'] for row in scored)):
        strata[('both' if b['eligible'] else 'only_30s') if a['eligible'] else
               ('only_15s' if b['eligible'] else 'neither')] += 1
    coarse, fine = (row['rates']['confirmed_recall_pct'] for row in scored)
    return dict(target=target, deadline_ms=deadline, refractory_s_30_15=list(gates),
                trace_sha256=base.digest(trace), mode='offline destination-only entry task',
                opportunity_strata=strata, cadence_seconds=dict(zip(('30', '15'), scored)),
                recall_difference_pp=None if coarse is None else fine - coarse)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('trace', nargs='?', default=EXAMPLE, type=Path)
    p.add_argument('--target', required=True, choices=STAGES)
    p.add_argument('--deadline-ms', type=int, default=60000)
    p.add_argument('--gate-30-s', type=int, default=0)
    p.add_argument('--gate-15-s', type=int, default=0)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    try:
        result = evaluate(a.trace, a.target, a.deadline_ms, (a.gate_30_s, a.gate_15_s))
        if a.out is None:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        else:
            base.write_json(a.out, result)
    except (OSError, ValueError) as error:
        p.error(str(error))


if __name__ == '__main__':
    main()
