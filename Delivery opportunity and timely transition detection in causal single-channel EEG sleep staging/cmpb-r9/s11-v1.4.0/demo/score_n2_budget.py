"""Freeze cadence-specific N2 refractory intervals, then score independent timed replays."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import score_ordered_transitions as scoring
from scripts.sit_bspc_stage_at_delivery import followup


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'N2_budget_protocol.md'
VERIFICATION_PIN = '14188f1bbcc75b05c889534fad9dc802264471ed3c24f9772691660a7af3e7a2'
CAP = 6.0
WORKLOAD_BAND = 0.5
GRID_S = np.arange(0, 1201, 15)
CADENCES_S = (30, 15)
DEADLINES_MS = (60024, 60000)
RESERVE_MS = 30000
BOOTSTRAP_SEED = 20261205
BOOTSTRAP_DRAWS = 10000
N2 = 2
METRICS = ('opportunity_pct', 'confirmed_recall_pct', 'conditional_recall_pct', 'notifications_per_h',
           'unmatched_per_h', 'matched_per_h', 'recall_with_30s_reserve_pct')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path, expected=None):
    if expected is not None and digest(path) != expected:
        raise ValueError(f'Unexpected digest for {path.name}')
    return json.loads(path.read_bytes())


def write_json(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as dst:
        json.dump(data, dst, indent=2, sort_keys=True, allow_nan=False)
        dst.write('\n')
    print(f'{path.name} SHA-256 {digest(path)}', flush=True)


@dataclass(frozen=True)
class Stream:
    axis: np.ndarray
    reference: np.ndarray
    calls: np.ndarray
    elapsed_ns: np.ndarray
    step: int

    @property
    def right(self):
        return np.flatnonzero(np.diff(self.axis) == 1) + 1

    @property
    def ends(self):
        return (self.axis + 1) * self.step

    @property
    def candidate_edges(self):
        right = self.right
        enter_n2 = (self.calls[right - 1] != N2) & (self.calls[right] == N2)
        return right[enter_n2]


def load_pair(folder, name, pin, verification=False):
    path = folder / f'{name}.npz'
    if digest(path) != pin:
        raise ValueError('Timed calls do not match the trace receipt')
    with np.load(path, allow_pickle=False) as saved:
        keys = ('axis', 'ref', 'calls', 'ns')
        fine = tuple(saved[f'A_15s_{key}'].astype(np.int64, copy=False) for key in keys)
        retained = fine[0] % 2 == 1
        coarse = (fine[0][retained] // 2, *(row[retained] for row in fine[1:]))
        if verification:
            for i, key in enumerate(keys[:3]):
                np.testing.assert_array_equal(coarse[i], saved[f'A_30s_{key}'])
    for axis, reference, calls, elapsed_ns in (coarse, fine):
        assert len(axis) > 0 and all(row.shape == axis.shape for row in (reference, calls, elapsed_ns))
        assert np.all(np.diff(axis) > 0) and np.all((0 <= reference) & (reference < 5))
        assert np.all((0 <= calls) & (calls < 5)) and np.all(elapsed_ns > 0)
    pair = tuple(Stream(*rows, 1000 * hop) for rows, hop in zip((coarse, fine), CADENCES_S))
    assert pair[0].step * len(pair[0].right) == pair[1].step * len(pair[1].right) > 0
    return pair


def admitted(cutoffs, interval_ms):
    """Return chronological indices, carrying the last sent cutoff across gaps."""
    if interval_ms == 0:
        return np.arange(len(cutoffs))
    selected = []
    last = -interval_ms
    for index, cutoff in enumerate(cutoffs):
        if cutoff - last >= interval_ms:
            last = cutoff
            selected.append(index)
    return np.asarray(selected, dtype=int)


def calibrate(traces, out):
    receipt_path = traces / 'sealed.json'
    receipt = read_json(receipt_path)
    assert receipt['protocol_sha256'] == digest(PROTOCOL)
    assert receipt['code_sha256'] == digest(HERE / 'record_n2_calibration.py')
    assert receipt['seed'] == 20261215 and receipt['verification_trace_sha256'] == VERIFICATION_PIN
    selected = receipt['selected']
    assert len(selected) == len(set(selected)) == 192 and set(receipt['traces']) == set(selected)
    counts = np.empty((len(selected), len(CADENCES_S), len(GRID_S)), int)
    exposure = []
    for i, name in enumerate(selected):
        pair = load_pair(traces, name, receipt['traces'][name])
        exposure.append(pair[0].step * len(pair[0].right) / 3600000)
        for j, stream in enumerate(pair):
            candidate_ends = stream.ends[stream.candidate_edges]
            counts[i, j] = [len(admitted(candidate_ends, gate * 1000)) for gate in GRID_S]
    rates = (counts / np.asarray(exposure)[:, None, None]).mean(axis=0)
    choices = {}
    for j, hop in enumerate(CADENCES_S):
        feasible = np.flatnonzero(rates[j] <= CAP)
        if not feasible.size:
            raise ValueError(f'No candidate meets the calibration ceiling at hop {hop} s')
        best = max(rates[j, feasible])
        slot = feasible[np.flatnonzero(best - rates[j, feasible] <= 1e-12)[0]]
        choices[str(hop)] = dict(interval_s=int(GRID_S[slot]), rate=float(rates[j, slot]),
                                 ungated_rate=float(rates[j, 0]), feasible_intervals=len(feasible),
                                 calibration_exceeding_cap=int(np.count_nonzero(counts[:, j, slot] / exposure > CAP)))
        print(f'{hop}-s: select {GRID_S[slot]} s at {rates[j,slot]:.6f}/h', flush=True)
    write_json(out, dict(protocol_sha256=digest(PROTOCOL), scorer_sha256=digest(Path(__file__)),
                         calibration_trace_sha256=digest(receipt_path), verification_trace_sha256=VERIFICATION_PIN,
                         weights_sha256=receipt['weights_sha256'], seed=receipt['seed'], ceiling_per_h=CAP,
                         calibration_psgs=len(selected), calibration_exposure_h=sum(exposure), choices=choices,
                         grid_s=GRID_S.tolist(), calibration_macro_rates_per_h={str(h): rates[j].tolist()
                                                                                 for j, h in enumerate(CADENCES_S)}))


@dataclass(frozen=True)
class Episodes:
    start: np.ndarray
    end: np.ndarray
    exit_observed: np.ndarray
    edge_ms: int
    all_entries: int


def reference_episodes(stream):
    events = scoring.events(stream.axis, stream.reference, stream.calls, stream.step)
    end, observed, _ = followup(stream.axis, stream.reference, stream.calls, events.reference, stream.step)
    n2 = events.reference_kind[:, 1] == N2
    return Episodes(events.reference[n2], end[n2], observed[n2], stream.step * events.counts.edges,
                    events.counts.changes)


def eligible_edges(stream, episodes, deadline):
    """Map every qualifying slot to the unique destination episode containing its receipt."""
    right = stream.right
    cutoffs = stream.ends
    received = cutoffs + (stream.elapsed_ns + 999999) // 1000000
    assert np.all(np.diff(received) > 0)
    receipt = np.maximum(received[right - 1], received[right])
    edge_to_episode = np.full(stream.axis.shape, -1, dtype=int)
    episode_idx = np.searchsorted(episodes.start, receipt, side='right') - 1
    available = episode_idx >= 0
    if np.any(available):
        j = episode_idx[available]
        a = receipt[available]
        e = cutoffs[right[available]]
        delay = a - episodes.start[j]
        valid = (e > episodes.start[j]) & (delay > 0) & (delay <= deadline) & (a < episodes.end[j])
        edge_to_episode[right[available][valid]] = j[valid]
    return edge_to_episode, received


def count_matches(stream, episodes, deadline, interval_s):
    mapping, receipt = eligible_edges(stream, episodes, deadline)
    opportunity = np.unique(mapping[mapping >= 0])
    edge = stream.candidate_edges
    sent = edge[admitted(stream.ends[edge], interval_s * 1000)]
    q = mapping[sent]
    qualifying = q >= 0
    hits, earliest = np.unique(q[qualifying], return_index=True)
    matched_edges = sent[qualifying][earliest]
    available = np.maximum(receipt[matched_edges - 1], receipt[matched_edges])
    delay, remaining = available - episodes.start[hits], episodes.end[hits] - available
    reserve = np.count_nonzero(remaining >= RESERVE_MS)
    r, q, m, p = len(episodes.start), len(opportunity), len(hits), len(sent)
    h = episodes.edge_ms / 3600000
    assert 0 <= reserve <= m <= q <= r and m <= p and np.all(np.isin(hits, opportunity))
    result = dict(eligible=int(q), matches=int(m), sent=int(p), with_reserve=int(reserve),
                  observed=episodes.exit_observed[hits], remaining_ms=remaining, elapsed_to_match_ms=delay)
    result['rates'] = np.array([100*q/r if r else np.nan, 100*m/r if r else np.nan,
                                100*m/q if q else np.nan, p/h, (p-m)/h, m/h,
                                100*reserve/r if r else np.nan])
    return result


def estimate(data, draws):
    assert data.ndim == 2 and data.shape[1] == len(METRICS)
    output = {}
    for i, metric in enumerate(METRICS):
        values = data[:, i]
        if np.isfinite(values).any():
            bins = values[draws]
            keep = np.isfinite(bins).any(axis=1)
            low, high = np.percentile(np.nanmean(bins[keep], axis=1), [2.5, 97.5])
            output[metric] = dict(mean=float(np.nanmean(values)), low=float(low), high=float(high),
                                  supported_psgs=int(np.isfinite(values).sum()))
        else:
            output[metric] = None
    return output


def pooled_timing(rows):
    def summary(values):
        quartiles = np.percentile(values / 1000, [25, 50, 75]).tolist() if len(values) else None
        return dict(n=len(values), q25_median_q75_s=quartiles)

    durations = np.concatenate([row['remaining_ms'] for row in rows])
    observed = np.concatenate([row['observed'] for row in rows])
    delays = np.concatenate([row['elapsed_to_match_ms'] for row in rows])
    return dict(remaining_observed_exit=summary(durations[observed]),
                remaining_censored_lower_bound=summary(durations[~observed]),
                time_to_match=summary(delays), remaining_at_least_30s=int((durations >= RESERVE_MS).sum()))


def evaluate(traces, frozen_path, frozen_pin, out):
    frozen = read_json(frozen_path, frozen_pin)
    assert frozen['scorer_sha256'] == digest(Path(__file__)) and frozen['protocol_sha256'] == digest(PROTOCOL)
    assert frozen['verification_trace_sha256'] == VERIFICATION_PIN and frozen['ceiling_per_h'] == CAP
    assert all(frozen['choices'][str(hop)]['interval_s'] in GRID_S and
               frozen['choices'][str(hop)]['rate'] <= CAP for hop in CADENCES_S)
    receipt = read_json(traces / 'sealed.json', VERIFICATION_PIN)
    assert frozen['seed'] == receipt['seed'] and frozen['weights_sha256'] == receipt['weights']['CNN_near_20261215']
    assert receipt['scorer_code_sha256'] == digest(Path(scoring.__file__))
    names = receipt['selected']
    assert len(names) == len(set(names)) == 24 and set(names) == set(receipt['traces'])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(names), size=(BOOTSTRAP_DRAWS, len(names)))
    rows = {(d, mode, hop): [] for d in DEADLINES_MS for mode in ('ungated', 'frozen') for hop in CADENCES_S}
    catalog = []
    for name in names:
        pair = load_pair(traces, name, receipt['traces'][name], verification=True)
        coarse, fine = (reference_episodes(s) for s in pair)
        for key in ('start', 'end', 'exit_observed', 'edge_ms', 'all_entries'):
            np.testing.assert_array_equal(getattr(coarse, key), getattr(fine, key))
        catalog.append(coarse)
        for d in DEADLINES_MS:
            for hop, stream, episodes in zip(CADENCES_S, pair, (coarse, fine)):
                gate = frozen['choices'][str(hop)]['interval_s']
                for mode, interval in (('ungated', 0), ('frozen', gate)):
                    rows[d, mode, hop].append(count_matches(stream, episodes, d, interval))
    assert sum(row.all_entries for row in catalog) == 3247
    assert sum(row.edge_ms for row in catalog) == 621480000
    entries = sum(len(row.start) for row in catalog)
    pooled_exposure = sum(row.edge_ms for row in catalog) / 3600000
    levels = {}
    contrasts = {}
    for d, mode, hop in rows:
        data = rows[d, mode, hop]
        rates = np.stack([row['rates'] for row in data])
        pooled = {key: sum(row[key] for row in data) for key in ('eligible', 'matches', 'sent', 'with_reserve')}
        levels[f'{d}/{mode}/{hop}'] = dict(metrics=estimate(rates, draws), counts=pooled,
                                          exceeding_cap_psgs=int(np.count_nonzero(rates[:, 3] > CAP)),
                                          timing=pooled_timing(data))
        if hop == 15:
            coarse = np.stack([row['rates'] for row in rows[d, mode, 30]])
            contrasts[f'{d}/{mode}'] = estimate(rates - coarse, draws)
    for mode in ('ungated', 'frozen'):
        for hop in CADENCES_S:
            assert levels[f'60024/{mode}/{hop}']['counts']['sent'] == levels[f'60000/{mode}/{hop}']['counts']['sent']
            assert levels[f'60024/{mode}/{hop}']['counts']['matches'] >= levels[f'60000/{mode}/{hop}']['counts']['matches']
            assert levels[f'60024/{mode}/{hop}']['counts']['eligible'] == levels[f'60024/ungated/{hop}']['counts']['eligible']
            assert levels[f'60024/frozen/{hop}']['counts']['matches'] <= levels[f'60024/ungated/{hop}']['counts']['matches']
    workload = contrasts['60024/frozen']['notifications_per_h']
    write_json(out, dict(protocol_sha256=digest(PROTOCOL), frozen_sha256=frozen_pin, scorer_sha256=digest(Path(__file__)),
                         verification_trace_sha256=VERIFICATION_PIN, verification_psgs=len(names),
                         n2_entries=entries, all_entries=3247, scored_edge_hours=pooled_exposure,
                         n2_ref_observed_exits=sum(int(row.exit_observed.sum()) for row in catalog),
                         ceiling_per_h=CAP, workload_band_per_h=WORKLOAD_BAND,
                         workload_interval_within_band=bool(workload['low'] >= -WORKLOAD_BAND and
                                                            workload['high'] <= WORKLOAD_BAND),
                         deadlines_ms=list(DEADLINES_MS), reserve_ms=RESERVE_MS, bootstrap_draws=BOOTSTRAP_DRAWS,
                         bootstrap_seed=BOOTSTRAP_SEED, levels=levels, paired_15s_minus_30s=contrasts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('calibrate', 'evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--traces', type=Path, required=True)
        p.add_argument('--out', type=Path, required=True)
        if name == 'evaluate':
            p.add_argument('--frozen', type=Path, required=True)
            p.add_argument('--frozen-sha256', required=True)
    args = parser.parse_args()
    if args.mode == 'calibrate':
        calibrate(args.traces, args.out)
    else:
        evaluate(args.traces, args.frozen, args.frozen_sha256, args.out)


if __name__ == '__main__':
    main()
