"""Compare the two 30-s readout phases of the same observed 15-s calls (aggregate only)."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN_SHA256 = '2b3029efba4def0dc7caa0ca01f3b7e7a2bcaaf696abaffa09a1b1da57bd3495'
GATE_S = 75
DEADLINES = (60000, 60024)
EPOCH_MS = 15000
PERIOD_MS = 30000
N2 = 2
PHASES = ('native', 'half')
COHORTS = ('mgh', 'isruc_r1')
DEFINITIONS = {
    'native_block': 'Maximal run of native 30-s grid samples (odd 15-s epochs 30 s apart); gaps are never bridged.',
    'shared_interval': 'Both readout phases are scored only inside (C0 + 30 s, CK] of a block, where C0 and CK are its first and last native cutoffs.',
    'native_phase': 'Right cutoffs C2..CK, each with its predecessor call 30 s earlier in the same block (epoch-aligned 30-s readout).',
    'half_phase': 'Right cutoffs Ci + 15 s for i = 1..K-1, from even epochs o_i + 1 with predecessor o_i - 1 (half-phase 30-s readout).',
    'entry': 'Canonical fine/reference destination entry with T0 <= b < T1; documented end clipped to T1 and flagged when shortened.',
    'credit': 'Cutoff strictly after entry, receipt strictly after entry and at or before the deadline, receipt strictly before the clipped end, one credit per entry through the earliest qualifying admitted alert.',
    'gate': 'Frozen 75-s refractory interval on cutoffs, pooled chronologically across blocks and carried across gaps; no recalibration.',
    'gate_alert': 'Primary gate basis: the interval applies to target-entering alert cutoffs, as in the sealed scorer.',
    'contrast': 'Half phase minus native phase, PSG-macro percentage points over records with at least one selected entry.',
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def write_json(path, data):
    path = Path(path)
    with path.open('x', encoding='utf-8', newline='\n') as file:
        json.dump(data, file, indent=2, sort_keys=True, allow_nan=False)
        file.write('\n')
    print(f'{path.name} SHA-256 {digest(path)}', flush=True)


def ceil_ms(ns):
    return (np.asarray(ns, dtype=np.int64) + 999999) // 1000000


def percent(numerator, denominator):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    out = np.full(np.broadcast(numerator, denominator).shape, np.nan)
    return np.divide(100.0 * numerator, denominator, out=out, where=denominator > 0)


def native_runs(axis):
    """Every maximal run of native 30-s grid samples (odd epochs 30 s apart, no gap bridged)."""
    axis = np.asarray(axis, dtype=np.int64)
    positions = np.flatnonzero(axis % 2 == 1)
    if positions.size == 0:
        return []
    split = np.flatnonzero(np.diff(axis[positions]) != 2)
    bounds = np.r_[-1, split, positions.size - 1]
    return [positions[lo + 1:hi + 1] for lo, hi in zip(bounds[:-1], bounds[1:])]


def native_blocks(axis):
    """Native 30-s blocks that span at least two intervals (K >= 2)."""
    return [block for block in native_runs(axis) if block.size >= 3]


def locate(axis, epoch):
    """Index of a required epoch, or -1 when the bank holds no such sample."""
    axis = np.asarray(axis, dtype=np.int64)
    index = int(np.searchsorted(axis, int(epoch)))
    return index if index < axis.size and int(axis[index]) == int(epoch) else -1


def block_window(axis, block):
    """Shared interval and K-1 right cutoffs per phase for one native block, or None if incomplete."""
    epoch = np.asarray(axis, dtype=np.int64)[block]
    intervals = epoch.size - 1
    require(intervals >= 2, 'Native blocks must span at least two 30-s intervals')
    t0 = (int(epoch[0]) + 1) * EPOCH_MS + PERIOD_MS
    t1 = (int(epoch[-1]) + 1) * EPOCH_MS
    require(t1 > t0, 'Shared interval must be non-empty')
    right, prior = np.asarray(block[2:]), np.asarray(block[1:-1])
    require(right.size == prior.size == intervals - 1, 'K-1 native right cutoffs inside the shared interval')
    even = epoch[1:-1]
    half_right = np.array([locate(axis, int(value) + 1) for value in even], dtype=np.int64)
    half_prior = np.array([locate(axis, int(value) - 1) for value in even], dtype=np.int64)
    if np.any(half_right < 0) or np.any(half_prior < 0):
        return None
    require(half_right.size == half_prior.size == intervals - 1, 'K-1 half-phase right cutoffs')
    return dict(t0=t0, t1=t1, intervals=intervals, native=dict(right=right, prior=prior),
                half=dict(right=half_right, prior=half_prior))


def grid_from_epochs(axis, calls, ns):
    """Right cutoffs and receipts of a 30-s grid over one contiguous run, without window trimming."""
    axis = np.asarray(axis, dtype=np.int64)
    calls, ns = np.asarray(calls), np.asarray(ns, dtype=np.int64)
    right = np.flatnonzero(np.diff(axis) == 2) + 1
    prior = right - 1
    cutoff = (axis[right] + 1) * EPOCH_MS
    arrival = np.maximum((axis[prior] + 1) * EPOCH_MS + ceil_ms(ns[prior]), cutoff + ceil_ms(ns[right]))
    return dict(cutoff=cutoff, arrival=arrival, source=calls[prior], destination=calls[right],
                block=np.zeros(right.size, dtype=np.int64))


def build_trace(axis, calls, ns, start, end):
    """Windowed readout grid of both phases with clipped entries, or None when no block is complete."""
    axis = np.asarray(axis, dtype=np.int64)
    calls, ns = np.asarray(calls), np.asarray(ns, dtype=np.int64)
    runs = native_runs(axis)
    windows = [window for window in (block_window(axis, block) for block in runs if block.size >= 3) if window]
    if not windows:
        return None
    t0 = np.array([window['t0'] for window in windows], dtype=np.int64)
    t1 = np.array([window['t1'] for window in windows], dtype=np.int64)
    require(np.all(t0[1:] > t1[:-1]), 'Shared intervals of a recording must be disjoint')
    start, end = np.asarray(start, dtype=np.int64), np.asarray(end, dtype=np.int64)
    owner = np.searchsorted(t0, start, side='right') - 1
    inside = np.flatnonzero(owner >= 0)
    inside = inside[start[inside] < t1[owner[inside]]]
    entry_block = owner[inside]
    entry_start, raw_end = start[inside], end[inside]
    entry_end = np.minimum(raw_end, t1[entry_block])
    require(np.all(entry_end > entry_start), 'Clipped entries must keep positive duration')
    trace = dict(entry_start=entry_start, entry_end=entry_end, entry_block=entry_block,
                 censored=entry_end < raw_end, t0=t0, t1=t1, windows=len(windows),
                 dropped_blocks=int(len(runs) - len(windows)))
    for phase in PHASES:
        index = np.concatenate([window[phase]['right'] for window in windows])
        prior = np.concatenate([window[phase]['prior'] for window in windows])
        owner_block = np.concatenate([np.full(window[phase]['right'].size, i, dtype=np.int64)
                                      for i, window in enumerate(windows)])
        cutoff = (axis[index] + 1) * EPOCH_MS
        arrival = np.maximum((axis[prior] + 1) * EPOCH_MS + ceil_ms(ns[prior]), cutoff + ceil_ms(ns[index]))
        require(np.all(np.diff(cutoff) > 0), 'Readout cutoffs must be chronological')
        require(np.all(cutoff > t0[owner_block]) and np.all(cutoff <= t1[owner_block]),
                'Every readout cutoff must fall inside its shared interval')
        trace[phase] = dict(cutoff=cutoff, arrival=arrival, source=calls[prior],
                            destination=calls[index], block=owner_block)
    require(trace['native']['cutoff'].size == trace['half']['cutoff'].size,
            'Both phases carry the same number of readout cutoffs')
    return trace


def gate_mask(admitted, cutoff, alert, gate_s):
    """Apply the frozen refractory mask to target-entry candidates."""
    mask = np.zeros(cutoff.size, dtype=bool)
    candidates = np.flatnonzero(alert)
    if candidates.size:
        mask[candidates[admitted(cutoff[candidates], gate_s * 1000)]] = True
    return mask


def score(trace, deadline, gate_s, admitted, phases=PHASES):
    """Opportunity, confirmed counts, alert totals and per-entry masks per phase."""
    start, end, owner = trace['entry_start'], trace['entry_end'], trace['entry_block']
    rows = {}
    for phase in phases:
        grid = trace[phase]
        alert = (grid['source'] != N2) & (grid['destination'] == N2)
        sent = gate_mask(admitted, grid['cutoff'], alert, gate_s)
        index = np.searchsorted(start, grid['arrival'], side='right') - 1
        found = np.flatnonzero(index >= 0)
        entry = index[found]
        arrival, cutoff = grid['arrival'][found], grid['cutoff'][found]
        keep = ((cutoff > start[entry]) & (arrival > start[entry]) & (arrival < end[entry]) &
                (arrival - start[entry] <= deadline) & (grid['block'][found] == owner[entry]))
        entry, found = entry[keep], found[keep]
        reach = np.zeros(start.size, dtype=bool)
        hit = np.zeros(start.size, dtype=bool)
        reach[entry] = True
        hit[entry[sent[found]]] = True
        rows[phase] = dict(opportunity=int(reach.sum()), matches=int(hit.sum()), alerts=int(sent.sum()),
                           reach=reach, hit=hit)
    return rows


def brute(trace, deadline, gate_s, admitted, phase):
    """Literal pairwise recount over entries and cutoffs of one phase, as an independent oracle."""
    grid = trace[phase]
    start, end, owner = trace['entry_start'], trace['entry_end'], trace['entry_block']
    alert = (grid['source'] != N2) & (grid['destination'] == N2)
    sent = gate_mask(admitted, grid['cutoff'], alert, gate_s)
    reach, hit = set(), set()
    for block in np.unique(grid['block']):
        members = np.flatnonzero(owner == block)
        cuts = np.flatnonzero(grid['block'] == block)
        for j in members:
            for k in cuts:
                if not grid['cutoff'][k] > start[j]:
                    continue
                arrival = int(grid['arrival'][k])
                if arrival <= start[j] or arrival >= end[j] or arrival - start[j] > deadline:
                    continue
                reach.add(int(j))
                if sent[k]:
                    hit.add(int(j))
    return len(reach), len(hit), int(sent.sum())


def interval(values, draws):
    """Pointwise 95% percentile interval of a PSG-macro statistic over participants."""
    values = np.asarray(values, dtype=float)
    resamples = values[draws]
    keep = np.isfinite(resamples).any(axis=1)
    low, high = np.percentile(np.nanmean(resamples[keep], axis=1), (2.5, 97.5))
    return [float(np.nanmean(values)), float(low), float(high)]


def gate_independence(trace, admitted):
    """Each readout phase must be gated and matched only over its own cutoffs."""
    checks = 0
    for deadline in DEADLINES:
        full = score(trace, deadline, GATE_S, admitted)
        for phase, other in (('native', 'half'), ('half', 'native')):
            alone = score({key: value for key, value in trace.items() if key != other},
                          deadline, GATE_S, admitted, phases=(phase,))[phase]
            require((alone['alerts'], alone['matches'], alone['opportunity']) ==
                    (full[phase]['alerts'], full[phase]['matches'], full[phase]['opportunity']),
                    'Gate and matching of one phase must not depend on the other phase')
            checks += 1
    return checks


def summarise(records, draws, original):
    """Return paired results on the full sealed participant roster."""
    require(len(records) == original and draws.shape[1] == original, 'Both phases must retain the full roster')
    require(np.all((0 <= draws) & (draws < original)), 'Bootstrap indices must refer to that roster')
    entries = np.array([record['entries'] for record in records], dtype=np.int64)
    exposure = np.array([record['exposure_h'] for record in records], dtype=float)
    require(np.all(exposure > 0), 'Every retained record must have positive exposure')
    output = dict(records=len(records), records_with_entries=int((entries > 0).sum()),
                  entries=int(entries.sum()), exposure_h=float(exposure.sum()),
                  blocks=int(sum(r['blocks'] for r in records)),
                  dropped_incomplete_blocks=int(sum(r['dropped_blocks'] for r in records)),
                  censored_entries=int(sum(int(r['censored'].sum()) for r in records)),
                  entries_off_30s_grid=int(sum(r['off_grid'] for r in records)),
                  readout_cutoffs_native_half=[int(sum(r['cutoffs'][0] for r in records)),
                                               int(sum(r['cutoffs'][1] for r in records))],
                  bootstrap=dict(original_records=int(original), retained_records=len(records), cluster='participant'))
    previous = {}
    for deadline in DEADLINES:
        levels, recall, alerts = {}, {}, {}
        for phase in PHASES:
            opportunity = np.array([r['cells'][deadline][phase]['opportunity'] for r in records])
            matches = np.array([r['cells'][deadline][phase]['matches'] for r in records])
            alerts[phase] = np.array([r['cells'][deadline][phase]['alerts'] for r in records])
            recall[phase] = percent(matches, entries)
            levels[phase] = dict(
                opportunity=int(opportunity.sum()), matches=int(matches.sum()), alerts=int(alerts[phase].sum()),
                opportunity_pct=interval(percent(opportunity, entries), draws),
                recall_pct=interval(recall[phase], draws),
                alert_rate_per_h=interval(np.divide(alerts[phase], exposure), draws),
                unmatched_per_h=interval(np.divide(alerts[phase] - matches, exposure), draws))
            require(np.all(matches <= opportunity) and np.all(opportunity <= entries),
                    'Matches, opportunity and entries must nest')
        for phase in previous:
            require(np.array_equal(alerts[phase], previous[phase]), 'Alert totals must be deadline invariant')
        previous = alerts
        delta = recall['half'] - recall['native']
        contribution = np.full((len(records), 4), np.nan)
        strata_rows = {key: np.zeros(3, dtype=np.int64) for key in ('neither', 'native_only', 'half_only', 'both')}
        for i, record in enumerate(records):
            cell = record['cells'][deadline]
            label = cell['native']['reach'].astype(int) + 2 * cell['half']['reach'].astype(int)
            for slot, key in enumerate(('neither', 'native_only', 'half_only', 'both')):
                mask = label == slot
                strata_rows[key] += [int(mask.sum()), int((cell['native']['hit'] & mask).sum()),
                                     int((cell['half']['hit'] & mask).sum())]
                if record['entries']:
                    contribution[i, slot] = (100.0 * ((cell['half']['hit'] & mask).sum() -
                                                      (cell['native']['hit'] & mask).sum()) / record['entries'])
        defined = np.isfinite(delta)
        require(np.all(np.isnan(contribution[~defined])),
                'Zero-entry records are excluded from stratum percentages exactly as from recall')
        np.testing.assert_allclose(contribution[defined].sum(axis=1), delta[defined], atol=1e-9, rtol=0.)
        output[str(deadline)] = dict(
            levels=levels, contrast_pp=interval(delta, draws),
            alert_rate_difference_per_h=interval(np.divide(alerts['half'] - alerts['native'], exposure), draws),
            strata={key: dict(entries_matches_native_half=row.tolist(), pp=interval(contribution[:, slot], draws))
                    for slot, (key, row) in enumerate(strata_rows.items())})
    return output


def kernel_parity(pair, episodes, base, gates):
    """Rebuild the native grid through the sealed stream origin and reproduce the sealed scorer exactly."""
    coarse, fine = pair
    odd = fine.axis % 2 == 1
    require(np.array_equal(fine.axis[odd], 2 * coarse.axis + 1), 'Translated origin of the native 30-s grid')
    translated = grid_from_epochs(fine.axis[odd], coarse.calls, coarse.elapsed_ns)
    require(np.array_equal(translated['cutoff'], coarse.ends[coarse.right]), 'Translated cutoffs')
    trace = dict(entry_start=episodes.start, entry_end=episodes.end,
                 entry_block=np.zeros(episodes.start.size, dtype=np.int64), native=translated)
    for deadline in DEADLINES:
        row = score(trace, deadline, GATE_S, base.admitted, phases=('native',))['native']
        sealed = base.count_matches(coarse, episodes, deadline, gates[0])
        require((row['opportunity'], row['matches'], row['alerts']) ==
                (sealed['eligible'], sealed['matches'], sealed['sent']),
                'Translated native grid must reproduce the sealed scorer')
    return int(translated['cutoff'].size)


def resolve_toolkit(path):
    """Accept the toolkit root or the directory that contains it."""
    path = Path(path).resolve()
    for candidate in (path, path.parent):
        if (candidate / 'stage_case.py').is_file() and (candidate / 'demo').is_dir():
            return candidate
    raise ValueError('Toolkit root must contain stage_case.py and demo/')


def mgh_bank(args, base, frozen):
    seal = base.read_json(args.mgh_traces / 'sealed.json', frozen['verification_trace_sha256'])
    roster = seal['selected']
    require(len(roster) == len(set(roster)) == 24 and set(roster) == set(seal['traces']), 'MGH timed roster')
    require(seal['seed'] == frozen['seed'] and seal['weights']['CNN_near_20261215'] == frozen['weights_sha256'],
            'Sealed MGH timing provenance')
    pairs = [base.load_pair(args.mgh_traces, name, seal['traces'][name], verification=True) for name in roster]
    draws = np.random.default_rng(base.BOOTSTRAP_SEED).integers(len(pairs), size=(base.BOOTSTRAP_DRAWS, len(pairs)))
    return pairs, len(pairs), draws, digest(args.mgh_traces / 'sealed.json')


def isruc_bank(args, ext, external):
    seal = external.read_seal(args.isruc_traces, ext['isruc_trace_sha256'], 'isruc')
    require(seal['reference_names'] == ['R1', 'R2'], 'Frozen external references')
    traces = [external.load_trace(args.isruc_traces, name, seal) for name in seal['selected']]
    people, draws = external.bootstrap(seal['selected'], seal)
    require(people == len(traces) == 97, 'ISRUC participant roster')
    return [external.pair(trace, 0) for trace in traces], people, draws, ext['isruc_trace_sha256']


def measure(pair, base, gates):
    """Per-record cells under both gate bases plus the oracle accounting for one recording."""
    fine = pair[1]
    episodes = base.reference_episodes(fine)
    require(np.all(episodes.start < episodes.end) and np.all(episodes.end[:-1] <= episodes.start[1:]),
            'Disjoint reference entries required')
    cutoffs = kernel_parity(pair, episodes, base, gates)
    trace = build_trace(fine.axis, fine.calls, fine.elapsed_ns, episodes.start, episodes.end)
    if trace is None:
        return None, cutoffs, 0, 0
    checks = gate_independence(trace, base.admitted)
    cells, recounts = {}, 0
    for deadline in DEADLINES:
        cells[deadline] = score(trace, deadline, GATE_S, base.admitted)
        for phase in PHASES:
            row = cells[deadline][phase]
            require((row['opportunity'], row['matches'], row['alerts']) ==
                    brute(trace, deadline, GATE_S, base.admitted, phase),
                    'Independent scalar recount must match the vectorized counts')
            recounts += 1
    record = dict(entries=int(trace['entry_start'].size), blocks=trace['windows'],
                  dropped_blocks=trace['dropped_blocks'],
                  exposure_h=float(np.sum(trace['t1'] - trace['t0'])) / 3600000,
                  censored=trace['censored'],
                  off_grid=int(np.count_nonzero((trace['entry_start'] // EPOCH_MS) % 2 == 1)),
                  cutoffs=(int(trace['native']['cutoff'].size), int(trace['half']['cutoff'].size)),
                  cells=cells)
    return record, cutoffs, recounts, checks


def study(args, scratch):
    toolkit = resolve_toolkit(args.toolkit)
    sys.path.insert(0, str(toolkit))
    case = import_module('stage_case')
    base = case.base
    require(Path(base.__file__).resolve().parent == toolkit / 'demo', 'Sealed scorer imported from the toolkit root')
    mgh, ext, frozen = case.inputs(args.supplements, scratch)
    gates = tuple(frozen['choices']['6'][str(hop)]['interval_s'] for hop in (30, 15))
    require(gates == (GATE_S, 165), 'Frozen 75-/165-s cutoff gates')
    sys.path.insert(0, str(scratch / 'external'))
    external = import_module('score_external')
    banks = {'mgh': mgh_bank(args, base, frozen), 'isruc_bank': isruc_bank(args, ext, external)}
    sealed_entries = {'mgh': int(mgh['n2_entries']),
                      'isruc_r1': int(ext['evaluation_sets']['isruc_mgh_transfer']['refs']['R1']['counts']['n2_entries'])}
    real = {'mgh': 'mgh', 'isruc_r1': 'isruc_bank'}
    report, translated, recounts, independence, totals = {}, {}, {}, {}, {}
    for key in COHORTS:
        pairs, people, draws, seal_digest = banks[real[key]]
        records, cutoffs_here, recounts_here, checks_here = [], 0, 0, 0
        for pair in pairs:
            record, cutoffs, count, checks = measure(pair, base, gates)
            cutoffs_here += cutoffs
            recounts_here += count
            checks_here += checks
            require(record is not None, 'The phase control requires shared support on every sealed recording')
            records.append(record)
        report[key] = summarise(records, draws, len(pairs))
        report[key].update(participants=people, seal_sha256=seal_digest, gate_basis='alert')
        translated[key] = int(cutoffs_here)
        recounts[key] = int(recounts_here)
        independence[key] = int(checks_here)
        totals[key] = dict(entries_selected=int(report[key]['entries']), entries_sealed_reference=sealed_entries[key])
        print(f'{key}: {len(records)}/{len(pairs)} records retained, {report[key]["entries"]} selected entries, '
              f'{recounts_here} scalar recounts, {checks_here} gate-independence checks, '
              f'{cutoffs_here} translated cutoffs',
              flush=True)
    return dict(report=report, translated=translated, recounts=recounts, independence=independence,
                totals=totals, base=base, gates=gates)


def save_outputs(out, packet, report):
    out.mkdir(parents=True, exist_ok=True)
    json_path, levels_path = out / 'N2_phase_control.json', out / 'N2_phase_control.csv'
    contrast_path = out / 'N2_phase_contrasts.csv'
    for path in (json_path, levels_path, contrast_path):
        require(not path.exists(), 'Use a new output directory')
    write_json(json_path, packet)
    columns = ('opportunity', 'matches', 'alerts', 'opportunity_pct', 'recall_pct', 'alert_rate_per_h',
               'unmatched_per_h')
    with levels_path.open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['cohort', 'deadline_ms', 'phase', *(f'{name}_{k}' for name in columns
                                                             for k in ('value', 'low', 'high'))])
        for cohort, block in report.items():
            for deadline in DEADLINES:
                levels = block[str(deadline)]['levels']
                for phase in PHASES:
                    row = []
                    for name in columns:
                        value = levels[phase][name]
                        row.extend(value if isinstance(value, list) else [value, None, None])
                    writer.writerow([cohort, deadline, phase, *row])
    with contrast_path.open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['cohort', 'deadline_ms', 'recall_delta_half_minus_native_pp', 'low_pp', 'high_pp',
                         'alert_rate_delta_per_h', 'low_per_h', 'high_per_h', 'stratum_both_pp',
                         'stratum_native_only_pp', 'stratum_half_only_pp', 'stratum_neither_pp'])
        for cohort, block in report.items():
            for deadline in DEADLINES:
                cell = block[str(deadline)]
                writer.writerow([cohort, deadline, *cell['contrast_pp'], *cell['alert_rate_difference_per_h'],
                                 *(cell['strata'][name]['pp'][0] for name in
                                   ('both', 'native_only', 'half_only', 'neither'))])
    print(f'{levels_path.name} SHA-256 {digest(levels_path)}', flush=True)
    print(f'{contrast_path.name} SHA-256 {digest(contrast_path)}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ('supplements', 'mgh-traces', 'isruc-traces', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--toolkit', type=Path, default=HERE)
    args = parser.parse_args()
    require(digest(HERE / 'phase_protocol.md') == PLAN_SHA256, 'Published phase-control plan')
    with TemporaryDirectory(prefix='cmpb-phase-') as folder:
        result = study(args, Path(folder))
    base, report = result['base'], result['report']
    packet = dict(
        schema_version=1,
        analysis='exploratory readout-phase control; descriptive cohort aggregates only',
        protocol_sha256=PLAN_SHA256, script_sha256=digest(Path(__file__)),
        phase_names=list(PHASES), gate_s=GATE_S, deadlines_ms=list(DEADLINES),
        gates_s_30_15=list(result['gates']), calibration_ceiling_per_h=6,
        bootstrap=dict(seed=base.BOOTSTRAP_SEED, draws=base.BOOTSTRAP_DRAWS, cluster='participant', pointwise=True),
        definitions=DEFINITIONS,
        checks=dict(translated_native_cutoffs={k: v for k, v in result['translated'].items()},
                    scalar_recount_cells={k: v for k, v in result['recounts'].items()},
                    gate_independence_cells={k: v for k, v in result['independence'].items()},
                    segment_and_roster_asserted=True, nesting_asserted=True,
                    deadline_invariant_alert_totals=True, sealed_scorer_parity=True,
                    complete_bootstrap_roster=True, stratum_support_matches_recall=True),
        cohorts={key: dict(entries_selected=result['totals'][key]['entries_selected'],
                           entries_sealed_reference=result['totals'][key]['entries_sealed_reference'], **block)
                 for key, block in report.items()},
        cohort_order=list(COHORTS),
        limitation=('Both phases select calls from the same 15-s output stream. The 75-s interval was calibrated '
                    'on the native phase. Reference annotations use a 30-s grid.'))
    save_outputs(args.out, packet, report)


if __name__ == '__main__':
    main()
