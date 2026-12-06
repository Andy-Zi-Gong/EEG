"""Recount revision sensitivities on authenticated S5/S6 timing banks, aggregate only."""
from argparse import ArgumentParser
import csv
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

try:
    import paired_deadline_contrast as lock
except ModuleNotFoundError as e:
    if e.name != 'paired_deadline_contrast':
        raise
    sys.path.append(str(Path(__file__).resolve().parent.parent))  # local build tree, not required in S10
    import paired_deadline_contrast as lock

DEADLINES = (60000, 60024)
DELAYS = (0, 10, 50, 100, 250, 500)
RESERVES = (0, 15, 30, 60)
TARGETS = (3, 4, 5, 6)
QUANTILES = (10, 25, 50, 75, 90)
GATES = (75, 165)
TOL = 1e-12


def estimate(v, draws):
    v = np.asarray(v, dtype=float)
    valid = np.isfinite(v)
    if not valid.any():
        return None
    boot = v[draws]
    boot = np.nanmean(boot[np.isfinite(boot).any(axis=1)], axis=1)
    lo, hi = np.percentile(boot, (2.5, 97.5))
    return dict(mean=float(v[valid].mean()), low=float(lo), high=float(hi), supported_psgs=int(valid.sum()))


def percent(n, d):
    return np.divide(100.0 * np.asarray(n), d, out=np.full(np.broadcast(n, d).shape, np.nan), where=np.asarray(d) > 0)


def quantiles(v):
    return {f'p{q}': float(x) for q, x in zip(QUANTILES, np.percentile(v, QUANTILES))}


def support_and_match(base, stream, ep, deadline, gate, gate_clock='cutoff'):
    """One observation of slot coverage and first admitted match per reference entry."""
    mapping, receipt = base.eligible_edges(stream, ep, deadline)
    candidate = stream.candidate_edges
    candidate_receipt = np.maximum(receipt[candidate - 1], receipt[candidate])
    x = stream.ends[candidate] if gate_clock == 'cutoff' else candidate_receipt
    if gate_clock not in ('cutoff', 'receipt') or np.any(np.diff(x) <= 0):
        raise ValueError('Gate candidates must be chronologically ordered on the chosen clock')
    sent = candidate[base.admitted(x, gate * 1000)]
    targets = mapping[sent]
    keep = targets >= 0
    ids, first = np.unique(targets[keep], return_index=True)
    first_edge = sent[keep][first]
    q = np.unique(mapping[mapping >= 0])
    remaining = ep.end[ids] - np.maximum(receipt[first_edge - 1], receipt[first_edge])
    assert len(ids) <= min(len(q), len(sent)) and np.all(remaining > 0)
    return q, ids, remaining, sent


def measured_arrays(base, bank, eps, deadline, gates, delay=None, gate_clock='cutoff'):
    outcomes = []
    for i, hop in enumerate((30, 15)):
        observations = []
        for pair, episodes in zip(bank, eps):
            stream, ep = pair[i], episodes[i]
            if delay == 'cap_at_24':
                stream = replace(stream, elapsed_ns=np.minimum(stream.elapsed_ns, 24_000_000))
            elif delay is not None:
                stream = replace(stream, elapsed_ns=np.full_like(stream.elapsed_ns, delay * 1_000_000))
            observations.append(support_and_match(base, stream, ep, deadline, gates[i], gate_clock))
        outcomes.append(observations)
    return outcomes


def recall_packet(den, counts, draws):
    levels = [percent(k, den) for k in counts]
    return dict(entries=int(np.sum(den)), matches_30_15=[int(np.sum(k)) for k in counts],
                recall_pct_30_15=[estimate(r, draws) for r in levels], contrast_pp=estimate(levels[1] - levels[0], draws))


def counts_on_clock(den, rows, draws):
    return dict(**recall_packet(den, [[len(row[1]) for row in arm] for arm in rows], draws),
                reachable_30_15=[sum(len(x[0]) for x in arm) for arm in rows],
                sent_30_15=[sum(len(x[3]) for x in arm) for arm in rows])


def workload_at_gate(rows, hours, draws):
    per_night = np.asarray([[len(x[3]) for x in arm] for arm in rows]) / hours
    exceeded = per_night > 6
    return dict(mean_per_h_30_15=per_night.mean(axis=1).tolist(), quantiles_30_15=[quantiles(x) for x in per_night],
                paired_mean_per_h=estimate(per_night[1] - per_night[0], draws),
                paired_difference_quantiles=quantiles(per_night[1] - per_night[0]),
                exceed_6=dict(both=int(np.sum(exceeded.all(axis=0))), only_30=int(np.sum(exceeded[0] & ~exceeded[1])),
                              only_15=int(np.sum(exceeded[1] & ~exceeded[0])), neither=int(np.sum(~exceeded.any(axis=0)))))


def interpolated(x, y, target):
    """Each row ordered shortest gate first; select first at ties, no extrapolation."""
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    assert x.shape == y.shape and np.all(np.diff(x, axis=1) <= TOL)
    upper = np.min(np.where(x >= target - TOL, x, np.inf), axis=1)
    lower = np.max(np.where(x <= target + TOL, x, -np.inf), axis=1)
    keep = np.isfinite(upper) & np.isfinite(lower)
    values = np.full(len(x), np.nan)
    if not np.any(keep):
        return values
    x, y, hi, lo = x[keep], y[keep], upper[keep], lower[keep]
    yl = y[np.arange(len(y)), (np.abs(x - lo[:, None]) <= TOL).argmax(axis=1)]
    yh = y[np.arange(len(y)), (np.abs(x - hi[:, None]) <= TOL).argmax(axis=1)]
    f = np.divide(target - lo, hi - lo, out=np.zeros_like(lo), where=(hi - lo) > TOL)
    values[keep] = (1 - f) * yl + f * yh
    return values


def weights(draws, nights):
    out = np.zeros((len(draws), nights))
    np.add.at(out, (np.arange(len(draws))[:, None], draws), 1)
    return out


def weighted_mean(w, values):
    finite = np.isfinite(values)
    # Width permits both one shared denominator and conditional rollups with missing events.
    assert np.all(finite == finite[:, :1])
    valid = finite[:, 0]
    denominator = w[:, valid].sum(axis=1, keepdims=True)
    return np.divide(w[:, valid] @ values[valid], denominator,
                     out=np.full((len(w), values.shape[1]), np.nan), where=denominator > 0)


def curve(base, pairs, eps, draws, hours, den):
    n, grid = len(pairs), base.GRID_S
    gate_count = np.empty((n, 2, len(grid)), dtype=np.int64)
    hits = np.zeros((n, 2, len(DEADLINES), len(grid)), dtype=np.int64)
    for row, (pair, e) in enumerate(zip(pairs, eps)):
        for j, (s, ep) in enumerate(zip(pair, e)):
            cand = s.candidate_edges
            cutoffs = s.ends[cand]
            maps = [base.eligible_edges(s, ep, deadline)[0][cand] for deadline in DEADLINES]
            for k, g in enumerate(grid):
                sent = base.admitted(cutoffs, g * 1000)
                gate_count[row, j, k] = len(sent)
                for h, mapping in enumerate(maps):
                    qualifying = mapping[sent]
                    hits[row, j, h, k] = len(np.unique(qualifying[qualifying >= 0]))
    assert np.all(np.diff(gate_count, axis=2) <= 0) and np.all(hits <= gate_count[:, :, None, :])
    assert np.all(hits[:, :, 0, :] <= hits[:, :, 1, :])
    workload = gate_count / hours[:, None, None]
    recalls = percent(hits, den[:, None, None, None])
    w = weights(draws, n)
    x = workload.mean(axis=0)
    bx = [weighted_mean(w, workload[:, j]) for j in range(2)]
    grid_rows, matches = [], []
    for h, d in enumerate(DEADLINES):
        y = np.nanmean(recalls[:, :, h, :], axis=0)
        by = [weighted_mean(w, recalls[:, j, h, :]) for j in range(2)]
        for j, hop in enumerate((30, 15)):
            for k, g in enumerate(grid):
                grid_rows.append(dict(deadline_ms=d, cadence_s=hop, gate_s=int(g), achieved_mean_per_h=float(x[j, k]),
                                      recall_pct=float(y[j, k]), matches=int(hits[:, j, h, k].sum()),
                                      sent=int(gate_count[:, j, k].sum())))
        for t in TARGETS:
            p = [float(interpolated(x[j], y[j], t)[0]) for j in range(2)]
            v = interpolated(bx[1], by[1], t) - interpolated(bx[0], by[0], t)
            valid = np.isfinite(v)
            if all(np.isfinite(p)):
                lo, hi = np.percentile(v[valid], (2.5, 97.5)) if valid.any() else (None, None)
                matches.append(dict(deadline_ms=d, target_mean_per_h=t, recall_30_pct=p[0], recall_15_pct=p[1],
                                    delta_pp=p[1] - p[0], low=None if lo is None else float(lo),
                                    high=None if hi is None else float(hi), supported_draw_fraction=float(valid.mean())))
            else:
                matches.append(dict(deadline_ms=d, target_mean_per_h=t, recall_30_pct=None, recall_15_pct=None,
                                    delta_pp=None, low=None, high=None, supported_draw_fraction=float(valid.mean())))
    return grid_rows, matches


def get_gate_pair(frozen):
    return tuple(frozen['choices']['6'][str(h)]['interval_s'] for h in (30, 15))


def load_banks(args, scratch):
    mgh, ext, frozen, local = lock.read_inputs(args.supplements, scratch)
    seal_bytes = (args.mgh_traces / 'sealed.json').read_bytes()
    assert sha256(seal_bytes).hexdigest() == mgh['verification_trace_sha256'] == frozen['verification_trace_sha256']
    seal = json.loads(seal_bytes)
    assert seal['seed'] == frozen['seed'] and seal['weights']['CNN_near_20261215'] == frozen['weights_sha256']
    with ZipFile(args.supplements / lock.S5) as z:
        for name, pin in (('score_ordered_transitions.py', seal['scorer_code_sha256']),
                          ('sit_bspc_stage_at_delivery.py', lock.SCORER_PIN)):
            data = z.read('scripts/' + name)
            assert sha256(data).hexdigest() == pin
            dest = scratch / 'scripts' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    sys.path[:0] = [str(scratch), str(scratch / 'external')]
    base, ext_scorer = (import_module(n) for n in ('score_n2_budget', 'score_external'))
    assert base.DEADLINES_MS == DEADLINES[::-1] and base.CADENCES_S == (30, 15)
    assert mgh['bootstrap_seed'] == ext['bootstrap_seed'] == base.BOOTSTRAP_SEED
    assert mgh['bootstrap_draws'] == ext['bootstrap_draws'] == base.BOOTSTRAP_DRAWS
    names = seal['selected']
    assert len(names) == len(set(names)) == 24 and set(names) == set(seal['traces'])
    assert get_gate_pair(frozen) == GATES and get_gate_pair(local) == (75, 150)
    mgh_bank = [base.load_pair(args.mgh_traces, n, seal['traces'][n], verification=True) for n in names]
    draws = np.random.default_rng(base.BOOTSTRAP_SEED).integers(len(names), size=(base.BOOTSTRAP_DRAWS, len(names)))
    bank = {'mgh': (mgh_bank, len(names), draws, GATES, mgh['by_ceiling']['6'], mgh['n2_entries'])}
    i = ext_scorer.read_seal(args.isruc_traces, ext['isruc_trace_sha256'], 'isruc')
    h = ext_scorer.read_seal(args.hsl_traces, ext['hsl_trace_sha256'], 'hsl')
    assert i['weights_sha256'] == h['weights_sha256'] == local['weights_sha256'] == frozen['weights_sha256']
    assert ext['isruc_trace_sha256'] == local['trace_sha256'] and local['protocol_sha256'] == ext['protocol_sha256']
    _, ihold = ext_scorer.isruc_split(i['selected'])
    assert sha256('\n'.join(ihold).encode('ascii')).hexdigest() == local['ordered_verification_keys_sha256']
    it = {n: ext_scorer.load_trace(args.isruc_traces, n, i) for n in i['selected']}
    ht = {n: ext_scorer.load_trace(args.hsl_traces, n, h) for n in h['selected']}
    for key, name, reference, n, tr, receipt, frozen_gate in (
        ('isruc', 'isruc_mgh_transfer', 'R1', i['selected'], it, i, GATES),
        ('isruc_r2', 'isruc_mgh_transfer', 'R2', i['selected'], it, i, GATES),
        ('isruc_local', 'isruc_local_holdout', 'R1', ihold, it, i, get_gate_pair(local)),
        ('hsl', 'hsl_mgh_transfer', 'HSL', h['selected'], ht, h, GATES),
    ):
        group = ext['evaluation_sets'][name]
        ref = group['refs'][reference]
        people, draw = ext_scorer.bootstrap(n, receipt)
        assert len(n) == group['n_psgs'] and people == group['n_participants']
        pairs = [ext_scorer.pair(tr[k], receipt['reference_names'].index(reference)) for k in n]
        bank[key] = (pairs, people, draw, frozen_gate, ref['clocks']['measured']['6'], ref['counts']['n2_entries'])
    return base, ext_scorer, bank


def run(args, scratch):
    base, external, bank = load_banks(args, scratch)
    result = dict(protocol_sha256=lock.sha256(Path(__file__).with_name('R3_protocol.md').read_bytes()).hexdigest(),
                  input_reports_sha256=lock.REPORTS, software={'python': sys.version.split()[0], 'numpy': np.__version__},
                  bootstrap=dict(seed=base.BOOTSTRAP_SEED, draws=base.BOOTSTRAP_DRAWS, cluster='participant', pointwise=True),
                  cohorts={})
    for key, (pairs, people, draws, gates, anchor, entries) in bank.items():
        eps = [external.episodes_for_pair(p) for p in pairs]
        lock.aggregate(pairs, eps, draws, {str(h): {'interval_s': g} for h, g in zip((30, 15), gates)}, anchor, entries, base)
        den = np.array([len(ep[0].start) for ep in eps])
        den_obs = np.array([int(ep[0].exit_observed.sum()) for ep in eps])
        hours = np.array([ep[0].edge_ms / 3_600_000 for ep in eps])
        assert np.all(hours > 0) and int(den.sum()) == entries
        delay_ns = np.concatenate([p[1].elapsed_ns for p in pairs])
        info = dict(psgs=len(pairs), people=people, gates_s_30_15=list(gates), hours=float(hours.sum()), entries=entries,
                    observed_exits=int(den_obs.sum()), censored_entries=int((den - den_obs).sum()),
                    fine_calls=int(delay_ns.size), fine_calls_over_24ms=int(np.count_nonzero(delay_ns > 24_000_000)),
                    fine_delay_ms=dict(zip(('median', 'p95', 'p99', 'max'), np.percentile(delay_ns / 1e6, (50, 95, 99, 100)).tolist())),
                    analyses={})
        for d in DEADLINES:
            measured = measured_arrays(base, pairs, eps, d, gates)
            M = counts_on_clock(den, measured, draws)
            for j, hop in enumerate((30, 15)):
                original = anchor[str(d)]['levels'][str(hop)]
                assert tuple(M[col][j] for col in ('reachable_30_15', 'matches_30_15', 'sent_30_15')) == tuple(
                    original['counts'][k] for k in ('eligible', 'matches', 'sent'))
            observed = [[int(ep[j].exit_observed[obs[1]].sum()) for ep, obs in zip(eps, arm)] for j, arm in enumerate(measured)]
            reserve = {str(r): recall_packet(den, [[int(np.count_nonzero(row[2] >= 1000 * r)) for row in a] for a in measured], draws)
                       for r in RESERVES}
            assert reserve['0']['matches_30_15'] == M['matches_30_15']
            for j, hop in enumerate((30, 15)):
                assert reserve['30']['matches_30_15'][j] == anchor[str(d)]['levels'][str(hop)]['counts']['with_reserve']
            cell = dict(measured=M, observed_exit_only=recall_packet(den_obs, observed, draws), reserve_s=reserve)
            info['analyses'][str(d)] = cell
            if d == DEADLINES[0]:
                info['nightly_workload'] = workload_at_gate(measured, hours, draws)
            if key not in ('mgh', 'isruc', 'hsl'):
                continue
            cell['delay'] = {}
            for delay in (*DELAYS, 'cap_at_24'):
                replacement = measured_arrays(base, pairs, eps, d, gates, delay=delay)
                t = counts_on_clock(den, replacement, draws)
                assert t['sent_30_15'] == M['sent_30_15']
                cell['delay'][str(delay)] = t
            assert all(a <= b for a, b in zip(M['reachable_30_15'], cell['delay']['0']['reachable_30_15']))
            receipt = measured_arrays(base, pairs, eps, d, gates, gate_clock='receipt')
            diff_sent = [sum(len(np.setdiff1d(a[3], b[3])) for a, b in zip(c, r)) for c, r in zip(measured, receipt)]
            added_sent = [sum(len(np.setdiff1d(b[3], a[3])) for a, b in zip(c, r)) for c, r in zip(measured, receipt)]
            cell['receipt_gate'] = dict(**counts_on_clock(den, receipt, draws),
                                        no_longer_admitted_30_15=diff_sent, additionally_admitted_30_15=added_sent,
                                        workload=workload_at_gate(receipt, hours, draws))
        if key in ('mgh', 'isruc', 'hsl'):
            info['workload_grid'], info['matched_mean_workload'] = curve(base, pairs, eps, draws, hours, den)
        result['cohorts'][key] = info
        print(f'{key}: {len(pairs)} nights, {entries} N2 entries; frozen parity and reporting checks passed', flush=True)
    if args.include_boundaries:
        import r3_boundaries
        assert np.array_equal(bank['isruc'][2], bank['isruc_r2'][2])
        result['annotator_agreement'] = r3_boundaries.summarize(base, bank['isruc'][0], bank['isruc_r2'][0], bank['isruc'][2], GATES, DEADLINES)
    return result


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ('supplements', 'mgh-traces', 'isruc-traces', 'hsl-traces', 'out'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    parser.add_argument('--include-boundaries', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Use a new output directory')
    with TemporaryDirectory(prefix='cmpb-s10-') as name:
        result = run(args, Path(name))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'N2_replay_sensitivity.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
    for key in ('workload_grid', 'matched_mean_workload'):
        write_csv(args.out / f'{key}.csv', [dict(cohort=k, **row) for k, group in result['cohorts'].items()
                                          for row in group.get(key, [])])
    print('Wrote only aggregate outputs')


if __name__ == '__main__':
    main()
