"""Freeze N3 gates on MGH calibration, then evaluate the sealed timed banks."""
from argparse import ArgumentParser
from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE / 'companion_seed'):
    if (folder / 'demo').is_dir() and (folder / 'validation').is_dir():
        sys.path[:0] = [str(folder / 'demo'), str(folder / 'validation')]
        break
import paired_deadline_contrast as lock
import score_stage_target as scorer

base = scorer.base
DEADLINES = (60000, 60024)
CALIBRATION_PIN = '4be0d7a193715adb7f659198d87702f4d6bf03c58144081216742f4bd409adfd'
PROTOCOL = HERE / 'N3_case_protocol.md'
PLAN_PIN = '88ed337ede385ebc7a0991027fdf316aac9169214601c53b84039b924f3bb099'
STRATA = ('neither', 'only_30s', 'only_15s', 'both')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(supplements, scratch):
    require(base.digest(PROTOCOL) == PLAN_PIN, 'Fixed N3 analysis plan')
    mgh, ext, frozen, _ = lock.read_inputs(supplements, scratch)
    require(base.digest(Path(base.__file__)) == frozen['legacy_scorer_sha256'], 'Same frozen N2 timing kernel')
    with ZipFile(supplements / lock.S5) as z:
        for name, pin in (('score_ordered_transitions', None), ('sit_bspc_stage_at_delivery', lock.SCORER_PIN)):
            mod = import_module('scripts.' + name)
            raw = z.read('scripts/' + name + '.py')
            require(Path(mod.__file__).read_bytes() == raw and (pin is None or lock.sha256(raw).hexdigest() == pin),
                    'Same sealed ordered-stage primitives')
    return mgh, ext, frozen


def calibration_seal(traces, frozen):
    seal = base.read_json(traces / 'sealed.json', CALIBRATION_PIN)
    names = seal['selected']
    require(len(names) == len(set(names)) == 192 and set(names) == set(seal['traces']), 'Exact MGH calibration roster')
    require(all(seal[k] == frozen[k] for k in ('seed', 'weights_sha256', 'verification_trace_sha256')),
            'Same fit and independent verification anchor')
    return seal


def select_gates(nightly, ceiling):
    mean = nightly.mean(axis=0)
    require(np.all(np.diff(mean, axis=1) <= 1e-12), 'Monotone calibration workload')
    out = {}
    for i, hop in enumerate(base.CADENCES_S):
        valid = np.flatnonzero(mean[i] <= ceiling)
        require(len(valid), f'No feasible calibration gate at {hop} seconds')
        k = valid[np.flatnonzero(mean[i, valid].max() - mean[i, valid] <= 1e-12)[0]]
        out[str(hop)] = dict(interval_s=int(base.GRID_S[k]), rate=float(mean[i, k]), ungated_rate=float(mean[i, 0]),
                             feasible_intervals=len(valid), calibration_exceeding_cap=int((nightly[:, i, k] > ceiling).sum()))
    return out


def workload_grid(bank, target, hours):
    counts = []
    for pair in bank:
        row = []
        for s in (scorer.select(s, target) for s in pair):
            ends = s.ends[s.candidate_edges]
            row.append([len(base.admitted(ends, g * 1000)) for g in base.GRID_S])
        counts.append(row)
    return np.asarray(counts) / hours[:, None, None]


def calibrate(traces, frozen):
    seal = calibration_seal(traces, frozen)
    bank = [base.load_pair(traces, name, seal['traces'][name]) for name in seal['selected']]
    hours = np.array([pair[0].step * len(pair[0].right) / 3600000 for pair in bank])
    n2_grid = workload_grid(bank, 'N2', hours)
    parity = select_gates(n2_grid, 6.)
    for hop, choice in parity.items():
        expected = frozen['choices']['6'][hop]
        require(choice.keys() == expected.keys(), 'N2 calibration metadata parity')
        np.testing.assert_allclose(list(choice.values()), [expected[k] for k in choice], atol=1e-12, rtol=0)
    nightly = workload_grid(bank, 'N3', hours)
    rates = nightly.mean(axis=0)
    ceiling = min(6., *rates[:, 0])
    return dict(target='N3', protocol_sha256=PLAN_PIN, calibration_trace_sha256=CALIBRATION_PIN,
                verification_trace_sha256=seal['verification_trace_sha256'], weights_sha256=seal['weights_sha256'],
                calibration_psgs=len(bank), calibration_hours=float(hours.sum()), grid_s=base.GRID_S.tolist(),
                ceiling_per_h=float(ceiling), choices=select_gates(nightly, ceiling),
                calibration_macro_rates_per_h=dict(zip(('30', '15'), rates.tolist())), n2_calibration_parity=True,
                implementation_sha256=base.digest(Path(__file__)), target_replay_sha256=base.digest(Path(scorer.__file__)))


def independent_recount(stream, deadline, interval_s):
    """Independent chronological enumeration of entries, slots and received alerts."""
    axis, labels, pred, ends = stream.axis, stream.reference, stream.calls, stream.ends
    begin, stop, observed, edges, alerts = [], [], [], [], []
    last_sent = -interval_s * 1000
    for k in range(1, len(axis)):
        if axis[k] != axis[k - 1] + 1:
            continue
        edges.append(k)
        if labels[k] == stream.target and labels[k - 1] != stream.target:
            i = k
            while i + 1 < len(axis) and axis[i + 1] == axis[i] + 1 and labels[i + 1] == stream.target:
                i += 1
            begin.append(int(ends[k - 1]))
            stop.append(int(ends[i]))
            observed.append(i + 1 < len(axis) and axis[i + 1] == axis[i] + 1)
        if pred[k] == stream.target and pred[k - 1] != stream.target and ends[k] - last_sent >= interval_s * 1000:
            alerts.append(k)
            last_sent = ends[k]
    arrived = ends + (stream.elapsed_ns + 999999) // 1000000
    edge_then = np.maximum(arrived[np.asarray(edges, dtype=int) - 1], arrived[edges])
    sent_set = set(alerts)
    slot, hit, rem = [], [], []
    for j, (b, d) in enumerate(zip(begin, stop)):
        first = np.searchsorted(edge_then, b, side='right')
        last = np.searchsorted(edge_then, min(b + deadline, d - 1), side='right')
        permitted = [(edges[i], edge_then[i]) for i in range(first, last) if ends[edges[i]] > b]
        if permitted:
            slot.append(j)
        for k, a in permitted:
            if k in sent_set:
                hit.append(j)
                rem.append(d - a)
                break
    return begin, stop, observed, slot, hit, rem, len(alerts), len(edges) * stream.step


def record_cell(s, ep, deadline, gate):
    r = base.count_matches(s, ep, deadline, gate)
    b, d, obs, slot, hit, remaining, sent, edge_ms = independent_recount(s, deadline, gate)
    assert edge_ms == ep.edge_ms
    np.testing.assert_array_equal(b, ep.start)
    np.testing.assert_array_equal(d, ep.end)
    np.testing.assert_array_equal(obs, ep.exit_observed)
    assert (len(slot), len(hit), sent) == (r['eligible'], r['matches'], r['sent'])
    np.testing.assert_array_equal(remaining, r['remaining_ms'])
    np.testing.assert_array_equal(ep.exit_observed[np.asarray(hit, dtype=int)], r['observed'])
    x, y = np.zeros(len(b), bool), np.zeros(len(b), bool)
    x[slot], y[hit] = True, True
    assert np.all(~y | x)
    nominal, _ = base.eligible_edges(replace(s, elapsed_ns=np.zeros_like(s.elapsed_ns)), ep, deadline)
    nominal_count = len(np.unique(nominal[nominal >= 0]))
    require(len(slot) <= nominal_count, 'Measured opportunity is bounded by nominal opportunity on emitted blocks')
    return r, x, y, nominal_count


def cohort(bank, draws, gates, anchors, n2_entries, n2_gates):
    legacy = [scorer.configure_pair(p, 'N2') for p in bank]
    lock.aggregate([p for p, _ in legacy], [e for _, e in legacy], draws, n2_gates, anchors, n2_entries, base)
    configured = [scorer.configure_pair(p, 'N3') for p in bank]
    den = np.array([len(ep[0].start) for _, ep in configured])
    out = dict(psgs=len(bank), entries=int(den.sum()), psgs_with_entries=int((den > 0).sum()), n2_parity=True,
               observed_exits=sum(int(ep[0].exit_observed.sum()) for _, ep in configured),
               scored_edge_hours=sum(ep[0].edge_ms for _, ep in configured) / 3600000, cells={})
    for deadline in DEADLINES:
        for mode, intervals in (('ungated', (0, 0)), ('frozen', gates)):
            per_arm = [[record_cell(s[j], e[j], deadline, gate) for s, e in configured]
                       for j, gate in enumerate(intervals)]
            rates = [np.stack([r['rates'] for r, *_ in arm]) for arm in per_arm]
            keys = ('eligible', 'matches', 'sent', 'with_reserve')
            levels = [dict(metrics=base.estimate(v, draws), counts={k: sum(row[0][k] for row in arm) for k in keys},
                           nominal_opportunity_count_on_emitted=sum(row[3] for row in arm),
                           workload_q10_median_q90=np.percentile(v[:, 3], (10, 50, 90)).tolist())
                      for v, arm in zip(rates, per_arm)]
            delta = rates[1] - rates[0]
            paired = base.estimate(delta, draws)
            diff_load = paired['notifications_per_h']
            near = diff_load['low'] >= -.5 and diff_load['high'] <= .5
            stratum_counts = np.zeros((len(bank), len(STRATA), 3), dtype=int)
            for i, (a, b) in enumerate(zip(*per_arm)):
                strata = a[1].astype(int) + 2 * b[1].astype(int)
                for j in range(len(STRATA)):
                    group = strata == j
                    stratum_counts[i, j] = (group.sum(), (a[2] & group).sum(), (b[2] & group).sum())
            assert np.array_equal(stratum_counts[:, :, 0].sum(axis=1), den)
            assert np.array_equal(stratum_counts[:, :, 1:].sum(axis=(0, 1)), [l['counts']['matches'] for l in levels])
            contrib = np.divide(100.0 * (stratum_counts[:, :, 2] - stratum_counts[:, :, 1]), den[:, None],
                                out=np.full((len(bank), len(STRATA)), np.nan), where=den[:, None] > 0)
            np.testing.assert_allclose(contrib.sum(axis=1), delta[:, 1], rtol=0., atol=1e-12, equal_nan=True)
            from clinical_sensitivity import estimate
            strata = {label: dict(counts_entries_matches30_matches15=values.tolist(),
                                  recall_contribution_pp=estimate(contrib[:, j], draws))
                      for j, (label, values) in enumerate(zip(STRATA, stratum_counts.sum(axis=0)))}
            out['cells'][f'{deadline}/{mode}'] = dict(levels_30_15=levels, paired_15_minus_30=paired,
                                                    workload_ci_in_descriptive_band=bool(near), strata=strata)
    for mode in ('ungated', 'frozen'):
        panels = [out['cells'][f'{d}/{mode}']['levels_30_15'] for d in DEADLINES]
        for a, b in zip(*panels):
            assert a['counts']['sent'] == b['counts']['sent'] and a['counts']['matches'] <= b['counts']['matches']
    return out


def evaluate(a, scratch, mgh, ext, frozen):
    choices = base.read_json(a.frozen, a.frozen_sha256)
    require(choices['protocol_sha256'] == PLAN_PIN and choices['target'] == 'N3' and choices['n2_calibration_parity'] and
            choices['implementation_sha256'] == base.digest(Path(__file__)) and
            choices['target_replay_sha256'] == base.digest(Path(scorer.__file__)), 'Use the frozen N3 calibration file')
    cal = calibration_seal(a.calibration, frozen)
    assert choices['calibration_trace_sha256'] == CALIBRATION_PIN
    seal_path = a.mgh_traces / 'sealed.json'
    seal = base.read_json(seal_path, frozen['verification_trace_sha256'])
    require(seal['seed'] == frozen['seed'] and seal['weights']['CNN_near_20261215'] == choices['weights_sha256'] and
            seal['scorer_code_sha256'] == base.digest(Path(base.scoring.__file__)), 'Exact measured MGH source')
    names = seal['selected']
    require(len(names) == len(set(names)) == 24 and set(names) == set(seal['traces']) and
            set(names).isdisjoint(cal['selected']), 'Disjoint timed verification roster')
    sys.path.insert(0, str(scratch / 'external'))
    external = import_module('score_external')
    e = external.read_seal(a.isruc_traces, ext['isruc_trace_sha256'], 'isruc')
    require(e['weights_sha256'] == choices['weights_sha256'] and e['reference_names'] == ['R1', 'R2'], 'Frozen external sources')
    i = [external.load_trace(a.isruc_traces, n, e) for n in e['selected']]
    people, idraws = external.bootstrap(e['selected'], e)
    require(people == 97, 'One recording per participant in the external PSG comparison')
    mbank = [base.load_pair(a.mgh_traces, n, seal['traces'][n], verification=True) for n in names]
    draws = np.random.default_rng(base.BOOTSTRAP_SEED).integers(len(mbank), size=(base.BOOTSTRAP_DRAWS, len(mbank)))
    gs = tuple(choices['choices'][str(h)]['interval_s'] for h in base.CADENCES_S)
    n2_gates = frozen['choices']['6']
    out = dict(target='N3', analysis='exploratory target-transfer demonstration; fixed receipts',
               protocol_sha256=PLAN_PIN, frozen_sha256=a.frozen_sha256,
               input_trace_seals={'calibration': CALIBRATION_PIN, 'mgh': base.digest(seal_path),
                                  'isruc': ext['isruc_trace_sha256']},
               bootstrap=dict(draws=base.BOOTSTRAP_DRAWS, seed=base.BOOTSTRAP_SEED, unit='participant', pointwise=True),
               gates_s_30_15=list(gs), calibration_ceiling_per_h=choices['ceiling_per_h'], cohorts={})
    out['cohorts']['mgh'] = cohort(mbank, draws, gs, mgh['by_ceiling']['6'], mgh['n2_entries'], n2_gates)
    for r, label in enumerate(e['reference_names']):
        ref = ext['evaluation_sets']['isruc_mgh_transfer']['refs'][label]
        out['cohorts'][f'isruc_{label.lower()}'] = cohort([external.pair(t, r) for t in i], idraws, gs,
                                                       ref['clocks']['measured']['6'], ref['counts']['n2_entries'], n2_gates)
    for label, row in out['cohorts'].items():
        print(f'{label}: N2 parity, independent chronological recount and support checks passed; {row["entries"]} N3 entries', flush=True)
    return out


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    for task in ('calibrate', 'evaluate'):
        cmd = sub.add_parser(task)
        for opt in ('calibration', 'supplements', 'out'):
            cmd.add_argument('--' + opt, required=True, type=Path)
        if task == 'evaluate':
            for opt in ('mgh-traces', 'isruc-traces', 'frozen'):
                cmd.add_argument('--' + opt, required=True, type=Path)
            cmd.add_argument('--frozen-sha256', required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError('Use a new aggregate output path')
    with TemporaryDirectory(prefix='cmpb-n3-') as name:
        scratch = Path(name)
        mgh, ext, frozen = inputs(a.supplements, scratch)
        packet = calibrate(a.calibration, frozen) if a.mode == 'calibrate' else evaluate(a, scratch, mgh, ext, frozen)
    base.write_json(a.out, packet)


if __name__ == '__main__':
    main()
