"""Enumerate changes in N2 opportunity and recall across integer-ms receipt deadlines."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN_SHA256 = '1c2627754596db8ff7b1bd155dd58371452f5d6e3389ac13c84cb6eaa13968a1'
S9 = 'Supplementary_File_S9_Reporting_and_Timing_Audits.zip'
S9_SHA256 = '997a70f649cd39879039b63582f7d8ef66d843536f37bfa691fb515fb0926f16'
ANCHORS = (60000, 60024)
MAX_MS = 120000
GATES = (75, 165)
MISSING = np.iinfo(np.int64).max
COHORTS = ('mgh', 'isruc_r1', 'isruc_r2')
GRID = (1, *range(15000, MAX_MS + 1, 15000), *range(59990, 60061))
CHECKS = (1, 15000, 15025, 30000, 45000, 59999, 60000, 60001, 60023, 60024, 60025, 60060, 75024, 90000, MAX_MS)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def first_thresholds(stream, episodes, gate_s, admitted):
    """Return per-entry first opportunities, candidates and hits with unrestricted L."""
    right = stream.right
    cutoffs = stream.ends
    received = cutoffs + (stream.elapsed_ns + 999999) // 1000000
    require(np.all(np.diff(received) > 0), 'The frozen receipt scorer requires ordered receipts')
    start, end = episodes.start, episodes.end
    require(np.all(start < end) and np.all(end[:-1] <= start[1:]), 'Disjoint destination episodes required')
    candidate = stream.candidate_edges
    sent = candidate[admitted(cutoffs[candidate], gate_s * 1000)]

    def earliest(edges):
        thresholds = np.full(start.size, MISSING, dtype=np.int64)
        if start.size and edges.size:
            arrival = np.maximum(received[edges - 1], received[edges])
            match = np.searchsorted(start, arrival, side='left') - 1
            index = np.flatnonzero(match >= 0)
            entry = match[index]
            in_episode = (cutoffs[edges[index]] > start[entry]) & (arrival[index] < end[entry])
            index, entry = index[in_episode], entry[in_episode]
            np.minimum.at(thresholds, entry, arrival[index] - start[entry])
        return thresholds

    opportunity, before_gate, confirmed = (earliest(edges) for edges in (right, candidate, sent))
    assert np.all((0 < opportunity) & (opportunity <= before_gate) & (before_gate <= confirmed))
    return opportunity, before_gate, confirmed, len(sent)


def make_snapshot(bank, external, base):
    records = []
    for pair in bank:
        eps = external.episodes_for_pair(pair)
        arms = tuple(first_thresholds(s, e, g, base.admitted) for s, e, g in zip(pair, eps, GATES))
        for stream, episodes, gate, arm in zip(pair, eps, GATES, arms):
            q, c, m, sent = arm
            for deadline in CHECKS:
                count = base.count_matches(stream, episodes, deadline, gate)
                assert (int((q <= deadline).sum()), int((m <= deadline).sum()), sent) == (
                    count['eligible'], count['matches'], count['sent'])
            # Spot-check the candidate-stage decomposition against the ungated scorer.
            for deadline in ANCHORS:
                assert int((c <= deadline).sum()) == base.count_matches(stream, episodes, deadline, 0)['matches']
        records.append((eps[0].edge_ms, arms))
    return records


def scan_points(snapshot):
    all_array = [threshold for records in snapshot.values() for _, arms in records
                 for arm in arms for threshold in (arm[0], arm[2])]
    updates = np.unique(np.concatenate(all_array))
    return np.unique(np.r_[GRID, updates[updates <= MAX_MS]])


def percent(numerator, denominator):
    return np.divide(100.0 * numerator, denominator,
                     out=np.full_like(numerator, np.nan, dtype=float), where=denominator > 0)


def summary(values, draws):
    resamples = values[draws]
    keep = np.isfinite(resamples).any(axis=1)
    lo, hi = np.percentile(np.nanmean(resamples[keep], axis=1), (2.5, 97.5))
    return [float(np.nanmean(values)), float(lo), float(hi)]


def scan(records, points, draws):
    denominator = np.array([len(arms[0][0]) for _, arms in records], dtype=np.int64)
    hours = np.array([ms for ms, _ in records], dtype=float) / 3600000
    alert_counts = np.asarray([[a[3] for a in arms] for _, arms in records])
    opportunity, hits = (np.empty((len(records), 2, len(points)), dtype=np.int64) for _ in range(2))
    for i, (_, arms) in enumerate(records):
        for j, (q, _, m, _) in enumerate(arms):
            opportunity[i, j] = np.searchsorted(np.sort(q), points, side='right')
            hits[i, j] = np.searchsorted(np.sort(m), points, side='right')
    assert np.all(np.diff(hits, axis=2) >= 0) and np.all(hits <= opportunity)
    support = denominator > 0
    q_pct = percent(opportunity, denominator[:, None, None])
    m_pct = percent(hits, denominator[:, None, None])
    contrast = m_pct[:, 1, :] - m_pct[:, 0, :]
    bootstrap_weights = np.zeros((len(draws), len(records)), dtype=float)
    np.add.at(bootstrap_weights, (np.arange(len(draws))[:, None], draws), 1)
    keep = bootstrap_weights[:, support].sum(axis=1) > 0
    weights = bootstrap_weights[keep][:, support]
    weights /= weights.sum(axis=1)[:, None]
    bounds = []
    for offset in range(0, len(points), 256):
        sampled = weights @ contrast[support, offset:offset + 256]
        bounds.append(np.percentile(sampled, (2.5, 97.5), axis=0))
    lo, hi = np.hstack(bounds)
    differences = np.nanmean(contrast, axis=0)
    levels = dict(opportunity_pct=np.nanmean(q_pct, axis=0), recall_pct=np.nanmean(m_pct, axis=0),
                  reachable=opportunity.sum(axis=0), matches=hits.sum(axis=0),
                  unmatched_per_h=((alert_counts[:, :, None] - hits) / hours[:, None, None]).mean(axis=0))

    def point(k):
        return dict(**{name: vals[:, k].tolist() for name, vals in levels.items()},
                    contrast_pp=[float(differences[k]), float(lo[k]), float(hi[k])])

    def anchor(deadline):
        k = int(np.searchsorted(points, deadline))
        state = point(k)
        strata = np.zeros((len(records), 4, 3), dtype=np.int64)
        miss = np.zeros((len(records), 2, 3), dtype=np.int64)
        for i, (_, arms) in enumerate(records):
            a, b = arms
            by_stratum = (a[0] <= deadline).astype(int) + 2 * (b[0] <= deadline)
            for z in range(4):
                mask = by_stratum == z
                strata[i, z, :] = [mask.sum(), (mask & (a[2] <= deadline)).sum(), (mask & (b[2] <= deadline)).sum()]
            for j, (q, candidate, m, _) in enumerate(arms):
                miss[i, j, :] = [(q > deadline).sum(), ((q <= deadline) & (candidate > deadline)).sum(),
                                 ((candidate <= deadline) & (m > deadline)).sum()]
        np.testing.assert_array_equal(strata[:, :, 0].sum(axis=1), denominator)
        np.testing.assert_array_equal(strata[:, :, 1:].sum(axis=1), hits[:, :, k])
        np.testing.assert_array_equal(miss.sum(axis=2) + hits[:, :, k], np.broadcast_to(denominator[:, None], miss.shape[:2]))
        contribution = percent(strata[:, :, 2] - strata[:, :, 1], denominator[:, None])
        np.testing.assert_allclose(contribution.sum(axis=1), contrast[:, k], atol=1e-12, rtol=0., equal_nan=True)
        state['by_opportunity'] = {key: dict(entries_matches_30_15=strata[:, z, :].sum(axis=0).tolist(),
                                               pp=summary(contribution[:, z], draws))
                                   for z, key in enumerate(('neither', 'only_30', 'only_15', 'both'))}
        state['miss_partition_30_15'] = miss.sum(axis=0).tolist()
        return state

    indices = [int(np.searchsorted(points, d)) for d in ANCHORS]
    anchors = {str(d): anchor(d) for d in ANCHORS}
    curve = {int(d): point(k) for k, d in enumerate(points)}
    return dict(psgs=len(records), psgs_with_entries=int(support.sum()), entries=int(denominator.sum()),
                scored_edge_hours=float(hours.sum()), workload_30_15=(alert_counts / hours[:, None]).mean(axis=0).tolist(),
                sent_30_15=alert_counts.sum(axis=0).tolist(), anchors=anchors,
                exact_minus_original_pp=summary(contrast[:, indices[0]] - contrast[:, indices[1]], draws)), curve


def validate_anchors(result, issued):
    for d, row in result['anchors'].items():
        sealed = issued[d]
        for i, hop in enumerate(('30', '15')):
            expected = sealed['levels'][hop]
            assert row['reachable'][i] == expected['counts']['eligible']
            assert row['matches'][i] == expected['counts']['matches']
            assert result['sent_30_15'][i] == expected['counts']['sent']
            for metric, col in (('opportunity_pct', 'opportunity_pct'), ('confirmed_recall_pct', 'recall_pct')):
                np.testing.assert_allclose(row[col][i], expected['metrics'][metric]['mean'], atol=1e-12, rtol=0.)
        interval = sealed['paired_15s_minus_30s']['confirmed_recall_pct']
        np.testing.assert_allclose(row['contrast_pp'], [interval[k] for k in ('mean', 'low', 'high')], atol=1e-12, rtol=0.)


def validate_legacy(supplements, result, curves):
    archive = supplements / S9
    require(digest(archive) == S9_SHA256, 'Issued deadline-sensitivity archive')
    with ZipFile(archive) as z:
        legacy = json.loads(z.read('R2_deadline_sweep.json'))['cohorts']
    tested = 0
    for key, name in (('mgh', 'mgh_verification'), ('isruc_r1', 'isruc_r1_transfer')):
        points = sorted(curves[key])
        for block in (legacy[name]['grid'], legacy[name]['micro']):
            for k, deadline in enumerate(block['L_ms']):
                row = curves[key][points[np.searchsorted(points, deadline, side='right') - 1]]
                for i, hop in enumerate(('30', '15')):
                    expected = block[hop][k]['pooled']
                    assert [row['reachable'][i], row['matches'][i], result[key]['sent_30_15'][i]] == [
                        expected['eligible'], expected['matches'], expected['sent']]
                np.testing.assert_allclose(row['contrast_pp'], [block['delta'][k][x] for x in ('mean', 'low', 'high')],
                                           atol=1e-12, rtol=0.)
                tested += 1
    return tested


def study(args, scratch):
    sys.path.insert(0, str(args.companion_root.resolve()))
    case = import_module('stage_case')
    lock, base = case.lock, case.base
    approved = args.companion_root / 'results/N3_frozen.json'
    require(digest(approved) == '314947655a922af8d56b566dc2eb354703c6590d5eac375f5ad1c529c70b06e8', 'Sealed fit identifier')
    choices = json.loads(approved.read_bytes())
    mgh, ext, frozen = case.inputs(args.supplements, scratch)
    require(tuple(frozen['choices']['6'][str(hop)]['interval_s'] for hop in (30, 15)) == GATES, 'Frozen gates')
    seal = base.read_json(args.mgh_traces / 'sealed.json', frozen['verification_trace_sha256'])
    roster = seal['selected']
    require(len(roster) == len(set(roster)) == 24 and set(roster) == set(seal['traces']), 'MGH timed roster')
    require(seal['seed'] == frozen['seed'] and seal['weights']['CNN_near_20261215'] == choices['weights_sha256'] and
            seal['scorer_code_sha256'] == digest(Path(base.scoring.__file__)), 'Sealed MGH timing provenance')
    sys.path.insert(0, str(scratch / 'external'))
    external = import_module('score_external')
    isruc = external.read_seal(args.isruc_traces, ext['isruc_trace_sha256'], 'isruc')
    require(isruc['weights_sha256'] == choices['weights_sha256'] and isruc['reference_names'] == ['R1', 'R2'], 'Same external fit')
    people, idraws = external.bootstrap(isruc['selected'], isruc)
    require(people == len(isruc['selected']) == 97, 'ISRUC participant roster')
    mbank = [base.load_pair(args.mgh_traces, n, seal['traces'][n], verification=True) for n in roster]
    traced = [external.load_trace(args.isruc_traces, n, isruc) for n in isruc['selected']]
    draws = (np.random.default_rng(base.BOOTSTRAP_SEED).integers(24, size=(base.BOOTSTRAP_DRAWS, 24)), idraws, idraws)
    groups = [mbank, [external.pair(t, 0) for t in traced], [external.pair(t, 1) for t in traced]]
    snapshots = {key: make_snapshot(pairs, external, base) for key, pairs in zip(COHORTS, groups)}
    points = scan_points(snapshots)
    result, curves = {}, {}
    for key, sampling in zip(COHORTS, draws):
        if key == 'mgh':
            issued, entries = mgh['by_ceiling']['6'], mgh['n2_entries']
        else:
            published = ext['evaluation_sets']['isruc_mgh_transfer']['refs'][key[-2:].upper()]
            issued, entries = published['clocks']['measured']['6'], published['counts']['n2_entries']
        result[key], curves[key] = scan(snapshots[key], points, sampling)
        validate_anchors(result[key], issued)
        assert result[key]['entries'] == entries
        print(f'{key}: {entries} entries, both anchors and {len(CHECKS)} direct scoring deadlines validated', flush=True)
    # Confirm the paired four-cell interval against the issued S8 summary.
    with ZipFile(args.supplements / 'Supplementary_File_S8_Paired_Deadline_Contrast.zip') as archive:
        filename, = [n for n in archive.namelist() if n.endswith('N2_paired_deadline_contrast.json')]
        paired = json.loads(archive.read(filename))['evaluation_sets']
    for key, source, ref in (('mgh', 'mgh_verification', 'primary'), ('isruc_r1', 'isruc_mgh_transfer', 'R1'),
                             ('isruc_r2', 'isruc_mgh_transfer', 'R2')):
        issued = paired[source][ref]['difference_pp']
        np.testing.assert_allclose(result[key]['exact_minus_original_pp'], [issued[x] for x in ('mean', 'low', 'high')],
                                   atol=1e-12, rtol=0.)
    parity = validate_legacy(args.supplements, result, curves)
    packet = dict(schema_version=1, cohorts=result, integer_deadline_domain_ms=[1, MAX_MS],
                  exact_grid_points=len(points), pointwise_intervals=True, bootstrap_draws=base.BOOTSTRAP_DRAWS,
                  bootstrap_seed=base.BOOTSTRAP_SEED, gates_s_30_15=list(GATES), calibration_ceiling_per_h=6,
                  partition_columns=['no_realized_slot', 'slot_without_qualifying_candidate', 'candidate_without_admission'],
                  protocol_sha256=PLAN_SHA256, script_sha256=digest(Path(__file__)),
                  input_seals={'mgh': digest(args.mgh_traces / 'sealed.json'), 'isruc': ext['isruc_trace_sha256']},
                  prior_measured_grid_checks=parity, direct_frozen_scoring_deadlines_ms=list(CHECKS))
    return packet, curves


def save_outputs(out, report, curves):
    out.mkdir(parents=True, exist_ok=True)
    js, table = out / 'N2_deadline_scan.json', out / 'N2_deadline_scan.csv'
    require(not js.exists() and not table.exists(), 'Use a new directory for the aggregate recount')
    with js.open('x', encoding='utf-8', newline='\n') as file:
        json.dump(report, file, indent=2, sort_keys=True, allow_nan=False)
        file.write('\n')
    metrics = ('reachable', 'matches', 'opportunity_pct', 'recall_pct', 'unmatched_per_h')
    with table.open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['cohort', 'deadline_ms', *(f'{key}_{hop}' for key in metrics for hop in (30, 15)),
                         'delta_pp', 'low_pp', 'high_pp'])
        for cohort, data in curves.items():
            for deadline, row in data.items():
                writer.writerow([cohort, deadline, *(v for key in metrics for v in row[key]), *row['contrast_pp']])
    print(f'{len(curves[COHORTS[0]])} shared grid points; {report["prior_measured_grid_checks"]} prior measured grid cells checked', flush=True)
    for p in (js, table):
        print(f'{p.name} SHA-256 {digest(p)}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ('supplements', 'mgh-traces', 'isruc-traces', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--companion-root', type=Path, default=HERE)
    args = parser.parse_args()
    require(digest(HERE / 'deadline_sweep_protocol.md') == PLAN_SHA256, 'Published analysis plan')
    with TemporaryDirectory(prefix='cmpb-deadline-scan-') as folder:
        report, curves = study(args, Path(folder))
    save_outputs(args.out, report, curves)


if __name__ == '__main__':
    main()
