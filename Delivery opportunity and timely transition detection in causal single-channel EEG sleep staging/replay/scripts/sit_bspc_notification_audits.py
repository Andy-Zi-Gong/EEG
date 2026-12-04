"""Check global scorer strata and rescore the authenticated local timing replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_clock_components as clocks
from scripts import sit_bspc_clock_metrics as prior_strata
from scripts import sit_bspc_notification_analysis as report
from scripts import sit_bspc_stage_at_delivery as delivery
from scripts import sit_bspc_stream_timing as timing

io = report.io
base = report.base
TIMING_PIN = '6cd4cebcd11eb62bc7b9e6f0ac8e99c2677fe1e7f04785b369791e6ced9197c5'
STRATA_PIN = 'bd5e5bc123efa0e980fecb2a8d6cc9a28f2e986859f7c509fbd3fe7fe9340962'
MATCH_ORDERS = ('global', 'min_agreed', 'max_agreed', 'independent')


def partition(event, agree):
    """Count assigned globally matched anchors by class under each tie objective."""
    tally = np.zeros((3, 2, 2), dtype=np.int32)
    for group in delivery.groups(event):
        agreed = agree[group.rows]
        windows = ((group.offset, np.abs(group.offset) <= 60000),
                   (group.delay, (group.delay > 0) & (group.delay <= 60000) & group.post_input))
        for c, (clock, allowed) in enumerate(windows):
            for k, obj in enumerate((None, agreed.astype(int), -agreed.astype(int))):
                rows = delivery.assign(clock, allowed, 60000, preferred=obj)
                tally[k, c] += (int(agreed[rows].sum()), len(rows) - int(agreed[rows].sum()))
    np.testing.assert_array_equal(tally.sum(axis=-1), np.broadcast_to(tally[0].sum(axis=-1), (3, 2)))
    assert (tally[1, :, 0] <= tally[0, :, 0]).all() and (tally[0, :, 0] <= tally[2, :, 0]).all()
    return tally


def stratum_record(grid, saved, item):
    axis, calls = grid.calls(item[1])
    annotations = grid.refs(item[1])
    support, independent = prior_strata.count_strata(grid, saved, item)
    global_counts = np.empty((len(annotations), *calls.shape[:-1], 3, 2, 2), dtype=np.int32)
    total = np.empty((len(annotations), *calls.shape[:-1], 2), dtype=np.int32)
    for r, reference in enumerate(annotations):
        other = annotations[1-r]
        for idx in np.ndindex(calls.shape[:-1]):
            event = delivery.scoring.events(axis, reference[axis], calls[idx])
            right = event.reference // base.EPOCH
            agree = (reference[right-1] == other[right-1]) & (reference[right] == other[right])
            global_counts[(r, *idx)] = partition(event, agree)
            total[(r, *idx)] = prior_strata.matching(event)
    np.testing.assert_array_equal(global_counts[..., 0, :, :].sum(axis=-1), total)
    return support, np.concatenate((global_counts, independent.swapaxes(-1,-2)[..., None, :, :]), axis=-3)


def strata(args):
    metadata = report.provenance()
    previous = io.json_checked(args.prior_report, STRATA_PIN)
    transfer = io.json_checked(args.transfer_report, clocks.TRANSFER_PIN)
    evidence = args.evidence
    grid = prior_strata.inputs.OriginalGrid(evidence, 'isruc', args.isruc)
    stamp, saved = prior_strata.archived_counts.load(evidence/'round8/counts', 'isruc',
                                                   prior_strata.archived_pins.R8_COUNTS['isruc'])
    assert stamp['scored'] == grid.names
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda item: stratum_record(grid, saved, item), enumerate(grid.names)))
    support, matches = map(np.stack, zip(*records))
    rng = np.random.default_rng(base.BOOT_SEED)
    for n in (transfer['panels']['original']['MGH verification']['waveform_cnn']['support']['psgs'],)*2:
        rng.multinomial(n, np.full(n, 1/n), size=base.N_BOOT)
    n = len(grid.names)
    weights = rng.multinomial(n, np.full(n, 1/n), size=base.N_BOOT).astype(float)
    rates = 100*delivery.divide(matches, support[:, :, None, None, None, None, :])
    results, lines = {}, []
    for r, ref in enumerate(base.PANELS['isruc']):
        cell = rates[:, r]
        estimates = report.summaries(cell, weights)
        gap = report.summaries(cell[..., 0, :] - cell[..., 1, :], weights)
        # Each clock is optimized separately. Opposite agreement extremes bound its share.
        by_stratum_min = np.stack((cell[..., 1, :, 0], cell[..., 2, :, 1]), axis=-1)
        by_stratum_max = np.stack((cell[..., 2, :, 0], cell[..., 1, :, 1]), axis=-1)
        gap_ties = [report.summaries(a[..., 0, :] - b[..., 1, :], weights)
                    for a, b in ((by_stratum_min, by_stratum_max), (by_stratum_max, by_stratum_min))]
        original = previous['scorer_strata'][ref]
        np.testing.assert_allclose(estimates[:, 3].swapaxes(1, 2), original['recall'], atol=1e-10, rtol=0)
        np.testing.assert_allclose(gap[:, 3], original['symmetric_minus_deadline'], atol=1e-10, rtol=0)
        full = 100 * delivery.divide(matches[:, r, ..., 0, :, :].sum(axis=-1), support[:, r].sum(axis=-1)[:, None, None, None])
        known = transfer['panels']['original'][ref]['waveform_cnn']['scores']
        np.testing.assert_allclose(report.summaries(full, weights),
                                   np.stack((known['symmetric_ordered'], known['deadline_ordered']), axis=1), atol=1e-10, rtol=0)
        results[ref] = dict(reference_changes=support[:, r].sum(axis=0), supporting_psgs=(support[:, r] > 0).sum(axis=0),
                            matched_across_seed_replays=matches[:, r].sum(axis=(0, 2)), recall=estimates,
                            symmetric_minus_deadline=gap, gap_tie_extremes=np.stack(gap_ties, axis=1))
        for a, layout in enumerate(base.ARM_NAMES):
            for k, order in enumerate(MATCH_ORDERS):
                for s, stratum in enumerate(prior_strata.STRATA):
                    for c, clock in enumerate(prior_strata.CLOCKS):
                        lines.append((ref, layout, order, stratum, clock, *estimates[a,k,c,s]))
                    lines.append((ref, layout, order, stratum, 'symmetric_minus_deadline', *gap[a,k,s]))
    metadata.update(code_sha256=io.file_sha(Path(__file__)), clock_report_sha256=STRATA_PIN,
                    transfer_sha256=clocks.TRANSFER_PIN, assignments=MATCH_ORDERS, clocks=prior_strata.CLOCKS,
                    strata=prior_strata.STRATA, layouts=base.ARM_NAMES, bootstrap_seed=base.BOOT_SEED,
                    bootstrap_draws=base.N_BOOT, panels=results)
    report.result(metadata, args.out, 'global_strata', lines,
                  ('reference','layout','assignment','stratum','clock','estimate','ci95_low','ci95_high'))


def traced(bank, name):
    axis, ref, call, delay_ns = (bank[f'{name}_{key}'] for key in ('axis', 'ref', 'calls', 'ns'))
    step = timing.STEPS_MS[name]
    cutoff = (axis + 1) * step
    measured = cutoff + (delay_ns + 999999)//1000000
    config = ((30000, 0), (60000, 0))
    counts, support, nominal = delivery.evaluate(axis, ref, call, config, epoch_ms=step)
    counts_real, support_real, actual = delivery.evaluate(axis, ref, call, config, epoch_ms=step,
                                                           input_end_ms=cutoff, delivered_ms=measured)
    np.testing.assert_array_equal(counts, counts_real)
    np.testing.assert_array_equal(support, support_real)
    event = delivery.scoring.events(axis, ref, call, step)
    assert not np.any(event.reference % delivery.EPOCH)
    return counts, support, np.stack((nominal, actual)), event.reference, event.reference_kind


def replay(args):
    metadata = report.provenance()
    previous = io.json_checked(args.prior_report, TIMING_PIN)
    seal = io.json_checked(args.traces/'sealed.json', previous['receipt_sha256'])
    for key in ('selection_sha256', 'protocol_sha256','timing_code_sha256','scorer_code_sha256','seed','fit_sha256'):
        assert seal[key] == previous[key]
    assert len(seal['selected']) == timing.N_RECORDS and set(seal['selected']) == set(seal['traces'])
    assert io.file_sha(Path(timing.__file__)) == seal['timing_code_sha256']
    assert io.file_sha(Path(delivery.scoring.__file__)) == seal['scorer_code_sha256']
    samples = {name: [] for name in timing.RUNS}
    for name in seal['selected']:
        path = args.traces/f'{name}.npz'
        assert io.file_sha(path) == seal['traces'][name]
        with np.load(path, allow_pickle=False) as bank:
            each = {stream: traced(bank, stream) for stream in timing.RUNS}
        first = each['A_30s']
        for stream, row in each.items():
            assert row[0][0]*timing.STEPS_MS[stream] == first[0][0]*timing.STEPS_MS['A_30s']
            np.testing.assert_array_equal(row[3], first[3])
            np.testing.assert_array_equal(row[4], first[4])
            samples[stream].append(row[:3])
    n = len(seal['selected'])
    weights = np.random.default_rng(base.BOOT_SEED).multinomial(n, np.full(n, 1/n), size=base.N_BOOT)
    def summarize(values):
        return base.stats.summarize_record(values, weights)

    outputs, lines = {}, []
    deadlines = (30000,60000)
    available = [previous['deadlines_ms'].index(d) for d in deadlines]
    for name, values in samples.items():
        counts, support, matched = map(np.stack, zip(*values))
        old = previous['streams'][name]
        step = timing.STEPS_MS[name]
        exposure, anchors, events = counts[:, :3].sum(axis=0)
        assert (exposure * step, anchors, events) == (old['duration_ms'], old['anchors'], old['predicted_edges'])
        rates = delivery.rates(counts, matched.sum(axis=-1), step)
        estimates = summarize(rates)
        changes = summarize(rates[:, 1]-rates[:, 0])
        np.testing.assert_allclose(estimates[:, :, 0, :4], np.asarray(old['levels'])[:, 0, available], atol=1e-10, rtol=0)
        np.testing.assert_allclose(changes[:, 0, :4], np.asarray(old['measured_minus_nominal'])[0, available], atol=1e-10, rtol=0)
        outputs[name] = dict(hop_ms=step, scored_edge_ms=int(exposure*step), reference_changes=int(anchors),
                             predicted_changes=int(events), changes_by_stratum=support.sum(axis=0),
                             psgs_by_stratum=(support>0).sum(axis=0), matched_by_stratum=matched.sum(axis=0),
                             levels=estimates, measured_minus_nominal=changes,
                             strict_minus_confirmed=summarize(rates[...,0,:]-rates[...,1,:]),
                             confirmed_recall_by_stratum=summarize(100*delivery.divide(matched[...,1,:], support[:,None,None])))
        for c, clock in enumerate((*timing.CLOCKS, 'measured_minus_nominal')):
            rows = changes if c == 2 else estimates[c]
            for i, deadline in enumerate(deadlines):
                for j, endpoint in enumerate(delivery.ENDPOINTS):
                    for v, metric in enumerate(delivery.METRICS):
                        lines.append((name, clock, deadline, endpoint, metric, *rows[i,j,v]))
    metadata.update(code_sha256=io.file_sha(Path(__file__)), timing_report_sha256=TIMING_PIN,
                    receipt_sha256=previous['receipt_sha256'], clocks=timing.CLOCKS, deadlines_ms=deadlines,
                    psgs=n, seed=seal['seed'], bootstrap_seed=base.BOOT_SEED, bootstrap_draws=base.N_BOOT, streams=outputs)
    report.result(metadata, args.out, 'notification_replay', lines,
                  ('stream', 'clock', 'deadline_ms', 'endpoint', 'metric', 'estimate', 'ci95_low', 'ci95_high'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    strata_cmd = modes.add_parser('strata')
    replay_cmd = modes.add_parser('replay')
    for command, keys in ((strata_cmd, ('evidence','isruc','transfer-report')), (replay_cmd, ('traces',))):
        for key in (*keys, 'prior-report', 'out'):
            command.add_argument('--'+key, required=True, type=Path)
    strata_cmd.add_argument('--workers', type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    (strata if args.mode == 'strata' else replay)(args)


if __name__ == '__main__':
    main()
