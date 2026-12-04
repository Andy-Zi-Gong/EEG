"""Rescore the same timed 15-s stream at two cadences using the issued scorer."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts import sit_bspc_notification_audits as audit
from scripts import sit_bspc_stage_at_delivery as delivery
from scripts import sit_bspc_review_products as tables


DEADLINES = (30000, 60000)
STREAMS = ('A_15s', 'A_15s_decimated', 'A_30s')
LABELS = ('15 s', 'Decimated to 30 s', 'Separate 30-s replay')
CLOCKS = ('cutoff_only', 'measured_delivery')
METRICS = (*delivery.METRICS, 'conditional_recall', 'opportunity')


def eligible(axis, reference, calls, step, cutoff, received):
    event = delivery.scoring.events(axis, reference, calls, step, cutoff, received)
    end, _, _ = delivery.followup(axis, reference, calls, event.reference, step)
    valid = (reference >= 0) & (calls >= 0)
    right = np.flatnonzero((np.diff(axis) == 1) & valid[:-1] & valid[1:]) + 1
    blocks = np.cumsum(np.r_[True, np.diff(axis[right]) != 1])[:len(right)]
    available = np.maximum(received[right-1], received[right])
    result = np.zeros(len(DEADLINES), dtype=int)
    for group in np.unique(event.reference_block):
        candidates = blocks == group
        anchors = event.reference_block == group
        boundary = event.reference[anchors, None]
        when = available[candidates]
        delay = when - boundary
        base = (cutoff[right[candidates]] > boundary) & (delay > 0) & (when < end[anchors, None])
        for i, deadline in enumerate(DEADLINES):
            result[i] += np.any(base & (delay <= deadline), axis=1).sum()
    return result, event.reference, event.reference_kind


def score_stream(axis, reference, calls, latency, step):
    cutoff = (axis+1)*step
    received = cutoff + (latency+999999)//1000000
    counts_by_clock, matches_by_clock, opportunity = [], [], []
    for when in (cutoff, received):
        counts, _, matched = delivery.evaluate(axis, reference, calls, [(d, 0) for d in DEADLINES],
                                                epoch_ms=step, input_end_ms=cutoff, delivered_ms=when)
        q, anchors, kinds = eligible(axis, reference, calls, step, cutoff, when)
        assert (matched[:, 1].sum(axis=-1) <= q).all() and (q <= counts[1]).all()
        counts_by_clock.append(counts)
        matches_by_clock.append(matched.sum(axis=-1))
        opportunity.append(q)
    np.testing.assert_array_equal(*counts_by_clock)
    e, r, p = counts_by_clock[0][:3]
    q = np.stack(opportunity)
    matches = np.stack(matches_by_clock)
    rates = delivery.rates(counts_by_clock[0], matches, step)
    confirmed = rates[..., 1, :]
    extra = np.stack((100*delivery.divide(matches[..., 1], q), 100*delivery.divide(q, r)), axis=-1)
    return dict(rates=np.concatenate((confirmed, extra), axis=-1), old_rates=rates, eligible=q,
                lifetime=e*step, reference_changes=r, predicted_changes=p, anchors=anchors, kinds=kinds)


def run(traces, aggregate, out):
    prior = audit.io.json_checked(aggregate/'stream_timing.json', audit.TIMING_PIN)
    previous = json.loads((aggregate/'notification_replay.json').read_bytes())
    seal = audit.io.json_checked(traces/'sealed.json', prior['receipt_sha256'])
    assert previous['receipt_sha256'] == prior['receipt_sha256']
    assert audit.io.file_sha(Path(delivery.__file__)) == previous['delivery_code_sha256']
    assert audit.io.file_sha(Path(delivery.scoring.__file__)) == seal['scorer_code_sha256']
    assert len(seal['selected']) == 24 and set(seal['selected']) == set(seal['traces'])
    results = {stream: [] for stream in STREAMS}
    alignment = dict(retained_slots=0, label_disagreements=0, delivery_ms_differences=0,
                     maximum_abs_delivery_delta_ms=0)
    for name in seal['selected']:
        path = traces/f'{name}.npz'
        assert audit.io.file_sha(path) == seal['traces'][name]
        with np.load(path, allow_pickle=False) as saved:
            keys = ('axis', 'ref', 'calls', 'ns')
            fine, coarse = (tuple(saved[f'{stream}_{key}'] for key in keys) for stream in ('A_15s', 'A_30s'))
        retained = (fine[0] % 2 == 1)
        np.testing.assert_array_equal(fine[0][retained], 2*coarse[0]+1)
        np.testing.assert_array_equal(fine[1][retained], coarse[1])
        cut = (fine[0][retained]//2, *(value[retained] for value in fine[1:]))
        alignment['retained_slots'] += int(retained.sum())
        alignment['label_disagreements'] += int((cut[2] != coarse[2]).sum())
        diff = (cut[3]+999999)//1000000 - (coarse[3]+999999)//1000000
        alignment['delivery_ms_differences'] += int((diff != 0).sum())
        alignment['maximum_abs_delivery_delta_ms'] = max(alignment['maximum_abs_delivery_delta_ms'], int(np.max(np.abs(diff))))
        rows = [score_stream(*signals, step) for signals, step in zip((fine, cut, coarse), (15000, 30000, 30000))]
        for stream, row in zip(STREAMS, rows):
            for field in ('anchors', 'kinds'):
                np.testing.assert_array_equal(row[field], rows[0][field])
            assert row['lifetime'] == rows[0]['lifetime']
            results[stream].append(row)
    n = len(seal['selected'])
    bootstrap = np.random.default_rng(previous['bootstrap_seed']).multinomial(n, np.full(n, 1/n),
                                                                             size=previous['bootstrap_draws'])
    def summarize(values):
        return audit.base.stats.summarize_record(np.asarray(values), bootstrap)

    streams, samples = {}, {}
    for stream, rows in results.items():
        samples[stream] = np.stack([k['rates'] for k in rows])
        entry = dict(levels=summarize(samples[stream]), eligible=np.sum([k['eligible'] for k in rows], axis=0))
        for field in ('lifetime', 'reference_changes', 'predicted_changes'):
            entry[field] = sum(int(k[field]) for k in rows)
        if stream in previous['streams']:
            np.testing.assert_allclose(summarize([k['old_rates'] for k in rows]), previous['streams'][stream]['levels'],
                                       atol=1e-10, rtol=0, equal_nan=True)
        streams[stream] = entry
    differences = {'fine_minus_decimated': summarize(samples[STREAMS[0]]-samples[STREAMS[1]]),
                   'decimated_minus_separate': summarize(samples[STREAMS[1]]-samples[STREAMS[2]])}
    report = dict(streams=streams, contrasts=differences, alignment=alignment, metrics=METRICS, clocks=CLOCKS,
                  deadlines_ms=DEADLINES, psgs=n, seed=seal['seed'], bootstrap_draws=previous['bootstrap_draws'],
                  bootstrap_seed=previous['bootstrap_seed'], receipt_sha256=prior['receipt_sha256'],
                  endpoint='confirmed ordered', replay_comparison_sha256=audit.io.file_sha(aggregate/'notification_replay.json'),
                  code_sha256=audit.io.file_sha(Path(__file__)))
    out.mkdir(parents=True, exist_ok=False)
    filename = out/'cadence_recheck.json'
    audit.io.json_atomic(filename, audit.base.original.r3_score.finite(report))
    clean = json.loads(filename.read_bytes())
    with (out/'cadence_summary.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('stream_or_contrast', 'clock', 'deadline_ms', 'metric', 'point', 'ci95_low', 'ci95_high'))
        for name, values in {**{k: v['levels'] for k, v in clean['streams'].items()}, **clean['contrasts']}.items():
            for c, clock in enumerate(CLOCKS):
                for d, deadline in enumerate(DEADLINES):
                    for j, metric in enumerate(METRICS):
                        writer.writerow((name, clock, deadline, metric, *values[c][d][j]))
    cadence_products(clean, out)
    print('Validated the original A-stream scores and paired the same-stream decimation.', flush=True)


def cadence_products(report, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, deadline in enumerate(DEADLINES):
        for name, label in zip(STREAMS, LABELS):
            v = report['streams'][name]['levels'][1][i]
            row = tables.row(deadline//1000, label, tables.num(v[6][0]), tables.interval(v[0]), tables.num(v[5][0]),
                             tables.interval(v[1]), tables.num(v[4][0]))
            rows.append(row)
    comparison = []
    for i, deadline in enumerate(DEADLINES):
        v = report['contrasts']['fine_minus_decimated'][1][i]
        comparison.append(tables.row(deadline//1000, *(tables.interval(v[j]) for j in (0, 1, 3, 4))))
    alignment = report['alignment']
    s = '\n'.join((r'\clearpage', r'\section*{S31. Withholding intermediate calls in the timed replay}',
                   (r'In the 24-PSG replay we keep the 15-s calls whose inputs close on the original 30-s '
                    r'boundaries. The kept calls retain their measured delivery times. We recompute '
                    r'notifications between consecutive kept labels and compare with the full stream '
                    r'at identical reference boundaries and scored exposure (172.63~h, 3,247 reference '
                    r'changes). The original 30-s replay uses a separate measurement of latency. Its '
                    f"{alignment['retained_slots']:,} labels at retained cutoffs had "
                    f"{alignment['label_disagreements']} disagreements with the decimated stream. The "
                    f"integer-millisecond delivery timestamps differed at {alignment['delivery_ms_differences']:,} "
                    f"cutoffs (maximum absolute difference {alignment['maximum_abs_delivery_delta_ms']}~ms). "
                    r'All levels and contrasts use the confirmed endpoint and the paired 10,000 PSG draws. '
                    r'File S5 includes the nominal clock, pooled opportunity counts and separate replay results.'),
                   tables.table(r'Confirmed ordered scores with measured delivery. The 15-s and decimated '
                                r'streams use the same fit and the same calls and latency on the retained slots. '
                                r'All rate columns except workload are percentages. Undefined $m/Q$ is shown by a dash.',
                                'tab:s_cadence', 'rlrrrrr', ('Deadline (s)', 'Stream', r'$Q/R$', r'$m/R$',
                                r'$m/Q$', r'$m/P$', 'Total/h'), rows),
                   tables.table(r'Paired 15-s minus 30-s-decimated differences with measured delivery. '
                                r'Recall and precision are in percentage points. Workloads are changes per scored edge-hour.',
                                'tab:s_cadence_pairs', 'rrrrr', ('Deadline (s)', 'Recall', 'Precision',
                                'Unmatched/h', 'Total/h'), comparison)))
    (out/'Cadence_recheck_results.tex').write_bytes(s.encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregate', type=Path, default=Path('aggregate'))
    parser.add_argument('--traces', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.traces:
        run(args.traces, args.aggregate, args.out)
    else:
        cadence_products(json.loads((args.aggregate/'cadence_recheck.json').read_bytes()), args.out)


if __name__ == '__main__':
    main()
