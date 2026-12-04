"""Count same-stream confirmed ordered matches by reference opportunity."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import sit_bspc_stage_at_delivery as delivery


CADENCE_SHA256 = 'cfe4c4cc9925965c15ba3767f2c76d5626c8c8559668fadf65ae482a5104a750'
DEADLINES = (30_000, 60_000)
STRATA = ('both', 'only_15s', 'neither')
STREAMS = ('A_15s_decimated', 'A_15s')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked_json(path, expected):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError(f'Digest mismatch: {path.name}')
    return json.loads(blob)


def score_stream(axis, reference, prediction, latency_ns, step):
    cutoff = (axis + 1) * step
    received = cutoff + (latency_ns + 999_999) // 1_000_000
    event = delivery.scoring.events(axis, reference, prediction, step, cutoff, received)
    end, _, _ = delivery.followup(axis, reference, prediction, event.reference, step)
    # All included calls and reference labels are present on the common support.
    assert np.all((reference >= 0) & (prediction >= 0))
    right = np.flatnonzero(np.diff(axis) == 1) + 1
    block = np.cumsum(np.r_[True, np.diff(axis[right]) != 1])[:len(right)]
    receipt = np.maximum(received[right - 1], received[right])
    eligible = np.zeros((len(DEADLINES), len(event.reference)), dtype=bool)
    matched = np.zeros_like(eligible)
    for group in np.unique(event.reference_block):
        anchor = event.reference_block == group
        edge = block == group
        when = receipt[edge]
        boundary = event.reference[anchor, None]
        delay = when - boundary
        ongoing = when < end[anchor, None]
        post_boundary = (cutoff[right[edge]] > boundary) & (delay > 0)
        for i, deadline in enumerate(DEADLINES):
            eligible[i, anchor] = np.any(post_boundary & ongoing & (delay <= deadline), axis=1)
    # Use the issued one-to-one assignment on the full reference stream first.
    for group in delivery.groups(event):
        ongoing = group.available < end[group.rows, None]
        for i, deadline in enumerate(DEADLINES):
            admissible = group.post_input & (group.delay > 0) & (group.delay <= deadline) & ongoing
            rows = delivery.assign(group.delay, admissible, deadline)
            matched[i, group.rows[rows]] = True
    assert not np.any(matched & ~eligible)
    original = delivery.evaluate(axis, reference, prediction, [(d, 0) for d in DEADLINES],
                                 epoch_ms=step, input_end_ms=cutoff, delivered_ms=received)[2]
    np.testing.assert_array_equal(matched.sum(axis=1), original[:, 1, :].sum(axis=1))
    return event, eligible, matched


def record_counts(path):
    with np.load(path, allow_pickle=False) as saved:
        fine = tuple(saved[f'A_15s_{key}'] for key in ('axis', 'ref', 'calls', 'ns'))
    keep = fine[0] % 2 == 1
    decimated = (fine[0][keep] // 2, *(value[keep] for value in fine[1:]))
    coarse, q30, m30 = score_stream(*decimated, step=30_000)
    full, q15, m15 = score_stream(*fine, step=15_000)
    np.testing.assert_array_equal(coarse.reference, full.reference)
    np.testing.assert_array_equal(coarse.reference_kind, full.reference_kind)
    assert coarse.counts.edges * 30_000 == full.counts.edges * 15_000
    assert not np.any(q30 & ~q15)
    masks = np.stack((q30, q15 & ~q30, ~q15), axis=1)
    return np.stack((masks.sum(axis=-1), (masks & m30[:, None, :]).sum(axis=-1),
                     (masks & m15[:, None, :]).sum(axis=-1)), axis=-1)


def intervals(values, weights):
    valid = np.isfinite(values)
    if not valid.any():
        return [None, None, None]
    observed = values[valid]
    draws = weights[:, valid]
    statistic = delivery.divide(draws @ observed, draws.sum(axis=1))
    return [round(float(mean), 10) for mean in (observed.mean(), *np.nanpercentile(statistic, [2.5, 97.5]))]


def reconcile(counts, base):
    reported = base['clocks'].index('measured_delivery')
    rate = base['metrics'].index('recall')
    q30 = counts[:, :, 0, 0]
    q15 = counts[:, :, :2, 0].sum(axis=-1)
    references = counts[..., 0].sum(axis=-1)
    for i, (name, eligible) in enumerate(zip(STREAMS, (q30, q15)), 1):
        stream = base['streams'][name]
        assert int(stream['reference_changes']) == int(references[:, 0].sum())
        np.testing.assert_array_equal(eligible.sum(axis=0), stream['eligible'][reported])
        observed = 100 * delivery.divide(counts[..., i].sum(axis=-1), references)
        issued = np.asarray(stream['levels'], dtype=float)[reported, :, rate, 0]
        np.testing.assert_allclose(np.nanmean(observed, axis=0), issued, atol=1e-10, rtol=0)


def summarize(counts, base, pin):
    n = len(counts)
    weights = np.random.default_rng(base['bootstrap_seed']).multinomial(
        n, np.full(n, 1 / n), size=base['bootstrap_draws'])
    rows = []
    for i, deadline in enumerate(DEADLINES):
        r_total = counts[:, i, :, 0].sum(axis=-1)
        for j, stratum in enumerate(STRATA):
            r, m30, m15 = counts[:, i, j, :].T
            n_ref, n30, n15 = (int(x.sum()) for x in (r, m30, m15))
            rows.append(dict(deadline_ms=deadline, opportunity_stratum=stratum,
                             reference_changes=n_ref, matches_decimated=n30, matches_15s=n15,
                             within_stratum_recall_decimated_percent=intervals(100 * delivery.divide(m30, r), weights),
                             within_stratum_recall_15s_percent=intervals(100 * delivery.divide(m15, r), weights),
                             within_stratum_recall_difference_pp=intervals(100 * delivery.divide(m15 - m30, r), weights),
                             contribution_to_overall_recall_gain_pp=intervals(100 * delivery.divide(m15 - m30, r_total), weights)))
    return dict(psgs=n, fitted_seed=base['seed'], endpoint='confirmed ordered', clock='measured_delivery',
                bootstrap_seed=base['bootstrap_seed'], bootstrap_draws=base['bootstrap_draws'],
                receipt_sha256=pin, cadence_recheck_sha256=CADENCE_SHA256,
                interval_columns=['estimate', 'ci95_low', 'ci95_high'], rows=rows)


def table_rows(report):
    """Format the two populated 60-s strata for Table S86."""
    labels = {'both': 'Both streams', 'only_15s': '15-s stream only'}
    lines = []
    for row in report['rows']:
        if row['deadline_ms'] != 60_000 or row['opportunity_stratum'] not in labels:
            continue
        r30 = row['within_stratum_recall_decimated_percent'][0]
        r15 = row['within_stratum_recall_15s_percent'][0]
        contribution = ''.join(f'{{{value:.2f}}}' for value in row['contribution_to_overall_recall_gain_pp'])
        lines.append(' & '.join((labels[row['opportunity_stratum']], f"{row['reference_changes']:,}",
                                 f"{row['matches_decimated']:,}", f"{row['matches_15s']:,}",
                                 f'{r30:.2f} / {r15:.2f}', r'\est' + contribution)) + r' \\')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregate', type=Path, default=Path('aggregate'))
    parser.add_argument('--traces', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = checked_json(args.aggregate / 'cadence_recheck.json', CADENCE_SHA256)
    audit = checked_json(args.aggregate / 'notification_replay.json', base['replay_comparison_sha256'])
    pin = base['receipt_sha256']
    seal = checked_json(args.traces / 'sealed.json', pin)
    assert audit['receipt_sha256'] == pin and seal['seed'] == base['seed']
    assert digest(Path(delivery.__file__)) == audit['delivery_code_sha256']
    assert digest(Path(delivery.scoring.__file__)) == seal['scorer_code_sha256']
    assert len(seal['selected']) == base['psgs'] == len(seal['traces'])
    assert set(seal['selected']) == set(seal['traces'])
    counts = []
    for key in seal['selected']:
        path = args.traces / (key + '.npz')
        if digest(path) != seal['traces'][key]:
            raise ValueError('One saved replay trace failed its digest check.')
        counts.append(record_counts(path))
    counts = np.asarray(counts)
    reconcile(counts, base)
    report = summarize(counts, base, pin)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'cadence_opportunity_strata.json').write_bytes(
        (json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + '\n').encode('utf-8'))
    flattened = []
    for row in report['rows']:
        flat = {}
        for key, value in row.items():
            if isinstance(value, list):
                flat.update({f'{key}_{column}': level for column, level in zip(report['interval_columns'], value)})
            else:
                flat[key] = value
        flattened.append(flat)
    with (args.out / 'cadence_opportunity_strata.csv').open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    (args.out / 'cadence_opportunity_rows.tex').write_bytes(table_rows(report).encode('ascii'))
    print(f'Validated {len(counts)} sealed PSG traces and reproduced the issued opportunity and recall.')


if __name__ == '__main__':
    main()
