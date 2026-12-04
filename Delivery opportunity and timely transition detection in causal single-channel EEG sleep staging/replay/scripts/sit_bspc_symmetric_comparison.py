"""Read default waveform A/D recovery against each ISRUC-I scorer beside scorer agreement."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_rater_agreement as agreement
from scripts import sit_bspc_review_inputs as inputs
from scripts import sit_bspc_round2_hmc_fit as fit

io, scoring = agreement.io, agreement.scoring
r4, symmetric = agreement.symmetric.r4, agreement.symmetric
PLAN = Path(__file__).resolve().parents[1]/'decisions'/'SIT_BSPC_symmetric_f1_20261203.md'
PROTOCOL_SHA256 = '1cf8e0bf0ea76e37c795d7388ae02106e1b7a7bc8b4485b83cf1018ab9ca9136'
ARMS = ('A', 'D')
LAYOUTS = ((2, 1, 0), (6, 5, 0))
TOLERANCES = (0, 30, 60)
REFERENCES = ('ISRUC-I R1', 'ISRUC-I R2')
AGREEMENT_NAMES = ('R1 matched fraction', 'R2 matched fraction', 'symmetric F1')
ARCHIVE = dict(reference_totals=[15154, 14386], matched_totals=[5688, 7304, 7971],
               symmetric_f1=[37.82277918240348, 48.66855238716671, 53.048430534749095],
               matched_pct=[[37.01948041388144, 47.607723105404716, 51.94242790170174],
                            [39.27854023642015, 50.58025548692783, 55.075685792093665]])
ARCHIVE_ATOL = 1e-9


def average(values, axis):
    """Mean over one axis, ignoring undefined entries."""
    return r4.divide(np.nansum(values, axis=axis), np.isfinite(values).sum(axis=axis))


def resampled(values, weights):
    """Finite-weighted PSG average of a [PSG, ...] array, keeping the draw axis first."""
    flat = values.reshape(len(values), -1)
    finite = np.isfinite(flat)
    return r4.divide(weights @ np.where(finite, flat, 0.),
                     weights @ finite.astype(float)).reshape(len(weights), *values.shape[1:])


def triple(values):
    return [None if not np.isfinite(v) else float(v) for v in np.ravel(values)]


def intervals(values):
    """Observation and marginal percentile bounds, keeping the input axes."""
    return scoring.stats.summarize(values[0], values[1:])


def recovery(edges, matches):
    """Ordered and untyped F1 from [..., 5] edge and [..., 2, 3] match counts."""
    predicted, changes = edges[..., 4], edges[..., 2]
    scores = []
    for typed in (1, 0):
        value = r4.divide(200*matches[..., typed, :], (predicted+changes)[..., None])
        scores.append(np.where(changes[..., None] > 0, value, np.nan))
    return np.stack(scores, axis=0)


def arm_seconds(values, labels):
    """[draw, reference, arm, tolerance] intervals under arm and reference keys."""
    estimates = intervals(values)
    return {arm: {ref: {f'{tol}': triple(estimates[r, a, t]) for t, tol in enumerate(TOLERANCES)}
                  for r, ref in enumerate(labels)} for a, arm in enumerate(ARMS)}


def arm_points(values, labels):
    """[draw, reference, arm] intervals under arm and reference keys."""
    estimates = intervals(values)
    return {arm: {ref: triple(estimates[r, a]) for r, ref in enumerate(labels)}
            for a, arm in enumerate(ARMS)}


def reference_seconds(values, labels):
    """[draw, reference, tolerance] intervals under reference and tolerance keys."""
    estimates = intervals(values)
    return {ref: {f'{tol}': triple(estimates[r, t]) for t, tol in enumerate(TOLERANCES)}
            for r, ref in enumerate(labels)}


def cohort_draws(lengths):
    """Reproduce the issued common cohort draws in role order."""
    rng = np.random.default_rng(agreement.waveform.BOOT_SEED)
    return {role: scoring.weights(lengths[role], rng) for role in inputs.ROLES}


def load(evidence, role):
    receipt, arrays = inputs.original.load(evidence/'round6'/'counts', role,
                                           inputs.pins.ROUND6_COUNTS[role])
    return receipt, arrays


def model_panel(arrays, weights, labels):
    edges, matches = arrays['wave_edges'], arrays['wave_matches']
    io.require(edges.ndim == 5 and matches.shape[:4] == edges.shape[:4] and
               matches.shape[-2:] == (2, len(TOLERANCES)), 'Recovery packet axes')
    values = np.stack([resampled(average(x, 3), weights) for x in recovery(edges, matches)], axis=0)
    support = dict(reference_changes=edges[..., 2].sum(axis=(0, 2, 3)).tolist(),
                   predicted_changes=edges[..., 4].sum(axis=(0, 2, 3)).tolist(),
                   typed_matches=[matches[..., 1, t].sum(axis=(0, 3)).tolist()
                                  for t in range(len(TOLERANCES))],
                   untyped_matches=[matches[..., 0, t].sum(axis=(0, 3)).tolist()
                                    for t in range(len(TOLERANCES))],
                   psgs_with_reference_changes=(edges[..., 2] > 0).any(axis=(2, 3)).sum(axis=0).tolist())
    panel = dict(typed_F1=arm_seconds(values[0], labels),
                 untyped_F1=arm_seconds(values[1], labels),
                 A_minus_D=dict(typed_F1=reference_seconds(values[0][:, :, 0]-values[0][:, :, 1], labels),
                                untyped_F1=reference_seconds(values[1][:, :, 0]-values[1][:, :, 1], labels),
                                note='positive means the adjacent layout scores higher; A and D are paired within a draw'),
                 support=support)
    return panel, values


def agreement_panel(arrays, weights):
    """Issued dual-scorer counts on the shared draws; no model output enters."""
    edges, matches = arrays['experts_edges'], arrays['experts_matches']
    io.require(edges.shape[1:] == (2, 5) and matches.shape[1:] == (2, 2, len(TOLERANCES)),
               'Issued scorer agreement packet')
    matched = matches[:, 0, 1, :]
    io.require(np.array_equal(matched, matches[:, 1, 1, :]), 'One-to-one scorer matches are symmetric')
    first, second = edges[:, 0, 2].astype(float), edges[:, 1, 2].astype(float)
    io.require((first > 0).all() and (second > 0).all(), 'Common support for every agreement rate')
    rates = 100*matched[:, :, None]/np.column_stack((first, second, (first+second)/2))[:, None, :]
    io.require(np.isfinite(rates).all(), 'Defined agreement rates')
    sampled = (weights @ rates.reshape(len(rates), -1)/weights.sum(axis=1, keepdims=True)).reshape(
        -1, *rates.shape[1:])
    estimates = intervals(sampled)
    return dict(intervals={name: {f'{tol}': triple(estimates[t, j]) for t, tol in enumerate(TOLERANCES)}
                           for j, name in enumerate(AGREEMENT_NAMES)},
                point_estimates={f'{tol}': {name: triple(estimates[t, j])[0]
                                            for j, name in enumerate(AGREEMENT_NAMES)}
                                 for t, tol in enumerate(TOLERANCES)},
                reference_totals=[int(first.sum()), int(second.sum())],
                matched_totals=[int(matched[:, t].sum()) for t in range(len(TOLERANCES))]), sampled


def checks(scorer, arrays):
    np.testing.assert_allclose(scorer['reference_totals'], ARCHIVE['reference_totals'], atol=0, rtol=0)
    np.testing.assert_allclose(scorer['matched_totals'], ARCHIVE['matched_totals'], atol=0, rtol=0)
    symmetric_f1 = [scorer['point_estimates'][f'{t}']['symmetric F1'] for t in TOLERANCES]
    matched_pct = [[scorer['point_estimates'][f'{t}'][name] for t in TOLERANCES]
                   for name in AGREEMENT_NAMES[:2]]
    np.testing.assert_allclose(symmetric_f1, ARCHIVE['symmetric_f1'], atol=ARCHIVE_ATOL, rtol=0)
    np.testing.assert_allclose(matched_pct, ARCHIVE['matched_pct'], atol=ARCHIVE_ATOL, rtol=0)
    return dict(issued_agreement_reproduced=True, psgs=len(arrays['wave_edges']),
                seed=agreement.waveform.BOOT_SEED, repeats=scoring.REPLICATES,
                seed_list=list(symmetric.r5.SEEDS), seed_list_matches_frozen_fit=fit.SEEDS == symmetric.r5.SEEDS,
                arm_layouts={a: list(v) for a, v in zip(ARMS, LAYOUTS)},
                layout_order_matches_frozen_fit=fit.LAGS == LAYOUTS == symmetric.r5.LAYOUTS,
                arm_order=['A adjacent (2,1,0)', 'D displaced (6,5,0)'],
                reference_order=list(REFERENCES))


def run(args):
    io.require(not args.out.exists(), 'Choose a fresh result path')
    io.require(io.file_sha(PLAN) == PROTOCOL_SHA256, 'Locked symmetric comparison design')
    io.require(tuple(inputs.PANELS['isruc']) == REFERENCES, 'Issued reference order')
    io.require(fit.ARMS == ('CNN_near', 'CNN_displaced') and fit.LAGS == LAYOUTS,
               'Arm 0 is adjacent A and arm 1 is displaced D')
    receipts, banks, lengths, pins = {}, {}, {}, {}
    for role in ('discovery', 'holdout', 'isruc'):
        receipt, arrays = load(args.evidence, role)
        receipts[role], banks[role] = receipt, arrays
        lengths[role] = len(receipt['scored'])
        pins[role] = io.file_sha(args.evidence/'round6'/'counts'/f'{role}.json')
    io.require(lengths['isruc'] == 97 and lengths['discovery'] == lengths['holdout'] == 192,
               'Issued cohort sizes')
    weights = cohort_draws(lengths)
    model, values = model_panel(banks['isruc'], weights['isruc'], REFERENCES)
    scorer, sampled = agreement_panel(banks['isruc'], weights['isruc'])
    report_checks = checks(scorer, banks['isruc'])
    gap = arm_seconds(values[0] - sampled[:, None, None, :, 2], REFERENCES)
    ladder = {}
    for role in ('discovery', 'holdout'):
        labels = inputs.PANELS[role]
        panel, panel_values = model_panel(banks[role], weights[role], labels)
        ladder[role] = dict(reference=list(labels),
                            default_waveform=panel,
                            typed_F1_60_minus_30=arm_points(panel_values[0][..., 2] -
                                                            panel_values[0][..., 1], labels),
                            untyped_F1_60_minus_30=arm_points(panel_values[1][..., 2] -
                                                              panel_values[1][..., 1], labels))
    report = dict(protocol_sha256=PROTOCOL_SHA256, code_sha256=io.file_sha(Path(__file__)),
                  inputs=pins, psgs=lengths, tolerances_s=list(TOLERANCES),
                  references=list(REFERENCES), arms=list(ARMS),
                  metric_order=['typed F1 = 200m/(P+R) on ordered stage pairs',
                                'untyped F1 = 200m/(P+R) on times only'],
                  isruc=dict(default_waveform=model, agreement=scorer, descriptive_gap=gap,
                             descriptive_gap_note='Model panel minus the agreement panel on the same '
                                                  'draws. The denominators differ by construction, so '
                                                  'this is a descriptive distance, not a contrast.'),
                  mgh=dict(note='One reference per PSG, so a dual-scorer symmetric F1 is undefined; '
                                'the same matcher on the model-to-reference axis is the available '
                                'reading at 30 and 60 s.', roles=ladder),
                  checks=report_checks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('SYMMETRIC_COMPARISON_SHA256='+io.json_atomic(args.out, report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
