"""Recount absolute clock metrics and paired ISRUC-I reference strata."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import score_ordered_transitions as scoring
from scripts import sit_bspc_review_inputs as inputs
from scripts import sit_bspc_round8_score as archived_counts
from scripts import sit_bspc_round9_stages as archived_pins
from scripts import sit_bspc_transition_transfer as base

io = base.io
PLAN = Path('decisions/SIT_BSPC_streaming_review_20261203.md')
REPORT_PIN = '1c938715a32b5517ef5b554596c5126b857fd0c471c1f80c0dff3f11a60e6585'
CLOCKS = ('symmetric', 'post_boundary_input')
STRATA = ('exact_ordered_agreement', 'other_reference_changes')


def matching(event):
    pairs = scoring.candidate_groups(event)
    return len(scoring.symmetric_matches(pairs, 60000)), len(scoring.deadline_matches(pairs, 60000))


def count_architectures(cohort, name):
    labels, _, axis, _, _, calls, _, _ = cohort.one(name, architecture=True)
    result = np.zeros((len(labels), *calls.shape[:-1], 2, 4), dtype=np.int32)
    for r, reference in enumerate(labels):
        for index in np.ndindex(calls.shape[:-1]):
            event = scoring.events(axis, reference[axis], calls[index])
            result[(r, *index)] = [(event.counts.edges, event.counts.changes, event.counts.predicted, match)
                                   for match in matching(event)]
    return result


def count_strata(grid, saved, item):
    i, name = item
    axis, predictions = grid.calls(name)
    labels = grid.refs(name)
    support = np.zeros((2, 2), dtype=np.int32)
    count = np.zeros((2, *predictions.shape[:-1], 2, 2), dtype=np.int32)
    for r, reference in enumerate(labels):
        for index in np.ndindex(predictions.shape[:-1]):
            event = scoring.events(axis, reference[axis], predictions[index])
            right = event.reference // base.EPOCH
            other = labels[1-r]
            agree = (reference[right-1] == other[right-1]) & (reference[right] == other[right])
            for s, select in enumerate((agree, ~agree)):
                restricted = replace(event, reference=event.reference[select], reference_block=event.reference_block[select],
                                     reference_kind=event.reference_kind[select])
                support[r, s] = int(select.sum())
                count[(r, *index, s)] = matching(restricted)
            assert matching(event)[0] == grid.counts['wave_matches'][(i, r, *index, 1, 2)]
    np.testing.assert_array_equal(count[:, :, :, 0, 0], np.stack((saved['timing'][i, -1, ..., 1, 2, :].sum(axis=-1),)*2))
    assert support[0, 0] == support[1, 0] == saved['timing_support'][i, -1]
    np.testing.assert_array_equal(support.sum(axis=-1), saved['timing_support'][i, :2])
    np.testing.assert_array_equal(count[0, :, :, 0], count[1, :, :, 0])
    assert (count[..., 1] <= count[..., 0]).all()
    return support, count


def summarize_nine(reference, observed, weights, prior):
    panels = {}
    for a, architecture in enumerate(base.ARCHITECTURES):
        edges, anchors, predicted, matches = np.moveaxis(observed[:, a], -1, 0)
        support = prior[architecture]['support']
        assert int(edges[:, 0, 0, 0].sum()) == support['scored_edges']
        assert int(anchors[:, 0, 0, 0].sum()) == support['changes']
        recall = 100*base.divide(matches, anchors)
        precision = 100*np.where(anchors > 0, base.divide(matches, predicted), np.nan)
        f1 = 200*np.where(anchors > 0, base.divide(matches, anchors+predicted), np.nan)
        unmatched = 120*base.divide(predicted-matches, edges)
        levels = base.estimate(np.stack((recall, precision, f1, unmatched), axis=-1), weights)
        contrast = recall[:, 0] - recall[:, 1]
        differences = base.estimate(contrast[:, None], weights)[0]
        interaction = base.estimate((contrast[..., 1]-contrast[..., 0])[:, None], weights)[0]
        known = prior[architecture]
        np.testing.assert_allclose(levels[:, 0, 0], known['scores']['symmetric_ordered'], atol=1e-10, rtol=0)
        np.testing.assert_allclose(levels[:, 1], np.asarray(known['deadlines'])[:, 0, 1, 0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(differences, known['layout_contrast']['table2'][4:6], atol=1e-10, rtol=0)
        np.testing.assert_allclose(interaction, known['layout_contrast']['deadline_minus_symmetric'], atol=1e-10, rtol=0)
        panels[architecture] = dict(levels=levels, A_minus_D=differences, deadline_minus_symmetric_A_minus_D=interaction,
                                    support=support)
    print(f'{reference}: reproduced clock contrasts and nominal deadline metrics', flush=True)
    return panels


def summarize_strata(args, weights):
    grid = inputs.OriginalGrid(args.evidence, 'isruc', args.isruc)
    receipt, saved = archived_counts.load(args.evidence/'round8/counts', 'isruc', archived_pins.R8_COUNTS['isruc'])
    assert receipt['scored'] == grid.names and len(grid.names) == weights.shape[1]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda item: count_strata(grid, saved, item), enumerate(grid.names)))
    support, matches = map(np.stack, zip(*results))
    assert (support.sum(axis=0)[:, 0] == 5688).all()
    scores = 100 * base.divide(matches, support[:, :, None, None, :, None])
    panels = {}
    for r, reference in enumerate(base.PANELS['isruc']):
        values = scores[:, r]
        panels[reference] = dict(reference_changes=support[:, r].sum(axis=0),
                                 supporting_psgs=(support[:, r] > 0).sum(axis=0),
                                 recall=base.estimate(values, weights),
                                 symmetric_minus_deadline=base.estimate(values[..., 0]-values[..., 1], weights))
    print('ISRUC-I: reproduced 5,688 agreed changes with the original matching support', flush=True)
    return panels


def run(args):
    prior = io.json_checked(args.transfer_report, REPORT_PIN)
    rng = np.random.default_rng(base.BOOT_SEED)
    first, _ = base.original.load(args.evidence/'round6/counts', 'discovery', base.ROUND6_COUNTS['discovery'])
    n = len(first['scored'])
    rng.multinomial(n, np.full(n, 1/n), size=base.N_BOOT)
    nine = {}
    for role, raw in (('holdout', args.mgh_verification), ('isruc', args.isruc)):
        role_refs = base.PANELS[role]
        if role == 'holdout':
            grid = inputs.OriginalGrid(args.evidence, role, raw)
            for name in grid.names:
                head, _, stage, wfdb = io.keys(name)
                for path in (head, stage, wfdb):
                    assert io.file_sha(raw/path) == grid.checksums[path], 'Use the local verified MGH inputs'
        cohort = base.archive.Cohort(SimpleNamespace(role=role, raw=raw, evidence=args.evidence,
                                     isruc_prediction=args.evidence/'round10/isruc_prediction',
                                     isruc_sha256=base.PINS['isruc_prediction/sealed.json']))
        n = len(cohort.names)
        assert n == (192 if role == 'holdout' else 97)
        weights = rng.multinomial(n, np.full(n, 1/n), size=base.N_BOOT).astype(float)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = np.stack(list(pool.map(lambda name: count_architectures(cohort, name), cohort.names)))
        for r, ref in enumerate(role_refs):
            nine[ref] = summarize_nine(ref, rows[:, r], weights, prior['panels']['nine_lag'][ref])
    strata = summarize_strata(args, weights)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(transfer_report_sha256=REPORT_PIN, code_sha256=io.file_sha(Path(__file__)),
                  protocol_sha256=io.file_sha(PLAN), scorer_sha256=io.file_sha(Path(scoring.__file__)),
                  bootstrap_seed=base.BOOT_SEED, bootstrap_draws=base.N_BOOT, clocks=CLOCKS, layouts=base.ARM_NAMES,
                  metrics=base.METRICS, strata_order=STRATA, interval_order=('estimate', 'ci95_low', 'ci95_high'),
                  nine_lag=nine, scorer_strata=strata)
    print('Clock and scorer-agreement report SHA-256 '+io.json_atomic(args.out/'clock_metrics.json',
          base.original.r3_score.finite(report)), flush=True)
    with (args.out/'ordered_clock_metrics.csv').open('w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(('reference', 'model', 'layout', 'clock', 'metric', 'estimate', 'ci95_low', 'ci95_high'))
        for ref, entries in nine.items():
            for model, entry in entries.items():
                for a, c, m in np.ndindex(2, 2, 4):
                    writer.writerow((ref, model, base.ARM_NAMES[a], CLOCKS[c], base.METRICS[m], *entry['levels'][a, c, m]))
                for c, clock in enumerate(CLOCKS):
                    writer.writerow((ref, model, 'A-D', clock, 'recall', *entry['A_minus_D'][c]))
                writer.writerow((ref, model, 'A-D', 'post_boundary_input-symmetric', 'recall', *entry['deadline_minus_symmetric_A_minus_D']))
    with (args.out/'scorer_strata.csv').open('w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(('reference', 'stratum', 'layout', 'reference_changes', 'supporting_psgs', 'clock',
                         'recall_estimate', 'ci95_low', 'ci95_high'))
        for ref, entry in strata.items():
            for s, a in np.ndindex(2, 2):
                prefix = ref, STRATA[s], base.ARM_NAMES[a], entry['reference_changes'][s], entry['supporting_psgs'][s]
                for c, clock in enumerate(CLOCKS):
                    writer.writerow((*prefix, clock, *entry['recall'][a, s, c]))
                writer.writerow((*prefix, 'symmetric-post_boundary_input', *entry['symmetric_minus_deadline'][a, s]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('evidence', 'mgh-verification', 'isruc', 'transfer-report', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    run(cli.parse_args())


if __name__ == '__main__':
    main()
