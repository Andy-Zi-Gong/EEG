"""Summarize paired ISRUC-I scorer agreement on the issued physical grid."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_review_waveform as waveform
from scripts import sit_bspc_round8_core as symmetric

inputs, io, scoring = waveform.inputs, waveform.io, waveform.scoring
PLAN = Path(__file__).resolve().parents[1]/'decisions/SIT_BSPC_rater_agreement_20261203.md'


def run(args):
    io.require(not args.out.exists(), 'Choose a fresh result path')
    grid = inputs.OriginalGrid(args.evidence, 'isruc', args.isruc)
    counts, matches, epoch_rates = [], [], []
    for index, name in enumerate(grid.names):
        axis, _ = grid.calls(name)
        refs = grid.refs(name)
        eligible = (refs[:, axis] >= 0).all(axis=0)
        epochs = axis[eligible]
        epoch_rates.append(100 * np.mean(refs[0, epochs] == refs[1, epochs]))
        scorer_counts = []
        for rater in (0, 1):
            other = refs[1-rater, axis].astype(np.int16)
            edges, _, _ = symmetric.r4.edges(axis, refs[rater], other)
            changes, hist = symmetric.timing_counts(axis, refs[rater], other)
            ordered = hist[1].sum(axis=-1)
            np.testing.assert_array_equal(edges, grid.counts['experts_edges'][index, rater])
            np.testing.assert_array_equal(ordered, grid.counts['experts_matches'][index, rater, 1])
            scorer_counts.append(changes)
            if rater == 0:
                matched = ordered
            else:
                np.testing.assert_array_equal(ordered, matched)
        counts.append(scorer_counts)
        matches.append(matched)
    counts = np.asarray(counts, dtype=np.int64)
    matches = np.asarray(matches, dtype=np.int64)
    np.testing.assert_array_equal(counts.sum(axis=0), [15154, 14386])
    np.testing.assert_array_equal(matches.sum(axis=0), [5688, 7304, 7971])
    io.require((counts > 0).all() and len(counts) == 97, 'Common support for all three agreement rates')
    denominators = np.column_stack((counts, counts.sum(axis=1)/2))
    rates = 100 * matches[:, :, None]/denominators[:, None, :]
    rng = np.random.default_rng(waveform.BOOT_SEED)
    input_pins = dict(isruc_grid=inputs.timing.R6_PRED['isruc'],
                      isruc_counts=inputs.pins.ROUND6_COUNTS['isruc'])
    for role in ('discovery', 'holdout'):
        pin = inputs.pins.ROUND6_COUNTS[role]
        receipt, _ = inputs.original.load(args.evidence/'round6/counts', role, pin)
        scoring.weights(len(receipt['scored']), rng)
        input_pins[f'{role}_counts'] = pin
    weights = scoring.weights(len(counts), rng)
    draws = (weights @ rates.reshape(len(counts), -1)/weights.sum(axis=1, keepdims=True)).reshape(-1, 3, 3)
    report = dict(code_sha256=io.file_sha(Path(__file__)), protocol_sha256=io.file_sha(PLAN), inputs=input_pins,
                  seed=waveform.BOOT_SEED, repeats=scoring.REPLICATES, psgs=len(counts),
                  eligible_edges=int(grid.counts['experts_edges'][:, 0][:, [0, 2]].sum()),
                  epoch_agreement_macro_pct=float(np.mean(epoch_rates)), tolerances_s=[0, 30, 60],
                  reference_totals=counts.sum(axis=0).tolist(), matched_totals=matches.sum(axis=0).tolist(),
                  metric_order=['R1 matched fraction', 'R2 matched fraction', 'symmetric F1'],
                  macro_pct=scoring.interval(draws))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('RATER_AGREEMENT_SHA256='+io.json_atomic(args.out, report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('evidence', 'isruc', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    run(parser.parse_args())
