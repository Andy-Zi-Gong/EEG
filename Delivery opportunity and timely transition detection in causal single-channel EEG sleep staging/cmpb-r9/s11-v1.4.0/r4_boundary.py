"""Bound the paired N2 recall contrast over two annotations on exactly shared entries."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
R3 = HERE.parent / 'R3'
if not (R3 / 'clinical_sensitivity.py').is_file():
    R3 = HERE / 'validation'
sys.path.insert(0, str(R3))
import clinical_sensitivity as clinical
from r3_boundaries import episodes_agreement, hit_flags

SETS = ('shared_entry', 'both_exits_observed', 'exact_complete')


def endpoints(coarse, fine):
    """R1/R2-by-entry hit arrays. Each bound picks one rater for both arms per entry."""
    if coarse.shape != fine.shape or coarse.ndim != 2 or coarse.shape[0] != 2:
        raise ValueError('Require two aligned R1/R2 hit rows per cadence')
    difference = fine.astype(int) - coarse.astype(int)
    return difference.min(axis=0), difference.max(axis=0)


def summarize(base, pairs_r1, pairs_r2, gates, draws, archived):
    """Match full fixed-alert timelines first, then count on aligned subsets."""
    assert len(pairs_r1) == len(pairs_r2) == archived['n_psgs']
    n = len(pairs_r1)
    denominators = np.zeros((len(SETS), n), int)
    counts = np.zeros((len(clinical.DEADLINES), len(SETS), n, 2), int)
    # Count agreement and reproduce the full S10 matched-set tallies before using bounds.
    joint_counts = np.zeros((len(clinical.DEADLINES), n, 2, 4), int)
    complete_counts = np.zeros((len(clinical.DEADLINES), n, 2), int)
    agreement = np.zeros((n, 8), int)
    for row, (r1, r2) in enumerate(zip(pairs_r1, pairs_r2)):
        for a, b in zip(r1, r2):
            for field in ('axis', 'calls', 'elapsed_ns'):
                np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        e1 = [base.reference_episodes(s) for s in r1]
        e2 = [base.reference_episodes(s) for s in r2]
        for pair in (e1, e2):
            for field in ('start', 'end', 'exit_observed'):
                np.testing.assert_array_equal(getattr(pair[0], field), getattr(pair[1], field))
        agreement[row], (i, j, exact) = episodes_agreement(e1[0], e2[0])
        observed = e1[0].exit_observed[i] & e2[0].exit_observed[j]
        masks = (np.ones(len(i), dtype=bool), observed, exact)
        denominators[:, row] = [int(mask.sum()) for mask in masks]
        for d, deadline in enumerate(clinical.DEADLINES):
            by_arm = []
            for h, gate in enumerate(gates):
                a = hit_flags(base, r1[h], e1[h], deadline, gate)[i]
                b = hit_flags(base, r2[h], e2[h], deadline, gate)[j]
                np.testing.assert_array_equal(a[exact], b[exact])
                joint_counts[d, row, h] = (a.sum(), b.sum(), (a & b).sum(), (a | b).sum())
                complete_counts[d, row, h] = a[exact].sum()
                by_arm.append(np.vstack((a, b)))
            low, high = endpoints(*by_arm)
            for s, mask in enumerate(masks):
                counts[d, s, row] = (low[mask].sum(), high[mask].sum())
    a, b, common, x, y, shared_exit, both_observed, complete = map(int, agreement.sum(axis=0))
    assert archived['entry_counts_r1_r2'] == [a,b] and archived['exact_shared_entries'] == common
    assert archived['observed_exit_counts_r1_r2'] == [x,y] and archived['exact_shared_observed_exit_times'] == shared_exit
    assert archived['shared_entries_both_exits_observed'] == both_observed
    assert archived['exact_entry_and_observed_exit'] == complete
    scores = {}
    for d, deadline in enumerate(clinical.DEADLINES):
        previous = archived['scores'][str(deadline)]
        assert complete_counts[d].sum(axis=0).tolist() == previous['exact_complete']['matches_30_15']
        for h, name in enumerate(('r1','r2','both','either')):
            assert joint_counts[d, :, :, h].sum(axis=0).tolist() == previous['shared_entry'][name]['matches_30_15']
        scores[str(deadline)] = {}
        for s, key in enumerate(SETS):
            denominator = denominators[s]
            totals = counts[d, s].sum(axis=0)
            estimate = [clinical.estimate(clinical.percent(counts[d, s, :, k], denominator), draws) for k in range(2)]
            scores[str(deadline)][key] = dict(entries=int(denominator.sum()),
                                              psgs=int((denominator > 0).sum()),
                                              low=estimate[0], high=estimate[1],
                                              pooled_pp=[float(100*x/denominator.sum()) for x in totals])
        assert scores[str(deadline)]['exact_complete']['low'] == scores[str(deadline)]['exact_complete']['high']
        assert scores[str(deadline)]['exact_complete']['low'] == previous['exact_complete']['contrast_pp'] or all(
            abs(scores[str(deadline)]['exact_complete']['low'][q]-previous['exact_complete']['contrast_pp'][q]) < 1e-12
            for q in ('mean','low','high'))
    return dict(schema_version=1, cohort='ISRUC-I', psgs=n, gates_s_30_15=list(gates),
                bootstrap=dict(seed=base.BOOTSTRAP_SEED, draws=base.BOOTSTRAP_DRAWS, unit='paired participant', pointwise=True),
                shared_entries_with_censoring=common-both_observed, scores=scores,
                estimand='Range of 15-s minus 30-s PSG-macro recall on shared entries using either observed annotation per entry, chosen jointly for both cadences after full fixed-alert matching. Endpoint intervals resample PSGs. The choice acts on scored hits, without synthesizing a new hypnogram.')


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ('supplements','mgh-traces','isruc-traces','hsl-traces','parity-reference','out'):
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    archived_raw = args.parity_reference.read_bytes()
    archived = json.loads(archived_raw)['annotator_agreement']
    with TemporaryDirectory(prefix='cmpb-annotation-') as scratch:
        base, _, bank = clinical.load_banks(args, Path(scratch))
        p, _, draws, gates, _, _ = bank['isruc']
        q, _, other_draws, other_gates, _, _ = bank['isruc_r2']
        assert gates == other_gates == (75,165)
        np.testing.assert_array_equal(draws, other_draws)
        result = summarize(base, p, q, gates, draws, archived)
    result['parity_reference_sha256'] = sha256(archived_raw).hexdigest()
    result['implementation_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    with args.out.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
    for deadline, cells in result['scores'].items():
        for mask, values in cells.items():
            print(deadline, mask, values['entries'], values['low'], values['high'])


if __name__ == '__main__':
    main()
