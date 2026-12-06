"""Rescore sealed alerts under latency and time-alignment perturbations (aggregate output only)."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
for directory in (HERE / 'validation', HERE.parent / 'R3'):
    if (directory / 'clinical_sensitivity.py').is_file():
        sys.path.insert(0, str(directory))
        break
import clinical_sensitivity as clinical

S9 = 'Supplementary_File_S9_Reporting_and_Timing_Audits.zip'
S10_RESULT_HASH = '27f3da0304fef7ab71b0512ef8d50b2d0fec5f96f7b4557a2d0fc2699dd61c51'
MAGNITUDES_MS = (1, 2, 5, 10, 15, 20, 24, 25, 30, 50, 60, 100, 250, 500, 1000, 2000, 5000, 10000, 15000)
OFFSETS_MS = tuple(-v for v in reversed(MAGNITUDES_MS)) + (0,) + MAGNITUDES_MS
RECEIPT_OFFSETS_MS = tuple(o for o in OFFSETS_MS if abs(o) <= 1000) + (2000, 5000, 10000, 15000, 20000, 30000)
COHORTS = ('mgh', 'isruc', 'isruc_r2', 'hsl')


def digest(raw):
    return sha256(raw).hexdigest()


def load_shift_source(archive, scratch):
    with ZipFile(archive) as z:
        pins = json.loads(z.read('MANIFEST.json'))['sha256']
        for name in ('r2_boundary_shift.py', 'r2_deadline_sweep.py', 'R2_boundary_shift.json'):
            raw = z.read(name)
            assert digest(raw) == pins[name], name
            (scratch / name).write_bytes(raw)
    sys.path.insert(0, str(scratch))
    return import_module('r2_boundary_shift'), json.loads((scratch / 'R2_boundary_shift.json').read_bytes())


def confirmation_slack_ms(start, end, deadline, matched_episode, edge_receipt):
    """Maximum extra integer delay preserving each hit through any of its timely sent edges."""
    slack = np.minimum(start[matched_episode] + deadline, end[matched_episode] - 1) - edge_receipt
    assert np.all(slack >= 0)
    best = np.full(len(start), -1, dtype=np.int64)
    np.maximum.at(best, matched_episode, slack)
    return best


def snapshot(base, pairs, episodes):
    """Cache fixed chronological admission indices and receipt rounding per arm."""
    return [[(stream, ep, stream.candidate_edges, (stream.elapsed_ns + 999_999) // 1_000_000)
             for stream, ep in zip(pair, eps)] for pair, eps in zip(pairs, episodes)]


def evaluate(base, replay, sent, deadline, episodes=None, receipt_bias_ms=0, collect_slack=False):
    hits = np.zeros((len(replay), 2), dtype=np.int64)
    eligible = np.zeros_like(hits)
    min_slack = [None, None]
    for i, (pair, admissions) in enumerate(zip(replay, sent)):
        for j, ((stream, original, _, _), alerts) in enumerate(zip(pair, admissions)):
            ep = original if episodes is None else episodes[i][j]
            if receipt_bias_ms:
                # Changing elapsed_ns here implements a timestamp offset in the existing scorer.
                # A negative offset is a clock-error stress, allowing apparent receipt before cutoff.
                stream = replace(stream, elapsed_ns=stream.elapsed_ns + receipt_bias_ms * 1_000_000)
            mapping, receipt = base.eligible_edges(stream, ep, deadline)
            supported = mapping[mapping >= 0]
            assigned = mapping[alerts]
            matching_edges = alerts[assigned >= 0]
            matched = assigned[assigned >= 0]
            hits[i, j] = len(np.unique(matched))
            eligible[i, j] = len(np.unique(supported))
            if collect_slack and len(matched):
                times = np.maximum(receipt[matching_edges - 1], receipt[matching_edges])
                slacks = confirmation_slack_ms(ep.start, ep.end, deadline, matched, times)
                value = int(slacks[slacks >= 0].min())
                if min_slack[j] is None or value < min_slack[j]:
                    min_slack[j] = value
    assert np.all(hits <= eligible)
    return hits, eligible, min_slack


def summary(hits, eligible, den, reference, draws):
    contrast = clinical.percent(hits[:, 1] - hits[:, 0], den)
    return dict(matches_30_15=hits.sum(axis=0).tolist(), reachable_30_15=eligible.sum(axis=0).tolist(),
                recall_pct_30_15=[float(np.nanmean(clinical.percent(hits[:, j], den))) for j in range(2)],
                contrast_pp=clinical.estimate(contrast, draws), change_pp=clinical.estimate(contrast - reference, draws))


def verify_baseline(result, expected, sent):
    for key in ('matches_30_15', 'reachable_30_15'):
        assert result[key] == expected[key], (key, result[key], expected[key])
    assert sent == expected['sent_30_15']
    for key in ('mean', 'low', 'high'):
        assert abs(result['contrast_pp'][key] - expected['contrast_pp'][key]) < 1e-12


def verify_boundary(result, archive_cell):
    assert result['matches_30_15'] == [archive_cell[h]['pooled']['matches'] for h in ('30', '15')]
    assert result['reachable_30_15'] == [archive_cell[h]['pooled']['eligible'] for h in ('30', '15')]
    assert abs(result['contrast_pp']['mean'] - archive_cell['delta_15_minus_30_pp']['mean']) < 1e-12


def run_cohort(key, bank, base, external, shifts, archive, exact_archive, parity):
    pairs, people, draws, gates, _, entries = bank
    eps = [external.episodes_for_pair(p) for p in pairs]
    blocks = [[shifts.scored_support_blocks(p[j]) for p in pairs] for j in (0, 1)]
    den = np.array([len(ep[0].start) for ep in eps])
    assert den.sum() == entries and len(pairs) == parity['psgs']
    replay = snapshot(base, pairs, eps)
    sent = [[cand[base.admitted(stream.ends[cand], gate * 1000)]
             for (stream, _, cand, _), gate in zip(row, gates)] for row in replay]
    sent_counts = [sum(len(r[j]) for r in sent) for j in range(2)]
    delay_ms = [np.concatenate([r[j][3] for r in replay]) for j in range(2)]
    # With a=e+latency and e>b, extra latency can only remove credit for a given edge.
    assert all(np.all(delay > 0) for delay in delay_ms)
    cases = {}
    views = {'mgh': 'mgh_verification', 'isruc': 'isruc_r1_transfer'}
    for deadline in clinical.DEADLINES:
        baseline_hits, reach, slack = evaluate(base, replay, sent, deadline, collect_slack=True)
        reference = clinical.percent(baseline_hits[:, 1] - baseline_hits[:, 0], den)
        baseline = summary(baseline_hits, reach, den, reference, draws)
        verify_baseline(baseline, parity['analyses'][str(deadline)]['measured'], sent_counts)
        # Include the exact first-loss breakpoint and preceding millisecond for each cadence.
        first_loss = [s + 1 for s in slack]
        offsets = sorted(set(RECEIPT_OFFSETS_MS).union(first_loss, (s - 1 for s in first_loss)))
        receipt_cells = {}
        for offset in offsets:
            hits, eligible, _ = evaluate(base, replay, sent, deadline, receipt_bias_ms=offset)
            if offset >= 0:
                assert np.all(hits <= baseline_hits)
                for j, loss in enumerate(first_loss):
                    assert (hits[:, j].sum() < baseline_hits[:, j].sum()) == (offset >= loss)
            result = summary(hits, eligible, den, reference, draws)
            result['calls_apparently_before_cutoff_30_15'] = [int(np.count_nonzero(d + offset < 0)) for d in delay_ms]
            receipt_cells[str(offset)] = result
        assert receipt_cells['0']['contrast_pp'] == baseline['contrast_pp']
        boundary_cells = {}
        for variant in shifts.VARIANTS:
            boundary_cells[variant] = {}
            for offset in OFFSETS_MS:
                moved, guards = shifts.shifted_state(eps, blocks, variant, offset)
                hits, eligible, _ = evaluate(base, replay, sent, deadline, episodes=moved)
                result = summary(hits, eligible, den, reference, draws)
                if key in views and offset in (-15000, -10000, -5000, 0, 5000, 10000, 15000):
                    old = archive if deadline == 60024 else exact_archive
                    name = views[key] if deadline == 60024 else key
                    verify_boundary(result, old['cohorts'][name]['cells'][f'{variant}/{offset}'])
                if offset == 0:
                    assert result == baseline
                result['guards_30_15'] = guards
                boundary_cells[variant][str(offset)] = result
        cases[str(deadline)] = dict(baseline=baseline, receipt_shift=receipt_cells, reference_shift=boundary_cells,
                                    first_confirmed_loss_extra_ms_30_15=first_loss)
        print(f'{key}, {deadline} ms: {entries} entries, parity passed, first loss at {first_loss} ms', flush=True)
    return dict(psgs=len(pairs), participants=people, entries=entries, sent_30_15=sent_counts,
                gates_s_30_15=list(gates), deadlines=cases)


def main():
    parser = ArgumentParser(description=__doc__)
    for opt in ('supplements','mgh-traces','isruc-traces','hsl-traces','parity-reference','exact-stress','out'):
        parser.add_argument('--'+opt, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Choose a new result path')
    raw_parity, raw_stress = args.parity_reference.read_bytes(), args.exact_stress.read_bytes()
    assert digest(raw_parity) == S10_RESULT_HASH
    parity = json.loads(raw_parity)['cohorts']
    exact = json.loads(raw_stress)
    archive = args.supplements / S9
    archive_hash = digest(archive.read_bytes())
    assert exact['parity_reference_sha256'] == S10_RESULT_HASH and exact['s9_sha256'] == archive_hash
    with TemporaryDirectory(prefix='n2-timing-') as name:
        scratch = Path(name)
        shifts, historical = load_shift_source(archive, scratch)
        base, external, banks = clinical.load_banks(args, scratch / 'input')
        result = dict(schema_version=1, software=dict(python=sys.version.split()[0], numpy=np.__version__),
                      input_sha256=dict(s10_recount=S10_RESULT_HASH, s9=archive_hash, s11_exact_stress=digest(raw_stress),
                                        implementation=digest(Path(__file__).read_bytes())),
                      bootstrap=dict(seed=base.BOOTSTRAP_SEED, draws=base.BOOTSTRAP_DRAWS, cluster='participant', pointwise=True),
                      reference_offsets_ms=OFFSETS_MS, receipt_grid_ms=RECEIPT_OFFSETS_MS,
                      definitions=dict(receipt_shift='Offset added to each rounded receipt timestamp. Nonnegative is additional uniform latency. Negative is a signed timestamp error diagnostic that can yield apparent receipt before cutoff.',
                                       reference_shift='Common deterministic shift of entry, observed exit, or both, constrained to scored blocks, leaving censoring limits fixed.',
                                       contrast='15 minus 30 s confirmed recall, equally weighted by PSG.',
                                       change='Perturbed minus measured reference-aligned contrast using paired resamples.',
                                       first_confirmed_loss='First extra nonnegative integer ms at which any previously matched entry loses all qualifying admitted alerts.'),
                      cohorts={})
        for key in COHORTS:
            result['cohorts'][key] = run_cohort(key, banks[key], base, external, shifts, historical, exact, parity[key])
    with args.out.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
