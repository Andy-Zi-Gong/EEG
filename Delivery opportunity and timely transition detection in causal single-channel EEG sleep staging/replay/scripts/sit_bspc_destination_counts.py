"""Recount confirmed transition notifications on the frozen 30-s output grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts import sit_bspc_notification_budget as prior
from scripts import sit_bspc_review_inputs as inputs
from scripts import sit_bspc_stage_at_delivery as delivery

budget, io = prior.budget, prior.io
base = budget.base
r10 = budget.stats.c.r10
PLAN = Path('decisions/SIT_BSPC_destination_workload_20261204.md')
PLAN_PIN = 'fd8c65559014b094f41cd7bd5959c26a8ae3b62dd17b65be18a3853f74c980b1'
CONDITIONS = ((60000, 0), (60000, 1))
ENDPOINTS = ('ordered', 'destination')


def confirmed_counts(axis, reference, calls):
    """Count by target stage at nominal 30-s closes and with 1-ms overhead.

    All calls are present on the physical grid. Eligible slots are the anchor and
    one later slot (nominal only). The entire scored episode through the receipt
    must be documented. Eligible windows lie inside disjoint destination episodes,
    so a notification cannot be eligible for two anchors. Each anchor receives
    credit once if any qualifying notification matches its target or ordered pair.
    """
    axis, reference, calls = map(np.asarray, (axis, reference, calls))
    if (axis.ndim != 1 or axis.shape != reference.shape or len(axis) != calls.shape[-1]
            or np.any(np.diff(axis) <= 0) or np.any((reference < -1) | (reference >= 5))
            or np.any((calls < 0) | (calls >= 5))):
        raise ValueError('Use an aligned physical grid with complete stage calls and scored or unknown references')
    adjacent = np.diff(axis) == 1
    scored = adjacent & (reference[:-1] >= 0) & (reference[1:] >= 0)
    continues = np.r_[scored & (reference[:-1] == reference[1:]), False, False]
    anchors = np.flatnonzero(scored & (reference[:-1] != reference[1:])) + 1
    before, target = reference[anchors-1], reference[anchors]
    first_ok = continues[anchors]
    late_ok = first_ok & continues[anchors+1]
    late_index = np.minimum(anchors+1, len(axis)-1)
    left, right = calls[..., anchors-1], calls[..., anchors]
    late = calls[..., late_index]
    first_dest = first_ok & (left != right) & (right == target)
    late_dest = late_ok & (right != late) & (late == target)
    first_pair = first_dest & (left == before)
    late_pair = late_dest & (right == before)
    matches = np.stack((np.stack((first_pair | late_pair, first_dest | late_dest), axis=-2),
                        np.stack((first_pair, first_dest), axis=-2)), axis=-3)
    targets = np.stack(tuple(target == k for k in range(5)))
    support = np.stack((targets.sum(axis=-1), (targets & first_ok).sum(axis=-1)))
    counts = np.stack(tuple(matches[..., mask].sum(axis=-1) for mask in targets), axis=-1).astype(np.int32)
    assert np.all(counts[..., 0, :] <= counts[..., 1, :])
    assert np.all(counts <= support[1])
    return support, counts


def read_issued(root, source, role):
    path = root/f'{role}.json'
    receipt = io.json_checked(path, source['count_receipts'][role])
    from scripts import sit_bspc_round3_cohort as cohort

    assert receipt['original_waveform_fit'] == cohort.HMC_FIT
    assert receipt['role'] == role and receipt['columns'] == list(budget.COLUMNS)
    assert receipt['arms'] == ['A', 'D', 'Markov A'] and receipt['protocol_sha256'] == source['protocol_sha256']
    assert io.file_sha(path.with_suffix('.npz')) == receipt['bank_sha256']
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as archive:
        raw, stage = archive['counts'], archive['support']
    n = source['support'][role]['psgs']
    nref = len(inputs.PANELS[role])
    assert receipt['psgs'] == n and raw.shape == (n, nref, 3, 81, 4, len(budget.COLUMNS))
    assert stage.shape == (n, nref, 5)
    return raw[:, :, :2], stage


def verify_counts(axis, ref, calls, expected, support):
    context = r10.count_context(axis, ref)
    np.testing.assert_array_equal(context[-1], support)
    np.testing.assert_array_equal(r10.counts(context, calls), expected[..., :11])
    right, before, after, changing = context[:4]
    adjacent = np.diff(axis[right]) == 1
    late = ((calls[..., right[1:]-1] == before[:-1]) & (calls[..., right[1:]] == after[:-1])
            & (adjacent & changing[:-1]))
    np.testing.assert_array_equal(late.sum(axis=-1), expected[..., 11])
    np.testing.assert_array_equal((late & ~changing[1:]).sum(axis=-1), expected[..., 12])


def verify_ordered(axis, ref, call, support, counts):
    edges, _, matches = delivery.evaluate(axis, ref, call, CONDITIONS)
    np.testing.assert_array_equal(counts[..., 0, :].sum(axis=-1), matches[:, 1].sum(axis=-1))
    assert support[0].sum() == edges[1]


def default_grid(args, role, grid):
    """Count the architecture sensitivity on the authenticated nine-lag grid."""
    cohort = base.archive.Cohort(SimpleNamespace(role=role, raw=grid.raw, evidence=args.evidence,
                                                isruc_prediction=args.evidence/'round10/isruc_prediction',
                                                isruc_sha256=base.PINS['isruc_prediction/sealed.json']))
    assert cohort.names == grid.names

    def collect(name):
        refs, _, axis, _, _, calls, _, _ = cohort.one(name, architecture=True)
        return tuple(np.stack(rows) for rows in zip(*(confirmed_counts(axis, ref[axis], calls) for ref in refs)))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return tuple(np.stack(rows) for rows in zip(*pool.map(collect, cohort.names)))


def recount(args):
    import torch
    from scripts import sit_bspc_round2_hmc_fit as frozen
    from scripts import sit_bspc_round3_cohort as cohort
    from scripts import sit_bspc_round3_predict as replay
    from scripts import sit_bspc_window_factorial as gpu

    assert io.file_sha(PLAN) == PLAN_PIN
    source = io.json_checked(args.sensitivity_report, budget.SENSITIVITY_PIN)
    choice = io.json_checked(args.event_budget, prior.PRIOR_PIN)
    offsets = budget.stats.c.OFFSETS
    np.testing.assert_array_equal(offsets, choice['offsets'])
    fit_dir = args.evidence/'round2/fits'
    fit, _ = frozen.validate(fit_dir, cohort.HMC_FIT)
    cnn = replay.cnn
    assert fit['context']['cnn_sha256'] == io.file_sha(Path(cnn.__file__))
    device = gpu.configure_device()
    models = [[replay.load_model(cnn.CausalCNN, fit_dir/f'{arm}_{seed}.npz', device)
               for seed in frozen.SEEDS] for arm in frozen.ARMS]
    args.out.mkdir(parents=True, exist_ok=True)
    for role in args.roles:
        path = args.out/f'{role}.npz'
        assert not path.exists() and not path.with_suffix('.json').exists(), 'Use a fresh role output path'
        grid = inputs.open_grid(args, role)
        expected, stage_support = read_issued(args.cost_counts, source, role)
        start = perf_counter()
        supports, counts = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for first in range(0, len(grid.names), args.workers):
                chunk = grid.names[first:first+args.workers]
                for i, (name, (axis, ids, waves)) in enumerate(zip(chunk, pool.map(grid.waveforms, chunk)), first):
                    issued_axis, issued_calls = grid.calls(name)
                    np.testing.assert_array_equal(axis, issued_axis)
                    refs = grid.refs(name)
                    bank = cnn.waveform_bank(waves, fit['context']['rms_uv'], device)
                    all_calls = []
                    for arm, lags in enumerate(frozen.LAGS):
                        positions = r10.r4.physical_positions(ids, axis, lags)
                        logits = np.stack([prior.logits(cnn, model, bank, positions) for model in models[arm]])
                        calls = r10.intercepts(r10.normalize(logits), offsets)
                        np.testing.assert_array_equal(calls[0], issued_calls[arm])
                        all_calls.append(calls)
                    del bank
                    all_calls = np.stack(all_calls)
                    record_support, record_counts = [], []
                    for r, ref in enumerate(refs):
                        verify_counts(axis, ref, all_calls, expected[i, r], stage_support[i, r])
                        label = ref[axis]
                        support, match = confirmed_counts(axis, label, all_calls)
                        assert support[0].sum() == expected[i, r, 0, 0, 0, 2]
                        verify_ordered(axis, label, all_calls[0, 0, 0], support, match[0, 0, 0])
                        record_support.append(support)
                        record_counts.append(match)
                    supports.append(np.stack(record_support))
                    counts.append(np.stack(record_counts))
                    if (i+1) % 24 == 0 or i+1 == len(grid.names):
                        print(f'{role}: {i+1}/{len(grid.names)} PSGs, all 81 offsets ({perf_counter()-start:.1f} s)', flush=True)
        output = dict(support=np.stack(supports), matched=np.stack(counts))
        if role != 'discovery':
            output['nine_support'], output['nine_matched'] = default_grid(args, role, grid)
        receipt = dict(protocol_sha256=PLAN_PIN, code_sha256=io.file_sha(Path(__file__)), role=role,
                       psgs=len(grid.names), scored_order_sha256=io.hashlib.sha256('\n'.join(grid.names).encode()).hexdigest(),
                       cost_count_receipt=source['count_receipts'][role], waveform_fit=cohort.HMC_FIT,
                       prediction_sha256=inputs.timing.R6_PRED[role], bank_sha256=io.npz_atomic(path, **output),
                       torch=str(torch.__version__), cuda=torch.version.cuda)
        print(f'{role} verified counts SHA-256 {io.json_atomic(path.with_suffix(".json"), receipt)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs.configure_args(parser)
    for name in ('sensitivity-report', 'event-budget', 'cost-counts', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--roles', nargs='+', choices=budget.ROLES, default=budget.ROLES)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=2)
    recount(parser.parse_args())


if __name__ == '__main__':
    main()
