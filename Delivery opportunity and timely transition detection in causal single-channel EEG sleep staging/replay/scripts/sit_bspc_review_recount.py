"""Recount symmetric and confirmed notifications on authenticated frozen streams."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import score_ordered_transitions as scorer
from scripts import sit_bspc_deadline_cost_counts as cost
from scripts import sit_bspc_destination_workload as destination
from scripts import sit_bspc_frozen_workload_clock as frozen_clock
from scripts import sit_bspc_stage_at_delivery as delivery

io, inputs, r11 = cost.io, cost.inputs, cost.r11
r10 = r11.r10
PLAN = Path('decisions/BSPC_peer_review_revision.md')


def symmetric_counts(axis, reference, calls):
    """Maximum cardinality at inclusive ±2 epochs, by block and ordered pair.

    For two sorted lists with a symmetric tolerance, match the earliest eligible
    prediction to the earliest compatible reference. If an optimum defers either
    event, replacing or uncrossing the two assignments preserves cardinality.
    The assignment scorer breaks ties by total displacement. Only the optimal
    count contributes to F1. Serialize reference edges but batch call streams.
    """
    right = np.flatnonzero((np.diff(axis) == 1) & (reference[:-1] >= 0) & (reference[1:] >= 0)) + 1
    ref_anchor = np.flatnonzero(reference[right-1] != reference[right])
    if not len(ref_anchor):
        return np.zeros(calls.shape[:-1], dtype=np.int32)
    block = np.cumsum(np.r_[0, np.diff(axis[right]) != 1])
    edge_time = axis[right]
    targets = edge_time[ref_anchor, None] + np.arange(-2, 3)
    positions = np.searchsorted(edge_time, targets).clip(max=len(right)-1)
    valid = (edge_time[positions] == targets) & (block[positions] == block[ref_anchor, None])
    edge_kind = reference[right-1] * 5 + reference[right]
    call = calls.reshape(-1, len(axis))
    pred_kind = call[:, right-1] * 5 + call[:, right]
    pairs = edge_kind[ref_anchor]
    allowed = valid & (pred_kind[:, positions] == pairs[:, None])
    last = np.full((len(call), 25), -1, dtype=int)
    counts = np.zeros(len(call), dtype=np.int32)
    row = np.arange(len(call))
    for j, pair in enumerate(pairs):
        candidate = positions[j]
        possible = allowed[:, j] & (candidate > last[:, pair, None])
        col = possible.argmax(axis=-1)
        found = possible[row, col]
        last[:, pair] = np.where(found, candidate[col], last[:, pair])
        counts += found
    return counts.reshape(calls.shape[:-1])


def remaining_times(axis, reference, call, hist, key):
    """Record observed continuation for confirmed matches, with explicit censoring."""
    event = scorer.events(axis, reference, call, delivery.EPOCH)
    ends, exits, _ = delivery.followup(axis, reference, call, event.reference, delivery.EPOCH)
    predicted = np.bincount(event.predicted_kind[:, 1], minlength=5)
    # Match by block, physical time and destination. For this grid the two
    # candidate slots are disjoint across reference episodes. At most one entry
    # to a given target can occur at consecutive edges.
    pred_at = {(b, t): (kind, cut, sent) for b, t, kind, cut, sent in zip(
        event.predicted_block, event.predicted, event.predicted_kind, event.input_end, event.delivered)}
    counted = np.zeros((2, 2, 5), dtype=np.int32)
    for t, b, (source, target), end, exited in zip(
            event.reference, event.reference_block, event.reference_kind, ends, exits):
        for condition, (limit, extra) in enumerate(destination.data.CONDITIONS):
            for predicted_boundary in (t, t + delivery.EPOCH):
                item = pred_at.get((b, predicted_boundary))
                if item is None:
                    continue
                (old, new), cut, sent = item
                delivered = sent + extra
                if new != target or cut <= t or not 0 < delivered-t <= limit or delivered >= end:
                    continue
                endpoints = (0, 1) if old == source else (1,)
                for endpoint in endpoints:
                    hist[(*key, condition, endpoint, int(target), bool(exited))][int(end-delivered)] += 1
                    counted[condition, endpoint, target] += 1
    return predicted, counted


def load_banks(args, role, sens, prior_destination):
    raw, stages, matched, receipt = destination.checked_arrays(args, sens, role)
    assert receipt == prior_destination['input_receipts'][role]
    path = args.cost_counts/f'{role}.npz'
    with np.load(path, allow_pickle=False) as bank:
        all_arms = bank['counts']
    np.testing.assert_array_equal(all_arms[:, :, :2], raw)
    return all_arms, stages, matched


def recount(args):
    import torch
    from scripts import sit_bspc_round2_hmc_fit as fit_module
    from scripts import sit_bspc_round3_cohort as cohort
    from scripts import sit_bspc_round3_predict as replay
    from scripts import sit_bspc_round10_counts as posterior_io
    from scripts import sit_bspc_window_factorial as gpu

    source = io.json_checked(args.aggregate/'operating_sensitivity.json', frozen_clock.budget.SENSITIVITY_PIN)
    prior = io.json_checked(args.aggregate/'destination_workload.json', frozen_clock.PRIOR_PIN)
    assert args.aggregate.is_dir() and PLAN.is_file()
    legacy = prior['caps']['22']['offset']
    np.testing.assert_array_equal(r11.OFFSETS, prior['offsets'])
    np.testing.assert_array_equal(legacy, (27, 13))
    issued = io.json_checked(args.evidence/'round11/score.json', cost.ISSUED_SCORES)
    args.markov_fit = args.evidence/'round11/fit'
    fit_dir = args.evidence/'round2/fits'
    fit, _ = fit_module.validate(fit_dir, cohort.HMC_FIT)
    cnn = replay.cnn
    assert fit['context']['cnn_sha256'] == io.file_sha(Path(cnn.__file__))
    assert fit_module.SEEDS == r10.r5.SEEDS and r11.POWERS[0] == 1
    device = gpu.configure_device()
    models = [[replay.load_model(cnn.CausalCNN, fit_dir/f'{arm}_{seed}.npz', device)
               for seed in fit_module.SEEDS] for arm in fit_module.ARMS]
    args.out.mkdir(parents=True, exist_ok=True)
    for role in args.roles:
        output = args.out/f'{role}.npz'
        if output.exists() or output.with_suffix('.json').exists():
            raise FileExistsError(output)
        grid = inputs.open_grid(args, role)
        expected, stages, destination_banks = load_banks(args, role, source, prior)
        path, seal, parameters, markov_nine, markov_support, markov_receipt, posterior_pin = cost.markov_inputs(
            args, issued, grid)
        sym_rows, markov_rows, stage_predictions = [], [], []
        hist = defaultdict(Counter)
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for first in range(0, len(grid.names), args.workers):
                names = grid.names[first:first+args.workers]
                for i, (name, (axis, ids, waves)) in enumerate(zip(names, pool.map(grid.waveforms, names)), first):
                    original_axis, original_calls = grid.calls(name)
                    np.testing.assert_array_equal(axis, original_axis)
                    bank = cnn.waveform_bank(waves, fit['context']['rms_uv'], device)
                    policies = []
                    for arm, lags in enumerate(fit_module.LAGS):
                        positions = r10.r4.physical_positions(ids, axis, lags)
                        logits = np.stack([destination.data.prior.logits(cnn, model, bank, positions)
                                           for model in models[arm]])
                        assert np.isfinite(logits).all()
                        calls = r10.intercepts(r10.normalize(logits), r11.OFFSETS)
                        np.testing.assert_array_equal(calls[0], original_calls[arm])
                        policies.append(calls)
                    del bank
                    posterior = posterior_io.load_payload(path, name, seal)
                    np.testing.assert_array_equal(posterior['ids'], ids)
                    slots = r10.slots(ids, axis, posterior['probability'], r11.SLOTS[0])
                    markov = next(r11.markov_scores(slots, r11.SLOTS[0], *parameters))
                    policies.append(r10.intercepts(r10.normalize(markov), r11.OFFSETS))
                    policies = np.stack(policies)
                    refs = grid.refs(name)
                    nine_axis = r10.r6.grids.grid(ids, tuple(range(9)))
                    nine = np.searchsorted(axis, nine_axis)
                    np.testing.assert_array_equal(axis[nine], nine_axis)
                    symmetric, confirmed_markov, pred_rows = [], [], []
                    for r, ref in enumerate(refs):
                        nine_ctx = next(r11.contexts(nine_axis, [ref]))
                        np.testing.assert_array_equal(nine_ctx[-1], markov_support[i, r])
                        np.testing.assert_array_equal(r11.count(nine_ctx, policies[2][..., nine]), markov_nine[i, r])
                        raw, support = cost.count_panel(axis, ref, policies)
                        np.testing.assert_array_equal(raw, expected[i, r])
                        np.testing.assert_array_equal(support, stages[i, r])
                        ref = ref[axis]
                        sym = symmetric_counts(axis, ref, policies)
                        assert np.all(sym <= np.minimum(raw[..., 2], raw[..., 4]))
                        for a in range(3):
                            event = scorer.events(axis, ref, policies[a, 0, 0])
                            oracle = len(scorer.symmetric_matches(scorer.candidate_groups(event), 60000))
                            assert sym[a, 0, 0] == oracle
                        symmetric.append(sym)
                        opportunity, confirmed = destination.data.confirmed_counts(axis, ref, policies[2])
                        np.testing.assert_array_equal(opportunity, destination_banks['support'][i, r])
                        destination.data.verify_ordered(axis, ref, policies[2, 0, 0], opportunity, confirmed[0, 0])
                        confirmed_markov.append(confirmed)
                        if role != 'discovery':
                            predictions = np.zeros((2, 2, 4, 5), dtype=np.int32)
                            for arm in range(2):
                                for row, offset in enumerate((0, legacy[arm])):
                                    for seed, label in enumerate(policies[arm, offset]):
                                        pred, matches = remaining_times(axis, ref, label, hist, (r, arm, row))
                                        predictions[arm, row, seed] = pred
                                        np.testing.assert_array_equal(pred.sum(), raw[arm, offset, seed, 4])
                                        np.testing.assert_array_equal(matches,
                                            destination_banks['matched'][i, r, arm, offset, seed])
                            pred_rows.append(predictions)
                    sym_rows.append(np.stack(symmetric))
                    markov_rows.append(np.stack(confirmed_markov))
                    if pred_rows:
                        stage_predictions.append(np.stack(pred_rows))
                    if (i+1) % 24 == 0 or i+1 == len(grid.names):
                        print(f'{role}: {i+1}/{len(grid.names)} PSGs, all arms and offsets ({perf_counter()-start:.1f} s)',
                              flush=True)
        arrays = dict(symmetric=np.stack(sym_rows), markov=np.stack(markov_rows))
        if stage_predictions:
            arrays['stage_predictions'] = np.stack(stage_predictions)
        histograms = [{'key': list(key), 'counts': sorted(h.items())} for key, h in sorted(hist.items())]
        receipt = dict(role=role, psgs=len(grid.names), bank_sha256=io.npz_atomic(output, **arrays),
                       protocol_sha256=io.file_sha(PLAN), code_sha256=io.file_sha(Path(__file__)),
                       cost_receipt=source['count_receipts'][role], destination_receipt=prior['input_receipts'][role],
                       fit_sha256=cohort.HMC_FIT, markov_receipt=markov_receipt, posteriors_sha256=posterior_pin,
                       torch=str(torch.__version__), cuda=torch.version.cuda, histograms=histograms)
        print(f'{role}: count receipt {io.json_atomic(output.with_suffix(".json"), receipt)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs.configure_args(parser)
    for arg in ('aggregate', 'cost-counts', 'counts', 'out'):
        parser.add_argument('--'+arg, required=True, type=Path)
    parser.add_argument('--roles', nargs='+', choices=inputs.ROLES, default=inputs.ROLES)
    parser.add_argument('--workers', type=int, default=4)
    recount(parser.parse_args())


if __name__ == '__main__':
    main()
