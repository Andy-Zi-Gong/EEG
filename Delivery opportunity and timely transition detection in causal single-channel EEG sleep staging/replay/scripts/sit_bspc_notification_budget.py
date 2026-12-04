"""Evaluate stage-at-delivery recovery on the issued common-budget offsets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_event_budget as budget
from scripts import sit_bspc_notification_analysis as report
from scripts import sit_bspc_review_inputs as inputs
from scripts import sit_bspc_stage_at_delivery as endpoint

io = report.io
PRIOR_PIN = '1c7b43f8dc076ca2c7b91e1063014dc8525f45c7b962235fef5a1b995ef2e50d'
METRICS = (*endpoint.METRICS, 'balanced_accuracy')
CONDITIONS = report.CONDITIONS[:2]


def logits(cnn, model, bank, positions):
    batches = []

    def capture(_head, _arguments, output):
        batches.append(output.float().cpu().numpy())

    handle = model.temporal.register_forward_hook(capture)
    try:
        calls = cnn.predict_tokens(model, bank, positions)
    finally:
        handle.remove()
    scores = np.concatenate(batches)
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(scores.argmax(axis=-1), calls)
    return scores


def score_calls(axis, reference, calls, expected, expected_support, r10):
    context = r10.count_context(axis, reference)
    counted = r10.counts(context, calls)
    np.testing.assert_array_equal(context[-1], expected_support)
    np.testing.assert_array_equal(counted, expected[..., :11])
    values = []
    for i, seed in enumerate(calls):
        counts, _, matches = endpoint.evaluate(axis, reference[axis], seed, CONDITIONS)
        counts_from_bank = expected[i]
        np.testing.assert_array_equal(counts[:3], (counts_from_bank[0]+counts_from_bank[2],
                                                 counts_from_bank[2], counts_from_bank[4]))
        totals = matches.sum(axis=-1)
        np.testing.assert_array_equal(totals[:, 0], (counts_from_bank[5]+counts_from_bank[11], counts_from_bank[5]))
        event_rates = endpoint.rates(counts, totals, endpoint.EPOCH)
        ba = 100 * np.nanmean(endpoint.divide(counted[i, 6:], expected_support))
        values.append(np.concatenate((event_rates, np.broadcast_to(ba, (*totals.shape, 1))), axis=-1))
    return values


def replay(args, role, rules, source, device, cnn, models, fit, lags, offsets):
    r10 = budget.stats.c.r10
    raw = args.mgh_verification if role == 'holdout' else args.isruc
    grid = inputs.OriginalGrid(args.evidence, role, raw)
    receipt_path = args.cost_counts/f'{role}.json'
    receipt = io.json_checked(receipt_path, source['count_receipts'][role])
    count_path = receipt_path.with_suffix('.npz')
    assert io.file_sha(count_path) == receipt['bank_sha256']
    assert receipt['role'] == role and receipt['psgs'] == len(grid.names)
    assert receipt['columns'] == list(budget.COLUMNS) and receipt['arms'] == ['A', 'D', 'Markov A']
    assert receipt['original_waveform_fit'] == fit[0] and receipt['protocol_sha256'] == source['protocol_sha256']
    with np.load(count_path, allow_pickle=False) as data:
        expected, support = data['counts'], data['support']
    stats = [{int(k): [] for k in arm} for arm in rules]
    start = perf_counter()
    names = grid.names
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for first in range(0, len(names), args.workers):
            chunk = names[first:first+args.workers]
            for i, (name, (axis, ids, waves)) in enumerate(zip(chunk, workers.map(grid.waveforms, chunk)), first):
                old_axis, old_calls = grid.calls(name)
                np.testing.assert_array_equal(axis, old_axis)
                refs = grid.refs(name)
                bank = cnn.waveform_bank(waves, fit[1]['context']['rms_uv'], device)
                for arm in range(2):
                    positions = r10.r4.physical_positions(ids, axis, lags[arm])
                    scores = np.stack([logits(cnn, model, bank, positions) for model in models[arm]])
                    np.testing.assert_array_equal(scores.argmax(axis=-1), old_calls[arm])
                    selected = list(stats[arm])
                    policies = r10.intercepts(r10.normalize(scores), offsets[selected])
                    for k, calls in zip(selected, policies):
                        stats[arm][k].append([score_calls(axis, ref, calls, expected[i, r, arm, k], support[i, r], r10)
                                              for r, ref in enumerate(refs)])
                if (i+1) % 24 == 0 or i+1 == len(names):
                    print(f'{role}: authenticated {i+1}/{len(names)} frozen score rows ({perf_counter()-start:.1f} s)', flush=True)
    return [{k: np.asarray(values) for k, values in arm.items()} for arm in stats]


def summary(values, weights):
    # Each cell is computed per PSG and seed before summarization.
    return report.summaries(values[:, None], weights)[0]


def run(args):
    import torch
    from scripts import sit_bspc_round2_hmc_fit as original_fit
    from scripts import sit_bspc_round3_cohort as cohort
    from scripts import sit_bspc_round3_predict as prediction
    from scripts import sit_bspc_window_factorial as gpu

    assert not args.out.exists(), 'Choose a fresh output directory'
    metadata = report.provenance()
    chosen = io.json_checked(args.event_budget, PRIOR_PIN)
    source = io.json_checked(args.sensitivity_report, budget.SENSITIVITY_PIN)
    offsets = budget.stats.c.OFFSETS
    np.testing.assert_array_equal(offsets, chosen['offsets'])
    caps = chosen['caps']
    ids_by_cap = {key: cap['selection']['offset_indices'] for key, cap in caps.items()}
    rules = [sorted({v[a] for v in ids_by_cap.values()} - {-1}) for a in range(2)]
    fit_dir = args.evidence/'round2/fits'
    fit, _ = original_fit.validate(fit_dir, cohort.HMC_FIT)
    cnn = prediction.cnn
    assert fit['context']['cnn_sha256'] == io.file_sha(Path(cnn.__file__))
    device = gpu.configure_device()
    models = [[prediction.load_model(cnn.CausalCNN, fit_dir/f'{arm}_{seed}.npz', device)
               for seed in original_fit.SEEDS] for arm in original_fit.ARMS]
    rng = np.random.default_rng(budget.BOOT_SEED)
    budget.stats.weights(source['support']['discovery']['psgs'], rng)
    panels = {}
    lines = []
    for role in ('holdout', 'isruc'):
        data = replay(args, role, rules, source, device, cnn, models, (cohort.HMC_FIT, fit), original_fit.LAGS, offsets)
        n = source['support'][role]['psgs']
        weights = budget.stats.weights(n, rng)[1:]
        for r, ref in enumerate(chosen['panels'][role]):
            panels[ref] = {}
            floor = chosen['ba_floors'][role]
            for cap, indices in ids_by_cap.items():
                previous = caps[cap]['cohorts'][role]['fixed']['layouts']['interval'][r]
                cells = {}
                arrays = []
                for a, (name, k) in enumerate(zip(chosen['layouts'], indices)):
                    if k < 0:
                        cells[name] = None
                        continue
                    arr = data[a][k][:, r]
                    arrays.append(arr)
                    estimates = summary(arr, weights)
                    np.testing.assert_allclose(estimates[:, 0, [0, 3, 1, 2, 5]], previous[a], rtol=0, atol=1e-10)
                    attainable = (estimates[..., 3, 0] <= int(cap)) & (estimates[..., 5, 0] >= floor)
                    stable = summary(arr[..., 0, :] - arr[..., 1, :], weights)
                    cells[name] = dict(offset=int(k), levels=estimates, attainment=attainable.tolist(),
                                       strict_minus_confirmed=stable)
                    for d, (deadline, extra) in enumerate(CONDITIONS):
                        for t, key in enumerate(endpoint.ENDPOINTS):
                            for m, metric in enumerate(METRICS):
                                lines.append((ref, cap, name, k, deadline, extra, key, bool(attainable[d,t]), metric,
                                              *estimates[d,t,m]))
                if len(arrays) == 2:
                    cells['A_minus_D'] = summary(arrays[0] - arrays[1], weights)
                    for d, (deadline, extra) in enumerate(CONDITIONS):
                        for t, key in enumerate(endpoint.ENDPOINTS):
                            for m, metric in enumerate(METRICS):
                                lines.append((ref, cap, 'A-D', '', deadline, extra, key, '', metric,
                                              *cells['A_minus_D'][d,t,m]))
                else:
                    cells['A_minus_D'] = None
                panels[ref][cap] = cells
    metadata.update(code_sha256=io.file_sha(Path(__file__)), event_budget_sha256=PRIOR_PIN,
                    cost_count_receipts=source['count_receipts'], conditions=CONDITIONS, metric_order=METRICS,
                    waveform_fit_sha256=cohort.HMC_FIT, torch=str(torch.__version__), cuda=torch.version.cuda,
                    bootstrap_seed=budget.BOOT_SEED, bootstrap_draws=budget.stats.REPLICATES,
                    observed_offsets=ids_by_cap, ba_floors=chosen['ba_floors'], panels=panels)
    report.result(metadata, args.out, 'notification_budget', lines,
                  ('reference', 'cap_per_hour', 'layout', 'offset_index', 'deadline_ms', 'added_ms', 'endpoint',
                   'attainment', 'metric', 'estimate', 'ci95_low', 'ci95_high'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('evidence', 'mgh-verification', 'isruc', 'cost-counts', 'event-budget', 'sensitivity-report', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=2)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
