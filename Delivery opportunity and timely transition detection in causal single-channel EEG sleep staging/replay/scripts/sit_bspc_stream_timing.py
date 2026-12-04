"""Time frozen waveform CNNs from in-memory samples to a local label consumer."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
import platform
from threading import Thread
from time import perf_counter, perf_counter_ns

import numpy as np
from scipy.signal import resample_poly

from scripts import score_ordered_transitions as scorer
from scripts import sit_bspc_review_inputs as inputs
from scripts import sit_bspc_round2_hmc_fit as hmc_fit
from scripts import sit_bspc_round3_cohort as cohort
from scripts import sit_bspc_transition_transfer as transfer

PLAN = Path('decisions/SIT_BSPC_streaming_review_20261203.md')
RUNS = {'A_30s': (0, 30), 'D_30s': (1, 30), 'A_15s': (0, 15)}
SEED = hmc_fit.SEEDS[0]
N_RECORDS = 24
SALT = b'bspc-stream-clock-20261203:'
STEPS_MS = {name: hop * 1000 for name, (_, hop) in RUNS.items()}
CLOCKS = ('cutoff_only', 'measured_delivery')
MODES = ('post_boundary_input', 'delivery_only')
DEADLINES = tuple(base + d for base in (30000, 60000) for d in (
    -1000, -100, -10, -1, 0, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 500, 1000, 2000))
io = inputs.io


class Consumer:
    """Receive one queued label and acknowledge the receiver's monotonic timestamp."""

    def __init__(self):
        self.inbox = SimpleQueue()
        self.receipts = SimpleQueue()
        self.worker = Thread(target=self.receive, name='stage-label-consumer')

    def receive(self):
        while True:
            message = self.inbox.get()
            delivered = perf_counter_ns()
            if message is None:
                return
            self.receipts.put((*message, delivered))

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.inbox.put(None)
        self.worker.join()

    def deliver(self, cutoff_ms, prediction):
        self.inbox.put((cutoff_ms, prediction))
        cutoff, stage, received = self.receipts.get()
        io.require((cutoff, stage) == (cutoff_ms, prediction), 'Matching label delivery')
        return received


def preprocess(digital, gain, baseline):
    uv = (digital.astype(np.float64) - baseline) / gain
    valid = (not np.any(digital == -32768) and (digital == 32767).mean() < .01 and
             uv.std() >= .5 and np.ptp(uv) <= 2000.)
    return resample_poly(uv, 1, 2).astype(np.float32, copy=False) if valid else None


def stream(digital, header, model, rms, lags, hop_s, consumer):
    """One new digital chunk per update. The internal history contains only past embeddings."""
    import torch

    samples = hop_s * 200
    chunks_per_window = 30 // hop_s
    history = tuple(lag * chunks_per_window for lag in lags)
    ring_size = 1 + max(history)
    cache = [None] * ring_size
    chunks = [None] * chunks_per_window
    n = len(digital) // samples
    predictions = np.full(n, -1, dtype=np.int8)
    delay_ns = np.zeros(n, dtype=np.int64)
    valid_windows = np.zeros(n, dtype=bool)
    with torch.inference_mode():
        for i in range(n):
            presented = perf_counter_ns()
            chunks[i % chunks_per_window] = digital[i * samples:(i + 1) * samples]
            if i < chunks_per_window - 1:
                continue
            window = chunks[0] if chunks_per_window == 1 else np.concatenate((chunks[(i-1) % 2], chunks[i % 2]))
            wave = preprocess(window, header['gain'], header['baseline'])
            valid_windows[i] = wave is not None
            j = i % ring_size
            cache[j] = None
            if wave is None:
                continue
            cell = torch.from_numpy(wave).unsqueeze(0)
            cell = ((cell - cell.mean(dim=1, keepdim=True)) / rms).clamp(-12., 12.)
            # A (1,1,1,3000) tensor has ambiguous strides. Force channels-last
            # layout to match the archived batched encoder on this Torch CPU backend.
            tensor = cell[:, None, None, :].to(memory_format=torch.channels_last)
            cache[j] = model.local(tensor)[0]
            if i < max(history):
                continue
            tokens = [cache[(i - lag) % ring_size] for lag in history]
            if any(token is None for token in tokens):
                continue
            stage = int(model.temporal(torch.stack(tokens)[None]).argmax(dim=1).item())
            received = consumer.deliver((i + 1) * hop_s * 1000, stage)
            predictions[i] = stage
            delay_ns[i] = received - presented
    io.require(np.array_equal(predictions >= 0, delay_ns > 0), 'Positive measured delay for each delivered call')
    return predictions, delay_ns, valid_windows


def select(scored):
    return sorted(scored, key=lambda name: sha256(SALT + name.encode('ascii')).digest())[:N_RECORDS]


def common_support(axis, labels, half_calls):
    fine = 2 * axis
    supported = axis[(labels[axis] >= 0) & (half_calls[fine] >= 0) & (half_calls[fine + 1] >= 0)]
    runs = np.split(supported, np.flatnonzero(np.diff(supported) != 1) + 1)
    fine_runs = [np.arange(2 * r[0] + 1, 2 * r[-1] + 2) for r in runs if len(r)]
    return supported, np.concatenate(fine_runs) if fine_runs else np.empty(0, dtype=np.int64)


def signed_signal(grid, name):
    head, mat, stages, wfdb = io.keys(name)
    for key in (head, mat, stages, wfdb):
        io.require((grid.raw/key).is_file(), f'Use the local PhysioNet release for {key}')
    record = grid.release['rows'][name]
    header = io.read_header(io.signed_object(grid.raw, head, grid.checksums[head]), name)
    io.require(header == record['header'], 'Archived EEG channel and clock')
    length = 24 + 2 * header['width'] * header['n_samples']
    path = io.signed_object(grid.raw, mat, grid.checksums[mat], length)
    return io.decode_signal(path, header), header


def record(args):
    import scipy
    import torch
    from scripts import sit_bspc_causal_cnn_model as cnn
    from scripts import sit_bspc_round3_predict as predictor

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checkpoint_root = args.evidence/'round2/fits'
    fit, receipts = hmc_fit.validate(checkpoint_root, cohort.HMC_FIT)
    io.require(fit['context']['cnn_sha256'] == io.file_sha(Path(cnn.__file__)), 'Same frozen model implementation')
    grid = inputs.OriginalGrid(args.evidence, 'holdout', args.mgh_verification)
    selected = select(grid.names)
    io.require(len(selected) == N_RECORDS, 'Fixed verification roster')
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cpu')
    keys = [f'{arm}_{SEED}' for arm in hmc_fit.ARMS]
    models = [predictor.load_model(cnn.CausalCNN, checkpoint_root/f'{key}.npz', device) for key in keys]
    rms = fit['context']['rms_uv']
    trace_pins, drift, parity = {}, np.zeros((2, 2), dtype=np.int64), {}
    start = perf_counter()
    with Consumer() as receiver:
        warm = np.tile(np.r_[np.full(3000, -5), np.full(3000, 5)], 26).astype(np.int16)
        for arm, hop in RUNS.values():
            stream(warm, dict(gain=1., baseline=0), models[arm], rms, hmc_fit.LAGS[arm], hop, receiver)
        for index, name in enumerate(selected, 1):
            digital, header = signed_signal(grid, name)
            results = {run: stream(digital, header, models[arm], rms, hmc_fit.LAGS[arm], hop, receiver)
                       for run, (arm, hop) in RUNS.items()}
            reference = grid.refs(name)[0]
            archived_axis, archived_calls = grid.calls(name)
            ids = np.flatnonzero(results['A_30s'][2])
            np.testing.assert_array_equal(results['A_30s'][2], results['D_30s'][2])
            np.testing.assert_array_equal(inputs.timing.r6.grids.grid(ids, inputs.timing.r6.grids.COMMON_LAGS), archived_axis)
            full_axis = inputs.timing.r6.grids.grid(ids, tuple(range(9)))
            io.require(len(full_axis) and len(reference) == len(digital)//6000, 'Original physical annotation support')
            axis, fine = common_support(full_axis, reference, results['A_15s'][0])
            within = np.searchsorted(archived_axis, axis)
            np.testing.assert_array_equal(archived_axis[within], axis)
            arrays = {}
            for run, (arm, hop) in RUNS.items():
                calls, delays, _ = results[run]
                positions = fine if hop == 15 else axis
                arrays.update({f'{run}_axis': positions,
                               f'{run}_ref': reference[positions//2 if hop == 15 else positions],
                               f'{run}_calls': calls[positions], f'{run}_ns': delays[positions]})
                io.require(np.all(calls[positions] >= 0), 'All common support stage calls delivered')
                if hop == 30:
                    drift[arm] += (np.count_nonzero(calls[axis] != archived_calls[arm, 0, within]), len(axis))
            if index == 1:
                waves, valid_ids = io.waveform_grid(digital, header['gain'], header['baseline'])
                np.testing.assert_array_equal(ids, valid_ids)
                bank = cnn.waveform_bank(waves, rms, device)
                for run, (arm, hop) in RUNS.items():
                    length = 18*6000
                    prefix, _, _ = stream(digital[:length], header, models[arm], rms, hmc_fit.LAGS[arm], hop, receiver)
                    np.testing.assert_array_equal(prefix, results[run][0][:len(prefix)])
                    io.require(np.count_nonzero(prefix >= 0) > 0, 'Prefix audit includes delivered stage calls')
                    parity[run] = dict(prefix_calls=int(np.count_nonzero(prefix >= 0)))
                    if hop == 30:
                        idx = np.searchsorted(ids, axis[:, None] - np.array(hmc_fit.LAGS[arm]))
                        batch = cnn.predict_tokens(models[arm], bank, idx)
                        np.testing.assert_array_equal(batch, arrays[f'{run}_calls'])
                        parity[run]['cpu_batch_calls'] = int(len(batch))
            trace_pins[name] = io.npz_atomic(args.out/f'{name}.npz', **arrays)
            if index % 4 == 0 or index == N_RECORDS:
                print(f'Timed {index}/{N_RECORDS} verification PSGs in {perf_counter()-start:.1f} s', flush=True)
    receipt = dict(protocol_sha256=io.file_sha(PLAN), timing_code_sha256=io.file_sha(Path(__file__)),
                   scorer_code_sha256=io.file_sha(Path(scorer.__file__)), selection_sha256=sha256('\n'.join(selected).encode()).hexdigest(),
                   fit_sha256=cohort.HMC_FIT, weights={k: receipts[k]['weights_sha256'] for k in keys}, seed=SEED,
                   reference_counts_sha256=inputs.pins.ROUND6_COUNTS['holdout'], archive_calls_sha256=inputs.timing.R6_PRED['holdout'],
                   archived_disagreements=drift.tolist(), parity=parity, selected=selected, traces=trace_pins,
                   environment=dict(cpu=platform.processor(), platform=platform.platform(), python=platform.python_version(),
                                    torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__, torch_threads=1))
    print('Trace receipt SHA-256 '+io.json_atomic(args.out/'sealed.json', receipt), flush=True)


def subject(bank, name):
    step = STEPS_MS[name]
    axis, ref, call, delay_ns = (bank[f'{name}_{key}'] for key in ('axis', 'ref', 'calls', 'ns'))
    cutoff = (axis + 1) * step
    delay_ms = (delay_ns + 999999)//1000000
    observed = scorer.events(axis, ref, call, step, cutoff, cutoff + delay_ms)
    nominal = scorer.events(axis, ref, call, step)
    assert observed.counts == nominal.counts
    matches = np.empty((len(CLOCKS), len(MODES), len(DEADLINES)), dtype=np.int32)
    for clock, event in enumerate((nominal, observed)):
        groups = scorer.candidate_groups(event)
        for mode, post_input in enumerate((True, False)):
            for k, limit in enumerate(DEADLINES):
                matches[clock, mode, k] = len(scorer.deadline_matches(groups, limit, post_input=post_input))
    io.require(np.all(np.diff(matches, axis=-1) >= 0) and np.all(matches[:, 0] <= matches[:, 1]),
               'Deadline and eligibility consistency')
    rates = np.full((*matches.shape, len(transfer.METRICS)), np.nan)
    c = observed.counts
    if c.changes:
        rates[..., 0] = 100 * matches / c.changes
        rates[..., 2] = 200 * matches / (c.changes + c.predicted)
        if c.predicted:
            rates[..., 1] = 100 * matches / c.predicted
    if c.edges:
        rates[..., 3] = (c.predicted - matches) * 3600000 / (c.edges*step)
    return rates, delay_ns, (c.edges*step, c.changes, c.predicted), (observed.reference, observed.reference_kind)


def score(args):
    seal_path = args.traces/'sealed.json'
    receipt = io.json_checked(seal_path, args.receipt_sha256)
    io.require(receipt['protocol_sha256'] == io.file_sha(PLAN) and receipt['scorer_code_sha256'] == io.file_sha(Path(scorer.__file__)) and
               receipt['timing_code_sha256'] == io.file_sha(Path(__file__)) and len(receipt['selected']) == N_RECORDS and
               set(receipt['selected']) == set(receipt['traces']), 'Use the trace receipt and scoring implementation for this design')
    samples = {name: [] for name in RUNS}
    for record_id in receipt['selected']:
        path = args.traces/f'{record_id}.npz'
        io.require(io.file_sha(path) == receipt['traces'][record_id], 'Sealed local stream trace')
        with np.load(path, allow_pickle=False) as bank:
            rows = [subject(bank, name) for name in RUNS]
        for (name, entries), row in zip(samples.items(), rows):
            assert row[2][:2] == rows[0][2][:2], 'Common exposure and anchor count'
            for values, expected in zip(row[3], rows[0][3]):
                np.testing.assert_array_equal(values, expected)
            entries.append(row[:3])
    rng = np.random.default_rng(transfer.BOOT_SEED)
    weights = rng.multinomial(N_RECORDS, np.full(N_RECORDS, 1/N_RECORDS), size=transfer.N_BOOT)
    outputs = {}
    for name, values in samples.items():
        levels, latencies, counts = zip(*values)
        latencies = np.concatenate(latencies)/1e6
        duration_ms, anchors, predictions = map(int, np.sum(counts, axis=0))
        estimates = transfer.stats.summarize_record(np.asarray(levels), weights)
        paired_changes = transfer.stats.summarize_record(np.asarray(levels)[:, 1]-np.asarray(levels)[:, 0], weights)
        outputs[name] = dict(hop_ms=STEPS_MS[name], duration_ms=duration_ms, anchors=anchors, predicted_edges=predictions,
                             measured_deliveries=len(latencies), latency_ms=np.percentile(latencies, [50, 95, 99, 100]),
                             levels=estimates, measured_minus_nominal=paired_changes)
    args.out.mkdir(parents=True, exist_ok=False)
    content = dict(psgs=N_RECORDS, seed=SEED, clock_order=CLOCKS, window_order=MODES, deadlines_ms=DEADLINES,
                   metric_order=transfer.METRICS, interval_order=('estimate', 'ci95_low', 'ci95_high'),
                   latency_order=('p50', 'p95', 'p99', 'max'), selection_sha256=receipt['selection_sha256'],
                   receipt_sha256=io.file_sha(seal_path), protocol_sha256=receipt['protocol_sha256'],
                   timing_code_sha256=receipt['timing_code_sha256'], scorer_code_sha256=receipt['scorer_code_sha256'],
                   fit_sha256=receipt['fit_sha256'], archived_disagreements=receipt['archived_disagreements'],
                   parity=receipt['parity'], environment=receipt['environment'], bootstrap_seed=transfer.BOOT_SEED,
                   bootstrap_draws=transfer.N_BOOT, streams=outputs)
    print('Streaming score report SHA-256 '+io.json_atomic(args.out/'stream_timing.json', transfer.original.r3_score.finite(content)), flush=True)
    with (args.out/'stream_timing.csv').open('w', newline='', encoding='utf-8') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(('stream', 'clock', 'window', 'deadline_ms', 'metric', 'estimate', 'ci95_low', 'ci95_high'))
        for name, values in outputs.items():
            for clock, window, d, m in np.ndindex(values['levels'].shape[:-1]):
                csv_writer.writerow((name, CLOCKS[clock], MODES[window], DEADLINES[d], transfer.METRICS[m], *values['levels'][clock, window, d, m]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode', required=True)
    trace = modes.add_parser('record')
    calc = modes.add_parser('score')
    for key in ('evidence', 'mgh-verification', 'out'):
        trace.add_argument('--'+key, type=Path, required=True)
    for key in ('traces', 'out'):
        calc.add_argument('--'+key, type=Path, required=True)
    calc.add_argument('--receipt-sha256', required=True)
    args = cli.parse_args()
    (record if args.mode == 'record' else score)(args)


if __name__ == '__main__':
    main()
