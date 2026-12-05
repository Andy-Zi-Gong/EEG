"""Train a visible-endpoint control and a third replicate of the native factorial."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from scripts import sit_bspc_jepa_spectral_factorial as parent

mh, v, sb, need = parent.mh, parent.v, parent.sb, parent.need
validation = parent.validation
RUN = 'sit_bspc_jepa_revision_20261203'
WORK = mh.ARCHIVE / RUN
PROTOCOL = parent.PROTOCOL.with_name('SIT_BSPC_JEPA_revision_20261203.md')
ADDED_SEED = 20261203
SEEDS = (*parent.SEEDS, ADDED_SEED)
ENDPOINT = 'A_P_E'
GRID = parent.GRID
DESIGN = {seed: (ENDPOINT,) if seed in parent.SEEDS else (*parent.ARMS, ENDPOINT) for seed in SEEDS}


def config(seed, device):
    original = parent.original
    return sb.sb_config(seed=seed, steps=parent.STEPS, device=str(device), wall_clock_s=10000,
                        lam_s=original.LAM_S, lam_left=original.LAM_B, lam_right=original.LAM_B)


def endpoint_targets(phi, windows, sigma):
    """Build signed changes along a linear interpolation between visible endpoints."""
    delta = phi[windows[:, 4]] - phi[windows[:, 0]]
    fractions = np.arange(1, 4, dtype=np.float64) / 4
    ramp = delta[:, None, :] * fractions[None, :, None] / sigma
    return np.repeat(ramp[:, None, :, :], 2, axis=1).astype(np.float32)


def schedule_and_targets(inputs, cfg, historical):
    if historical is not None:
        schedule, windows, target, sigma, proof = parent.make_schedule(inputs, cfg, historical)
    else:
        schedule = [sb._prepare_step(inputs['stream'], cfg, step) for step in range(parent.STEPS)]
        windows, pool, geometry = mh.windows_of_five(inputs, schedule)
        raw = mh.deltas(inputs['phi'], windows)
        sigma = mh.scales(mh.deltas(inputs['phi'], pool))
        target = torch.from_numpy((raw / sigma).astype(np.float32))
        hashes = [row_sha for _, _, batch in schedule for _, _, row_sha, _, _ in batch]
        chain = sb.a.window_mask_chain_init()
        for i, (_, _, batch) in enumerate(schedule):
            for j, (_, _, row_sha, mask_sha, _) in enumerate(batch):
                chain = sb.a.window_mask_chain_record(chain, i, j, row_sha, mask_sha)
        proof = dict(geometry=dict(geometry, sigma=sigma.tolist(), target_sha256=v.sha_array(target.numpy(), '<f4')),
                     schedule=dict(batch_digests_sha256=sb._sha256_text(sb._canonical(hashes)), mask_chain_sha256=chain))
    null = endpoint_targets(inputs['phi'], windows, sigma)
    proof['endpoint_target_sha256'] = v.sha_array(null, '<f4')
    return schedule, windows, target, torch.from_numpy(null), sigma, proof


class HeldWindows:
    """Sample physical VAL10 windows using EDF geometry and no stages."""

    def __init__(self, raw, roster_path, normalizer):
        cache = v.cache
        policy = cache.AccessPolicy.real([raw.resolve()], cache.SCOPE)
        roster = v.read_new_json(roster_path, validation.VAL_ROSTER_SHA)['nights']
        self.nights = []
        for row in roster:
            path = v.local_file(raw, row['psg'])
            need(v.sha_file(path) == row['source_sha256'], 'held-waveform digest')
            head = cache._load_header(path, 'psg', policy)
            grid = cache.align.build_epoch_grid(head, psg_channel=cache.LEAD, epoch_seconds=30)
            need(grid.n_epochs == row['N'], 'held night geometry')
            starts = np.linspace(0, grid.n_epochs // 5 - 1, min(128, grid.n_epochs // 5), dtype=np.int64) * 5
            rows = (starts[:, None] + np.arange(5)).reshape(-1)
            with cache.audit.FileByteSource(path) as source:
                cal = cache._calibration(source.read_at(0, head.header_bytes), head, grid.channel_index)
                native = np.stack([cache._read_epoch_native(source, head, grid, int(i), head.record_bytes) for i in rows])
                waves = cache.sps.resample_poly(cal.to_uv(native), 2, 1, axis=-1).astype(np.float32)
            phi = v.read_phi(waves).reshape(-1, 5, mh.WIDTH)
            eligible = np.isfinite(phi).all(axis=(1, 2))
            ends = waves.reshape(-1, 5, 6000)[eligible][:, (0, 4), :]
            ends = normalizer.apply(ends.reshape(-1, 1, 6000)).reshape(-1, 2, 1, 6000)
            need(len(ends) > 0 and np.isfinite(ends).all(), 'at least one eligible held window per night')
            audit = dict(windows=int(eligible.sum()), candidates=len(phi),
                         window_index_sha256=v.sha_array(rows.reshape(-1, 5)[eligible], '<i8'))
            self.nights.append((torch.from_numpy(np.ascontiguousarray(ends)), phi[eligible], audit))

    @torch.inference_mode()
    def measure(self, model, sigma, device):
        model.eval()
        errors, by_night = [], []
        frac = (np.arange(1, 4) / 4)[None, :, None]
        for waves, phi, audit in self.nights:
            pred = torch.cat([mh.predict_aux(model, batch.to(device))[0].cpu() for batch in waves.split(24)])
            delta = pred.numpy() * sigma
            actual = phi[:, 1:4]
            left, right = phi[:, :1], phi[:, 4:]
            learned = 0.5 * ((left + delta[:, 0]) + (right - delta[:, 1, ::-1]))
            linear = left + frac * (right - left)
            persistence = np.where(frac > .5, right, left)
            by_night.append(np.stack([np.abs(y - actual).mean(axis=0) / sigma[-1]
                                      for y in (learned, linear, persistence)]))
            errors.append(audit)
        people = np.stack(by_night).reshape(10, 2, 3, 3, mh.WIDTH).mean(axis=1)
        return dict(methods=['head', 'linear', 'persistence'], people_mae=people.tolist(), nights=errors)


def train_unit(out, inputs, cfg, schedule, windows, target, sigma, validator, initial, identity, device, arm, held):
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / 'complete.json'
    if receipt.exists():
        old = v.read_new_json(receipt, v.sha_file(receipt))
        need(old['identity'] == identity and old['arm'] == arm and old['seed'] == cfg.seed, 'resuming sealed unit')
        return old
    start = perf_counter()
    active = 'A_P_B' if arm == ENDPOINT else arm
    use_b = parent.DESIGN[active][1]
    model = parent.initialized_model(cfg, sigma, initial['parameters'])
    init = sb.init_state_hashes(model)
    need(init == initial['hashes'], 'matched initialization')
    model.to(device)
    settings = sb.a.make_cfg_dict(cfg)
    optimizer = sb.smoke.make_optimizer(model, settings)
    budget = sb.a.UpdateBudget(limit=parent.STEPS, planned=parent.STEPS)
    if 'score' not in initial:
        initial['score'] = validator.measure(model.core.encoder)
    trace = [dict(step=0, **initial['score'])]
    best, best_state = trace[0], v.snapshot(model.core.encoder)
    progress = []
    for i, batch in enumerate(schedule, start=1):
        lr = sb.smoke.lr_at(i - 1, settings)
        for group in optimizer.param_groups:
            group['lr'] = lr
        _, micros, _ = sb._micros_for_step(inputs, cfg, i - 1, device, prepared=batch)
        endpoints = targets = ()
        if use_b:
            begin, end = (i - 1) * cfg.windows_per_step, i * cfg.windows_per_step
            rows = windows[begin:end].reshape(cfg.accum, cfg.batch_windows, 5)
            endpoints = [mh.endpoint_tensor(inputs, cfg, part, device) for part in rows]
            targets = target[begin:end].to(device).split(cfg.batch_windows)
        loss = parent.factorial_step(model, optimizer, cfg, micros, endpoints, targets, inputs['band_stats'], budget, device, active)
        if i == 1 or i % 200 == 0:
            progress.append(dict(step=i, lr=lr, **loss))
            print(f'[{cfg.seed}/{arm}] {i}/{parent.STEPS} {loss} {perf_counter() - start:.1f}s', flush=True)
        if i % parent.EVERY == 0:
            row = dict(step=i, **validator.measure(model.core.encoder))
            trace.append(row)
            if row['ba_pct'] > best['ba_pct']:
                best, best_state = row, v.snapshot(model.core.encoder)
            print(f'[{cfg.seed}/{arm}] VAL10 {i} {row["ba_pct"]:.5f}', flush=True)
    need(budget.used == parent.STEPS and parent.best_row(trace) == best, 'complete schedule and earliest VAL10 maximum')
    terminal = parent.checkpoint(out, 'terminal', v.snapshot(model.core.encoder), parent.STEPS, inputs, cfg, arm)
    selected = terminal if best['step'] == parent.STEPS else parent.checkpoint(out, 'best', best_state, best['step'], inputs, cfg, arm)
    diagnostics = held.measure(model, sigma, device) if held is not None and use_b else None
    result = dict(seed=cfg.seed, arm=arm, init=init, identity=identity, validation=trace, updates=budget.used,
                  best=selected, terminal=terminal, diagnostics=diagnostics, progress=progress, wall_s=perf_counter()-start)
    mh.seal(receipt, result)
    return result


def run(args):
    device = v.configure_runtime('cuda:0')
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = args.out / 'trained.json'
    need(not receipt.exists(), 'revision experiment already sealed')
    baseline = v.read_new_json(args.baseline, parent.native.BASE_PIN)
    identity = dict(protocol_sha256=v.sha_file(PROTOCOL), runner_sha256=v.sha_file(Path(__file__)),
                    parent_runner_sha256=v.sha_file(Path(parent.__file__)), ledger_sha256=args.ledger_sha256,
                    historical_sha256=parent.native.BASE_PIN, fit_plan_sha256=validation.FIT_PLAN_SHA,
                    fit_manifest_sha256=mh.FIT_RECEIPT_SHA, val_roster_sha256=validation.VAL_ROSTER_SHA)
    source, first, fit_y = validation.load_fit(args.raw, args.fit_plan, args.fit_manifest, device)
    val = validation.load_val(args.raw, args.val_roster)
    validator = parent.Validator(source, fit_y, val, first['normalizer'], device)
    del fit_y, val
    held = HeldWindows(args.raw, args.val_roster, first['normalizer'])
    seeds = {}
    with mh.cuda_compat.mask_backward():
        for seed in SEEDS:
            cfg = config(seed, device)
            inputs = first if seed == SEEDS[0] else sb.build_inputs(source, source.meta(), first['fold'], cfg, first['phi'])
            need(mh.ro.normalizer_stats(inputs['normalizer'].as_dict())[2] == validator.norm_sha == mh.NORMALIZER_SHA,
                 'archived scalar normalization')
            np.testing.assert_allclose([inputs['band_stats'][k] for k in ('mean', 'std')], v.EXPECTED_BAND, atol=1e-5, rtol=0.)
            ref = baseline['seeds'].get(str(seed))
            schedule, windows, target, null, sigma, proof = schedule_and_targets(inputs, cfg, ref)
            init_path = args.init_dir / f'init_{seed}.safetensors'
            parameters = load_file(str(init_path), device='cpu')
            hashes = sb.init_state_hashes(parent.initialized_model(cfg, sigma, parameters))
            if ref is not None:
                need(hashes == ref['units']['FIXED_TAU']['init'], 'historical initialization parity')
            initial = dict(hashes=hashes, parameters=parameters)
            units = {}
            for arm in DESIGN[seed]:
                folder = args.out / f'seed_{seed}' / arm
                units[arm] = train_unit(folder, inputs, cfg, schedule, windows, null if arm == ENDPOINT else target,
                                       sigma, validator, initial, identity, device, arm, held if seed == ADDED_SEED else None)
            access = inputs['source'].audit()
            mh.attribution_archive.fit_access(access)
            seeds[str(seed)] = dict(units=units, access=access, initialization_file_sha256=v.sha_file(init_path), **proof)
    result = dict(schema='sit-bspc-jepa-revision-v1', identity=identity, seeds=seeds, checkpoint_grid=list(GRID),
                  stack=mh.cuda_stack(device), normalizer_sha256=validator.norm_sha,
                  optimization_target_label_reads=0, downstream_payload_reads=0, ended_utc=mh.utc())
    print('REVISION_TRAINING_SHA256=' + mh.seal(receipt, result), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('raw', 'fit-plan', 'fit-manifest', 'val-roster', 'baseline', 'init-dir', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--ledger-sha256', required=True)
    run(cli.parse_args())
