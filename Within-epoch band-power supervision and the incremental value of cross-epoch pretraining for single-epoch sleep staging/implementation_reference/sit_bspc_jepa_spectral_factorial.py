"""Native SIT-JEPA: matched 2x2 spectral and fixed multi-horizon B training."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from scripts import sit_bspc_jepa_earlystop_train as validation
from scripts import sit_bspc_jepa_sit as native
from scripts import sit_jbhi_b_multihorizon_train as mh

v, sb, original, need = mh.v, mh.sb, mh.original, mh.need
RUN = 'sit_bspc_jepa_spectral_factorial_v1_20261203'
WORK = mh.ARCHIVE / RUN
SCHEMA = 'sit-bspc-jepa-spectral-factorial-v1'
PROTOCOL = mh.PROTOCOL.with_name('SIT_BSPC_JEPA_spectral_factorial_v1_20261203.md')
DESIGN = {'A': (False, False), 'A_P': (True, False), 'A_B': (False, True), 'A_P_B': (True, True)}
ARMS, SEEDS = tuple(DESIGN), mh.SEEDS
STEPS, EVERY = mh.STEPS, 400
GRID = tuple(range(0, STEPS + 1, EVERY))


def factorial_step(model, opt, cfg, micros, endpoints, targets, band_stats, budget, device, arm):
    use_p, use_b = DESIGN[arm]
    n_masked = sum(m['n_masked'] for m in micros)
    n_windows = sum(len(m['x_windows']) for m in micros)
    need(n_windows == cfg.windows_per_step and len(micros) == cfg.accum and n_masked > 0, 'matched step layout')
    need(len(endpoints) == len(targets) == (len(micros) if use_b else 0), 'B inputs only in B arms')
    opt.zero_grad(set_to_none=True)
    tally = torch.zeros(4, device=device)
    for i, micro in enumerate(micros):
        je = sb.a.microbatch_loss(model.core, micro['x'], micro['mask'], cfg, False, device)
        need(je['n_valid'] == micro['n_masked'], 'masked denominator')
        loss = je['loss_sum'] / n_masked
        tally[0] += loss.detach()
        if use_p:
            spec = sb.sb_spec_terms(model, micro['x_windows'], micro['mask'], cfg, band_stats)
            need(spec['n_windows'] == len(micro['x_windows']), 'spectral denominator')
            spectral = spec['sum'] / n_windows
            tally[1] += spectral.detach()
            loss = loss + original.LAM_S * spectral
        if use_b:
            pred, _, _ = mh.predict_aux(model, endpoints[i])
            target = targets[i]
            need(pred.shape == target.shape == (len(endpoints[i]), 2, 3, mh.WIDTH), 'B target layout')
            horizon = F.smooth_l1_loss(pred, target, reduction='none').mean(dim=(2, 3)).sum(dim=0) / n_windows
            tally[2:] += horizon.detach()
            loss = loss + original.LAM_B * horizon.sum()
        loss.backward()
    if budget.used == 0:
        need(all((p.grad is not None) == use_p for p in model.s_head.parameters()), 'P gradient isolation')
        need(all((p.grad is not None) == (use_b and p.requires_grad) for p in model.aux.parameters()),
             'B gradient isolation and fixed tau')
        need(all(p.grad is None for p in model.core.target.parameters()), 'EMA target gradient isolation')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip, error_if_nonfinite=True)
    budget.charge('train')
    opt.step()
    model.core.update_target(cfg.ema)
    return dict(zip(('A', 'P', 'B_left', 'B_right'), tally.tolist()), grad_norm_preclip=float(norm))


def make_schedule(inputs, cfg, baseline):
    schedule = [sb._prepare_step(inputs['stream'], cfg, step) for step in range(STEPS)]
    row_hashes, chain = [], sb.a.window_mask_chain_init()
    for step, (n, _, micros) in enumerate(schedule):
        need(n == cfg.windows_per_step and len(micros) == cfg.accum, 'historical sampling layout')
        for micro, (_, _, row_sha, mask_sha, _) in enumerate(micros):
            row_hashes.append(row_sha)
            chain = sb.a.window_mask_chain_record(chain, step, micro, row_sha, mask_sha)
    evidence = dict(batch_digests_sha256=sb._sha256_text(sb._canonical(row_hashes)), mask_chain_sha256=chain)
    need(all(baseline['schedule'][k] == x for k, x in evidence.items()), 'historical row and mask parity')
    windows, eligible, geometry = mh.windows_of_five(inputs, schedule)
    need(all(baseline['geometry'][k] == x for k, x in geometry.items()), 'historical five-epoch geometry')
    sigma = mh.scales(mh.deltas(inputs['phi'], eligible))
    np.testing.assert_allclose(sigma, baseline['geometry']['sigma'], rtol=1e-8, atol=1e-10)
    targets = np.asarray(mh.deltas(inputs['phi'], windows) / sigma, dtype=np.float32)
    target_sha = v.sha_array(targets, '<f4')
    proof = dict(schedule=evidence, geometry=dict(geometry, sigma=sigma.tolist(), target_sha256=target_sha,
                 historical_target_byte_parity=target_sha == baseline['geometry']['target_occurrences_sha256']))
    return schedule, windows, torch.from_numpy(targets), sigma, proof


class Validator:
    """Read out each fully trainable encoder on identical FIT and VAL grids."""

    def __init__(self, source, fit_labels, val, normalizer, device):
        self.device = device
        self.fit_y = np.concatenate([y[y >= 0] for y in fit_labels]).astype(np.int64)
        self.val_y = [y.astype(np.int64) for _, y in val]
        n_fit = self.fit_n = len(self.fit_y)
        n_val = sum(map(len, self.val_y))
        need(n_fit == 85811 and n_val == 54169 and len(val) == 20
             and np.bincount(self.fit_y, minlength=5).tolist() == [59408, 6082, 13540, 2132, 4649],
             'FIT16 and held VAL10 grids')
        mean, std, self.norm_sha = mh.ro.normalizer_stats(normalizer.as_dict())
        self.x = torch.empty((n_fit + n_val, 1, 6000), dtype=torch.float32, device=device)
        offset = 0
        for raw, y in list(zip(source.blocks, fit_labels)) + val:
            good = np.flatnonzero(y >= 0)
            for start in range(0, len(good), 1024):
                batch = mh.ro._normalise_signal(raw[good[start:start+1024]], mean, std)
                self.x[offset:offset+len(batch), 0].copy_(torch.from_numpy(batch))
                offset += len(batch)
        need(offset == n_fit + n_val, 'all validation waveforms placed')
        print(f'[selection] {n_fit} FIT16 and {n_val} VAL10 epochs ready', flush=True)

    @torch.inference_mode()
    def measure(self, encoder, batch_size=192):
        was_training = encoder.training
        encoder.eval()
        try:
            features = torch.empty((len(self.x), 192), device=self.device)
            for start in range(0, len(self.x), batch_size):
                block = self.x[start:start+batch_size]
                features[start:start+len(block)] = encoder(block).mean(dim=1)
        finally:
            encoder.train(was_training)
        x = features.cpu().numpy().astype(np.float64)
        head = validation.ridge.ridge_candidate(x[:self.fit_n], self.fit_y, validation.SELECTOR)
        prediction = (head.standardize(x[self.fit_n:]) @ head.W + head.b).argmax(-1)
        offset, by_night = 0, []
        for y in self.val_y:
            by_night.append(validation.ridge.validation_ba(y, prediction[offset:offset+len(y)]))
            offset += len(y)
        by_person = 100. * np.asarray(by_night).reshape(-1, 2).mean(axis=1)
        return dict(ba_pct=float(by_person.mean()), participant_ba_pct=by_person.tolist())


def best_row(trace):
    need(tuple(r['step'] for r in trace) == GRID, 'complete shared checkpoint grid')
    return max(trace, key=lambda row: (row['ba_pct'], -row['step']))


def checkpoint(out, label, state, step, inputs, cfg, arm):
    state_sha = sb._state_sha(state)
    need(sum(t.numel() for t in state.values()) == 1812672
         and all(bool(torch.isfinite(t).all()) for t in state.values()), 'finite native encoder')
    path = out / f'{label}.pt'
    file_sha = sb.save_checkpoint_atomic(str(path), dict(schema=SCHEMA, seed=cfg.seed, arm=arm, updates=step,
               encoder_config=sb.b.encoder_config(cfg), encoder_sha256=state_sha, encoder_state_dict=state,
               normalizer=inputs['normalizer'].as_dict()))
    return dict(name=path.name, step=step, weights_sha256=file_sha, encoder_sha256=state_sha)


def initialized_model(cfg, sigma, frozen_initial):
    model = mh.model_for(cfg, 'FIXED_TAU', sigma, 'cpu')
    need(set(frozen_initial) == set(dict(model.named_parameters())), 'all initial parameters present')
    state = model.state_dict()
    state.update(frozen_initial)
    model.load_state_dict(state, strict=True)
    return model


def train_arm(out, inputs, cfg, schedule, windows, targets, sigma, validator, seed_init, identity, device, arm):
    out.mkdir(parents=True, exist_ok=True)
    receipt = out/'complete.json'
    if receipt.exists():
        old = v.read_new_json(receipt, v.sha_file(receipt))
        need(old['identity'] == identity and (old['seed'], old['arm']) == (cfg.seed, arm)
             and best_row(old['validation'])['step'] == old['best']['step']
             and all(v.sha_file(out/old[k]['name']) == old[k]['weights_sha256'] for k in ('best', 'terminal')),
             'completed arm matches frozen receipt')
        return old
    started = perf_counter()
    use_b = DESIGN[arm][1]
    model = initialized_model(cfg, sigma, seed_init['parameters'])
    init = sb.init_state_hashes(model)
    need(init == seed_init['hashes'], 'all branches and EMA start identically')
    model.to(device)
    params = sb.a.make_cfg_dict(cfg)
    opt = sb.smoke.make_optimizer(model, params)
    budget = sb.a.UpdateBudget(limit=STEPS, planned=STEPS)
    if 'score' not in seed_init:
        seed_init['score'] = validator.measure(model.core.encoder)
        print(f'[{cfg.seed}] validation step 0 BA={seed_init["score"]["ba_pct"]:.5f}', flush=True)
    trace = [dict(step=0, **seed_init['score'])]
    best = trace[0]
    best_state = v.snapshot(model.core.encoder)
    progress = []
    torch.cuda.reset_peak_memory_stats(device)
    for i, batch in enumerate(schedule):
        lr = sb.smoke.lr_at(i, params)
        for group in opt.param_groups:
            group['lr'] = lr
        _, micros, _ = sb._micros_for_step(inputs, cfg, i, device, prepared=batch)
        endpoints = target_batches = ()
        if use_b:
            lo, hi = i * cfg.windows_per_step, (i+1) * cfg.windows_per_step
            rows = windows[lo:hi].reshape(cfg.accum, cfg.batch_windows, 5)
            endpoints = [mh.endpoint_tensor(inputs, cfg, r, device) for r in rows]
            target_batches = targets[lo:hi].to(device).split(cfg.batch_windows)
        loss = factorial_step(model, opt, cfg, micros, endpoints, target_batches, inputs['band_stats'], budget, device, arm)
        if i == 0 or (i+1) % 200 == 0:
            progress.append(dict(step=i+1, lr=lr, seconds=perf_counter()-started, **loss))
            print(f'[{cfg.seed}/{arm}] {i+1}/{STEPS} A={loss["A"]:.4f} P={loss["P"]:.4f} '
                  f'B={loss["B_left"]+loss["B_right"]:.4f} {perf_counter()-started:.1f}s', flush=True)
        if (i+1) % EVERY == 0:
            row = dict(step=i+1, **validator.measure(model.core.encoder))
            trace.append(row)
            if row['ba_pct'] > best['ba_pct']:
                best = row
                best_state = v.snapshot(model.core.encoder)
            print(f'[{cfg.seed}/{arm}] VAL10 step {i+1} BA={row["ba_pct"]:.5f}, best {best["step"]}', flush=True)
    need(budget.used == STEPS and best_row(trace) == best, 'full budget and earliest best by independent validation')
    terminal = checkpoint(out, 'terminal', v.snapshot(model.core.encoder), STEPS, inputs, cfg, arm)
    selected = terminal if best['step'] == STEPS else checkpoint(out, 'best', best_state, best['step'], inputs, cfg, arm)
    need(terminal['encoder_sha256'] != init['encoder_sha256'], 'updated encoder')
    doc = dict(identity=identity, seed=cfg.seed, arm=arm, updates=budget.used, init=dict(init),
               best=selected, terminal=terminal, validation=trace, progress=progress,
               peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20, wall_s=perf_counter()-started)
    mh.seal(receipt, doc)
    return doc


def run(args):
    device = v.configure_runtime('cuda:0')
    mh.invariants()
    baseline = v.read_new_json(args.baseline, native.BASE_PIN)
    identity = dict(protocol_sha256=v.sha_file(PROTOCOL), ledger_sha256=args.ledger_sha256,
                    runner_sha256=v.sha_file(Path(__file__)), historical_sha256=native.BASE_PIN,
                    fit_manifest_sha256=mh.FIT_RECEIPT_SHA, fit_plan_sha256=validation.FIT_PLAN_SHA,
                    val_roster_sha256=validation.VAL_ROSTER_SHA)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/'trained.json'
    need(not path.exists(), 'these four arms were already sealed')
    started = perf_counter()
    source, first, fit_y = validation.load_fit(args.raw, args.fit_plan, args.fit_manifest, device)
    val = validation.load_val(args.raw, args.val_roster)
    validator = Validator(source, fit_y, val, first['normalizer'], device)
    del fit_y, val
    seeds = {}
    with mh.cuda_compat.mask_backward():
        for seed in SEEDS:
            cfg = original.config(seed, device)
            need(cfg.steps == STEPS, 'native optimization horizon')
            inputs = first if seed == SEEDS[0] else sb.build_inputs(source, source.meta(), first['fold'], cfg, first['phi'])
            need(mh.ro.normalizer_stats(inputs['normalizer'].as_dict())[2] == validator.norm_sha,
                 'one matched normalizer for training and selection')
            np.testing.assert_allclose([inputs['band_stats'][k] for k in ('mean', 'std')],
                                       v.EXPECTED_BAND, rtol=0., atol=1e-5)
            ref = baseline['seeds'][str(seed)]
            schedule, windows, targets, sigma, proof = make_schedule(inputs, cfg, ref)
            init_path = args.init_dir/f'init_{seed}.safetensors'
            init_parameters = load_file(str(init_path), device='cpu')
            init = sb.init_state_hashes(initialized_model(cfg, sigma, init_parameters))
            need(init == ref['units']['FIXED_TAU']['init'], 'exact historical native initialization')
            print(f'[{seed}] initialization, A/P rows and masks match archive, '
                  f'{proof["geometry"]["unique_eligible"]} legal five-windows', flush=True)
            initial = dict(hashes=init, parameters=init_parameters)
            proof['initialization_file_sha256'] = v.sha_file(init_path)
            units = {}
            for arm in ARMS:
                output = args.out / f'seed_{seed}' / arm
                units[arm] = train_arm(output, inputs, cfg, schedule, windows, targets, sigma, validator,
                                       initial, identity, device, arm)
            access = inputs['source'].audit()
            mh.attribution_archive.fit_access(access)
            seeds[str(seed)] = dict(units=units, access=access, **proof)
    payload = dict(schema=SCHEMA, identity=identity, arms=list(ARMS), seeds=seeds,
                   updates_per_arm=STEPS, checkpoint_grid=list(GRID), total_updates=STEPS*len(ARMS)*len(SEEDS),
                   selection=dict(ridge=validation.SELECTOR.label, fit_epochs=85811, val_epochs=54169,
                                  val_people=10, earliest_tie=True),
                   loss_weights=[original.LAM_S, original.LAM_B, original.LAM_B],
                   normalizer_sha256=validator.norm_sha, stack=mh.cuda_stack(device),
                   optimization_target_label_reads=0, downstream_payload_reads=0,
                   ended_utc=mh.utc(), wall_s=perf_counter()-started)
    print('SPECTRAL_FACTORIAL_SHA256=' + mh.seal(path, payload), flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('raw', 'fit-plan', 'fit-manifest', 'val-roster', 'baseline', 'init-dir', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--ledger-sha256', required=True)
    run(cli.parse_args())


if __name__ == '__main__':
    main()
