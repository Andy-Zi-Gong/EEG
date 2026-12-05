"""Complete the matched endpoint factorial and replay the terminal auxiliary heads."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from scripts import sit_bspc_jepa_revision_train as revision

parent, mh, v, sb, need = revision.parent, revision.mh, revision.v, revision.sb, revision.need
validation = revision.validation
WORK = mh.ARCHIVE / 'sit_bspc_jepa_review_followup_20261203'
PLAN = revision.PROTOCOL.with_name('SIT_BSPC_JEPA_review_followup_20261203.md')
ORIGINAL_PIN = '22f4168e376bc01444954fc1b0d94011d63874c25aafc9df464094293185a733'
REVISION_PIN = '6c9951cc43e3d51bcd209ccba3d75e5631690e14697a0dd4b441c6c6e8dae57e'
SEEDS = revision.SEEDS
ENDPOINT = 'A_E'
REPLAYS = ('A_P_B', 'A_P_E')
AUDIT_STEPS = (1, 400, 1200, 2400, 4000)


class HeldWindows(revision.HeldWindows):
    @torch.inference_mode()
    def audit(self, model, sigma, device):
        model.eval()
        fractions = (np.arange(1, 4) / 4)[None, :, None]
        nights, coverage = [], []
        for waves, phi, row in self.nights:
            predicted = torch.cat([mh.predict_aux(model, batch.to(device))[0].cpu()
                                   for batch in waves.split(24)]).numpy() * sigma
            left, actual, right = phi[:, :1], phi[:, 1:4], phi[:, 4:]
            observed = np.stack((actual - left, right - actual[:, ::-1]), axis=1)
            linear = left + fractions * (right - left)
            reconstructed = 0.5 * (left + predicted[:, 0] + right - predicted[:, 1, ::-1])
            persistence = np.where(fractions > .5, right, left)
            residual = (actual - linear) / sigma[-1]
            residual_prediction = (reconstructed - linear) / sigma[-1]
            error = residual_prediction - residual
            nights.append(dict(head_mae=np.abs(error).mean(axis=0),
                               linear_mae=np.abs(residual).mean(axis=0),
                               persistence_mae=(np.abs(persistence - actual) / sigma[-1]).mean(axis=0),
                               residual_mse=np.square(error).mean(axis=0),
                               zero_residual_mse=np.square(residual).mean(axis=0),
                               leg_mae=(np.abs(predicted - observed) / sigma[-1]).mean(axis=0)))
            coverage.append(row)
        people = {key: np.stack([night[key] for night in nights]).reshape(10, 2, *values.shape).mean(axis=1).tolist()
                  for key, values in nights[0].items()}
        return dict(people=people, nights=coverage)


def gradient_audit(model, endpoint, target, device):
    devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        prediction = mh.predict_aux(model, endpoint)[0]
        loss = 2 * parent.original.LAM_B * F.smooth_l1_loss(prediction, target)
        gradients = torch.autograd.grad(loss, tuple(model.core.encoder.parameters()))
        squared = torch.stack([g.detach().square().sum() for g in gradients]).sum()
    return dict(weighted_auxiliary_loss=float(loss.detach()),
                auxiliary_encoder_grad_l2=float(squared.sqrt()))


def run_unit(out, arm, inputs, cfg, batch_data, initial, validator, held, device, expected, identity):
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / 'complete.json'
    if receipt.exists():
        old = v.read_new_json(receipt, v.sha_file(receipt))
        need(old['identity'] == identity and (old['seed'], old['arm']) == (cfg.seed, arm), 'same completed unit')
        if expected is None:
            need(all(v.sha_file(out/old[k]['name']) == old[k]['weights_sha256'] for k in ('best', 'terminal')),
                 'sealed A+E encoder')
        return old
    schedule, windows, target, sigma = batch_data
    model = parent.initialized_model(cfg, sigma, initial['parameters'])
    init = sb.init_state_hashes(model)
    need(init == initial['hashes'], 'matched initialization')
    model.to(device)
    settings = sb.a.make_cfg_dict(cfg)
    optimizer = sb.smoke.make_optimizer(model, settings)
    budget = sb.a.UpdateBudget(limit=parent.STEPS, planned=parent.STEPS)
    active = 'A_B' if arm == ENDPOINT else 'A_P_B'
    trace, best, best_state = [], None, None
    if expected is None:
        first = dict(step=0, **validator.measure(model.core.encoder))
        trace.append(first)
        best, best_state = first, v.snapshot(model.core.encoder)
    started = perf_counter()
    progress, gradients = [], []
    for step, batch in enumerate(schedule, start=1):
        lr = sb.smoke.lr_at(step - 1, settings)
        for group in optimizer.param_groups:
            group['lr'] = lr
        _, micros, _ = sb._micros_for_step(inputs, cfg, step - 1, device, prepared=batch)
        start, stop = (step - 1) * cfg.windows_per_step, step * cfg.windows_per_step
        rows = windows[start:stop].reshape(cfg.accum, cfg.batch_windows, 5)
        endpoints = [mh.endpoint_tensor(inputs, cfg, part, device) for part in rows]
        target_batches = target[start:stop].to(device).split(cfg.batch_windows)
        if step in AUDIT_STEPS:
            gradients.append(dict(step=step, **gradient_audit(model, endpoints[0], target_batches[0], device)))
        loss = parent.factorial_step(model, optimizer, cfg, micros, endpoints, target_batches,
                                     inputs['band_stats'], budget, device, active)
        if step == 1 or step % 200 == 0:
            progress.append(dict(step=step, lr=lr, **loss))
            print(f'[{cfg.seed}/{arm}] {step}/{parent.STEPS} {loss} {perf_counter() - started:.1f}s', flush=True)
        if expected is None and step % parent.EVERY == 0:
            row = dict(step=step, **validator.measure(model.core.encoder))
            trace.append(row)
            if row['ba_pct'] > best['ba_pct']:
                best, best_state = row, v.snapshot(model.core.encoder)
            print(f'[{cfg.seed}/{arm}] VAL10 {step} {row["ba_pct"]:.5f}', flush=True)
    need(budget.used == parent.STEPS, 'complete matched schedule')
    state = v.snapshot(model.core.encoder)
    result = dict(seed=cfg.seed, arm=arm, identity=identity, init=init, updates=budget.used,
                  progress=progress, auxiliary_gradient=gradients, wall_s=perf_counter() - started)
    if expected is None:
        need(best == parent.best_row(trace), 'earliest VAL10 maximum')
        terminal = parent.checkpoint(out, 'terminal', state, parent.STEPS, inputs, cfg, arm)
        selected = terminal if best['step'] == parent.STEPS else parent.checkpoint(
            out, 'best', best_state, best['step'], inputs, cfg, arm)
        result.update(validation=trace, terminal=terminal, best=selected)
    else:
        expected_sha = expected['terminal']['encoder_sha256']
        actual_sha = sb._state_sha(state)
        old_rows = {row['step']: row for row in expected['progress']}
        loss_keys = ('A', 'P', 'B_left', 'B_right', 'grad_norm_preclip')
        differences = {key: max(abs(row[key] - old_rows[row['step']][key]) for row in progress)
                       for key in loss_keys}
        result.update(terminal_encoder_sha256=actual_sha, archived_encoder_sha256=expected_sha,
                      exact_terminal_replay=actual_sha == expected_sha, max_archived_log_difference=differences,
                      diagnostics=held.audit(model, sigma, device))
        print(f'[{cfg.seed}/{arm}] exact terminal encoder replay: {actual_sha == expected_sha}', flush=True)
    mh.seal(receipt, result)
    return result


def run(args):
    device = v.configure_runtime('cuda:0')
    old = v.read_new_json(args.original, ORIGINAL_PIN)
    prior = v.read_new_json(args.revision, REVISION_PIN)
    baseline = v.read_new_json(args.baseline, parent.native.BASE_PIN)
    identity = dict(protocol_sha256=v.sha_file(PLAN), runner_sha256=v.sha_file(Path(__file__)),
                    parent_runner_sha256=v.sha_file(Path(parent.__file__)), ledger_sha256=args.ledger_sha256,
                    original_sha256=ORIGINAL_PIN, revision_sha256=REVISION_PIN,
                    fit_plan_sha256=validation.FIT_PLAN_SHA, fit_manifest_sha256=mh.FIT_RECEIPT_SHA,
                    val_roster_sha256=validation.VAL_ROSTER_SHA)
    source, first, fit_y = validation.load_fit(args.raw, args.fit_plan, args.fit_manifest, device)
    val = validation.load_val(args.raw, args.val_roster)
    validator = parent.Validator(source, fit_y, val, first['normalizer'], device)
    del fit_y, val
    held = HeldWindows(args.raw, args.val_roster, first['normalizer'])
    seeds = {}
    with mh.cuda_compat.mask_backward():
        for seed in SEEDS:
            cfg = revision.config(seed, device)
            inputs = first if seed == SEEDS[0] else sb.build_inputs(source, source.meta(), first['fold'], cfg, first['phi'])
            need(mh.ro.normalizer_stats(inputs['normalizer'].as_dict())[2] == validator.norm_sha == mh.NORMALIZER_SHA,
                 'archived scalar normalization')
            np.testing.assert_allclose([inputs['band_stats'][key] for key in ('mean', 'std')], v.EXPECTED_BAND,
                                       atol=1e-5, rtol=0.)
            schedule, windows, truth, endpoint, sigma, proof = revision.schedule_and_targets(
                inputs, cfg, baseline['seeds'].get(str(seed)))
            ref = prior['seeds'][str(seed)]
            need(proof['schedule'] == ref['schedule'] and proof['geometry'] == ref['geometry']
                 and proof['endpoint_target_sha256'] == ref['endpoint_target_sha256'], 'archived windows, masks and targets')
            init_path = args.init_dir / f'init_{seed}.safetensors'
            init_pin = v.sha_file(init_path)
            need(init_pin == ref['initialization_file_sha256'], 'archived initial tensor bytes')
            weights = load_file(str(init_path), device='cpu')
            expected_b = old['seeds'].get(str(seed), ref)['units']['A_P_B']
            expected = {'A_P_B': expected_b, 'A_P_E': ref['units']['A_P_E']}
            need(all(unit['init'] == expected_b['init'] for unit in expected.values()), 'matched historical starts')
            initial = dict(parameters=weights, hashes=expected_b['init'])
            units = {}
            for arm in (ENDPOINT, *REPLAYS):
                units[arm] = run_unit(args.out/f'seed_{seed}'/arm, arm, inputs, cfg,
                                      (schedule, windows, truth if arm == 'A_P_B' else endpoint, sigma),
                                      initial, validator, held, device, expected.get(arm), identity)
            access = inputs['source'].audit()
            mh.attribution_archive.fit_access(access)
            seeds[str(seed)] = dict(units=units, access=access, initialization_file_sha256=init_pin, **proof)
    print('REVIEW_TRAINING_SHA256=' + mh.seal(args.out/'trained.json', dict(
        schema='sit-bspc-jepa-review-training-v1', seeds=seeds, identity=identity, checkpoint_grid=list(parent.GRID),
        stack=mh.cuda_stack(device), normalizer_sha256=validator.norm_sha, optimization_target_label_reads=0,
        downstream_payload_reads=0, ended_utc=mh.utc())), flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('raw', 'fit-plan', 'fit-manifest', 'val-roster', 'baseline', 'original', 'revision', 'init-dir', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--ledger-sha256', required=True)
    run(cli.parse_args())


if __name__ == '__main__':
    main()
