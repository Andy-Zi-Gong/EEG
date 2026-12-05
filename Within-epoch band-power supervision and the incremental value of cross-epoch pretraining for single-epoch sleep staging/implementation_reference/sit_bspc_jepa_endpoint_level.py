"""Train the matched endpoint-level control on the native FIT16 schedule."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from scripts import sit_bspc_jepa_review_train as review

revision, parent, mh, v, sb, need = review.revision, review.parent, review.mh, review.v, review.sb, review.need
HERE = Path(__file__).resolve().parents[1]
PLAN = HERE / 'decisions/SIT_BSPC_JEPA_endpoint_level_20261204.md'
WORK = mh.ARCHIVE / 'sit_bspc_jepa_endpoint_level_20261204'
SCHEMA = 'sit-bspc-jepa-endpoint-level-v1'
ARM, ENDPOINT, SEEDS = 'A_P_L', revision.ENDPOINT, revision.SEEDS
FRACTIONS = np.arange(1, 4, dtype=np.float64) / 4


def fit_affine(eligible):
    """Match pooled FIT level median and MAD to those of the ordered difference."""
    endpoints = eligible[:, (0, 4)]
    level = endpoints.reshape(-1, mh.WIDTH)
    change = endpoints[:, 1] - endpoints[:, 0]

    def median_mad(array):
        median = np.median(array, axis=0)
        mad = 1.4826 * np.median(np.abs(array - median), axis=0)
        need(np.isfinite(array).all() and (mad > 1e-6).all(), 'nondegenerate FIT target scales')
        return median, mad

    level_center, level_scale = median_mad(level)
    change_center, change_scale = median_mad(change)
    return dict(level_center=level_center.tolist(), level_scale=level_scale.tolist(),
                change_center=change_center.tolist(), change_scale=change_scale.tolist())


def level_targets(descriptors, sigma, affine):
    endpoints = descriptors[:, (0, 4)]
    centered = (endpoints - affine['level_center']) / affine['level_scale']
    amplitude = centered * affine['change_scale'] + affine['change_center']
    return (amplitude[:, :, None, :] * FRACTIONS[None, None, :, None] / sigma).astype(np.float32)


def waveform_source(raw, plan_path, manifest):
    validation = parent.validation
    plan = validation.attn_plan.load_plan(plan_path, validation.FIT_PLAN_SHA)
    archived = v.read_new_json(manifest, mh.FIT_RECEIPT_SHA)
    specs = {row.key: row for row in plan.nights}
    keys = [(p, n) for p in v.FIT for n in v.NIGHTS]
    need([(row['person'], row['night']) for row in archived['nights']] == keys
         and set(specs) == set(keys), 'archived FIT16 roster')

    def load_waveform(row):
        key = row['person'], row['night']
        spec = specs[key]
        need(spec.N == row['epochs'] and spec.source_sha256 == row['psg_sha256'], 'FIT PSG identity')
        wave, valid, _ = v.load_signal(raw, dict(
            psg=spec.psg, source_sha256=spec.source_sha256, N=spec.N, n_valid=spec.N,
            valid_sha256=v.sha_array(np.ones(spec.N, dtype=np.uint8), 'u1'), X_sha256=row['signal_sha256']))
        return key, wave, valid, v.read_phi(wave)

    with ThreadPoolExecutor(max_workers=4) as workers:
        blocks = list(workers.map(load_waveform, archived['nights']))
    need(sum(len(block[1]) for block in blocks) == archived['epochs'] == 85926, 'FIT16 physical epoch count')
    fold = sb.a.FoldSpec(v.FOLD_ID, sorted(v.FIT + v.LEGACY + v.SC29), v.SC29, v.LEGACY)
    return v.FitSignals(blocks), fold, np.concatenate([block[3] for block in blocks])


def prepare(data, cfg, baseline, reference):
    source, fold, phi = data
    inputs = sb.build_inputs(source, source.meta(), fold, cfg, phi)
    need(not source.labels_available and mh.ro.normalizer_stats(inputs['normalizer'].as_dict())[2] == mh.NORMALIZER_SHA,
         'waveform-only FIT16 input and archived normalization')
    np.testing.assert_allclose([inputs['band_stats'][key] for key in ('mean', 'std')], v.EXPECTED_BAND, atol=1e-5, rtol=0)
    schedule, windows, _, local_e, local_sigma, proof = revision.schedule_and_targets(inputs, cfg, baseline)
    matched_keys = ('eligible_sha256', 'max_remap_epochs', 'occurrences', 'remapped', 'unique_eligible', 'window_sha256')
    geom = reference['geometry']
    need(proof['schedule'] == reference['schedule'] and all(proof['geometry'][key] == geom[key] for key in matched_keys),
         'archived rows, masks and five-epoch windows')
    sigma = np.asarray(geom['sigma'], dtype=np.float64)
    np.testing.assert_allclose(local_sigma, sigma, rtol=1e-8, atol=1e-10)
    e = revision.endpoint_targets(phi, windows, sigma)
    np.testing.assert_allclose(local_e.numpy(), e, rtol=1e-7, atol=1e-8)
    _, pool, eligible_geometry = mh.windows_of_five(inputs, schedule)
    need(eligible_geometry['eligible_sha256'] == geom['eligible_sha256'], 'same FIT pool for target scaling')
    affine = fit_affine(phi[pool])
    level = level_targets(phi[windows], sigma, affine)
    need(level.shape == e.shape and level.dtype == e.dtype and np.isfinite(level).all(), 'matched target tensors')
    audit = dict(schedule=proof['schedule'], geometry={key: geom[key] for key in matched_keys}, sigma=sigma.tolist(),
                 scales=affine, recorded_e_sha256=reference['endpoint_target_sha256'],
                 e_sha256=v.sha_array(e, '<f4'), level_sha256=v.sha_array(level, '<f4'),
                 moments={arm: dict(mean=target.mean(axis=0, dtype=np.float64).tolist(),
                                    sd=target.std(axis=0, dtype=np.float64).tolist())
                          for arm, target in ((ENDPOINT, e), (ARM, level))})
    return inputs, schedule, windows, torch.from_numpy(e), torch.from_numpy(level), sigma, audit


@torch.inference_mode()
def held_error(model, held, sigma, affine, device):
    model.eval()
    model_error, median_error, nights = [], [], []
    median = np.asarray(affine['change_center']) * FRACTIONS[-1] / sigma[-1]
    for waves, phi, evidence in held.nights:
        predicted = torch.cat([mh.predict_aux(model, batch.to(device))[0].cpu() for batch in waves.split(24)])
        actual = level_targets(phi, sigma, affine)[:, :, -1]
        model_error.append(np.mean(np.abs(actual - predicted.numpy()[:, :, -1]), axis=0))
        median_error.append(np.mean(np.abs(actual - median), axis=0))
        nights.append(evidence)
    return dict(model_mae=np.mean(model_error, axis=0).tolist(), median_mae=np.mean(median_error, axis=0).tolist(),
                by_night=nights)


def train_seed(out, data, cfg, baseline, reference, init_path, stack, device, identity, held_args, steps):
    output = out / f'seed_{cfg.seed}' / ARM
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / 'complete.json'
    if receipt.exists():
        old = v.read_new_json(receipt, v.sha_file(receipt))
        need(old['identity'] == identity and old['seed'] == cfg.seed and old['updates'] == steps
             and old['terminal']['weights_sha256'] == v.sha_file(output / 'terminal.pt'), 'same trained unit')
        return old
    inputs, schedule, windows, e, level, sigma, audit = prepare(data, cfg, baseline, reference)
    if steps == parent.STEPS:
        need(audit['e_sha256'] == audit['recorded_e_sha256'], 'exact archived E targets on production stack')
    init_pin = v.sha_file(init_path)
    need(init_pin == reference['initialization_file_sha256'], 'archived initialization tensor file')
    weights = load_file(str(init_path), device='cpu')
    expected = reference['units'][ENDPOINT]
    settings = sb.a.make_cfg_dict(cfg)

    def initialized():
        model = parent.initialized_model(cfg, sigma, weights)
        need(sb.init_state_hashes(model) == expected['init'], 'initial encoder, teacher and heads')
        model.to(device)
        return model, sb.smoke.make_optimizer(model, settings)

    def step(model, optimizer, i, targets, budget):
        lr = sb.smoke.lr_at(i, settings)
        for group in optimizer.param_groups:
            group['lr'] = lr
        _, micros, row_hashes = sb._micros_for_step(inputs, cfg, i, device, prepared=schedule[i])
        need(row_hashes == [part[2] for part in schedule[i][2]], 'prepared FIT triplet parity')
        lo, hi = i * cfg.windows_per_step, (i + 1) * cfg.windows_per_step
        rows = windows[lo:hi].reshape(cfg.accum, cfg.batch_windows, 5)
        endpoints = [mh.endpoint_tensor(inputs, cfg, part, device) for part in rows]
        batches = targets[lo:hi].to(device).split(cfg.batch_windows)
        loss = parent.factorial_step(model, optimizer, cfg, micros, endpoints, batches,
                                     inputs['band_stats'], budget, device, 'A_P_B')
        return dict(step=i + 1, lr=lr, **loss)

    model, optimizer = initialized()
    first = step(model, optimizer, 0, e, sb.a.UpdateBudget(limit=1, planned=1))
    del model, optimizer
    first_old = expected['progress'][0]
    keys = ('A', 'P', 'B_left', 'B_right', 'grad_norm_preclip')
    first_diffs = {key: first[key] - first_old[key] for key in keys}
    if steps == parent.STEPS:
        np.testing.assert_allclose([first[k] for k in keys[:-1]], [first_old[k] for k in keys[:-1]], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(first['grad_norm_preclip'], first_old['grad_norm_preclip'], rtol=1e-5, atol=1e-5)
    print(f'[{cfg.seed}] E first-step replay discrepancies {first_diffs}', flush=True)

    model, optimizer = initialized()
    budget = sb.a.UpdateBudget(limit=steps, planned=steps)
    progress = []
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(steps):
        record = step(model, optimizer, i, level, budget)
        n = record['step']
        if n == 1:
            np.testing.assert_allclose([record[key] for key in ('A', 'P')], [first[key] for key in ('A', 'P')],
                                       rtol=1e-6, atol=1e-6)
        if n in (1, steps) or n % 200 == 0:
            progress.append(record)
            print(f'[{cfg.seed}/{ARM}] {n}/{steps} at {perf_counter() - started:.1f} s {record}', flush=True)
    need(budget.used == steps, 'fixed update budget')
    terminal = parent.checkpoint(output, 'terminal', v.snapshot(model.core.encoder), steps, inputs, cfg, ARM)
    need(terminal['encoder_sha256'] != expected['init']['encoder_sha256'], 'updated single-epoch encoder')
    diagnostics = (held_error(model, revision.HeldWindows(*held_args, inputs['normalizer']), sigma, audit['scales'], device)
                   if held_args is not None else None)
    evidence = dict(identity=identity, model_stack=stack, seed=cfg.seed, arm=ARM, updates=steps, init=expected['init'],
                    init_file_sha256=init_pin, terminal=terminal, audit=audit, e_first_step_difference=first_diffs,
                    progress=progress, held_level_error=diagnostics, wall_s=perf_counter()-started,
                    peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
    mh.seal(receipt, evidence)
    return evidence


def run(args):
    device = v.configure_runtime('cuda:0')
    stack = mh.cuda_stack(device)
    previous = v.read_new_json(args.revision, review.REVISION_PIN)
    baseline = v.read_new_json(args.baseline, parent.native.BASE_PIN)
    identity = dict(schema=SCHEMA, protocol_sha256=v.sha_file(PLAN), runner_sha256=v.sha_file(Path(__file__)),
                    parent_runner_sha256=v.sha_file(Path(parent.__file__)), ledger_sha256=args.ledger_sha256,
                    reference_sha256=review.REVISION_PIN, base_sha256=parent.native.BASE_PIN,
                    normalizer_sha256=mh.NORMALIZER_SHA, fit_manifest_sha256=mh.FIT_RECEIPT_SHA)
    units = {}
    with mh.cuda_compat.mask_backward():
        if args.smoke:
            with mh.fit_data() as data:
                seed = SEEDS[0]
                train_seed(args.out / 'smoke', data, revision.config(seed, device), baseline['seeds'][str(seed)],
                           previous['seeds'][str(seed)], args.init_dir / f'init_{seed}.safetensors', stack, device,
                           identity, None, 3)
            return
        need(all(stack[key] == previous['stack'][key] for key in ('gpu', 'torch', 'numpy', 'deterministic')),
             'matched production training stack')
        data = waveform_source(args.raw, args.fit_plan, args.fit_manifest)
        print('[FIT16] 32 archived waveform grids verified with no labels', flush=True)
        for seed in SEEDS:
            units[str(seed)] = train_seed(args.out, data, revision.config(seed, device), baseline['seeds'].get(str(seed)),
                                          previous['seeds'][str(seed)], args.init_dir / f'init_{seed}.safetensors',
                                          stack, device, identity, (args.raw, args.val_roster), parent.STEPS)
    print('LEVEL_TRAINING_SHA256=' + mh.seal(args.out / 'trained.json', dict(
        identity=identity, stack=stack, seeds=list(SEEDS), arm=ARM, updates=parent.STEPS, units=units,
        optimization_target_label_reads=0, downstream_payload_reads=0)), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('baseline', 'revision', 'init-dir', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('raw', 'fit-plan', 'fit-manifest', 'val-roster'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--ledger-sha256', required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not args.smoke and not all((args.raw, args.fit_plan, args.fit_manifest, args.val_roster)):
        parser.error('production runs require --raw, --fit-plan, --fit-manifest and --val-roster')
    run(args)


if __name__ == '__main__':
    main()
