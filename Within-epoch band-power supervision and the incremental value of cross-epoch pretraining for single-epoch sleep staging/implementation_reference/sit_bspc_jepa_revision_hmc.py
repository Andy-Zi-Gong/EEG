"""Score clock-verified HMC v1.1 with the archived single-epoch native checkpoints."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import sit_bspc_jepa_revision_train as revision
from scripts import sit_bspc_jepa_score_followup as followup
from scripts import sit_jbhi_hmc_population as hmc
from scripts import sit_jbhi_hmc_release as release
from scripts import sit_jbhi_hmc_score as reference

fe, ev, cx, stats = followup.fe, followup.ev, followup.cx, followup.stats
need, sha = ev.need, ev.sha
PLAN = revision.PROTOCOL.with_name('SIT_BSPC_JEPA_revision_HMC_20261203.md')
PLAN_SHA = 'ce75a1eb66d21f0037f7e52c276e3920b554726ced210837da16e98ac556d24b'
FIT_DISTRIBUTION = [59408, 6082, 13540, 2132, 4649]
BOOTSTRAPS = (20261124, 20261130)
# The original run sealed these predictions before a score-only coverage serialization fix.
ARCHIVED_PRESCORE = 'c8bd034ba1c1cbd951f49f166ce28e13dbd12d8dc7fa4495a3bad47820f719b9'
ARCHIVED_PREDICTOR = 'aa85e6a971899a76187b154af8cb37f5611eed47397bcb1e512b76fd1e3d04f8'


def source_manifest(original):
    need(sha(PLAN) == PLAN_SHA, 'frozen HMC revision protocol')
    trained = fe.training_record(original, followup.TRAINED)
    directory = original/'matched'/'terminal'/'wearanize'/'population'
    fit_path, weights_path = directory/'fit.json', directory/'heads.npz'
    fit_pin = sha(fit_path)
    fit = stats.load_json(fit_path, fit_pin)
    need(fit['identity'] == fe.identity(followup.TRAINED, 'terminal')
         and fit['fit_epochs'] == 85811 and fit['fit_stage_counts'] == FIT_DISTRIBUTION
         and len(fit['fit_people']) == 16 and fit['fold_count'] == 4
         and fit['target_label_reads'] == fit['target_signal_reads'] == fit['encoder_updates'] == 0
         and sha(weights_path) == fit['weights_sha256'], 'archived FIT16 population heads and roles')
    scope = dict(protocol_sha256=PLAN_SHA, runner_sha256=sha(Path(__file__)), release=release.PINNED,
                 waveform_reader_sha256=sha(Path(hmc.intake.__file__)), reference_reader_sha256=sha(Path(reference.__file__)),
                 lead=hmc.LEAD, native_rate=hmc.NATIVE_RATE, training_sha256=followup.TRAINED,
                 population_sha256=fit_pin, fit_epochs=fit['fit_epochs'], fit_people=len(fit['fit_people']),
                 fit_groups=fit['fold_count'], arms=list(fe.ARMS), seeds=list(fe.SEEDS), query_labels_read=0)
    return trained, fit, weights_path, scope


def native_heads(path):
    heads = {}
    with np.load(path, allow_pickle=False) as z:
        expected = {f'{a}:{s}/{field}' for a in fe.ARMS for s in fe.SEEDS for field in ev.oa.FIELDS}
        need(set(z.files) == expected, 'exact archived head keys')
        for arm in fe.ARMS:
            for seed in fe.SEEDS:
                fields = tuple(z[f'{arm}:{seed}/{field}'] for field in ev.oa.FIELDS)
                need(tuple(x.shape for x in fields) == ((192, 5), (5,), (192,), (192,))
                     and all(np.isfinite(x).all() for x in fields) and (fields[-1] > 0).all(), 'finite FIT16 heads')
                heads[arm, seed] = cx.ridge.cal.Source(*fields)
    return heads


def predict_record(path, digest, units, heads, device):
    need(not path.is_symlink() and release.sha256(path) == digest, 'official HMC v1.1 PSG bytes')
    row = dict(signal_sha256=digest, signal_bytes=path.stat().st_size)
    try:
        header, signal, calibration, header_pin = hmc.intake.read_edf(path, hmc.LEAD, hmc.NATIVE_RATE, check_tal=True)
        hmc.intake.admit(header.start_datetime is not None, 'declared PSG clock')
        n_complete, remainder = divmod(len(signal), 30*hmc.NATIVE_RATE)
        row.update(start=header.start_datetime.isoformat(), header_sha256=header_pin,
                   n_complete=n_complete, tail_samples=remainder)
        waves, ids, full = hmc.intake.wave_grid(signal, hmc.NATIVE_RATE, calibration)
        need(full == n_complete, 'same 30 s PSG grid')
    except (hmc.intake.TechnicalExclusion, hmc.intake.edf.HeaderAuditError) as exc:
        return dict(row, waveform_eligible=False, reason=type(exc).__name__, detail=str(exc)), None
    features = ev.encode(units, waves, device)
    predictions = np.empty((len(fe.ARMS), len(fe.SEEDS), len(ids)), dtype=np.int8)
    for i, arm in enumerate(fe.ARMS):
        for j, seed in enumerate(fe.SEEDS):
            head = heads[arm, seed]
            scores = head.standardize(features[arm, seed]) @ head.W + head.b
            need(np.isfinite(scores).all() and scores.shape == (len(ids), 5), 'finite frozen predictions')
            predictions[i, j] = scores.argmax(-1)
    return dict(row, waveform_eligible=True, waveform_epochs=len(ids)), dict(ids=ids, predictions=predictions)


def predict(root, out, original, device):
    roster, checksums = release.catalog(root)
    trained, fit, weights, assumptions = source_manifest(original)
    units, pins = fe.load_units(original, trained, device, 'terminal')
    need(pins == fit['encoders'] and all(x['step'] == 4000 for x in pins.values()), 'frozen terminal population encoders')
    heads = native_heads(weights)
    scope = dict(assumptions, torch_version=str(torch.__version__), device=str(device))
    directory = out/'predictions'
    directory.mkdir(parents=True, exist_ok=True)
    rows, started = [], monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for i, relative in enumerate(roster, start=1):
        name = Path(relative).stem
        receipt, output = directory/f'{name}.json', directory/f'{name}.npz'
        if receipt.exists():
            saved = stats.load_json(receipt)
            row = saved['row']
            need(saved['scope'] == scope and row['signal_sha256'] == checksums[relative]
                 and (not row['waveform_eligible'] or sha(output) == row['prediction_sha256']), 'exact prediction resume')
        else:
            row, payload = predict_record(root/relative, checksums[relative], units, heads, device)
            if payload is not None:
                row['prediction_sha256'] = ev.store.save_npz(output, **payload)
            ev.seal(receipt, dict(scope=scope, row=row))
        if i == 1 and device.type == 'cuda':
            peak = torch.cuda.max_memory_reserved(device) / 2**20
            need(peak <= 3276.8, 'local GPU reserved-memory limit')
            print(f'HMC GPU peak reserved {peak:.0f} MiB', flush=True)
        rows.append(dict(row, record=name))
        if i == 1 or i % 10 == 0 or i == len(roster):
            print(f'HMC waveform prediction {i}/{len(roster)} in {monotonic()-started:.1f}s', flush=True)
    print('HMC_PRESCORE_SHA256=' + ev.seal(directory/'complete.json', dict(scope=scope, rows=rows)), flush=True)


def score(root, out, original):
    roster, checksums = release.catalog(root)
    _, _, _, scope = source_manifest(original)
    directory = out/'predictions'
    path = directory/'complete.json'
    pin = sha(path)
    seal = stats.load_json(path, pin)
    prediction_identity = dict(scope)
    if pin == ARCHIVED_PRESCORE:
        prediction_identity['runner_sha256'] = ARCHIVED_PREDICTOR
    need(all(seal['scope'][k] == value for k, value in prediction_identity.items())
         and [r['record'] for r in seal['rows']] == [Path(p).stem for p in roster]
         and [r['signal_sha256'] for r in seal['rows']] == [checksums[p] for p in roster], 'sealed official prescore roster')
    data = {}
    for row in seal['rows']:
        if not row['waveform_eligible']:
            continue
        ids, prediction = cx.gx.npz_with_digest(directory/f'{row["record"]}.npz', row['prediction_sha256'], ('ids', 'predictions'))
        need(ids.dtype == np.int64 and len(ids) == row['waveform_epochs'] and (np.diff(ids) > 0).all()
             and ids[0] >= 0 and ids[-1] < row['n_complete'] and prediction.dtype == np.int8
             and prediction.shape == (len(fe.ARMS), len(fe.SEEDS), len(ids))
             and ((prediction >= 0) & (prediction < 5)).all(), 'verified waveform-only prediction geometry')
        data[row['record']] = ids, prediction
    guard = ev.seal(out/'before_reference.json', dict(prescore_sha256=pin, verified_payloads=len(data), query_labels_read=0))
    matrices, offsets, failures = [], [], Counter()
    coverage = Counter(roster=len(roster), verified_waveforms=len(roster), waveform_people=len(data))
    for row, relative in zip(seal['rows'], roster):
        _, edf_path, text_path = release.files_for(relative)
        edf = reference.checked_reference(root, edf_path, checksums[edf_path])
        text = reference.checked_reference(root, text_path, checksums[text_path])
        coverage['verified_companions'] += 2
        name = row['record']
        coverage['complete_epochs'] += row.get('n_complete', 0)
        if name not in data:
            failures['waveform: '+row['reason']] += 1
            continue
        ids, predictions = data[name]
        coverage['waveform_epochs'] += len(ids)
        try:
            gold, note = reference.reference(edf, datetime.fromisoformat(row['start']), row['n_complete'], text=text)
        except (hmc.intake.TechnicalExclusion, hmc.intake.edf.HeaderAuditError) as exc:
            failures['reference: '+type(exc).__name__] += 1
            continue
        coverage['aligned_companions'] += 1
        coverage['reference_epochs'] += len(gold['ids'])
        coverage['outside_annotations'] += note['annotation_epochs_outside_signal']
        coverage['unknown_or_movement'] += note['unknown_or_movement']
        coverage['unannotated_epochs'] += note['no_annotation']
        offsets.append(note['declared_offset_s'])
        common, pred_rows, true_rows = np.intersect1d(ids, gold['ids'], assume_unique=True, return_indices=True)
        if not len(common):
            failures['no jointly eligible epochs'] += 1
            continue
        truth, prediction = gold['y'][true_rows], predictions[..., pred_rows]
        matrix = followup.sm.confusion(truth, prediction)
        np.testing.assert_array_equal(matrix, cx.recount_draw(truth, prediction))
        matrices.append(matrix)
        coverage['scored_epochs'] += len(common)
    counts = np.stack(matrices)
    need(len(counts) + sum(failures.values()) == len(roster) and coverage['verified_companions'] == 2 * len(roster),
         'complete coverage accounting')
    coverage['scored_people'] = len(counts)
    coverage['verified_confusions'] = len(counts) * len(fe.ARMS) * len(fe.SEEDS)
    truth = counts[:, 0, 0].sum(-1)
    need(np.all(counts.sum(-1) == truth[:, None, None, :]) and truth.sum() == coverage['scored_epochs'], 'common HMC reference')
    coverage = dict(coverage, stage_epochs=truth.sum(axis=0).tolist(), stage_people=(truth > 0).sum(axis=0).tolist(),
                    distinct_offsets_s=sorted(set(offsets)), technical_exclusions=dict(failures))
    target = out/'anonymous_counts.npz'
    if not target.exists():
        ev.store.save_npz(target, counts=counts)
    with np.load(target, allow_pickle=False) as saved:
        np.testing.assert_array_equal(counts, saved['counts'])
    summary = dict(scope=scope, prediction_runner_sha256=prediction_identity['runner_sha256'],
                   prescore_sha256=pin, before_reference_sha256=guard, counts_sha256=sha(target),
                   coverage=coverage, metrics=calculate(counts))
    print('HMC_RESULTS_SHA256=' + ev.seal(out/'results.json', summary), flush=True)
    print('HMC coverage', dict(coverage), flush=True)
    print('HMC BA', summary['metrics']['BA'], flush=True)


def calculate(counts):
    """One record per row. Empty stage strata remain undefined where appropriate."""
    recall, ba, _ = followup.sm.rates(counts)
    predicted, reference_rows = counts.sum(-2), counts.sum(-1)
    correct = counts.diagonal(axis1=-2, axis2=-1)
    precision = followup.sm.divide(correct, predicted)
    f1 = np.divide(2*correct, predicted+reference_rows, where=(predicted+reference_rows) > 0,
                   out=np.zeros_like(correct, dtype=np.float64)).mean(-1)
    metrics = {'BA': ba, 'Accuracy': correct.sum(-1) / reference_rows.sum(-1), 'Macro F1': f1}
    for i, name in enumerate(followup.sm.STAGES):
        metrics[f'{name} recall'] = recall[..., i]
        metrics[f'{name} precision'] = precision[..., i]

    def paired(values):
        valid = np.isfinite(values).all(axis=1)
        values = 100 * values[valid]
        if not len(values):
            return dict(n=0)
        person = values.mean(axis=1)
        intervals = {}
        for seed in BOOTSTRAPS:
            sample = np.random.RandomState(seed).randint(len(person), size=(20000, len(person)))
            intervals[str(seed)] = np.quantile(person[sample].mean(axis=1), [.025, .975]).tolist()
        return dict(n=len(person), mean=float(person.mean()), by_seed=values.mean(axis=0).tolist(),
                    ci95=intervals[str(BOOTSTRAPS[0])], intervals=intervals)

    result = {}
    for key, value in metrics.items():
        absolute = {arm: paired(value[:, i]) for i, arm in enumerate(fe.ARMS)}
        contrast = {}
        for name, weights in fe.CONTRASTS.items():
            active = np.flatnonzero(weights)
            contrast[name] = paired(np.einsum('kas,a->ks', value[:, active], weights[active]))
        result[key] = dict(absolute=absolute, contrasts=contrast)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('predict', 'score', 'all'))
    parser.add_argument('--root', type=Path, default=release.ROOT)
    parser.add_argument('--out', type=Path, default=revision.WORK/'hmc')
    parser.add_argument('--original', type=Path, default=fe.train.WORK)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.phase in ('predict', 'all'):
        device = fe.train.v.configure_runtime(args.device)
        predict(args.root.resolve(), args.out, args.original, device)
    if args.phase in ('score', 'all'):
        score(args.root.resolve(), args.out, args.original)


if __name__ == '__main__':
    main()
