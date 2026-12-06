"""Conventional five-stage epoch agreement on the sealed N2/N3 replay banks (R8 addendum).

Re-expresses the already frozen per-epoch calls of the sealed timed replay banks in the
conventional sleep-staging language: accuracy, macro-F1, balanced accuracy, Cohen's kappa,
per-class N2/N3 precision/recall/F1 and the pooled confusion matrix, computed on exactly the
predictions and exactly the common scored support that the N2 and N3 replays use.  No model,
gate, deadline, admission, calibration or training is touched.  See
R8_stage_agreement_protocol.md, whose digest is recorded in the output.

Aggregate-only: no recording identifier, per-participant row, signal or checkpoint is written.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'R8_stage_agreement_protocol.md'
S5 = 'Supplementary_File_S5_Replay.zip'
S6 = 'Supplementary_File_S6_N2_budget.zip'
S5_FILE_PIN = '8a7f20f727ae19b5b12ecc650477833abf9bbc0dc9956de003d44cebd6c98773'
S6_FILE_PIN = '1830d6cd22db35f85889f9c2922827dae69dd07fa49a0b90d71b424ca03d7fc1'
PRIMITIVE_PIN = '6556d1d82daeeec35598175c6b4b08eb1c67e160d8d75b958ada28e73fe1a944'
ORDERED_SCORER_PIN = 'a9c7a4e63de27a0e1358a79f1931644f2a5036a350b5108da2c9abd1fe1d212a'
RECORDER_PIN = '6ccf2dbd33a969cc34701d39b15fa52f976ce0811e30004c8666f63cf97d2b8b'
REPORTS = {
    'N2_budget_extension_results.json': '6be249322aaeae97b81eca0d4750fdf4ef6ac5f9bfc0b392682b866a83a37b0b',
    'external/N2_external_results.json': 'cf72af1694e6302e2f65741e551b5e89cdbd1269d2f52e6cd2cc3c81e212bd2e',
}
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
N2, N3 = 2, 3
EPOCH_S = 30
PER_CLASS = (('W', 0), ('N1', 1), ('N2', N2), ('N3', N3), ('REM', 4))
PRIMARY, SENSITIVITY, PHASE = 'scored_edge_epochs', 'all_supported_epochs', 'phase_diagnostic_15s'
SAMPLES = (PRIMARY, SENSITIVITY)
METRICS = ('accuracy_pct', 'macro_f1_pct', 'balanced_accuracy_pct', 'cohen_kappa',
           'n2_recall_pct', 'n2_precision_pct', 'n2_f1_pct', 'n3_recall_pct', 'n3_precision_pct',
           'n3_f1_pct', 'w_f1_pct', 'n1_f1_pct', 'rem_f1_pct')
RATER = 'human_rater_pair_R2_scored_against_R1'
# Quoted from CMPB/核验/R6/N3_timed_case.json (cohorts.*.entries); constants, not read at run time.
N3_CHANGE_ANCHORS = {'mgh': 311, 'isruc_r1': 1021, 'isruc_r2': 701}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8', newline='\n') as dst:
        json.dump(data, dst, indent=2, sort_keys=True, allow_nan=False)
        dst.write('\n')
    print(f'{Path(path).name} SHA-256 {digest(path)}', flush=True)


# ---------------------------------------------------------------------------- sealed inputs


def sealed_toolkit(supplements, scratch):
    """Unpack, pin and import the same sealed scorer the N2/N3 replays used."""
    supplements = Path(supplements)
    require(digest(supplements / S5) == S5_FILE_PIN, f'{S5} is not the sealed S5 archive')
    require(digest(supplements / S6) == S6_FILE_PIN, f'{S6} is not the sealed S6 archive')

    def member(archive, name, pin):
        raw = archive.read(name)
        require(sha256(raw).hexdigest() == pin, f'SHA-256 mismatch: {name}')
        return raw

    with ZipFile(supplements / S6) as archive:
        mgh = json.loads(member(archive, 'N2_budget_extension_results.json',
                                REPORTS['N2_budget_extension_results.json']))
        ext = json.loads(member(archive, 'external/N2_external_results.json',
                                REPORTS['external/N2_external_results.json']))
        gates = json.loads(member(archive, 'N2_budget_extension_frozen.json', mgh['frozen_sha256']))
        anchor = json.loads(member(archive, 'N2_budget_frozen.json', gates['legacy_frozen_sha256']))
        local = json.loads(member(archive, 'external/N2_external_frozen.json', ext['isruc_frozen_sha256']))
        counted = json.loads(member(archive, 'N2_budget_results.json', mgh['anchor_result_sha256']))
        require(ext['mgh_gates_sha256'] == local['mgh_gates_sha256'] == mgh['frozen_sha256'],
                'Same MGH freeze in both external reports')
        require(gates['choices']['6'] == anchor['choices'], 'Original 6/h gates')
        require(mgh['n2_entries'] == counted['n2_entries'] and
                mgh['scored_edge_hours'] == counted['scored_edge_hours'], 'Same anchored MGH counts')
        for name, pin in (('score_n2_budget.py', gates['legacy_scorer_sha256']),
                          ('N2_budget_protocol.md', anchor['protocol_sha256']),
                          ('external/score_external.py', ext['scorer_sha256']),
                          ('external/N2_external_protocol.md', ext['protocol_sha256']),
                          ('external/record_external.py', RECORDER_PIN)):
            path = Path(scratch) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(member(archive, name, pin))
    with ZipFile(supplements / S5) as archive:
        for name, pin in (('score_ordered_transitions.py', ORDERED_SCORER_PIN),
                          ('sit_bspc_stage_at_delivery.py', PRIMITIVE_PIN)):
            path = Path(scratch) / 'scripts' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(member(archive, 'scripts/' + name, pin))
    sys.path[:0] = [str(scratch), str(Path(scratch) / 'external')]
    base = import_module('score_n2_budget')
    external = import_module('score_external')
    require(digest(base.__file__) == gates['legacy_scorer_sha256'], 'Same sealed budget scorer')
    require(digest(external.__file__) == ext['scorer_sha256'], 'Same sealed external scorer')
    require(base.BOOTSTRAP_SEED == mgh['bootstrap_seed'] == ext['bootstrap_seed'] and
            base.BOOTSTRAP_DRAWS == mgh['bootstrap_draws'] == ext['bootstrap_draws'],
            'Same frozen bootstrap design')
    return base, external, mgh, ext, gates, counted


def mgh_partners(folder, pin, base):
    """24-PSG MGH timed verification bank, validated by the sealed loader."""
    seal = base.read_json(Path(folder) / 'sealed.json', pin)
    names = seal['selected']
    require(len(names) == len(set(names)) == 24 and set(names) == set(seal['traces']),
            'Exact MGH timed verification roster')
    require(seal['seed'] == 20261215 and 'CNN_near_20261215' in seal['weights'], 'Same frozen fit')
    return seal, [base.load_pair(folder, name, seal['traces'][name], verification=True) for name in names]


def isruc_traces(folder, pin, external):
    """97-PSG ISRUC-I timed transfer bank, validated by the sealed external loader."""
    seal = external.read_seal(Path(folder), pin, 'isruc')
    names = seal['selected']
    return seal, {name: external.load_trace(Path(folder), name, seal) for name in names}


def reference_pairs(traces, external, seal, label):
    index = seal['reference_names'].index(label)
    return [external.pair(traces[name], index) for name in seal['selected']]


# -------------------------------------------------------------- epoch sample and label join


def sample_rows(axis, mode):
    """Deduplicated 30-s epoch rows of the native grid for one support definition."""
    axis = np.asarray(axis, dtype=np.int64)
    require(axis.ndim == 1 and len(axis) > 0 and np.all(np.diff(axis) > 0),
            'Epoch indices must be a nonempty strictly increasing vector')
    if mode == PRIMARY:
        return np.flatnonzero(np.diff(axis) == 1) + 1
    require(mode == SENSITIVITY, f'Unknown sample {mode}')
    return np.arange(len(axis))


def recount(axis, reference, prediction):
    """Independent chronological walk; reuses no vectorised mask from the primary path."""
    axis, reference, prediction = (np.asarray(v, dtype=np.int64) for v in (axis, reference, prediction))
    require(axis.shape == reference.shape == prediction.shape, 'Recount vectors must align')
    edges, changes, rows = 0, [0] * len(STAGES), []
    previous = None
    for position in range(len(axis)):
        if previous is not None and axis[position] == previous + 1:
            edges += 1
            rows.append(position)
            if reference[position - 1] != reference[position]:
                changes[int(reference[position])] += 1
        previous = axis[position]
    return edges, changes, np.asarray(rows, dtype=np.int64)


def check_stream(coarse, fine):
    """Verify end labelling, support boundaries, the 15-s identity and the label join."""
    axis = np.asarray(coarse.axis, dtype=np.int64)
    ends = np.asarray(coarse.ends, dtype=np.int64)
    require(np.array_equal(ends, (axis + 1) * coarse.step), 'Calls must end-label their epoch')
    require(np.all((0 <= coarse.reference) & (coarse.reference < len(STAGES))) and
            np.all((0 <= coarse.calls) & (coarse.calls < len(STAGES))), 'Stage codes must be 0..4')
    rows = sample_rows(axis, PRIMARY)
    edges, _, naive = recount(axis, coarse.reference, coarse.calls)
    require(edges == len(rows) and np.array_equal(naive, rows), 'Independent edge recount must agree')
    require(np.all(axis[rows] == axis[rows - 1] + 1), 'Scored rows must follow their predecessor epoch')
    require(np.all(np.diff(ends[rows]) > 0), 'Scored cutoffs must be increasing')
    fine_axis = np.asarray(fine.axis, dtype=np.int64)
    odd = fine_axis % 2 == 1
    require(np.array_equal(axis, fine_axis[odd] // 2), 'Coarse grid must be the second 15-s half')
    require(np.array_equal(np.asarray(coarse.calls), np.asarray(fine.calls)[odd]) and
            np.array_equal(np.asarray(coarse.reference), np.asarray(fine.reference)[odd]),
            'Coarse call and reference must be the same physical call and annotation')
    require(np.array_equal(ends, np.asarray(fine.ends)[odd]), 'Coarse cutoff must be a 15-s cutoff')
    halves = np.flatnonzero((np.diff(fine_axis) == 1) & (fine_axis[:-1] % 2 == 0))
    require(np.array_equal(np.asarray(fine.reference)[halves], np.asarray(fine.reference)[halves + 1]),
            'A 30-s annotation must be constant across its two 15-s halves')
    return edges, int(halves.size)


def confusion(reference, prediction):
    reference = np.asarray(reference, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    require(reference.shape == prediction.shape, 'Reference and prediction must align')
    out = np.zeros((len(STAGES), len(STAGES)), dtype=np.int64)
    np.add.at(out, (reference, prediction), 1)
    return out


def rows_of(coarse, mode):
    rows = sample_rows(coarse.axis, mode)
    return rows, np.asarray(coarse.reference)[rows], np.asarray(coarse.calls)[rows]


def stacked(pairs, mode):
    """One 5x5 matrix per PSG for the frozen calls against the frozen reference."""
    return np.stack([confusion(*rows_of(coarse, mode)[1:]) for coarse, _ in pairs])


def stacked_phase(pairs, mode):
    out = []
    for _, fine in pairs:
        rows = sample_rows(fine.axis, mode)
        out.append(confusion(np.asarray(fine.reference)[rows], np.asarray(fine.calls)[rows]))
    return np.stack(out)


def stacked_rater(first, second, mode):
    """R1 as reference and R2 as the compared label, on the identical rows."""
    out = []
    for (coarse, _), (other, _) in zip(first, second):
        rows = sample_rows(coarse.axis, mode)
        require(np.array_equal(coarse.axis, other.axis), 'Both references must share the grid')
        out.append(confusion(np.asarray(coarse.reference)[rows], np.asarray(other.reference)[rows]))
    return np.stack(out)


# ------------------------------------------------------------------------------- metrics


def single(conf):
    """One 5x5 matrix to conventional staging metrics under the protocol's conventions."""
    conf = np.asarray(conf, dtype=np.int64)
    require(conf.shape == (len(STAGES), len(STAGES)), 'A 5x5 confusion matrix is required')
    rows, cols = conf.sum(axis=1), conf.sum(axis=0)
    total, hit = int(conf.sum()), int(np.diag(conf).sum())
    recall, precision, f1 = [], [], []
    for stage in range(len(STAGES)):
        supported = bool(rows[stage])
        recall.append(float(conf[stage, stage]) / float(rows[stage]) if supported else None)
        if cols[stage]:
            precision.append(float(conf[stage, stage]) / float(cols[stage]))
        else:
            precision.append(0.0 if supported else None)
        if not supported:
            f1.append(None)
        elif precision[stage] + recall[stage] > 0:
            f1.append(2 * precision[stage] * recall[stage] / (precision[stage] + recall[stage]))
        else:
            f1.append(0.0)
    present = [stage for stage in range(len(STAGES)) if rows[stage]]
    kappa = None
    if total:
        expected = float(np.dot(rows, cols)) / float(total) ** 2
        if expected < 1.0:
            kappa = (hit / total - expected) / (1.0 - expected)
    return dict(rows=int(total), hit=int(hit),
                support=[int(v) for v in rows], predicted=[int(v) for v in cols],
                accuracy_pct=100.0 * hit / total if total else None,
                macro_f1_pct=100.0 * float(np.mean([f1[s] for s in present])) if present else None,
                balanced_accuracy_pct=(100.0 * float(np.mean([recall[s] for s in present]))
                                       if present else None),
                cohen_kappa=kappa,
                recall_pct=[None if v is None else 100.0 * v for v in recall],
                precision_pct=[None if v is None else 100.0 * v for v in precision],
                f1_pct=[None if v is None else 100.0 * v for v in f1],
                matrix=conf.tolist())


def named(result):
    out = {f'{name.lower()}_{kind}_pct': result[f'{kind}_pct'][index]
           for name, index in PER_CLASS for kind in ('recall', 'precision', 'f1')}
    out.update({key: result[key] for key in ('accuracy_pct', 'macro_f1_pct',
                                             'balanced_accuracy_pct', 'cohen_kappa')})
    return out


def interval(values, draws):
    """PSG-macro mean with the frozen paired participant percentile interval."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).any():
        return None
    resampled = values[draws]
    keep = np.isfinite(resampled).any(axis=1)
    if not keep.any():
        return None
    low, high = np.percentile(np.nanmean(resampled[keep], axis=1), (2.5, 97.5))
    return dict(mean=float(np.nanmean(values)), low=float(low), high=float(high),
                supported_psgs=int(np.isfinite(values).sum()))


def summarize(matrices, draws):
    """PSG-macro estimators with intervals plus the pooled matrix and its point estimates."""
    matrices = np.asarray(matrices, dtype=np.int64)
    require(matrices.ndim == 3 and matrices.shape[1:] == (len(STAGES), len(STAGES)),
            'Expect one 5x5 matrix per PSG')
    rows = [named(single(matrix)) for matrix in matrices]
    pooled = single(matrices.sum(axis=0))
    block = dict(psgs=int(len(matrices)), rows=int(pooled['rows']), hit=int(pooled['hit']),
                 psgs_with_rows=int(sum(1 for matrix in matrices if matrix.sum() > 0)),
                 kappa_defined_psgs=int(sum(1 for row in rows if row['cohen_kappa'] is not None)),
                 psg_macro={}, pooled=named(pooled),
                 pooled_matrix=pooled['matrix'], pooled_support=pooled['support'],
                 pooled_predicted=pooled['predicted'], pooled_recall_pct=pooled['recall_pct'],
                 pooled_precision_pct=pooled['precision_pct'], pooled_f1_pct=pooled['f1_pct'])
    for metric in METRICS:
        block['psg_macro'][metric] = interval(
            [np.nan if row[metric] is None else row[metric] for row in rows], draws)
    require(sum(block['pooled_support']) == block['rows'] == sum(block['pooled_predicted']),
            'Pooled confusion matrix must conserve counts')
    return block


# ------------------------------------------------------------------------------- cohorts


def count_anchors(pairs):
    """Independent recount of scored edges, epochs and per-stage reference changes."""
    changes, edges, epochs = [0] * len(STAGES), 0, 0
    for coarse, _ in pairs:
        found, per_stage, _ = recount(coarse.axis, coarse.reference, coarse.calls)
        edges += found
        epochs += len(np.asarray(coarse.axis))
        changes = [a + b for a, b in zip(changes, per_stage)]
    return edges, epochs, changes


def cohort(pairs, draws, anchors, reference_label, extras=()):
    require(len(pairs) == anchors['psgs'], 'Exact cohort roster size')
    halves = 0
    for coarse, fine in pairs:
        halves += check_stream(coarse, fine)[1]
    edges, epochs, changes = count_anchors(pairs)
    require(edges == anchors['edge_epochs'],
            f'Scored edge epochs must equal the anchored exposure ({anchors["edge_epochs"]})')
    require(epochs == anchors['supported_epochs'], 'Supported epoch count must match the archive')
    require(changes[N2] == anchors['n2'], 'Recount must reproduce the sealed N2 entry count')
    require(changes[N3] == anchors['n3'], 'Recount must reproduce the sealed N3 entry count')
    require(sum(changes) == anchors['all'], 'Recount must reproduce the sealed all-stage entry count')
    block = dict(reference_label=reference_label, psgs=len(pairs), unit='30-s epoch',
                 edge_epochs=edges, supported_epochs=epochs, half_epochs_checked=halves,
                 reference_changes=dict(all=sum(changes),
                                        **{STAGES[s]: changes[s] for s in range(len(STAGES))}),
                 anchors=dict(anchors),
                 checks='independent recount, end labelling, support boundaries, label join, '
                        'half-epoch annotation consistency, pooled count conservation')
    block['primary'] = summarize(stacked(pairs, PRIMARY), draws)
    block['sensitivity'] = summarize(stacked(pairs, SENSITIVITY), draws)
    require(block['primary']['rows'] == edges and block['sensitivity']['rows'] == epochs,
            'Row counts must equal the independently recounted support')
    block[PHASE] = summarize(stacked_phase(pairs, PRIMARY), draws)
    block[PHASE]['note'] = ('half-step phase diagnostic on the 15-s call grid; the reference is constant '
                            'within each 30-s epoch, so these rows are not independent epochs and the '
                            '30-s denominator is not doubled')
    for label, matrices, note in extras:
        block[label] = summarize(matrices, draws)
        block[label]['note'] = note
    return block


def blocks_of(block):
    for key in ('primary', 'sensitivity', PHASE, RATER):
        if key in block:
            yield key, block[key]


def run(args, scratch):
    base, external, mgh, ext, gates, counted = sealed_toolkit(args.supplements, scratch)
    report = dict(
        analysis='conventional five-stage epoch agreement on the frozen replay banks; aggregate only; '
                 'no model, gate, deadline, admission or calibration change',
        protocol_sha256=digest(PROTOCOL), implementation_sha256=digest(Path(__file__)),
        stages=list(STAGES), metric_order=list(METRICS), samples=list(SAMPLES),
        definition=dict(prediction='the call issued at the ending cutoff of its own 30-s epoch',
                        reference='the human annotation of the same 30-s epoch',
                        rows='deduplicated 30-s epochs on the native grid within consecutive support',
                        primary='scored_edge_epochs: epochs that carry an emittable boundary, equal '
                                'to the replay exposure (scored edge hours x 3600 / 30)',
                        secondary='all_supported_epochs: adds the first epoch of each supported block'),
        bootstrap=dict(draws=base.BOOTSTRAP_DRAWS, seed=base.BOOTSTRAP_SEED, unit='participant',
                       interval='pointwise 2.5 and 97.5 percentiles', exploratory=True),
        input_seals=dict(S5_sha256=S5_FILE_PIN, S6_sha256=S6_FILE_PIN,
                         mgh_trace_sha256=mgh['verification_trace_sha256'],
                         isruc_trace_sha256=ext['isruc_trace_sha256'],
                         weights_sha256=gates['weights_sha256'],
                         gate_choices_sha256=mgh['frozen_sha256'],
                         scorer_sha256=gates['legacy_scorer_sha256'],
                         external_scorer_sha256=ext['scorer_sha256']),
        anchors_source='sealed S6 reports (MGH and ISRUC-I entry counts and exposure) and '
                       'R6 N3_timed_case.json cohort entry counts',
        cohorts={})

    if args.bank in ('all', 'mgh'):
        seal, pairs = mgh_partners(args.mgh_traces, mgh['verification_trace_sha256'], base)
        draws = np.random.default_rng(base.BOOTSTRAP_SEED).integers(
            len(seal['selected']), size=(base.BOOTSTRAP_DRAWS, len(seal['selected'])))
        anchors = dict(psgs=int(mgh['verification_psgs']),
                       edge_epochs=int(round(counted['scored_edge_hours'] * 3600 / EPOCH_S)),
                       supported_epochs=sum(len(np.asarray(p[0].axis)) for p in pairs),
                       all=int(counted['all_entries']), n2=int(counted['n2_entries']),
                       n3=N3_CHANGE_ANCHORS['mgh'])
        report['cohorts']['mgh'] = cohort(pairs, draws, anchors, 'reference')
    if args.bank in ('all', 'isruc'):
        seal, traces = isruc_traces(args.isruc_traces, ext['isruc_trace_sha256'], external)
        people, draws = external.bootstrap(seal['selected'], seal)
        require(people == len(seal['selected']) == 97,
                'One recording per participant in the external comparison')
        pairs = {label: reference_pairs(traces, external, seal, label) for label in ('R1', 'R2')}
        for first, second in zip(pairs['R1'], pairs['R2']):
            require(np.array_equal(np.asarray(first[0].axis), np.asarray(second[0].axis)),
                    'Both references score the same physical grid')
        rater = stacked_rater(pairs['R1'], pairs['R2'], PRIMARY)
        for label, key in (('R1', 'isruc_r1'), ('R2', 'isruc_r2')):
            group = ext['evaluation_sets']['isruc_mgh_transfer']
            counts = group['refs'][label]['counts']
            anchors = dict(psgs=int(group['n_psgs']),
                           edge_epochs=int(round(float(counts['exposure_h']) * 3600 / EPOCH_S)),
                           supported_epochs=sum(len(np.asarray(p[0].axis)) for p in pairs[label]),
                           all=int(counts['all_stage_entries']),
                           n2=int(counts['n2_entries']), n3=N3_CHANGE_ANCHORS[key])
            extras = ()
            if label == 'R1':
                extras = ((RATER, rater,
                           'descriptive human reference on the identical sample, scored as R2 against '
                           'R1. Only accuracy and Cohen kappa are symmetric under swapping reference and '
                           'compared label; balanced accuracy averages row recalls over reference-supported '
                           'classes and macro-F1 averages per-class F1 (which mixes row recall with column '
                           'precision), so both depend on the direction and on which support sets enter the '
                           'average. Read this row as R2-against-R1 only.'),)
            report['cohorts'][key] = cohort(pairs[label], draws, anchors, label, extras=extras)
        first = report['cohorts']['isruc_r1']['primary']
        second = report['cohorts']['isruc_r2']['primary']
        pooled_rater = np.asarray(rater).sum(axis=0)
        require(first['pooled_predicted'] == second['pooled_predicted'],
                'One model, one row set: both references must see identical prediction counts')
        require(first['pooled_support'] == pooled_rater.sum(axis=1).tolist() and
                second['pooled_support'] == pooled_rater.sum(axis=0).tolist(),
                'Each reference support must equal its margin of the R1-by-R2 rater matrix')
        report['cross_reference_checks'] = dict(
            checks='both ISRUC-I references score the same rows with one model',
            identical_prediction_counts=True, r1_support_equals_rater_rows=True,
            r2_support_equals_rater_columns=True)
        del pairs, traces
    for name, block in report['cohorts'].items():
        print(f'{name}: {block["psgs"]} PSGs, {block["edge_epochs"]} scored 30-s epochs, '
              f'{block[PHASE]["rows"]} half-step diagnostic rows, checks passed', flush=True)
    return report


# -------------------------------------------------------------------------------- outputs


def write_tables(directory, report):
    long_rows, matrix_rows, class_rows = [], [], []
    for name, block in report['cohorts'].items():
        for sample, part in blocks_of(block):
            for metric in METRICS:
                macro = part['psg_macro'][metric]
                long_rows.append(dict(cohort=name, reference=block['reference_label'], block=sample,
                                      unit='psg_macro', metric=metric, rows=part['rows'],
                                      estimate=None if macro is None else round(macro['mean'], 6),
                                      low=None if macro is None else round(macro['low'], 6),
                                      high=None if macro is None else round(macro['high'], 6),
                                      supported_psgs=None if macro is None else macro['supported_psgs']))
                pooled = part['pooled'][metric]
                long_rows.append(dict(cohort=name, reference=block['reference_label'], block=sample,
                                      unit='pooled', metric=metric, rows=part['rows'],
                                      estimate=None if pooled is None else round(pooled, 6),
                                      low=None, high=None, supported_psgs=part['psgs_with_rows']))
            for stage, row in zip(STAGES, part['pooled_matrix']):
                matrix_rows.append(dict(cohort=name, reference=block['reference_label'], block=sample,
                                        reference_stage=stage, **{pred: int(value) for pred, value
                                                                  in zip(STAGES, row)},
                                        row_total=int(sum(row))))
            for stage, index in PER_CLASS:
                class_rows.append(dict(cohort=name, reference=block['reference_label'], block=sample,
                                       stage=stage, support=part['pooled_support'][index],
                                       predicted=part['pooled_predicted'][index],
                                       recall_pct=part['pooled_recall_pct'][index],
                                       precision_pct=part['pooled_precision_pct'][index],
                                       f1_pct=part['pooled_f1_pct'][index]))
    write_csv(Path(directory) / 'R8_stage_agreement.csv', long_rows)
    write_csv(Path(directory) / 'R8_pooled_confusion.csv', matrix_rows)
    write_csv(Path(directory) / 'R8_per_class.csv', class_rows)


def write_csv(path, rows):
    with Path(path).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{Path(path).name} SHA-256 {digest(path)}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--supplements', required=True, type=Path,
                        help='directory holding the sealed S5 and S6 archives')
    parser.add_argument('--bank', default='all', choices=('all', 'mgh', 'isruc'),
                        help='authorized bank alias: all, mgh (24 timed PSG) or isruc (97 timed PSG)')
    parser.add_argument('--mgh-traces', type=Path, help='sealed MGH timed verification bank directory')
    parser.add_argument('--isruc-traces', type=Path, help='sealed ISRUC-I timed transfer bank directory')
    parser.add_argument('--out', required=True, type=Path, help='new directory for the aggregate outputs')
    args = parser.parse_args()
    try:
        if args.bank in ('all', 'mgh') and args.mgh_traces is None:
            raise ValueError('--mgh-traces is required for the MGH bank')
        if args.bank in ('all', 'isruc') and args.isruc_traces is None:
            raise ValueError('--isruc-traces is required for the ISRUC-I bank')
        require(not args.out.exists(), 'Choose a new output directory')
        with TemporaryDirectory(prefix='cmpb-r8-') as name:
            report = run(args, Path(name))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / 'R8_stage_agreement.json', report)
    write_tables(args.out, report)
    for name, block in report['cohorts'].items():
        primary = block['primary']
        print(f'{name} {block["reference_label"]}: rows {primary["rows"]}, '
              f'acc {fmt(primary["psg_macro"]["accuracy_pct"])} %, '
              f'macro-F1 {fmt(primary["psg_macro"]["macro_f1_pct"])} %, '
              f'BA {fmt(primary["psg_macro"]["balanced_accuracy_pct"])} %, '
              f'kappa {fmt(primary["psg_macro"]["cohen_kappa"])}', flush=True)


def fmt(item):
    return 'n/a' if item is None else f'{item["mean"]:.2f} [{item["low"]:.2f}, {item["high"]:.2f}]'


if __name__ == '__main__':
    main()
