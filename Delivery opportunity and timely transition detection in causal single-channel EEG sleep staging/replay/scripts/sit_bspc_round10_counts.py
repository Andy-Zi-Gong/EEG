"""Evaluate every policy against the existing authenticated reference panels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round8_counts as count8
from scripts import sit_bspc_round8_score as score8
from scripts import sit_bspc_round9_stages as stage9
from scripts import sit_bspc_round10_core as c

io = c.io
R4_PRED = dict(discovery='63fb27ec6fa4505d759782d075570ebca79251fb8174e5b472cbbbca8ce1d691',
               holdout='4901f2872211af473c12c8e511a9ed7c4284260457d115ad945db4ce5d39c689')


def load_payload(root, name, stamp):
    path = root/f'{name}.npz'
    io.require(io.file_sha(path) == stamp['rows'][name]['sha256'], f'Authenticated {name} at {root}')
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


class Cohort:
    def __init__(self, args):
        self.role = role = args.role
        self.raw = args.raw
        self.isruc = role == 'isruc'
        evidence = args.evidence
        self.r6 = evidence/'round6'/('predictions_isruc_final' if self.isruc else f'predictions/{role}')
        self.r7 = evidence/'round7/predictions'/role
        self.r8 = evidence/'round8/predictions'/role
        self.wave = io.json_checked(self.r6/'sealed.json', c.previous.R6_PRED[role])
        c.r6.verify(self.wave)
        self.shared = io.json_checked(self.r7/'sealed.json', c.previous.R7_PRED[role])
        c.r7.verify(self.shared)
        self.signed, self.prior = score8.load(evidence/'round8/counts', role, stage9.R8_COUNTS[role])
        self.issued = io.json_checked(self.r8/'sealed.json', self.signed['prediction_sha256'])
        c.previous.verify(self.issued)
        self.annotations = io.json_checked(evidence/'round6/counts'/f'{role}.json', self.signed['original_counts_sha256'])
        self.names = self.signed['scored']
        io.require(self.names == self.annotations['scored'] and self.issued['role'] == role, 'Same scored subjects and role')
        if self.isruc:
            self.cells = args.isruc_prediction
            self.cells_pin = args.isruc_sha256
            io.require(self.cells is not None and self.cells_pin is not None, 'ISRUC prediction seal required')
            self.cell = io.json_checked(self.cells/'sealed.json', self.cells_pin)
            io.require(self.cell['original_sha256'] == c.previous.R6_PRED[role] and self.cell['protocol_sha256'] == c.PIN and
                       self.cell['target_reference_reads'] == 0, 'New predictions retain the waveform binding')
        else:
            self.cells = evidence/'round3'/role
            self.cells_pin = count8.mgh_pins[role]
            self.cell = io.json_checked(self.cells/'sealed.json', self.cells_pin)
            self.attention = evidence/'round4/predictions'/role
            self.spectral = io.json_checked(self.attention/'sealed.json', R4_PRED[role])
            _, self.checksums, _, _ = io.catalog(self.raw, fetch=True)

    def one(self, name, architecture=False):
        if self.isruc:
            references, audit = count8.r6counts.paired_isruc(self.raw, name, self.wave['rows'][name])
            data = load_payload(self.cells, name, self.cell)
        else:
            row = self.cell['rows'][name]
            reference, audit = count8.mgh.get_labels(self.raw, name, row, self.checksums)
            references = reference[None, :]
            data = count8.mgh.load_row(self.cells, name, row)
        io.require(references is not None and all(self.annotations['rows'][name][k] == v for k, v in audit.items()),
                   'Same annotation bytes and admission as the original scored bank')
        ids, p = data['ids'], data['probability']
        logit_bank = load_payload(self.r8, name, self.issued)
        history_bank = load_payload(self.r7, name, self.shared)
        axis, logits = logit_bank['axis'], logit_bank['scores']
        np.testing.assert_array_equal(history_bank['axis'], axis)
        np.testing.assert_array_equal(history_bank['ids'], ids)
        np.testing.assert_array_equal(history_bank['logits'][list(c.r7.PAIR)], logits[2:])
        np.testing.assert_array_equal(c.centered_log(p[:, np.searchsorted(ids, axis)]), logits[0])
        for layout, history in zip(c.r7.LAYOUTS, history_bank['historical']):
            np.testing.assert_array_equal(c.slots(ids, axis, p, layout)[..., :2, :].mean(axis=-2, dtype=np.float32), history)
        if not architecture:
            return references, ids, axis, p, logits
        wave = load_payload(self.r6, name, self.wave)
        within = np.searchsorted(wave['axis'], axis)
        np.testing.assert_array_equal(wave['axis'][within], axis)
        if self.isruc:
            np.testing.assert_array_equal(data['axis'], axis)
            gru, attention = data['gru'], data['attention']
        else:
            spectral = load_payload(self.attention, name, self.spectral)
            np.testing.assert_array_equal(spectral['axis'], axis)
            np.testing.assert_array_equal(data['axis'], wave['axis'])
            gru, attention = data['hmc_gru'][..., within], spectral['predictions'][[8, 9]]
        calls = np.stack((wave['wave'][..., within], gru, attention))
        io.require(calls.shape == (len(c.ARCHITECTURES), 2, len(c.r5.SEEDS), len(axis)) and
                   calls.dtype == np.uint8 and (calls < 5).all(), 'Verified architecture predictions')
        return references, ids, axis, p, logits, calls, wave['axis'], wave['wave']


def count_subject(cohort, item):
    index, name = item
    references, ids, axis, probability, logits = cohort.one(name)
    contexts = [c.count_context(axis, ref) for ref in references]
    by_arm = {arm: [] for arm in c.ARMS}
    for arm, calls in c.policy_batches(ids, axis, probability, logits):
        entry = np.stack([c.counts(ctx, calls) for ctx in contexts])
        io.require(entry.max(initial=0) <= np.iinfo(np.uint16).max, 'Counts fit unsigned 16-bit bank')
        by_arm[arm].append(entry.astype(np.uint16))
    values = {arm: np.concatenate(batches, axis=1) for arm, batches in by_arm.items()}
    for j, arm in enumerate(c.previous.ARMS):
        orig = values[arm][:, c.ranges(arm, 'legacy')]
        np.testing.assert_array_equal(orig[..., :6], cohort.prior['frontier'][index, :, j])
        np.testing.assert_array_equal(orig[:, 0, :, 6:], np.diagonal(cohort.prior['classes'][index, :, j], axis1=-2, axis2=-1))
    values['stage_support'] = np.stack([ctx[-1] for ctx in contexts])
    return values


def cli(parser):
    parser.add_argument('--role', choices=c.ROLES, required=True)
    for flag in ('raw', 'evidence', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--isruc-prediction', type=Path)
    parser.add_argument('--isruc-sha256')
    parser.add_argument('--workers', type=int, default=4)


def audit(cohort):
    return dict(role=cohort.role, scored=cohort.names, waveform_seal_sha256=c.previous.R6_PRED[cohort.role],
                single_cell_seal_sha256=cohort.cells_pin, policy_counts_sha256=stage9.R8_COUNTS[cohort.role])


def run(args):
    binding = c.binding()
    cohort = Cohort(args)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out/cohort.role
    io.require(not dest.with_suffix('.json').exists() and not dest.with_suffix('.npz').exists(), 'New count outputs required')
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, values in enumerate(pool.map(lambda entry: count_subject(cohort, entry), enumerate(cohort.names)), 1):
            rows.append(values)
            if i % 32 == 0 or i == len(cohort.names):
                print(f'{cohort.role}: {i}/{len(cohort.names)} policy count rows', flush=True)
    bank = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    pin = io.npz_atomic(dest.with_suffix('.npz'), **bank)
    receipt = dict(binding, **audit(cohort), arms=list(c.ARMS), metrics=list(c.METRICS), bank_sha256=pin,
                   count_code_sha256=io.file_sha(Path(__file__)))
    print(cohort.role.upper()+'_POLICY_COUNTS_SHA256='+io.json_atomic(dest.with_suffix('.json'), receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    cli(parser)
    run(parser.parse_args())
