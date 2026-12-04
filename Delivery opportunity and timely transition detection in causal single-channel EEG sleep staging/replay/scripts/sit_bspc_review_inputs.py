"""Read authenticated original-grid EEG calls and references for the BSPC revision."""
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_counts as mgh
from scripts import sit_bspc_round6_counts as references
from scripts import sit_bspc_round6_score as original
from scripts import sit_bspc_round7_counts as pins
from scripts import sit_bspc_round8_core as timing
from scripts.sit_bspc_round4_counts import R3

io = timing.io
ROLES = timing.ROLES
PANELS = {'discovery': ('MGH initial',), 'holdout': ('MGH verification',),
          'isruc': ('ISRUC-I R1', 'ISRUC-I R2')}


class OriginalGrid:
    def __init__(self, evidence, role, raw):
        self.role = role
        self.raw = raw
        self.isruc = role == 'isruc'
        self.folder = evidence/'round6'/('predictions_isruc_final' if self.isruc else f'predictions/{role}')
        self.prediction = io.json_checked(self.folder/'sealed.json', timing.R6_PRED[role])
        timing.r6.verify(self.prediction)
        self.issued, self.counts = original.load(evidence/'round6/counts', role, pins.ROUND6_COUNTS[role])
        io.require(self.issued['prediction_sha256'] == timing.R6_PRED[role] and
                   self.prediction['role'] == role and
                   self.prediction['target_reference_reads'] == self.prediction['target_optimization_updates'] == 0,
                   'Same frozen calls and scoring receipt')
        self.names = self.issued['scored']
        if not self.isruc:
            self.release = io.json_checked(evidence/'round3'/role/'sealed.json', R3[role])
            io.require(self.prediction['original_sha256'] == R3[role], 'Original MGH receipt')
            _, self.checksums, _, _ = io.catalog(self.raw)
        for name in self.names:
            io.require(io.file_sha(self.folder/f'{name}.npz') == self.prediction['rows'][name]['sha256'],
                       f'{role}: authenticated original waveform calls')

    def calls(self, name):
        row = self.prediction['rows'][name]
        axis, wave, _, _ = references.load_row(self.folder/f'{name}.npz', row, self.isruc)
        return axis.astype(np.int64, copy=False), wave

    def refs(self, name):
        if self.isruc:
            labels, audit = references.paired_isruc(self.raw, name, self.prediction['rows'][name])
        else:
            head, _, stage, wfdb = io.keys(name)
            for key in (head, stage, wfdb):
                io.require((self.raw/key).is_file(), 'Local signed MGH reference inputs required')
            label, audit = mgh.get_labels(self.raw, name, self.release['rows'][name], self.checksums)
            labels = label[None]
        io.require(labels is not None and all(self.issued['rows'][name][key] == value for key, value in audit.items()),
                   f'{self.role}: same reference bytes and physical clock')
        return labels

    def waveforms(self, name):
        if self.isruc:
            from scripts import sit_bspc_round2_prepare_portable as edf
            from scripts import sit_bspc_round6_predict as replay

            audit, ids, axis, waves = replay.read_wave(self.raw, name, edf.load_waveform_methods())
            row = self.prediction['rows'][name]
            io.require(ids is not None and all(row[key] == value for key, value in audit.items()),
                       'Same signed ISRUC-I waveform and admission')
            return axis, ids, waves

        head, mat, _, _ = io.keys(name)
        stamp = self.release['rows'][name]
        io.require((self.raw/head).is_file() and (self.raw/mat).is_file(), 'Local signed MGH waveform required')
        header = io.read_header(io.signed_object(self.raw, head, self.checksums[head]), name)
        io.require(header == stamp['header'], 'Same MGH lead, gain, baseline and clock')
        length = 24+2*header['width']*header['n_samples']
        path = io.signed_object(self.raw, mat, self.checksums[mat], length)
        waves, ids = io.waveform_grid(io.decode_signal(path, header), header['gain'], header['baseline'])
        return timing.r6.grids.grid(ids, timing.r6.grids.COMMON_LAGS), ids, waves


def configure_args(parser):
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--mgh-initial', type=Path, required=True)
    parser.add_argument('--mgh-verification', type=Path, required=True)
    parser.add_argument('--isruc', type=Path, required=True)


def open_grid(args, role):
    raw = {'discovery': args.mgh_initial, 'holdout': args.mgh_verification, 'isruc': args.isruc}[role]
    return OriginalGrid(args.evidence, role, raw)
