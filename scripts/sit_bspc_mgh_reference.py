"""Decode the official MGH stage exports on the waveform sample clock."""
from pathlib import Path

import h5py
import numpy as np
import wfdb

from scripts import sit_bspc_mgh_release as release


STAGE_DATASETS = ('wake', 'nonrem1', 'nonrem2', 'nonrem3', 'rem')
STAGE_AUXILIARY = {'W': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'R': 4, 'REM': 4, 'U': -1, '?': -1, 'UNDEFINED': -1}
MAT_CLOCK_SHIFT_SAMPLES = 1
require = release.require


def mask_axis(path, samples):
    """Read mutually exclusive stage masks at their native array indices."""
    axis = np.full(samples, -2, dtype=np.int8)
    with h5py.File(path, 'r') as source:
        stages = source['data']['sleep_stages']
        require(set(stages) == set(STAGE_DATASETS) | {'undefined'}, 'five known stage masks and an undefined mask')
        for code, name in enumerate((*STAGE_DATASETS, 'undefined')):
            values = stages[name]
            require(values.shape in ((samples,), (1, samples), (samples, 1)), 'stage vector uses the waveform sample clock')
            vector = values[...].reshape(-1)
            require(np.logical_or(vector == 0, vector == 1).all(), 'binary full-record stage mask')
            active = vector.astype(bool, copy=False)
            require(np.all(axis[active] == -2), 'stage masks never overlap')
            axis[active] = code if code < len(STAGE_DATASETS) else -1
    axis[axis == -2] = -1
    return axis


def companion_axis(path, samples):
    """Expand 0-based WFDB stage events on the annotated 30-s lattice."""
    ann = wfdb.rdann(str(path.with_suffix('')), 'arousal')
    require(ann.fs == 200 and len(ann.sample) == len(ann.aux_note), 'WFDB companion coordinate in 200-Hz samples')
    events = [(int(t), STAGE_AUXILIARY[note.strip().upper()]) for t, note in zip(ann.sample, ann.aux_note)
              if note.strip().upper() in STAGE_AUXILIARY]
    require(events and all(0 <= t < samples and t % release.CELLS == 0 for t, _ in events) and
            all(a[0] < b[0] for a, b in zip(events, events[1:])), 'ordered WFDB stage events on the 30-s lattice')
    axis = np.full(samples, -1, dtype=np.int8)
    ends = [t for t, _ in events[1:]] + [samples]
    for (start, code), end in zip(events, ends):
        axis[start:end] = code
    return axis, events[0][0], len(events)


def complete_labels(mask_path, companion_path, samples):
    """Align the two exports and require shared known labels over complete epochs."""
    mask = mask_axis(mask_path, samples)
    companion, first_onset, events = companion_axis(companion_path, samples)
    unaligned = int(np.count_nonzero(mask != companion))
    shift = MAT_CLOCK_SHIFT_SAMPLES
    aligned = np.empty_like(mask)
    aligned[:shift] = mask[0]
    aligned[shift:] = mask[:-shift]
    prefix = int(np.count_nonzero(aligned[:first_onset] != companion[:first_onset]))
    mismatch = int(np.count_nonzero(aligned[first_onset:] != companion[first_onset:]))
    require(mismatch == 0, f'annotation mismatch after the first WFDB stage in {mask_path.name}: {mismatch} samples')
    aligned[:first_onset] = -1
    frames = aligned[:samples-samples % release.CELLS].reshape(-1, release.CELLS)
    valid = (frames[:, 0] >= 0) & (frames == frames[:, :1]).all(axis=1)
    has_known = (frames >= 0).any(axis=1)
    labels = np.where(valid, frames[:, 0], -1).astype(np.int8)
    return labels, dict(fully_scored=int(valid.sum()), partly_scored=int((has_known & ~valid).sum()),
                        no_known_samples=int((~has_known).sum()), trailing_samples=samples % release.CELLS,
                        wfdb_stage_events=events, wfdb_compared_known=int(valid.sum()),
                        unaligned_disagreement_samples=unaligned, unknown_prefix_disagreement_samples=prefix,
                        post_onset_disagreement_samples=mismatch)


def decode_record(root: Path, record, checksums, header):
    _, _, mat, wf = release.keys(record)
    stage_path = release.signed_object(root, mat, checksums[mat])
    companion_path = release.signed_object(root, wf, checksums[wf])
    labels, audit = complete_labels(stage_path, companion_path, header['n_samples'])
    supported = np.flatnonzero(labels >= 0)
    return dict(ids=supported, y=labels[supported]), dict(audit, stage_sha256=checksums[mat], wfdb_sha256=checksums[wf])
