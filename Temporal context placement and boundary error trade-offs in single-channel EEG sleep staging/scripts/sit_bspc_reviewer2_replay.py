"""Replay the revision from released scoring companions and frozen predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts import sit_bspc_reviewer2_score as score
from scripts import sit_jbhi_hmc_release as hmc
from scripts import sleep_edf_epoch_align as edf


mgh, primary, require = score.mgh, score.primary, score.require
HMC_POPULATION = 'ce6bee24031e2520fd713fd9d4fc3e2b3688dfc54922d9e9586215fe5c6a0955'
HMC_CLOCK = '7e1841190db960223ae9ad9936c8d7009ddb013cca3d03faa82c79636fd51f08'
SEVEN_LAGS = (0, 1, 2, 3, 5, 6, 7)
STAGES = {'W': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'REM': 4, 'UNKNOWN': -1, 'MOVEMENT': -1}


def arrays(folder, record, digest):
    path = folder/(record+'.npz')
    require(mgh.file_sha(path) == digest, f'frozen array: {folder.name}/{record}')
    with np.load(path, allow_pickle=False) as payload:
        return {k: payload[k] for k in payload.files}


def physical_ids(values, n_full):
    require(values.ndim == 1 and values.dtype.kind in 'iu' and np.all(np.diff(values) > 0) and
            np.all((0 <= values) & (values < n_full)), 'ordered unique source cells')
    return values


def checked_decisions(values, shape):
    require(values.shape == shape and values.dtype == np.uint8 and np.all(values < 5), 'complete frozen predictions')
    return values


def common_hmc(payload, n_full):
    wave = physical_ids(payload['CNN_current_ids'], n_full)
    grid = primary.grid(wave, primary.COMMON_LAGS)
    selected = []
    for model, lags in primary.ARMS.items():
        axis = payload[model+'_ids']
        require(np.array_equal(axis, primary.grid(wave, lags)), 'archived original HMC native grid')
        pred = checked_decisions(payload[model+'_pred'], (2, len(axis)))
        selected.append(pred[:, np.searchsorted(axis, grid)])
    current = payload['CNN_current_pred']
    a, b, c = current[:, np.searchsorted(wave, grid[:, None]-(2, 1, 0))].transpose(2, 0, 1)
    return wave, grid, np.stack([*selected, np.where(a == b, a, c)])


def factorial(folder, seal, name, wave, n_full):
    row = seal['rows'][name]
    scope = seal['binding']
    require(row['binding']['scope'] == scope and row['binding']['source']['n_full'] == n_full and
            scope['role'] == folder.name and scope['target_reference_reads'] == 0, 'bound factorial prediction receipt')
    payload = arrays(folder, name, row['npz_sha256'])
    axis = primary.grid(wave, SEVEN_LAGS)
    require(np.array_equal(payload['wave_ids'], wave) and np.array_equal(payload['grid'], axis), 'shared seven-cell grid')
    return axis, checked_decisions(payload['predictions'], (4, 4, len(axis)))


def revised(folder, seal, name, wave, axis, original, source):
    scope = seal['binding']
    row = seal['rows'][name]
    seeds = score.SPECS['mgh_'+folder.name][1]
    require(scope['role'] == folder.name and scope['seeds'] == list(seeds) and scope['arms'] == list(score.ORIGINAL) and
            scope['protocol_sha256'] == score.PLAN_SHA and scope['source_score_sha256'] == primary.SCORE_SHA256 and
            scope['target_reference_reads'] == 0 and row['binding'] == dict(
                scope=scope, n_full=source['n_full'], header_sha256=source['hea_sha256'], signal_sha256=source['mat_sha256']),
            'bound revision predictions')
    payload = arrays(folder, name, row['npz_sha256'])
    require(np.array_equal(payload['wave_ids'], wave) and np.array_equal(payload['grid'], axis), 'fixed wave and prediction support')
    predictions = checked_decisions(payload['predictions'], (4, len(seeds), len(axis)))
    if folder.name == 'continuous':
        require(np.array_equal(predictions[[0, 3]], original[[0, 3]]), 'same current and vote decisions')
    return axis, predictions


def canonical_stage(text):
    stage = edf.canonical_stage(text)
    if stage is None:
        require(not ' '.join(text.lower().split()).startswith('sleep stage'), 'recognized stage code')
    return stage


def stage_interval(onset, duration, stage):
    duration = 30 if duration in (None, 0) else duration
    left, span = Fraction(onset, 30), Fraction(duration, 30)
    require(left.denominator == span.denominator == 1 and span > 0, 'whole 30-s reference intervals')
    return int(left), int(left+span), stage


def hmc_reference(raw_edf, raw_text, start, n_full):
    header = edf._header_from_file_bytes(raw_edf, role='hypnogram')
    require(header.version_ok and header.format == 'EDF+C' and header.single_annotation_channel and
            header.annotation_only and header.n_records == 1 and header.record_duration == 0 and
            header.expected_file_size == len(raw_edf) and header.start_datetime is not None, 'public HMC EDF+ scoring file')
    delta = header.start_datetime-start
    require(delta.microseconds == 0, 'integer EDF annotation clock')
    offset = delta.days*86400+delta.seconds
    tals = edf.parse_hypnogram_tals([raw_edf[header.header_bytes:]], header.record_duration)
    intervals = []
    for tal in tals.tals:
        for description in tal.texts:
            stage = canonical_stage(description)
            if stage is not None:
                intervals.append(stage_interval(tal.onset+offset, tal.duration, stage))
    reader = csv.reader(raw_text.decode('utf-8-sig').splitlines(), skipinitialspace=True, strict=True)
    fields = ('Date', 'Time', 'Recording onset', 'Duration', 'Annotation', 'Linked channel')
    require(tuple(s.strip() for s in next(reader)) == fields, 'public HMC text scoring file')
    companion = []
    for row in reader:
        if row:
            date, time, onset, duration, text, _ = (s.strip() for s in row)
            stage = canonical_stage(text)
            if stage is not None:
                diff = datetime.strptime(f'{date} {time}', '%d.%m.%y %H.%M.%S')-start
                seconds = Fraction(onset)
                require(diff.microseconds == 0 and seconds == diff.days*86400+diff.seconds, 'HMC text clock')
                companion.append(stage_interval(seconds, Fraction(duration), stage))
    require(sorted(intervals) == sorted(companion), 'HMC public annotation companions agree')
    labels = np.full(n_full, -2, dtype=np.int8)
    for begin, end, stage in intervals:
        left, right = max(0, begin), min(n_full, end)
        if right > left:
            require(np.all(labels[left:right] == -2), 'nonoverlapping HMC stages')
            labels[left:right] = STAGES[stage]
    labels[labels == -2] = -1
    return labels


def hmc_catalog(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, digest in hmc.PINNED.items():
        hmc.fetch(root, name, digest)
    return hmc.catalog(root)


def jobs(args, base, revised_pins):
    root = args.evidence
    chosen, mgh_sums, _, _ = mgh.catalog(args.mgh_data, fetch=True)
    hmc_names, hmc_sums = hmc_catalog(args.hmc_data)
    wave = mgh.json_checked(root/'mgh_wave'/'complete.json', base['wave_sha256'])['rows']
    m0 = primary.checked_rows(root, base, chosen, mgh_sums)
    factors = {k: mgh.json_checked(root/k/'sealed.json', base['prediction_sha256'][k]) for k in ('mgh_factorial', 'hmc_factorial')}
    alternatives = {k: mgh.json_checked(root/'revision'/k/'sealed.json', pin) for k, pin in revised_pins.items()}
    old_hmc = root/'original'/'hmc'/'prediction'
    orig_master = mgh.json_checked(root/'original'/'sealed.json', '077347623f11279c07db6b4f246b176e3c7092e3683838b0511ecdac63215eae')
    require(orig_master['cohorts']['hmc'] == HMC_POPULATION, 'archived original HMC prediction seal')
    h0 = mgh.json_checked(old_hmc/'sealed.json', HMC_POPULATION)['rows']
    hclock = mgh.json_checked(root/'hmc_population'/'sealed.json', HMC_CLOCK)['rows']
    mgh_jobs, hmc_jobs = [], []
    for (name, header, axis, predictions), source in zip(m0, wave):
        views = {'mgh_common': (axis, np.stack([predictions[k] for k in score.ORIGINAL]))}
        row_path = root/'mgh_original'/(name+'.npz')
        with np.load(row_path, allow_pickle=False) as p:
            ids = p['wave_ids']
        n_full = source['n_full']
        require(name == source['record'] and source['header'] == header, 'matched source clock and signed record')
        f = 'mgh_factorial'
        views[f] = factorial(root/f, factors[f], name, ids, n_full)
        for k, seal in alternatives.items():
            views['mgh_'+k] = revised(root/'revision'/k, seal, name, ids, axis, views['mgh_common'][1], source)
        mgh_jobs.append((name, header, ids, views))
    for psg, original, clock in zip(hmc_names, h0, hclock):
        name = Path(psg).stem
        n_full = clock['n_full']
        require(name == original['record'] == clock['record'] and clock['admitted'] and n_full == original['n_full'] and
                hmc_sums[psg] == original['source_sha256'] == clock['signal_sha256'], 'HMC PSG clock and checksums')
        payload = arrays(old_hmc, name, original['artifact']['sha256'])
        ids, axis, pred = common_hmc(payload, n_full)
        require(len(ids) == clock['waveform_valid'], 'HMC waveform counts')
        f = 'hmc_factorial'
        views = {'hmc_common': (axis, pred), f: factorial(root/f, factors[f], name, ids, n_full)}
        ea, et = hmc.files_for(psg)[1:]
        hmc_jobs.append((ea, et, datetime.fromisoformat(clock['start']), n_full, ids, views))
    require(len(mgh_jobs) == 192 and len(hmc_jobs) == 151, 'complete published prediction cohorts')
    return mgh_jobs, hmc_jobs, mgh_sums, hmc_sums


def run(args):
    root = args.evidence
    base = mgh.json_checked(root/'scored_aligned.json', primary.SCORE_SHA256)
    meta = mgh.json_checked(root/'revision'/'review2_score_input.json')
    target = root/'revision'/'review2_score_counts.npz'
    require(mgh.file_sha(target) == meta['counts_sha256'] and meta['protocol_sha256'] == score.PLAN_SHA,
            'frozen revision score counts')
    m_jobs, h_jobs, m_sums, h_sums = jobs(args, base, meta['prediction_sha256'])
    print('Verified all frozen prediction supports before opening either scoring release.', flush=True)

    def check_mgh(job):
        name, header, ids, views = job
        header_key = mgh.keys(name)[0]
        source_path = mgh.signed_object(args.mgh_data, header_key, m_sums[header_key])
        require(mgh.read_header(source_path, name) == header, 'matching official WFDB clock')
        gold, _ = score.reference.decode_record(args.mgh_data, name, m_sums, header)
        labels = score.label_vector(gold, header['n_samples']//mgh.CELLS)
        return score.per_record(labels, ids, views)

    def check_hmc(job):
        ea, et, start, n_full, ids, views = job
        raw = []
        for key in (ea, et):
            hmc.fetch(args.hmc_data, key, h_sums[key])
            raw.append((args.hmc_data/key).read_bytes())
        return score.per_record(hmc_reference(*raw, start, n_full), ids, views)

    with np.load(target, allow_pickle=False) as expected, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for cohort, method, items in (('hmc', check_hmc, h_jobs), ('mgh', check_mgh, m_jobs)):
            keys = [k for k in expected.files if k.startswith(cohort) and not k.endswith('_changed')]
            frozen = {k: expected[k] for k in keys}
            for i, (views, qc) in enumerate(pool.map(method, items)):
                np.testing.assert_array_equal(qc, frozen[cohort+'_qc'][i])
                for name, tallies in views.items():
                    for key, counts in tallies.items():
                        np.testing.assert_array_equal(counts, frozen[name+'_'+key][i])
                if (i+1) % 32 == 0 or i+1 == len(items):
                    print(f'{cohort.upper()}: {i+1}/{len(items)} exact integer tables', flush=True)
    print('Both public scoring releases reproduce all per-record history, direction, timing and confusion counts.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=Path('evidence'))
    parser.add_argument('--mgh-data', type=Path, required=True)
    parser.add_argument('--hmc-data', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    require(1 <= args.workers <= 12, '1–12 reference readers')
    run(args)


if __name__ == '__main__':
    main()
