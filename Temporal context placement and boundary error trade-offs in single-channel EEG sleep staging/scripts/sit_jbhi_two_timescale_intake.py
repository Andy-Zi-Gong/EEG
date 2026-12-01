"""Create independently sealed signal and stage inputs for repeat-night staging."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
from fractions import Fraction
import hashlib
from io import StringIO
import json
from math import gcd
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly

from scripts import sleep_edf_header_audit as edf
from scripts import sit_jbhi_repeat_night_public as public
from scripts import sit_jbhi_two_timescale_features as features

ROOT = Path('F:/data/EEG_pilot_runs/sit_jbhi_two_timescales_public_v1')
PLAN = public.REPO / 'decisions/SIT_JBHI_two_timescales_public_20261130.md'
PLAN_SHA = '5c70c67bd93d9f2baa580d9683ed3c97989fad8c4fe450b7611c6544ebad4fa8'
CATALOG_SHA = {
    'eesm19': 'cff72ad742b8217dd3b2e41b701842cad16fe5f852fdd08a92e96c420fa15340',
    'boas': 'af36da8d094badab79ed9d8ed4a5f9d16df1398185343a620176844731d47c35',
    'eesm23': '3ad389a9b5e0c5d11c565fbd8bd9005d2216323cc4364aaa7c7318a926e34bdb',
}
COHORTS = ('eesm19', 'boas', 'sc29', 'gx36m', 'eesm23')
MANUAL = dict(Wake=0, N1=1, N2=2, N3=3, REM=4, A=-1, Artefact=-1)
EESM19_EVENTS = {'1': 0, '2': 4, '3': 1, '4': 2, '5': 3, '7': -1}
BOAS_EVENTS = {str(k): k for k in range(5)} | {'8': -1}
LEADS = dict(eesm19='F4-M1', boas='PSG_F4', sc29='EEG Fpz-Cz', gx36m='F4-A1', eesm23='F4-M1')
require, file_sha, write_json = public.require, public.file_sha, public.write_json


class TechnicalExclusion(ValueError):
    """A release recording cannot meet the documented admission criteria."""


def admit(ok, reason):
    if not ok:
        raise TechnicalExclusion(reason)


def read_json(path, digest=None):
    payload = path.read_bytes()
    if digest is not None:
        require(hashlib.sha256(payload).hexdigest() == digest, f'JSON digest mismatch: {path.name}')
    return json.loads(payload)


def signed_npz(path, **arrays):
    temp = path.with_suffix('.new')
    with temp.open('wb') as out:
        np.savez(out, **arrays)
    temp.replace(path)
    return file_sha(path)


def checked(root, item, *, size_only=False):
    path = root / item['path']
    require(path.stat().st_size == item['bytes'] and (size_only or file_sha(path) == item['sha256']),
            f'pinned release bytes: {item["path"]}')
    return path


def tsv(data):
    return list(csv.DictReader(StringIO(data.decode('utf-8-sig')), delimiter='\t'))


def read_edf(path, channel, native_rate, *, check_tal=False):
    with path.open('rb') as stream:
        header = stream.read(256)
        size = int(header[184:192])
        require(512 <= size <= edf.MAX_HEADER_BYTES, 'bounded EDF header')
        header += stream.read(size - 256)
    info = edf.parse_header(header, role='psg')
    admit(info.version_ok and info.format in ('EDF', 'EDF+C') and
          info.expected_file_size == path.stat().st_size and info.layout == edf.LAYOUT_FIELD_MAJOR,
          'continuous EDF and matching sizes required')
    admit(info.labels.count(channel) == 1, f'physical channel unavailable: {channel}')
    index = info.labels.index(channel)
    n_in_record = info.samples_per_record[index]
    admit(n_in_record == info.record_duration * native_rate, 'unexpected native channel rate')
    offsets = edf._field_major_offsets(info.n_signals)

    def field(name):
        offset = offsets[name] + 8*index
        return header[offset:offset+8].decode('ascii').strip()

    lower, upper = (float(field(name)) for name in ('physical_min', 'physical_max'))
    dmin, dmax = (int(field(name)) for name in ('digital_min', 'digital_max'))
    admit(field('dimension') == 'uV' and np.isfinite([lower, upper]).all() and lower < upper and
          -32768 <= dmin < dmax <= 32767, 'physical channel calibration in microvolts')
    width = sum(info.samples_per_record)
    frames = np.memmap(path, mode='r', dtype='<i2', offset=size, shape=(info.n_records, width))
    try:
        if check_tal and info.format == 'EDF+C':
            admit(info.labels.count('EDF Annotations') == 1, 'missing EDF+C clock channel')
            index_tal = info.labels.index('EDF Annotations')
            first = sum(info.samples_per_record[:index_tal])
            width_tal = info.samples_per_record[index_tal]
            for k in range(0, info.n_records, 1024):
                for record, encoded in enumerate(frames[k:k+1024, first:first+width_tal].copy(), k):
                    prefix = encoded.tobytes().split(b'\x14', 1)[0]
                    admit(re.fullmatch(rb'\+\d+(?:\.\d+)?', prefix) is not None and
                          Fraction(prefix[1:].decode('ascii')) == info.record_duration * record,
                          'EDF+C timekeeping discontinuity or subsecond offset')
        start = sum(info.samples_per_record[:index])
        digital = frames[:, start:start+n_in_record].copy().reshape(-1)
    finally:
        del frames
    return info, digital, (lower, upper, dmin, dmax), hashlib.sha256(header).hexdigest()


def wave_grid(digital, rate, calibration, origin=0):
    span = rate*30
    n_full = (digital.size - origin) // span
    admit(0 <= origin < span and n_full > 6, 'insufficient physical epoch grid')
    lower, upper, dmin, dmax = calibration
    binned = digital[origin:origin+n_full*span].reshape(n_full, span)
    factor = (upper-lower)/(dmax-dmin)
    factor_gcd = gcd(200, rate)
    ok, x_parts = [], []
    for left in range(0, n_full, 32):
        block = binned[left:left+32]
        scaled = (block.astype(np.float64)-dmin)*factor+lower
        valid = (np.isfinite(scaled).all(axis=1) & (scaled.std(axis=1) >= .5) & (np.ptp(scaled, axis=1) <= 2000.) &
                 (((block <= dmin) | (block >= dmax)).mean(axis=1) < .01) &
                 ((block >= dmin) & (block <= dmax)).all(axis=1))
        ok.append(valid)
        if valid.any():
            x_parts.append(resample_poly(scaled[valid], 200//factor_gcd, rate//factor_gcd, axis=1).astype(np.float32))
    wave_ids = np.flatnonzero(np.concatenate(ok)).astype(np.int64)
    admit(len(wave_ids) > 6, 'insufficient technically valid epochs')
    return np.concatenate(x_parts), wave_ids, n_full


def manual_vendor(raw):
    lines = raw.decode('latin-1').splitlines()
    require([line.split(':', 1)[1].strip() for line in lines if line.startswith('Rate:')] == ['30 s'], 'vendor scores use 30 s')
    starts = [line.split(':', 1)[1].strip() for line in lines if line.startswith('Start Time:')]
    require(len(starts) == 1, 'one vendor scoring clock origin')
    start = datetime.strptime(starts[0], '%d-%m-%Y %H:%M:%S')
    stamps, labels = [], []
    for line in lines:
        if ';' in line:
            stamp, label = (word.strip() for word in line.split(';'))
            require(label in MANUAL, f'undefined scoring token {label}')
            stamps.append(datetime.strptime(stamp.replace(',', '.'), '%H:%M:%S.%f').time())
            labels.append(MANUAL[label])
    require(len(labels) > 6 and all(value == (start + timedelta(seconds=30*i)).time() for i, value in enumerate(stamps)),
            'continuous timed manual scoring grid')
    return start, np.asarray(labels, dtype=np.int64)


def eesm19_reference(root, spec, start, n_full, origin):
    ref_start, manual = manual_vendor(checked(root, spec['stages']).read_bytes())
    delta = int((ref_start-start).total_seconds())
    require((delta*256) % 7680 == origin, 'epoch origin matches scorer-1 clock')
    rows = tsv(checked(root, spec['events']).read_bytes())
    onset = np.asarray([float(row['onset']) for row in rows])
    rel = (onset-delta)/30
    indices = np.rint(rel).astype(int)
    labels = np.asarray([EESM19_EVENTS[row['Scoring1']] for row in rows], dtype=np.int64)
    require(np.allclose(rel, indices, rtol=0, atol=.15/30) and np.all(np.diff(indices) > 0) and
            all(float(row['duration']) == 30 for row in rows), 'scorer-1 events on same EDF-relative 30 s grid')
    intersect = (indices >= 0) & (indices < len(manual))
    require(intersect.all() and np.array_equal(labels, manual[indices]) and
            np.array_equal(indices[labels >= 0], np.flatnonzero(manual >= 0)), 'all valid scorer-1 stages corroborate BIDS')
    all_ids = np.arange(len(manual)) + delta//30
    within = (all_ids >= 0) & (all_ids < n_full)
    keep = within & (manual >= 0)
    return all_ids[keep], manual[keep], dict(manual_rows=len(manual), corroborated=len(labels),
                                            scored_outside_edf=int((~within & (manual >= 0)).sum()))


def boas_reference(root, spec, n_full):
    rows = tsv(checked(root, spec['events']).read_bytes())
    onset = np.asarray([float(row['onset']) for row in rows])
    bins = np.rint(onset/30).astype(np.int64)
    require(len(bins) > 6 and bins[0] >= 0 and np.all(np.diff(bins) > 0) and np.array_equal(onset, bins*30),
            'BOAS event grid on physical 30-second bins')
    require(all(int(float(row['begsample'])) == i*7680+1 and int(float(row['endsample'])) == (i+1)*7680 and
                float(row['offset']) == 0 and float(row['duration']) == 30 for i, row in zip(bins, rows)),
            'BOAS sample and event clocks agree')
    values = np.asarray([BOAS_EVENTS[row['stage_hum']] for row in rows], dtype=np.int64)
    within = bins < n_full
    kept = within & (values >= 0)
    return bins[kept], values[kept], dict(consensus_rows=len(values), unknown=int((values < 0).sum()),
                                        scored_outside_edf=int((~within & (values >= 0)).sum()))


def check_roster_boas(root, catalog):
    people = defaultdict(list)
    for row in tsv(checked(root, catalog['participants']).read_bytes()):
        people['pid-'+row['pid']].append(row['participant_id'])
    nums = lambda visits: sorted(visits, key=lambda p: int(p.split('-')[1]))
    expected = {p: nums(visits)[:2] for p, visits in people.items() if len(visits) >= 2}
    seen = {pair['person']: [n['id'] for n in pair['nights']] for pair in catalog['rows']}
    require(len(people) == 100 and len(expected) == 20 and seen == expected, 'BOAS same-person recordings')


def public_rows(cohort):
    root = public.BASE / public.RELEASES[cohort][2]
    catalog = read_json(root/'repeat_night_release.json', CATALOG_SHA[cohort])
    if cohort == 'boas':
        check_roster_boas(root, catalog)
    else:
        roster = {r['participant_id'] for r in tsv(checked(root, catalog['participants']).read_bytes())}
        require(roster == {r['person'] for r in catalog['rows']}, 'EESM19 participant roster')
    for row in catalog['rows']:
        if 'nights' not in row:
            yield row['person'], [], dict(reason=row['excluded'])
            continue
        nights = [(n['id'], lambda n=n: public_night(cohort, root, n)) for n in row['nights']]
        note = {}
        if cohort == 'eesm19':
            sessions = tsv(checked(root, row['sessions']).read_bytes())
            selected = [float(sessions[i]['sessionsStartTime']) for i in range(2)]
            require([int(sessions[i]['sessionNumber']) for i in range(2)] == [1, 2] and selected[1] > selected[0],
                    'session table confirms sessions 1 to 2')
            note['session_start'] = [(datetime.fromordinal(int(day)) + timedelta(days=day%1-366)).isoformat()
                                     for day in selected]
        yield row['person'], nights, note


def public_night(cohort, root, spec):
    path = checked(root, spec['signal'])
    hdr, digital, cal, header_sha = read_edf(path, LEADS[cohort], 256, check_tal=True)
    starts = None
    if cohort == 'eesm19':
        start, _ = manual_vendor(checked(root, spec['stages']).read_bytes())
        origin = int((start-hdr.start_datetime).total_seconds() * 256) % 7680
        starts = hdr.start_datetime.isoformat()
    else:
        sidecar = read_json(checked(root, spec['sidecar']))
        entries = tsv(checked(root, spec['channels']).read_bytes())
        lead = [row for row in entries if row['name'] == LEADS[cohort]]
        require(len(lead) == 1 and lead[0]['units'] == 'uV' and float(lead[0]['sampling_frequency']) == 256 and
                sidecar['EEGReference'] == 'M1 (left mastoid)' and sidecar['RecordingDuration'] == hdr.total_duration,
                'BOAS electrode, reference and duration metadata')
        origin = 0
    waves, ids, n_full = wave_grid(digital, 256, cal, origin)
    ref_ids, labels, label_note = (eesm19_reference(root, spec, hdr.start_datetime, n_full, origin) if cohort == 'eesm19'
                                   else boas_reference(root, spec, n_full))
    note = dict(signal_sha256=spec['signal']['sha256'], header_sha256=header_sha, epoch_origin_native_samples=origin,
                duration_s=float(hdr.total_duration), start=starts, calibration=list(cal), **label_note)
    return waves, ids, n_full, ref_ids, labels, note


def eesm23_rows():
    from scripts import sit_jbhi_b_eesm23_intake as old

    root = public.BASE/'EESM23_OpenNeuro_v1_0_0'
    catalog = read_json(root/'release.json', CATALOG_SHA['eesm23'])

    def load(spec):
        path = checked(root, spec['signal'])
        hdr, digital, calibration, header_sha = read_edf(path, 'F4-M1', 256, check_tal=True)
        require(spec['header_sha256'] == header_sha and hdr.start_datetime.isoformat() == spec['start'],
                'EESM23 pinned header and clock')
        clock, manual = old.parse_manual(checked(root, spec['stages']).read_bytes())
        note = old.compare_bids(checked(root, spec['bids_events']).read_bytes(), manual)
        delta = int((clock-hdr.start_datetime).total_seconds()*256)
        origin = delta % 7680
        waves, ids, n_full = wave_grid(digital, 256, calibration, origin)
        all_ids = np.arange(len(manual), dtype=np.int64) + delta//7680
        covered = (manual >= 0) & (all_ids >= 0) & (all_ids < n_full)
        return waves, ids, n_full, all_ids[covered], manual[covered], dict(
            start=spec['start'], duration_s=float(hdr.total_duration), epoch_origin_native_samples=origin,
            signal_sha256=spec['signal']['sha256'], header_sha256=header_sha, **note)

    for row in catalog['people']:
        nights = [(s['session'], lambda s=s: load(s)) for s in row['records']] if row['both_have_lead'] else []
        yield row['person'], nights, {} if nights else dict(reason='physical F4-M1 unavailable')


def sc_rows():
    from scripts import sit_jbhi_three_gaps_data as old
    from scripts import sit_jbhi_sc_xdu_visibility_score as stages

    roster = old.sc_roster()
    root = old.local.RAW

    def load(record):
        path = root/record['psg']
        require(file_sha(path) == record['source_sha256'], 'SC29 PSG digest')
        hdr, digital, calibration, header_sha = read_edf(path, LEADS['sc29'], 100)
        waves, ids, n_full = wave_grid(digital, 100, calibration)
        labels, scored = stages.read_stage(root, record, hdr, np.ones(n_full, dtype=bool))
        require(n_full == record['N'], 'SC29 native grid and frozen roster agree')
        return waves, ids, n_full, np.flatnonzero(scored), labels[scored], dict(
            start=hdr.start_datetime.isoformat(), duration_s=float(hdr.total_duration),
            signal_sha256=record['source_sha256'], header_sha256=header_sha)

    for person in old.v.SC29:
        nights = [(n, lambda r=roster[person, n]: load(r)) for n in old.v.NIGHTS]
        yield person, nights, {}


def gx_rows():
    from scripts import sit_jbhi_gx36m_intake as old

    root = public.BASE/'GX36M_OSF_v1'
    legacy = ROOT.parent/'sit_jbhi_gx36m_forward_v1_20261129'/'intake'/'ready.json'
    prior = read_json(legacy)
    catalog = read_json(root/'osf_v1_manifest.json', prior['osf_catalog_sha256'])['files']

    def load(person, day, record, path):
        stem = f'{person}/{person}_Day{day}/{person}_Day{day}'
        with ZipFile(path) as archive:
            hdr = old.geometry_for(archive, stem)
            ref_ids, labels, _ = old.night_for(archive, stem, hdr)
            entry = old.entry_for(archive, stem+'.edf')
            with archive.open(entry) as stream:
                require(old.read_geometry(stream, entry.file_size) == hdr, 'GX36M pinned EDF grid')
                digital = old.read_digital(stream, hdr).reshape(-1)
        calibration = (hdr.physical_min, hdr.physical_max, hdr.digital_min, hdr.digital_max)
        waves, ids, n_full = wave_grid(digital, 500, calibration)
        return waves, ids, n_full, ref_ids, labels, dict(start=hdr.start.isoformat(), duration_s=hdr.records,
                                                        zip_sha256=record['sha256'], edf_crc32=f'{entry.CRC:08x}')

    for row in prior['rows']:
        person = row['person']
        if not row['admitted']:
            yield person, [], dict(reason=row['reason'])
            continue
        record = catalog[person]
        path = root/record['name']
        require(path.stat().st_size == record['bytes'] and file_sha(path) == record['sha256'], 'GX36M original ZIP digest')
        yield person, [(str(day), lambda day=day, p=person, r=record, f=path: load(p, day, r, f))
                       for day in (1, 2)], {}


def rows_for(cohort):
    if cohort in public.RELEASES:
        return public_rows(cohort)
    return {'sc29': sc_rows, 'gx36m': gx_rows, 'eesm23': eesm23_rows}[cohort]()


def source_join(ids, label_ids, labels):
    _, rows, refs = np.intersect1d(ids, label_ids, assume_unique=True, return_indices=True)
    return rows, labels[refs]


def implementation(cohort):
    legacy = {
        'eesm23': ['sit_jbhi_b_eesm23_intake.py'],
        'sc29': ['sit_jbhi_sc_xdu_visibility_score.py', 'sit_sc_local_cache.py'],
        'gx36m': ['sit_jbhi_gx36m_intake.py'],
    }
    files = [Path(__file__), Path(features.__file__), Path(edf.__file__), Path(public.__file__),
             Path(features.rich.__file__), Path(features.rich.spectral.__file__),
             Path(features.rich.spectral.sb.__file__), Path(features.rich.spectral.i5.__file__)]
    files.extend(Path(__file__).with_name(x) for x in legacy.get(cohort, []))
    return {p.name: file_sha(p) for p in files}


def staged_night(storage, person, visit, load, code):
    prefix = f'{person}_{visit}'
    signal, label = (storage/folder/f'{prefix}.npz' for folder in ('signal', 'labels'))
    receipt = storage/'nights'/f'{prefix}.json'
    if receipt.is_file():
        cached = read_json(receipt)
        require(cached['implementation'] == code and file_sha(signal) == cached['signal']['sha256'] and
                file_sha(label) == cached['label']['sha256'], 'verified resumed intake')
        return cached
    waves, ids, n_full, ref_ids, labels, note = load()
    require(ref_ids.shape == labels.shape and np.all(np.diff(ref_ids) > 0) and np.isin(labels,np.arange(5)).all() and
            (not len(ref_ids) or 0 <= ref_ids[0] <= ref_ids[-1] < n_full), 'physical scored grid')
    arrays = features.extract(waves, ids, n_full)
    signal_record = dict(name=signal.name, sha256=signed_npz(signal, **arrays))
    label_record = dict(name=label.name, sha256=signed_npz(label, ids=ref_ids, y=labels))
    complete_ids = features.indices(ids,n_full).complete_ids
    common = len(source_join(complete_ids, ref_ids, labels)[0])
    result = dict(signal=signal_record, label=label_record, implementation=code, name=visit,
                  n_full=n_full, n_valid=len(ids), n_complete=len(complete_ids), n_scored=len(ref_ids),
                  n_eval=common, fft_error=float(arrays['fft_error']), **note)
    write_json(receipt, result)
    print(f'{person} {visit}: physical/valid/complete {n_full}/{len(ids)}/{len(complete_ids)}', flush=True)
    return result


def intake(cohort):
    require(file_sha(PLAN) == PLAN_SHA, 'locked pre-outcome plan')
    storage = ROOT/cohort/'intake'
    for directory in ('signal', 'labels', 'nights'):
        (storage/directory).mkdir(exist_ok=True, parents=True)
    require(not (storage/'ready.json').exists(), 'cohort intake already finalized')
    code = implementation(cohort)
    summaries, predictions, references = [], [], []
    for person, visits, info in rows_for(cohort):
        try:
            if not visits:
                raise TechnicalExclusion(info['reason'])
            a, b = (staged_night(storage, person, visit, loader, code) for visit, loader in visits)
            nights = [{k:v for k,v in n.items() if k not in {'label','signal','implementation'}} for n in (a,b)]
            if cohort != 'boas':
                times = [datetime.fromisoformat(n['start']) for n in nights]
                gap = (times[1]-times[0]).total_seconds()
                admit(gap > a['duration_s'], 'actual night clock order or overlap')
                info['start_gap_days'] = gap/86400
                if cohort == 'eesm19':
                    clock_difference = [abs((time-datetime.fromisoformat(wall)).total_seconds())
                                        for time, wall in zip(times, info['session_start'])]
                    admit(max(clock_difference) <= 120, 'EESM19 PSG and public session table disagree on wall clock')
                    info['max_session_clock_error_s'] = max(clock_difference)
                else:
                    info['session_gap_calendar_days'] = ((times[1]-timedelta(hours=12)).date() -
                                                        (times[0]-timedelta(hours=12)).date()).days
            directions = [(a,b)] if cohort != 'boas' else [(a,b),(b,a)]
            admit(all(src['n_eval'] >= 180 and dst['n_eval'] > 0 for src,dst in directions),
                  'requires 180 complete scored source epochs and available scored target rows')
            for src,dst in directions:
                key = dict(person=person, direction=f'{src["name"]}_to_{dst["name"]}')
                predictions.append(dict(**key, source=src['signal'], target=dst['signal'], train=src['label']))
                references.append(dict(**key, reference=dst['label']))
            summaries.append(dict(person=person, admitted=True, nights=nights, **info))
        except TechnicalExclusion as e:
            summaries.append(dict(person=person, admitted=False, reason=str(e)))
            print(f'{person}: {e}', flush=True)
    require(bool(predictions), 'no useable pairs in this cohort')
    grid = write_json(storage/'predict.json', dict(plan_sha256=PLAN_SHA, cohort=cohort, rows=predictions))
    score = write_json(storage/'reference.json', dict(plan_sha256=PLAN_SHA, cohort=cohort, rows=references))
    pin = write_json(storage/'ready.json', dict(cohort=cohort, plan_sha256=PLAN_SHA, implementation=code,
                     release_manifest_sha256=CATALOG_SHA.get(cohort), predict_sha256=grid, reference_sha256=score,
                     lead=LEADS[cohort], rows=summaries))
    print(f'{cohort}: sealed {len(predictions)} directions, intake SHA-256 {pin}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', choices=COHORTS)
    intake(parser.parse_args().cohort)


if __name__ == '__main__':
    main()
