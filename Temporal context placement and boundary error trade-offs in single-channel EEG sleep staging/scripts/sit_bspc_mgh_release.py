"""Acquire the protocol-selected MGH waveforms from the open PhysioNet release."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import re
import struct
from time import perf_counter, sleep
from urllib.request import Request, urlopen

import numpy as np
from scipy.signal import resample_poly


ROOT = Path('E:/data/dataset_EEG/PhysioNet_CinC_2018/v1.0.0')
PLAN = Path('decisions/SIT_BSPC_external_windows_20261201.md')
PLAN_SHA = '959cd76358271834c295bd2b14ddd6a7b498977cd933c7f9d62e0e646c3b77a6'
PINNED = {
    'training/RECORDS': '23709d7cb0dd2692dfb7cdf6d36593c1602a665a0f47490e4c56cc0be4e05ac8',
    'age-sex.csv': 'fbc97f5bd28eccbd27da5b1b2f8d6a1c551fdc44978ed185fd14afd267b14afd',
    'SHA256SUMS.txt': '3af34948bcee480d4e34d6ed556f2e832e5234ddb17a4b0f964f0b28ddc47e8b',
}
MIRRORS = tuple(base + '/challenge-2018/1.0.0/' for base in (
    'https://physionet-open.s3.amazonaws.com', 'https://s3.amazonaws.com/physionet-open',
    'https://physionet-open.s3.us-east-1.amazonaws.com'))
RECORD_PATTERN = re.compile(r'tr\d{2}-\d{4}')
SELECTION = b'SIT-BSPC-MGH-192-v1:'
LEAD, CELLS, SAMPLES = 'F4-M1', 6000, 192


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def json_atomic(path, value):
    temporary = path.with_suffix('.new')
    with temporary.open('w', encoding='utf-8', newline='\n') as dst:
        json.dump(value, dst, sort_keys=True, indent=2, allow_nan=False)
        dst.write('\n')
    temporary.replace(path)
    return file_sha(path)


def npz_atomic(path, **arrays):
    temporary = path.with_suffix('.new')
    with temporary.open('wb') as dst:
        np.savez(dst, **arrays)
    temporary.replace(path)
    return file_sha(path)


def json_checked(path, sha=None):
    if sha is not None:
        require(file_sha(path) == sha, f'JSON SHA-256: {path.name}')
    return json.loads(path.read_text(encoding='utf-8'))


def signed_object(root, relative, expected_sha, expected_size=None):
    target = root/relative
    partial = target.with_suffix(target.suffix+'.part')
    for path in (target, partial):
        require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), 'download path within data root')
    if target.is_file():
        require((expected_size is None or target.stat().st_size == expected_size) and file_sha(target) == expected_sha,
                f'existing release object SHA-256: {relative}')
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(9):
        offset = partial.stat().st_size if partial.exists() else 0
        if expected_size is not None and offset == expected_size and file_sha(partial) == expected_sha:
            partial.replace(target)
            return target
        if offset and (expected_size is None or offset >= expected_size):
            partial.write_bytes(b'')
            offset = 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        try:
            with urlopen(Request(MIRRORS[attempt % len(MIRRORS)]+relative, headers=headers), timeout=22) as response:
                size = int(response.headers['Content-Length'])
                if offset:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    require(response.status == 206 and match is not None and
                            tuple(map(int, match.groups())) == (offset, expected_size-1, expected_size) and
                            size == expected_size-offset, 'release range and length')
                else:
                    require(response.status == 200 and 0 < size <= 250_000_000 and expected_size in (None, size),
                            'release object and content length')
                remaining = size
                with partial.open('ab' if offset else 'wb') as dst:
                    while remaining:
                        data = response.read1(min(2**20, remaining))
                        if not data:
                            raise OSError('short HTTP response')
                        dst.write(data)
                        remaining -= len(data)
            require(partial.stat().st_size == offset+size, 'downloaded object size')
            if file_sha(partial) != expected_sha:
                partial.write_bytes(b'')
                raise ValueError('public checksum mismatch')
            partial.replace(target)
            return target
        except (OSError, ValueError, KeyError) as exc:
            last = exc
            if attempt < 8:
                sleep(min(attempt+1, 5))
    raise RuntimeError(f'release object unavailable after retry: {relative}: {last}') from last


def keys(record):
    require(RECORD_PATTERN.fullmatch(record), 'public training record ID')
    stem = f'training/{record}/{record}'
    return (stem+'.hea', stem+'.mat', stem+'-arousal.mat', stem+'.arousal')


def catalog(root, fetch=False):
    require(file_sha(PLAN) == PLAN_SHA, 'locked experiment decision')
    for key, sha in PINNED.items():
        if fetch:
            signed_object(root, key, sha)
        require(file_sha(root/key) == sha, f'published catalog: {key}')
    lines = (root/'training/RECORDS').read_text(encoding='ascii').splitlines()
    ids = [line.removesuffix('/') for line in lines]
    require(len(ids) == len(set(ids)) == 994 and all(RECORD_PATTERN.fullmatch(r) for r in ids), '994 training IDs')
    with (root/'age-sex.csv').open(encoding='ascii', newline='') as src:
        demographics = list(csv.DictReader(src))
    groups = {row['Record']: row for row in demographics}
    require(len(groups) == len(demographics) and set(ids) <= groups.keys(), 'unique training demographics')
    adults = [r for r in ids if groups[r]['Age'].isdigit() and int(groups[r]['Age']) >= 18]
    chosen = sorted(sorted(adults, key=lambda r: hashlib.sha256(SELECTION+r.encode('ascii')).digest())[:SAMPLES])
    require(len(chosen) == SAMPLES, 'fixed size of adult sample')
    checksums = {}
    for row in (root/'SHA256SUMS.txt').read_text(encoding='ascii').splitlines():
        sha, name = row.split(maxsplit=1)
        require(re.fullmatch(r'[0-9a-f]{64}', sha) and name not in checksums, 'release SHA-256 syntax')
        checksums[name] = sha
    require(all(key in checksums for r in chosen for key in keys(r)), 'checksums for every selected object')
    return chosen, checksums, groups, len(adults)


def read_header(path, record):
    lines = [line.split() for line in path.read_text(encoding='ascii').splitlines() if line and not line.startswith('#')]
    main = lines.pop(0)
    require(len(main) >= 4 and main[0] == record and main[2] == '200', 'recorded 200-Hz WFDB clock')
    width, n_samples = int(main[1]), int(main[3])
    require(len(lines) == width and CELLS < n_samples <= 9_000_000 and
            all(len(line) == 9 and line[0] == record+'.mat' and line[1] == '16+24' and line[3] == '16' for line in lines),
            'WFDB interleaved 16-bit rectangular data')
    hits = [i for i, row in enumerate(lines) if row[-1] == LEAD]
    if len(hits) != 1:
        return dict(width=width, n_samples=n_samples, reason='recorded F4-M1 unavailable or duplicated')
    index = hits[0]
    row = lines[index]
    gain = re.fullmatch(r'(\d+(?:\.\d+)?)(?:\((-?\d+)\))?/uV', row[2])
    require(gain is not None and float(gain[1]) > 0., 'WFDB gain in digital units per microvolt')
    baseline = int(gain[2] or row[4])
    return dict(width=width, n_samples=n_samples, index=index, gain=float(gain[1]), baseline=baseline,
                initial=int(row[5]), checksum=int(row[6]))


def decode_signal(path, header):
    width, samples, lead = (header[k] for k in ('width', 'n_samples', 'index'))
    with path.open('rb') as src:
        require(struct.unpack('<5i4s', src.read(24)) == (30, width, samples, 0, 4, b'val\x00'), 'MAT v4 int16 matrix offset')
    matrix = np.memmap(path, mode='r', offset=24, shape=(samples, width), dtype='<i2')
    try:
        digital = matrix[:, lead].copy()
    finally:
        del matrix
    require(int(digital[0]) == header['initial'] and int(digital.sum()) % 65536 == header['checksum'] % 65536,
            'selected-channel WFDB initial sample and checksum')
    return digital


def waveform_grid(digital, gain, baseline):
    complete = len(digital)//CELLS
    binned = digital[:complete*CELLS].reshape(complete, CELLS)
    values, positions = [], []
    for start in range(0, complete, 32):
        cell = binned[start:start+32]
        uv = (cell.astype(np.float64)-baseline)/gain
        valid = (np.isfinite(uv).all(axis=1) & (uv.std(axis=1) >= .5) & (np.ptp(uv, axis=1) <= 2000.) &
                 ~(cell == -32768).any(axis=1) & (((cell == -32768) | (cell == 32767)).mean(axis=1) < .01))
        if valid.any():
            values.append(resample_poly(uv[valid], 1, 2, axis=1).astype(np.float32))
            positions.append(start+np.flatnonzero(valid))
    if values:
        return np.concatenate(values), np.concatenate(positions).astype(np.int64)
    return np.empty((0, 3000), dtype=np.float32), np.empty(0, dtype=np.int64)


def prepare_record(root, cache, record, checksums):
    hea_key, mat_key, _, _ = keys(record)
    manifest = cache/(record+'.json')
    signal = cache/(record+'.npz')
    context = dict(record=record, protocol_sha256=PLAN_SHA, hea_sha256=checksums[hea_key], mat_sha256=checksums[mat_key])
    if manifest.is_file():
        saved = json_checked(manifest)
        require(all(saved[k] == value for k, value in context.items()) and
                (not saved['admitted'] or file_sha(signal) == saved['npz_sha256']), 'cached public waveform')
        return saved
    header = read_header(signed_object(root, hea_key, checksums[hea_key]), record)
    receipt = dict(context, header=header, n_full=header['n_samples']//CELLS, admitted=False)
    if 'reason' not in header:
        length = 24 + 2*header['width']*header['n_samples']
        path = signed_object(root, mat_key, checksums[mat_key], length)
        digital = decode_signal(path, header)
        waves, ids = waveform_grid(digital, header['gain'], header['baseline'])
        receipt.update(admitted=True, valid_cells=len(ids), npz_sha256=npz_atomic(signal, waves=waves, ids=ids))
    json_atomic(manifest, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    require(1 <= args.workers <= 16, 'use 1 to 16 independent public record transfers')
    ids, checksums, demographics, n_adults = catalog(args.root, fetch=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    selection = dict(protocol_sha256=PLAN_SHA, public_release=PINNED, eligible_adults=n_adults,
                     records=ids, selected_female=sum(demographics[r]['Sex'] == 'F' for r in ids),
                     selected_age_summary=np.percentile([int(demographics[r]['Age']) for r in ids], [0, 25, 50, 75, 100]).tolist())
    selection_sha = json_atomic(args.cache/'cohort.json', selection)
    print(f'MGH_COHORT_SHA256={selection_sha} (fixed {len(ids)} of {n_adults} adults)', flush=True)
    errors, results = [], {}
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(prepare_record, args.root, args.cache, record, checksums): record for record in ids}
        for index, job in enumerate(as_completed(jobs), 1):
            record = jobs[job]
            try:
                results[record] = job.result()
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                errors.append(record)
                print(f'{record}: {exc}', flush=True)
            if index == 1 or index % 8 == 0 or index == len(ids):
                print(f'MGH waveforms {len(results)}/{len(ids)}, {len(errors)} errors, {perf_counter()-start:.1f} s', flush=True)
    require(not errors, f'Incomplete selection requires retry or structural audit: {errors}')
    print('MGH_WAVEFORMS_SHA256='+json_atomic(args.cache/'complete.json', dict(cohort_sha256=selection_sha,
          rows=[results[record] for record in ids])), flush=True)


if __name__ == '__main__':
    main()
