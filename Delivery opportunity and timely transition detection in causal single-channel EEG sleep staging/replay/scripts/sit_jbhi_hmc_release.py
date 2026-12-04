"""Fetch the pinned HMC v1.1 public release by record and verify published checksums."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

ROOT = Path('E:/data/dataset_EEG/HMC_v1_1')
MIRRORS = ('https://physionet-open.s3.amazonaws.com/hmc-sleep-staging/1.1/',
           'https://physionet.org/files/hmc-sleep-staging/1.1/')
RANGE_MIRRORS = (MIRRORS[0], 'https://s3.amazonaws.com/physionet-open/hmc-sleep-staging/1.1/',
                 'https://physionet-open.s3.us-east-1.amazonaws.com/hmc-sleep-staging/1.1/')
RANGE_SIZE = 8 * 2**20
PINNED = {'RECORDS': '4fbc32e2fe8f1e7ee3d98da3ea65a8278f9322408ed8501abc27a8e93e44d00b',
          'SHA256SUMS.txt': '8089d591e654e8a312012c173a12173251929d522d7955064fa4cae223715db7'}
WAVE_PATH = re.compile(r'recordings/(SN\d{3})\.edf')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def catalog(root):
    for name, digest in PINNED.items():
        need(sha256(root/name) == digest, f'pinned HMC v1.1 {name}')
    listed = (root/'RECORDS').read_text(encoding='ascii').splitlines()
    expected = {f'recordings/SN{i:03d}.edf' for i in range(1, 155) if i not in (14, 64, 135)}
    need(len(listed) == 151 and set(listed) == expected and all(WAVE_PATH.fullmatch(p) for p in listed),
         'all 151 official v1.1 records and the three published removals')
    checksums = {}
    for line in (root/'SHA256SUMS.txt').read_text(encoding='ascii').splitlines():
        digest, name = line.split(maxsplit=1)
        need(re.fullmatch(r'[0-9a-f]{64}', digest) and name not in checksums, 'unambiguous published checksums')
        checksums[name] = digest
    for path in listed:
        for name in files_for(path):
            need(name in checksums, f'missing release checksum: {name}')
    return listed, checksums


def files_for(signal):
    stem = signal.removesuffix('.edf')
    return signal, stem+'_sleepscoring.edf', stem+'_sleepscoring.txt'


def fetch_signal_ranges(name, part, start, attempt):
    uri = RANGE_MIRRORS[attempt % len(RANGE_MIRRORS)] + name
    total = None
    while total is None or start < total:
        end = start + RANGE_SIZE - 1
        request = Request(uri, headers={'Range': f'bytes={start}-{end}'})
        with urlopen(request, timeout=20) as response:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            need(response.status == 206 and match is not None, f'bounded range response: {name}')
            lo, hi, length = (int(v) for v in match.groups())
            need(lo == start and hi == min(end, length-1) and lo <= hi and total in (None, length),
                 f'exact range and stable object size: {name}')
            total = length
            with part.open('ab' if start else 'wb') as stream:
                remaining = hi-lo+1
                while remaining:
                    data = response.read1(min(remaining, 2**20))
                    if not data:
                        raise OSError(f'truncated byte range: {name}')
                    stream.write(data)
                    remaining -= len(data)
            start = hi+1
    return total


def fetch(root, name, digest):
    path = root/name
    need(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), 'public release path stays in its root')
    if path.is_file():
        need(sha256(path) == digest, f'existing release file differs: {path.name}')
        return path.stat().st_size
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(path.suffix + '.part')
    need(part.resolve().is_relative_to(root.resolve()) and not part.is_symlink(), 'resumable temporary file stays in the release root')
    last_error = None
    for attempt in range(8):
        try:
            start = part.stat().st_size if part.exists() else 0
            if start and sha256(part) == digest:
                part.replace(path)
                return start
            if WAVE_PATH.fullmatch(name):
                expected_size = fetch_signal_ranges(name, part, start, attempt)
            else:
                uri = MIRRORS[attempt % len(MIRRORS)]+name
                with urlopen(Request(uri), timeout=20) as response:
                    need(response.status == 200, 'full public metadata object')
                    expected_size = int(response.headers['Content-Length'])
                    part.write_bytes(response.read())
            need(part.stat().st_size == expected_size, f'incomplete transfer: {name}')
            if sha256(part) != digest:
                part.write_bytes(b'')
                raise ValueError(f'published checksum does not match {name}')
            part.replace(path)
            return expected_size
        except (OSError, ValueError) as exc:
            last_error = exc
            if attempt < 7:
                time.sleep(min(1+attempt, 5))
    raise RuntimeError(f'could not fetch {name}: {last_error}') from last_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('signals', 'references', 'catalog'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    root = args.root.resolve()
    need(1 <= args.workers <= 16, 'choose 1 to 16 transfers')
    for name, digest in PINNED.items():
        fetch(root, name, digest)
    signals, checksums = catalog(root)
    if args.kind == 'catalog':
        print(f'{len(signals)} records in the checked HMC v1.1 publication lists', flush=True)
        return
    wanted = signals if args.kind == 'signals' else [p for s in signals for p in files_for(s)[1:]]
    start = time.monotonic()
    errors = []
    size = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        submissions = {pool.submit(fetch, root, name, checksums[name]): name for name in wanted}
        for i, future in enumerate(as_completed(submissions), 1):
            name = submissions[future]
            try:
                size += future.result()
            except (OSError, ValueError, RuntimeError) as exc:
                print(f'{name}: {exc}', flush=True)
                errors.append(name)
            if i == 1 or i % 10 == 0 or i == len(wanted):
                print(f'{args.kind} {i-len(errors)}/{len(wanted)} verified, {size/10**9:.2f} GB, '
                      f'{time.monotonic()-start:.1f} s', flush=True)
    need(not errors, f'{len(errors)} incomplete files: {errors}')


if __name__ == '__main__':
    main()
