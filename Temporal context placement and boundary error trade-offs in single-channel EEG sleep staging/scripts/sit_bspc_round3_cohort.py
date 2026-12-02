"""Lock a nonoverlapping MGH holdout and acquire only waveform files."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_mgh_release as io


PLAN = Path('decisions/SIT_BSPC_round3_20261201.md')
PIN = 'e7846b21fe49baad0075c27c7f56fa52a45327d034e4ef4c12b10ffdc7b5bff6'
PREFIX = b'SIT-BSPC-MGH-holdout-v1:'
SIZE = 192
BASE_SCORE = '0ff2e2f6c9b24249064bd0ffae4c201e34f17a275e4ad9f025ce2fbc6cbad6fb'
HMC_FIT = 'a6a8ff3106c22703c3a13958cce6f601bc60f5ea5214bd5d6109c6cfb9156bf5'
HMC_INPUT = '6c5d5522ecd00bbcf6a5f478eaa54cba5b08f940ca92dfd08b297c579d224420'
HMC_PRED = '5e961b9c588148db61d5bcd5ae3883096f2cfe612e316efd683d350672bf9968'
REFIT_FIT = '0f850c955762af4d7ab03ffc3d1d277f4b00145707feed508568e6de1af6a081'
require = io.require


def protocol():
    require(io.file_sha(PLAN) == PIN, 'fixed holdout protocol')
    return PIN


def eligible(catalog, demo):
    ids = [(x.removesuffix('/')) for x in (catalog/'training/RECORDS').read_text(encoding='ascii').splitlines()]
    require(len(ids) == len(set(ids)) == 994 and all(io.RECORD_PATTERN.fullmatch(x) for x in ids), 'public training roster')
    return sorted(x for x in ids if demo[x]['Age'].isdigit() and int(demo[x]['Age']) >= 18)


def choose(ids, excluded):
    return sorted(sorted(set(ids)-set(excluded), key=lambda x: io.hashlib.sha256(PREFIX+x.encode('ascii')).digest())[:SIZE])


def register(args):
    protocol()
    require(not args.out.exists(), 'do not overwrite the locked roster')
    origin, _, demo, total = io.catalog(args.catalog)
    ids = eligible(args.catalog, demo)
    require(len(ids) == total, 'same adult criteria')
    p = args.prior
    base = io.json_checked(p/'scored_aligned.json', BASE_SCORE)
    require(origin == base['recording_counts']['records'], 'original roster from release and locked score')
    files = ('mgh_wave/cohort.json', 'mgh_wave/complete.json', 'mgh_original/sealed.json',
             'mgh_factorial/sealed.json', 'revision/refit/sealed.json', 'round2/hmc_mgh/sealed.json',
             'round2/round2_input.json')
    prior = {}
    for key in files:
        data = io.json_checked(p/key)
        if key.endswith('cohort.json'):
            roster = data['records']
        elif key.endswith('round2_input.json'):
            roster = data['roster']['mgh']
        elif isinstance(data['rows'], dict):
            roster = list(data['rows'])
        else:
            roster = [r['record'] for r in data['rows']]
        require(roster == origin, f'same discovery roster: {key}')
        prior[key] = io.file_sha(p/key)
    parts = args.catalog/'training'
    downloaded = sorted(x.name for x in parts.iterdir() if x.is_dir() and io.RECORD_PATTERN.fullmatch(x.name))
    used = sorted(set(origin) | set(downloaded))
    selection = choose(ids, used)
    require(len(selection) == SIZE and set(used).isdisjoint(selection) and set(used) <= demo.keys(), 'disjoint fixed holdout')
    doc = dict(protocol_sha256=PIN, base_score_sha256=BASE_SCORE, prior_manifests=prior,
               released_metadata=io.PINNED, prefix=PREFIX.decode('ascii'), prior_local_roster=downloaded,
               excluded=used, available_adults=len(set(ids)-set(used)), roster=selection,
               age_0_25_50_75_100=np.percentile([int(demo[x]['Age']) for x in selection], [0,25,50,75,100]).tolist(),
               female=sum(demo[x]['Sex']=='F' for x in selection),
               registered_at_utc=datetime.now(timezone.utc).isoformat(), target_labels_opened=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('HOLDOUT_ROSTER_SHA256='+io.json_atomic(args.out, doc), flush=True)
    print(f'{len(selection)} of {doc["available_adults"]} available adult IDs; {len(used)} excluded', flush=True)


def check_roster(path, digest, catalog):
    protocol()
    doc = io.json_checked(path, digest)
    origin, sums, demo, _ = io.catalog(catalog, fetch=True)
    ids = eligible(catalog, demo)
    require(doc['protocol_sha256'] == PIN and doc['prefix'] == PREFIX.decode('ascii') and
            doc['released_metadata'] == io.PINNED and doc['base_score_sha256'] == BASE_SCORE and
            doc['target_labels_opened'] == 0 and doc['excluded'] == sorted(set(origin) | set(doc['prior_local_roster'])) and
            doc['roster'] == choose(ids, doc['excluded']) and len(doc['roster']) == SIZE,
            'unaltered deterministic holdout roster')
    return doc, sums


def acquire_record(root, name, sums):
    head, signal, _, _ = io.keys(name)
    header = io.read_header(io.signed_object(root, head, sums[head]), name)
    row = dict(record=name, header=header, head_sha256=sums[head], signal_sha256=sums[signal])
    if 'reason' not in header:
        length = 24+2*header['width']*header['n_samples']
        io.signed_object(root, signal, sums[signal], length)
        row['bytes'] = length
    return row


def acquire(args):
    require(not args.out.exists() and 1 <= args.workers <= 16, 'new acquisition seal and bounded readers')
    doc, sums = check_roster(args.roster, args.roster_sha256, args.raw)
    ready = {}
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(acquire_record, args.raw, name, sums): name for name in doc['roster']}
        for job in as_completed(jobs):
            name = jobs[job]
            ready[name] = job.result()
            if len(ready)%8 == 0:
                print(f'Waveform acquisitions: {len(ready)}/{SIZE}; {sum(x.get("bytes", 0) for x in ready.values())/1e9:.2f} GB; '
                      f'{perf_counter()-start:.1f} s', flush=True)
    summary = dict(protocol_sha256=PIN, roster_sha256=args.roster_sha256,
                   rows=[ready[r] for r in doc['roster']], target_labels_opened=0,
                   wave_decoder_sha256=io.file_sha(Path(io.__file__)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('HOLDOUT_WAVE_SHA256='+io.json_atomic(args.out, summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    p = sub.add_parser('register')
    for k in ('catalog', 'prior', 'out'):
        p.add_argument('--'+k, type=Path, required=True)
    p = sub.add_parser('acquire')
    for k in ('roster', 'raw', 'out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--roster-sha256', required=True)
    p.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    (register if args.operation == 'register' else acquire)(args)


if __name__ == '__main__':
    main()
