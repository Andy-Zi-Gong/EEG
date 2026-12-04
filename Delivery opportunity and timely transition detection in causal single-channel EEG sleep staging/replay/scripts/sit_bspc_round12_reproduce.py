"""Verify original inputs, replay scores, or package the R12 supplement."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile


USUAL_ARCHIVES = {
    9: ('SIT_BSPC_round9_reproducibility_20261201.zip',
        'b6fdeeffd9b4c051c35a347acc4c17ed458baad6344101c882a7394f05171a3b'),
    10: ('SIT_BSPC_round10_reproducibility_20261201.zip',
         'e76f5098f95d8326a140d863a102a9f0636f61110e4e09ef685c63e386f95666'),
    11: ('SIT_BSPC_round11_reproducibility_20261202.zip',
         '0ad22ebdc7140cf4e6e76903a7e86e24476d5ce99b38d0182de84667fb560094'),
}
ORIGINAL_INPUTS = {
    9: ('round3/discovery/', 'round3/holdout/', 'round4/source/',
        'round4/predictions/discovery/sealed.json', 'round4/predictions/holdout/sealed.json',
        'round5/source/', 'round5/cache/', 'round6/counts/', 'round6/predictions/',
        'round6/predictions_isruc_final/', 'round7/fit/', 'round7/predictions/',
        'round8/counts/', 'round8/predictions/'),
    10: ('round10/isruc_prediction/',),
    11: ('round11/counts/', 'round11/score.json'),
}
MANIFEST = 'SHA256SUMS.txt'
DESIGNS = ('decisions/SIT_BSPC_round12_adaptive_fusion_20261203.md',
           'decisions/SIT_BSPC_round12_history_selection_20261203.md')
SCRIPTS = ('fusion', 'history', 'score', 'reproduce', 'products')


def sha_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def inventory(archive):
    return {name: pin for pin, name in (line.split('  ', 1) for line in
            archive.read(MANIFEST).decode('utf-8').splitlines())}


def extract_inputs(archives, out, replay_only):
    for round_id, (name, digest) in USUAL_ARCHIVES.items():
        if replay_only and round_id != 11:
            continue
        path = archives/name
        if sha_file(path) != digest:
            raise ValueError(f'Unexpected archive digest for {path.name}')
        with ZipFile(path) as zipped:
            pins = inventory(zipped)
            folders = tuple('evidence/'+p for p in ORIGINAL_INPUTS[round_id])
            count = 0
            for entry, pin in sorted(pins.items()):
                if not entry.startswith(folders):
                    continue
                target = out/Path(*PurePosixPath(entry).parts)
                if not target.resolve().is_relative_to(out.resolve()):
                    raise ValueError(f'Unsafe archive entry {entry}')
                if target.exists() and sha_file(target) == pin:
                    count += 1
                    continue
                if target.exists():
                    raise FileExistsError(f'Conflicting archive input {target}')
                payload = zipped.read(entry)
                if hashlib.sha256(payload).hexdigest() != pin:
                    raise ValueError(f'Unexpected digest for {entry}')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                count += 1
            print(f'R{round_id}: {count} authenticated inputs', flush=True)


def replay(evidence, run, out):
    out.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       PYTHONIOENCODING='utf-8')
    for mode, score, fit, counts in (('score', 'score.json', 'fit', 'counts'),
                                     ('history', 'history_score.json', 'history_fit', 'history_counts')):
        stage = ['score'] if mode == 'history' else []
        subprocess.run([sys.executable, '-B', '-u', '-m', f'scripts.sit_bspc_round12_{mode}', *stage,
                        '--evidence', str(evidence), '--fit', str(run/fit), '--counts', str(run/counts),
                        '--out', str(out/score)], check=True, env=environment)
        if sha_file(out/score) != sha_file(run/score):
            raise ValueError(f'Replayed {score} differs from the archived result')
        print(f'Byte-identical {score}', flush=True)


def pack(run, products, out):
    entries = {name: Path(name) for name in (*DESIGNS, 'tests/test_sit_bspc_round12.py',
               *(f'scripts/sit_bspc_round12_{part}.py' for part in SCRIPTS))}
    for folder in ('fit', 'history_fit', 'counts', 'history_counts'):
        entries.update((f'run/{folder}/{p.name}', p) for p in (run/folder).iterdir()
                       if p.suffix in ('.json', '.npz'))
    for name in ('score.json', 'history_score.json'):
        entries['run/'+name] = run/name
    for name in ('README.md', '结果与写入建议.md', 'Manuscript_insert.md', 'operating_points.csv', 'paired_effects.csv'):
        entries['products/'+name] = products/name
    manifest = dict((entry, sha_file(p)) for entry, p in sorted(entries.items()))
    with ZipFile(out, 'x', compression=ZIP_DEFLATED, compresslevel=6) as zipped:
        for entry, p in sorted(entries.items()):
            zipped.write(p, entry)
        zipped.writestr(MANIFEST, ''.join(f'{sha}  {entry}\n' for entry, sha in manifest.items()))
    with ZipFile(out) as zipped:
        if inventory(zipped) != manifest or set(zipped.namelist()) != set(entries) | {MANIFEST}:
            raise ValueError('Unexpected archive directory or manifest')
        for entry, pin in manifest.items():
            if hashlib.sha256(zipped.read(entry)).hexdigest() != pin:
                raise ValueError(f'Archive member digest mismatch for {entry}')
    print(f'{len(entries)} verified archive files, {out.stat().st_size:,} bytes\nSHA256 {sha_file(out)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    prepare = stages.add_parser('prepare')
    prepare.add_argument('--archives', type=Path, required=True)
    prepare.add_argument('--out', type=Path, required=True)
    prepare.add_argument('--replay-only', action='store_true')
    for stage, options in (('replay', ('evidence', 'run', 'out')), ('pack', ('run', 'products', 'out'))):
        sub = stages.add_parser(stage)
        for arg in options:
            sub.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'prepare':
        extract_inputs(args.archives, args.out, args.replay_only)
    elif args.stage == 'replay':
        replay(args.evidence, args.run, args.out)
    else:
        pack(args.run, args.products, args.out)


if __name__ == '__main__':
    main()
