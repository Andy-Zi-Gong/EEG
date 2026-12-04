"""Prepare signed inputs, replay both scores, or package the Round 13 experiment."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts import sit_bspc_round12_reproduce as prior

SCRIPTS = ('schedules', 'selector', 'score', 'reproduce')
DESIGNS = tuple(f'decisions/SIT_BSPC_round13_{part}_20261203.md' for part in ('schedules', 'third_epoch'))
PRODUCTS = ('README.md', '复用对照与第三段选择.md', 'Manuscript_insert.md')


def prepare(archives, out, counts_only):
    prior.extract_inputs(archives, out, counts_only)
    name, expected_archive = prior.USUAL_ARCHIVES[10]
    archive = archives/name
    if prior.sha_file(archive) != expected_archive:
        raise ValueError(f'Unexpected original layout archive {archive}')
    prefixes = ('evidence/round10/layout_counts/', 'evidence/round10/layout_score.json')
    if not counts_only:
        prefixes += ('evidence/round10/layout_fit/',)
    number = 0
    with ZipFile(archive) as zipped:
        for entry, expected in prior.inventory(zipped).items():
            if not entry.startswith(prefixes):
                continue
            path = out/entry
            if not path.resolve().is_relative_to(out.resolve()):
                raise ValueError(f'Unsafe original archive path {entry}')
            if not path.exists():
                data = zipped.read(entry)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f'Invalid original archive member {entry}')
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as dst:
                    dst.write(data)
            if prior.sha_file(path) != expected:
                raise ValueError(f'Divergent original layout input {entry}')
            number += 1
    if number != (7 if counts_only else 12):
        raise ValueError('Incomplete set of audited original layout files')
    print(f'R10 layout addendum: {number} authenticated inputs', flush=True)


def replay(evidence, run, out):
    from scripts import sit_bspc_round13_schedules as schedules
    from scripts import sit_bspc_round13_score as selector_score

    out.mkdir(parents=True, exist_ok=False)
    schedules.selection(evidence, run/'schedule_counts', out/'schedules.json')
    selector_score.measure(evidence, run/'selector_counts', run/'fit', out/'selector.json')
    for name in ('schedules.json', 'selector.json'):
        if prior.sha_file(out/name) != prior.sha_file(run/name):
            raise ValueError(f'Replay differs from the issued score {name}')
        print(f'Byte identical: {name}', flush=True)


def pack(run, products, out):
    items = {name: Path(name) for name in (*DESIGNS, 'tests/test_sit_bspc_round13.py',
                                         *(f'scripts/sit_bspc_round13_{part}.py' for part in SCRIPTS),
                                         *(f'scripts/sit_bspc_round12_{part}.py' for part in
                                           ('fusion', 'score', 'history', 'reproduce')))}
    for folder in ('schedule_counts', 'selector_counts'):
        for role in ('discovery', 'holdout', 'isruc'):
            for extension in ('npz', 'json'):
                relative = f'{folder}/{role}.{extension}'
                items[f'run/{relative}'] = run/relative
    for name in ('fit/fit.json', 'schedules.json', 'selector.json'):
        items['run/'+name] = run/name
    for name in PRODUCTS:
        items['products/'+name] = products/name
    manifest = {entry: prior.sha_file(path) for entry, path in sorted(items.items())}
    with ZipFile(out, 'x', ZIP_DEFLATED, compresslevel=6) as zipped:
        for name, path in sorted(items.items()):
            zipped.write(path, name)
        zipped.writestr(prior.MANIFEST, ''.join(f'{pin}  {path}\n' for path, pin in manifest.items()))
    with ZipFile(out) as zipped:
        if prior.inventory(zipped) != manifest or set(zipped.namelist()) != set(items) | {prior.MANIFEST}:
            raise ValueError('Invalid replay archive manifest')
        for entry, pin in manifest.items():
            if hashlib.sha256(zipped.read(entry)).hexdigest() != pin:
                raise ValueError(f'Archive hash mismatch {entry}')
    print(f'{len(items)} verified entries, {out.stat().st_size:,} bytes\nSHA256 {prior.sha_file(out)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='action', required=True)
    prep = modes.add_parser('prepare')
    prep.add_argument('--archives', type=Path, required=True)
    prep.add_argument('--out', type=Path, required=True)
    prep.add_argument('--counts-only', action='store_true')
    for mode, flags in (('replay', ('evidence', 'run', 'out')), ('pack', ('run', 'products', 'out'))):
        sub = modes.add_parser(mode)
        for flag in flags:
            sub.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.archives, args.out, args.counts_only)
    elif args.action == 'replay':
        replay(args.evidence, args.run, args.out)
    else:
        pack(args.run, args.products, args.out)


if __name__ == '__main__':
    main()
