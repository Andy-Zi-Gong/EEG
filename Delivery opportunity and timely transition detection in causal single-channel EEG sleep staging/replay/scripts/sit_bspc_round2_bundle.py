"""Assemble, checksum and optionally extract the cumulative BSPC evidence bundle."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


PRIOR = '824d9399a8ddc725167ebe2ef8a71a93e836202ea55dd76fcd932b8261c73220'
FILE = 'SIT_BSPC_round2_'
DATE = '_20261201'
MANIFEST = 'SHA256SUMS.txt'
RUN = 'evidence/round2/'
PINS = {
    'round2_counts.npz': '93411a86db81b290f0c075702f5a0e164ee5d5b53acb359d67f645769f3f1594',
    'round2_input.json': '77b1cfa993f731ff73a68f0ff88effae6c3ce6185c412df0b25c0c5ecbbc077a',
    'round2_score.json': '2e027cb14c78e49be96815755028483ccbe007af4d9325b4a907a682c52faf53',
    'fits/fit.json': 'a6a8ff3106c22703c3a13958cce6f601bc60f5ea5214bd5d6109c6cfb9156bf5',
    'fits/source.json': '6c5d5522ecd00bbcf6a5f478eaa54cba5b08f940ca92dfd08b297c579d224420',
    'hmc_mgh/sealed.json': '5e961b9c588148db61d5bcd5ae3883096f2cfe612e316efd683d350672bf9968',
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def verify_zip(archive, extract=None):
    listed = {}
    with ZipFile(archive) as z:
        for row in z.read(MANIFEST).decode('utf-8').splitlines():
            value, name = row.split('  ', 1)
            posix = PurePosixPath(name)
            require(re.fullmatch(r'[0-9a-f]{64}', value) and name not in listed and
                    not posix.is_absolute() and not any(p in ('.', '..') for p in posix.parts) and
                    ':' not in name and '\\' not in name and posix.as_posix() == name,
                    f'unsafe or duplicate payload: {name}')
            listed[name] = value
        require(len(z.namelist()) == len(listed)+1 and set(z.namelist()) == set(listed) | {MANIFEST}, 'exact archive coverage')
        if extract is not None:
            extract.mkdir(parents=True, exist_ok=False)
        for name, value in listed.items():
            raw = z.read(name)
            require(digest(raw) == value, 'digest mismatch: '+name)
            if extract is not None:
                target = extract/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
        if extract is not None:
            (extract/MANIFEST).write_bytes(z.read(MANIFEST))
    return listed


def put(z, name, raw):
    record = ZipInfo(name, (2026, 12, 1, 0, 0, 0))
    record.create_system = 3
    record.external_attr = (0o100755 if name.endswith('.sh') else 0o100644) << 16
    z.writestr(record, raw, compress_type=ZIP_DEFLATED, compresslevel=6)


def assemble(args):
    require(file_sha(args.prior) == PRIOR and not args.out.exists(), 'pinned prior bundle; new output')
    prior = verify_zip(args.prior)
    assert len(prior) == 2045
    inventory = {('README_prior_revision.md' if name == 'README.md' else name): name for name in prior}
    repo = args.repo
    readme = repo/'reports'/(FILE+'reproducibility'+DATE+'.md')
    local = {'README.md': readme}
    for subdir, prefix, extensions in (('reports', FILE, ('.tex', '.md', '.pdf', '.csv', '.txt')),
                                      ('audits', FILE, ('.md',)), ('decisions', FILE, ('.md',)),
                                      ('scripts', 'sit_bspc_round2_', ('.py',)),
                                      ('scripts', 'run_sit_bspc_round2_', ('.sh',)), ('tests', 'test_sit_bspc_round2', ('.py',))):
        for path in (repo/subdir).glob(prefix+'*'):
            if path.suffix in extensions:
                local[subdir+'/'+path.name] = path
    intake = 'scripts/sit_jbhi_two_timescale_intake.py'
    local[intake] = repo/intake
    r = args.run
    for name in ('round2_counts.npz', 'round2_input.json', 'round2_score.json'):
        local[RUN+name] = r/'complete'/name
    for folder, pattern, n in [('fits', 'CNN_*.npz', 8), ('fits', '*.json', 10),
                               ('hmc_mgh', '*.npz', 192), ('hmc_mgh', 'sealed.json', 1)]:
        paths = sorted((r/folder).glob(pattern))
        require(len(paths) == n, f'complete {folder}/{pattern}')
        local.update((RUN+folder+'/'+p.name, p) for p in paths)
    require(all(file_sha(local[RUN+p]) == v for p, v in PINS.items()) and inventory.keys().isdisjoint(local),
            'pinned new outputs; no replacement of prior material')
    for pdf in ('manuscript', 'supplement'):
        p = local['reports/'+FILE+pdf+DATE+'.pdf']
        require(p.is_file() and p.stat().st_size > 10000 and p.read_bytes().startswith(b'%PDF-'), 'built PDF: '+pdf)
    # Only the previous vetted archive and explicitly scoped additions enter the bundle.
    manifest = []
    with ZipFile(args.prior) as original, ZipFile(args.out, 'x') as out:
        for name in sorted(inventory.keys() | local.keys()):
            raw = original.read(inventory[name]) if name in inventory else local[name].read_bytes()
            put(out, name, raw)
            manifest.append(f'{digest(raw)}  {name}\n')
        put(out, MANIFEST, ''.join(manifest).encode('utf-8'))
    checked = verify_zip(args.out, args.extract)
    require(all(checked[new] == prior[old] for new, old in inventory.items()), 'prior bundle reproduced exactly')
    print(f'{len(checked)} verified payloads; {args.out.stat().st_size:,} bytes')
    print('ROUND2_BUNDLE_SHA256='+file_sha(args.out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('prior', 'repo', 'run', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--extract', type=Path)
    assemble(p.parse_args())


if __name__ == '__main__':
    main()
