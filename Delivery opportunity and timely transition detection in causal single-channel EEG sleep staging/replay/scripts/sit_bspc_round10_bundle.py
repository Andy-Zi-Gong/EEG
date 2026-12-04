"""Package and verify the Round 10 addendum to the cumulative Round 9 archive."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.sit_bspc_round2_bundle import MANIFEST, digest, file_sha, put, require, verify_zip
from scripts.sit_bspc_round10_core import PIN as DESIGN_PIN, ROLES, r5

DATE = '20261201'
BASE = 'b6fdeeffd9b4c051c35a347acc4c17ed458baad6344101c882a7394f05171a3b'
PINS = {
    'layout_fit/fit.json': 'd84c2f59837e7218449aeb8758a2cce957605f9b2a7f8346993cd07a3029bc89',
    'isruc_prediction/sealed.json': 'c6d8ea526ab7018c988eb70840d27ec6a827abacfb57d67061cadb621b341661',
    'policy_score.json': '07ec9ed3b72769bb1cc65d358f51d5e0d3b16ae5f6105c2b1c3b82eb41e440da',
    'layout_score.json': '3ae060a740d4ec9996d77855099f2a4fe4eb5efb86ff6292fe9fd7023941594c',
    'validation_score.json': '3aebeef183a617786d37470e9bb716c8795800c47a9d2474e63773d5ade75068',
    'products/products.json': '8cb01a2243f78175da367b5c916b7cb51150f7f0d774e1b169619023b5e30d51',
}


def artifact_path(run, key):
    if key.startswith('products/'):
        return run/'products_final'/key.split('/', 1)[1]
    return run/key


def authenticated_files(run):
    files = {}

    def receipt(key, pin):
        path = artifact_path(run, key)
        require(file_sha(path) == pin, f'Authenticated {key}')
        files[key] = pin
        return json.loads(path.read_bytes())

    stamp = {name: receipt(name,pin) for name,pin in PINS.items()}
    for key, bank, field, fit in (('policy_score.json', 'policy_counts', 'bank_sha256', None),
                                     ('layout_score.json', 'layout_counts', 'layout_counts_sha256', PINS['layout_fit/fit.json'])):
        for role in ROLES:
            name = f'{bank}/{role}.json'
            recorded = receipt(name, stamp[key]['input_counts'][role])
            if fit is not None:
                require(recorded['fit_sha256'] == fit, 'Consistent eight-layout checkpoint')
            files[f'{bank}/{role}.npz'] = recorded[field]
    models = stamp['layout_fit/fit.json']['models']
    require(set(models) == {str(seed) for seed in r5.SEEDS}, 'Four complete layout fits')
    for seed, model in models.items():
        files[f'layout_fit/shared_{seed}.npz'] = model['weights_sha256']
    rows = stamp['isruc_prediction/sealed.json']['rows']
    require(len(rows) == 100, 'Complete ISRUC-I forecast attempt')
    for record, summary in rows.items():
        if 'sha256' in summary:
            files[f'isruc_prediction/{record}.npz'] = summary['sha256']
    files.update((f'products/{name}',pin) for name,pin in stamp['products/products.json']['products'].items())
    return files


def assemble(args):
    require(file_sha(args.base) == BASE, 'Expected cumulative Round 9 archive')
    require(not args.out.exists() and not args.extract.exists(), 'Use new output and extraction paths')
    repo = args.repo
    parents = ('reports', 'scripts', 'tests')
    patterns = (f'SIT_BSPC_round10_*_{DATE}.*', 'sit_bspc_round10_*.py', 'test_sit_bspc_round10.py')
    paper = f'SIT_BSPC_round10_manuscript_{DATE}.pdf'
    supplement = f'SIT_BSPC_round10_supplement_{DATE}.pdf'
    local = {}
    for parent, pattern in zip(parents, patterns):
        for path in (repo/parent).glob(pattern):
            if path.is_file() and path.suffix in ('.md','.pdf','.tex','.py'):
                local[f'{parent}/{path.name}'] = path
    design = f'decisions/SIT_BSPC_round10_{DATE}.md'
    local[design] = repo/design
    require(file_sha(local[design]) == DESIGN_PIN, 'Issued design protocol')
    require(all((repo/'reports'/name).read_bytes().startswith(b'%PDF-') for name in (paper, supplement)), 'Complete PDFs')
    require(file_sha(repo/'reports'/paper) == args.pdf_sha256, 'PDF-only review of the frozen main text')
    review = f'audits/SIT_BSPC_R10_PDF_only_review_{DATE}.md'
    local[review] = repo/review
    require(args.pdf_sha256 in local[review].read_text(encoding='utf-8'), 'Review cites the same main PDF')
    verified = authenticated_files(args.run)
    manifest = {name: digest(path.read_bytes()) for name,path in local.items()}
    root = 'evidence/round10/'
    manifest.update((root+name,pin) for name,pin in verified.items())
    index = dict(PINS, prior_zip_sha256=BASE)
    raw_index = (json.dumps(index, sort_keys=True, indent=2)+'\n').encode('utf-8')
    manifest[root+'pins.json'] = digest(raw_index)
    with ZipFile(args.out, 'x') as package:
        for name, pin in sorted(manifest.items()):
            if name in local:
                raw = local[name].read_bytes()
            elif name == root+'pins.json':
                raw = raw_index
            else:
                raw = artifact_path(args.run, name[len(root):]).read_bytes()
            require(digest(raw) == pin, f'Authenticated ZIP entry {name}')
            put(package, name, raw)
        put(package, MANIFEST, ''.join(f'{pin}  {name}\n' for name,pin in sorted(manifest.items())).encode())
    require(verify_zip(args.out, args.extract) == manifest, 'Addendum coverage and byte integrity')
    print(f'R10 addendum verified, {len(manifest)} entries plus the SHA-256 manifest.\nSHA256={file_sha(args.out)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('base','repo','run','out','extract'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--pdf-sha256', required=True)
    assemble(parser.parse_args())
