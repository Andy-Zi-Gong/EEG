"""Recompute the Round 11 score receipt and products from archived counts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from scripts import sit_bspc_mgh_release as io


def replay(evidence, output):
    pins = io.json_checked(evidence/'pins.json')
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MPLBACKEND='Agg', SOURCE_DATE_EPOCH='1796083200', PYTHONIOENCODING='utf-8')
    score, products = output/'score.json', output/'products'
    command = [sys.executable, '-B', '-u', '-m']
    subprocess.run([*command, 'scripts.sit_bspc_round11_score', '--counts', str(evidence/'counts'),
                    '--fit-sha256', pins['fit/fit.json'], '--out', str(score)], check=True, env=env)
    io.json_checked(score, pins['score.json'])
    subprocess.run([*command, 'scripts.sit_bspc_round11_products', '--score', str(score),
                    '--score-sha256', pins['score.json'], '--out', str(products)], check=True, env=env)
    expected = io.json_checked(evidence/'products/products.json', pins['products/products.json'])['products']
    actual = io.json_checked(products/'products.json')['products']
    io.require(actual.keys() == expected.keys(), 'Same report products')
    for name, digest in expected.items():
        expected_bytes = io.file_sha(evidence/'products'/name)
        io.require(digest == expected_bytes and actual[name] == io.file_sha(products/name),
                   f'Valid product receipts for {name}')
        if name.endswith(('.tex','.csv')):
            io.require(actual[name] == digest, f'Byte-exact numerical product {name}')
    same = sum(actual[name] == digest for name, digest in expected.items())
    print(f'Validated the score receipt and {len(expected)} report products ({same} byte-identical).', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=Path('evidence/round11'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    replay(args.evidence, args.out)
