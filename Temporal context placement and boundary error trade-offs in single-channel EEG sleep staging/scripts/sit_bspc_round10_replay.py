"""Regenerate the manuscript results from archived subject-level count banks."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from scripts import sit_bspc_mgh_release as io


def run_module(module, *arguments):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MPLBACKEND='Agg', SOURCE_DATE_EPOCH='1796083200', PYTHONIOENCODING='utf-8')
    subprocess.run([sys.executable, '-B', '-u', '-m', f'scripts.sit_bspc_round10_{module}',
                    *map(str, arguments)], check=True, env=env)


def replay(evidence, output):
    reference = io.json_checked(evidence/'pins.json')
    output.mkdir(parents=True, exist_ok=False)
    counts = evidence/'policy_counts'
    policy = output/'policy_score.json'
    layout = output/'layout_score.json'
    validation = output/'validation_score.json'
    run_module('score', '--counts', counts, '--out', policy)
    io.json_checked(policy, reference['policy_score.json'])
    run_module('layouts', 'score', '--counts', evidence/'layout_counts',
               '--fit-sha256', reference['layout_fit/fit.json'], '--out', layout)
    io.json_checked(layout, reference['layout_score.json'])
    run_module('validation', '--counts', counts, '--score', policy, '--score-sha256',
               reference['policy_score.json'], '--out', validation)
    io.json_checked(validation, reference['validation_score.json'])
    products = output/'products'
    run_module('products', '--policy', policy, '--policy-sha256', reference['policy_score.json'],
               '--layout', layout, '--layout-sha256', reference['layout_score.json'],
               '--validation', validation, '--validation-sha256', reference['validation_score.json'], '--out', products)
    expected = io.json_checked(evidence/'products/products.json', reference['products/products.json'])['products']
    actual = io.json_checked(products/'products.json')['products']
    io.require(actual.keys() == expected.keys(), 'Same generated products')
    for name, digest in expected.items():
        if name.endswith(('.tex','.csv')):
            io.require(actual[name] == digest, f'Matching numerical product: {name}')
    print(f'Validated three score receipts and {len(expected)} generated products ({sum(a==expected[n] for n,a in actual.items())} byte-identical).', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=Path('evidence/round10'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    replay(args.evidence, args.out)
