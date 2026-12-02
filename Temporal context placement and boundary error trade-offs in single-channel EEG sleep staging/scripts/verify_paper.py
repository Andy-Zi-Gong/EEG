"""Regenerate and verify the numerical exhibits from the study's count banks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ROLES = ('discovery', 'holdout', 'isruc')


def verify(path, expected, exact=True):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected and exact:
        raise ValueError(f'SHA-256 mismatch for {path}: {actual} != {expected}')
    if actual != expected:
        print(f'Figure generated with different PDF bytes: {path}', flush=True)


def run(module, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MPLBACKEND='Agg', SOURCE_DATE_EPOCH='1796083200',
               PYTHONIOENCODING='utf-8')
    subprocess.run([sys.executable, '-B', '-u', '-m', f'scripts.{module}',
                    *map(str, args)], cwd=ROOT, env=env, check=True)


def original_grid(evidence, output, round_n, pins):
    prefix = f'sit_bspc_round{round_n}'
    calibration, score = output/'calibration.json', output/'score.json'
    count_dir = evidence/'counts'
    count_flags = [f'--{role}-sha256={pins["counts"][role]}' for role in ROLES]
    run(prefix+'_score', 'calibrate', '--counts', count_dir, count_flags[0], '--out', calibration)
    verify(calibration, pins['calibration'])
    run(prefix+'_score', 'score', '--counts', count_dir, *count_flags,
        '--calibration', calibration, '--calibration-sha256', pins['calibration'], '--out', score)
    verify(score, pins['score'])
    extra = []
    if round_n == 6:
        replication = output/'replication.json'
        run(prefix+'_replication', '--counts', count_dir, '--score', score,
            '--score-sha256', pins['score'], '--out', replication)
        verify(replication, pins['replication'])
    if round_n == 7:
        extra = ['--wave-score', output.parent/'round6/score.json']
    flag = '--score-sha256' if round_n == 6 else '--sha256'
    run(prefix+'_products', '--score', score, flag, pins['score'], *extra, '--out', output/'products')


def layout_results(evidence, output, pins):
    policy = output/'policy_score.json'
    layout = output/'layout_score.json'
    validation = output/'validation_score.json'
    run('sit_bspc_round10_score', '--counts', evidence/'policy_counts', '--out', policy)
    verify(policy, pins['policy_score'])
    run('sit_bspc_round10_layouts', 'score', '--counts', evidence/'layout_counts',
        '--fit-sha256', pins['layout_fit'], '--out', layout)
    verify(layout, pins['layout_score'])
    run('sit_bspc_round10_validation', '--counts', evidence/'policy_counts',
        '--score', policy, '--score-sha256', pins['policy_score'], '--out', validation)
    verify(validation, pins['validation_score'])
    run('sit_bspc_round10_products', '--policy', policy, '--policy-sha256', pins['policy_score'],
        '--layout', layout, '--layout-sha256', pins['layout_score'], '--validation', validation,
        '--validation-sha256', pins['validation_score'], '--out', output/'products')


def calibration_results(evidence, output, pins):
    score = output/'score.json'
    run('sit_bspc_round11_score', '--counts', evidence/'counts',
        '--fit-sha256', pins['fit'], '--out', score)
    verify(score, pins['score'])
    run('sit_bspc_round11_products', '--score', score, '--score-sha256', pins['score'],
        '--out', output/'products')
    run('verify_supplement', '--counts', evidence/'counts', '--score', score,
        '--score-sha256', pins['score'], '--s3', output/'products/SIT_BSPC_round11_sensitivity_20261202.csv',
        '--out', output/'products')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', required=True, type=Path, help='directory containing round6, round7, round8, round10 and round11')
    parser.add_argument('--out', required=True, type=Path, help='new directory for generated scores, tables and figures')
    args = parser.parse_args()
    evidence, out = args.evidence.resolve(strict=True), args.out.resolve()
    pins = json.loads((ROOT/'verification.json').read_text(encoding='utf-8'))
    out.mkdir(parents=True, exist_ok=False)
    for round_n in (6, 7, 8, 10, 11):
        name = f'round{round_n}'
        source, destination = evidence/name, out/name
        destination.mkdir()
        if round_n < 10:
            original_grid(source, destination, round_n, pins[name])
        elif round_n == 10:
            layout_results(source, destination, pins[name])
        else:
            calibration_results(source, destination, pins[name])
        for name, expected in pins[name]['exhibits'].items():
            verify(destination/'products'/name, expected, exact=not name.endswith('.pdf'))
    print('Verified all score receipts and frozen numerical exhibits. Figures regenerated.', flush=True)


if __name__ == '__main__':
    main()
