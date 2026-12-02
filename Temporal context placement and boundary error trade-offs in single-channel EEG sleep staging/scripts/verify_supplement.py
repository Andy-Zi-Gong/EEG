"""Recreate supplementary Tables S4 and S10 and the joint-attainment CSV."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round11_score as score
from scripts.sit_bspc_round10_products import est, pct_tuple


REFERENCES = ('MGH verification', 'ISRUC-I R1', 'ISRUC-I R2')
ARMS = (('adjacent', 'MLP'), ('smooth_a', 'Averaging'), ('markov_a', 'Markov'), ('linear_a', 'Affine'))
METRICS = ('miss', 'correct_pair', 'wrong_pair', 'recall_N1')


def write_table(path, align, header, rows):
    lines = [r'\begin{tabular}{'+align+'}', r'\toprule', ' & '.join(header)+r' \\', r'\midrule']
    lines.extend(r'\addlinespace' if row is None else ' & '.join(row)+r' \\' for row in rows)
    lines.extend((r'\bottomrule', r'\end{tabular}'))
    # Match the line endings of the two source fragments in the submission ZIP.
    with path.open('x', encoding='utf-8', newline='\r\n') as file:
        file.write('\n'.join(lines)+'\n')


def common_floor(source, out):
    rates = {}
    with source.open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            reference = row['reference']
            floor = 65 if reference == REFERENCES[0] else 55
            if (reference not in REFERENCES or row['arm'] not in dict(ARMS)
                    or row['mode'] != 'expanded_miss' or row['floor'] == 'relative'):
                continue
            if float(row['floor']) == floor:
                key = int(float(row['cap'])), row['arm'], reference
                if key in rates:
                    raise ValueError(f'Duplicate operating point: {key}')
                rates[key] = pct_tuple([float(row[k]) for k in ('false_cut','miss','correct_pair','ba')])
    rows = []
    for cap in (16, 18, 21):
        if rows:
            rows.append(None)
        for index, (arm, label) in enumerate(ARMS):
            cap_cell = f'{cap}\\%' if index == 0 else ''
            rows.append([cap_cell, label, *(rates[cap, arm, reference] for reference in REFERENCES)])
    write_table(out/'Common_floor_operating_points.tex', 'rlccc', ('FC cap','Readout',*REFERENCES), rows)


def joint_attainment(count_dir, frozen, out):
    receipts, digests = score.load_receipts(count_dir, frozen['fit_sha256'])
    score.io.require(digests == frozen['input_counts'], 'Same bank receipts as the replayed score')
    subjects = receipts['isruc']['scored']
    assignment = score.r10.folds(subjects)
    score.io.require(dict(zip(subjects, assignment.tolist())) == frozen['fold_assignments'], 'Same study folds')
    samples = score.stratified(assignment, np.random.default_rng(20261229))
    setting = (16., 'common')
    estimates = []
    with np.load(count_dir/'isruc.npz', allow_pickle=False) as bank:
        for arm in ('adjacent', 'markov_a'):
            rates = score.r10.average(score.c.rates(bank[arm], bank['support']), -2)
            fit = score.crossfit(rates, assignment, samples, (setting,))[setting]
            estimates.append(fit['values'])
    mlp, markov = estimates
    paired = score.paired(mlp, markov)
    expected = frozen['contrasts']['local']['16/common']['adjacent-markov_a']
    score.io.require(paired == expected, 'Same complete-pair contrast as the replayed score')
    joint = score.compliant(mlp, 55.) & score.compliant(markov, 55.)
    score.io.require(joint[0].all(), 'Both methods meet both targets in the observed cohort')
    selected = joint[1:].sum(axis=0).tolist()
    conditional = np.asarray(score.interval(np.where(joint[..., None], mlp - markov, np.nan)))
    columns = ('reference', 'calibration_fc_cap_percent', 'calibration_ba_floor_percent',
               'held_out_fc_cap_percent', 'held_out_ba_floor_percent', 'total_bootstrap_draws',
               'paired_complete_draws', 'jointly_compliant_draws', 'metric', 'mlp_minus_markov_pp',
               'conditional_percentile_95_lower_pp', 'conditional_percentile_95_upper_pp')
    table_rows = []
    with (out/'Joint_compliance_sensitivity.csv').open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(columns)
        for index, reference in enumerate(REFERENCES[1:]):
            complete = paired['qualifying_draws'][index]
            retained = selected[index]
            cells = [f'R{index + 1}', f'{retained}/{complete}']
            for metric in METRICS:
                triple = conditional[index, score.c.PANELS.index(metric)]
                cells.append(est(triple))
                writer.writerow((reference, 16, 55, 18, 55, score.REPLICATES, complete, retained,
                                 metric, *(format(value, '.17g') for value in triple)))
            table_rows.append(cells)
    write_table(out/'Joint_attainment_sensitivity.tex', 'lrrrrr',
                ('Reference','Draws','Exact miss','Correct pair','Wrong pair','N1 recall'), table_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('counts', 'score', 's3', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--score-sha256', required=True)
    args = parser.parse_args()
    common_floor(args.s3, args.out)
    joint_attainment(args.counts, score.io.json_checked(args.score, args.score_sha256), args.out)


if __name__ == '__main__':
    main()
