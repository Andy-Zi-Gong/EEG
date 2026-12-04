"""Generate the fixed-clock main table and Supplementary Section S28."""
import argparse
import hashlib
import json
from pathlib import Path

REPORT_SHA = 'f7ede019605ee1449666572843234393c125177e68b3f06ef5abc4e77ab49643'
MODEL = {'waveform_cnn': 'Waveform CNN', 'cnn_gru': 'CNN--GRU', 'spectral_attention': 'Spectral attention'}


def pair(a, d):
    return f'{a:.2f} / {d:.2f}'


def est(interval):
    return r'\est{' + '}{'.join(f'{x:.2f}' for x in interval) + '}' if interval[0] is not None else '--'


def row(*cells):
    return ' & '.join(map(str, cells)) + r' \\'


def tabular(columns, header, rows):
    return '\n'.join([r'\begin{tabular}{@{}' + columns + '@{}}', r'\toprule', row(*header),
                      r'\midrule', *rows, r'\bottomrule', r'\end{tabular}'])


def joint(items, ref=0):
    fixed = items['fixed']
    reselected = items['reselected']
    assert fixed['joint_attainment'][ref] == reselected['joint_attainment'][ref]
    point = 'yes' if fixed['joint_attainment'][ref] else 'no'
    return f"{point} / {fixed['joint_attainment_draws'][ref]:,} / {reselected['joint_attainment_draws'][ref]:,}"


def main_table(result):
    cap22 = result['caps']['22']['evaluation']['holdout']['fixed']
    a, d = cap22['layouts']['interval'][0]
    delta = cap22['A_minus_D']['interval'][0]
    rows = []
    for k, (_, ms) in enumerate(result['conditions']):
        recall, _, precision, unmatched, total, ba = [pair(a[k][m][0], d[k][m][0]) for m in range(6)]
        rows.append(row(ms, recall, precision, total, unmatched, ba, est(delta[k][0])))
    levels = tabular('rrrrrrr', ('Added ms', r'Recall (\%)', r'Precision (\%)', 'Total/h', '$U$/h', r'BA (\%)', '$A-D$ recall (pp)'), rows)
    attainment = []
    for cap, item in sorted(result['caps'].items(), key=lambda entry: int(entry[0])):
        holdout = item['evaluation']['holdout']
        isruc = item['evaluation']['isruc']
        a, d = (f'{n:,}' for n in item['feasible_draws'])
        attainment.append(row(cap, f'{a} / {d}', joint(holdout), joint(isruc), joint(isruc, 1)))
    counts = tabular('rrrrr', ('Cap/h', 'Initial feasible draws A/D', 'MGH verification', 'ISRUC-I R1', 'ISRUC-I R2'), attainment)
    return '\n'.join([r'\textit{(a) Frozen 22/h rules on MGH verification (A/D)}\\[2pt]',
                      r'\begin{fitcolumns}', levels, r'\end{fitcolumns}\par\smallskip',
                      r'\textit{(b) Joint attainment by cap (point / fixed draws / reselected draws)}\\[2pt]',
                      r'\begin{fitcolumns}', counts, r'\end{fitcolumns}', ''])


def float_table(caption, label, content):
    return '\n'.join([r'\begin{table}[!htbp]', r'\centering\small', r'\caption{' + caption + '}',
                      r'\label{' + label + '}', r'\begin{fitcolumns}', content,
                      r'\end{fitcolumns}', r'\end{table}', ''])


def supplement(result):
    start = r'''\clearpage
\section*{S28. Eligible-event denominators and fixed-rule clock sensitivity}
For each PSG and seed, $m$ counts matched changes and $R$ counts all scored reference changes. The conditional recall denominator $Q$ counts reference changes with at least one eligible slot. On these 30-s calls, 1-ms overhead moves the second slot past 60~s and preserves eligibility for every episode with a first slot before its exclusive end. Precision uses all scored predicted changes $P$ with the support policy from S23 ($R>0$ and $P>0$). Conditional recall requires $Q>0$. We average the individual ratios across defined seeds and then PSGs. The PSG-macro opportunity is the mean of $Q/R$ among PSGs with $R>0$.

The uniform-overhead comparison uses the nominally selected rules from S27 in both scoring conditions. We also use each nominal calibration choice for both clocks in the 1,000 paired reselection draws. The MGH verification, ISRUC-I R1 and ISRUC-I R2 BA floors are 65\%, 55\% and 55\%, respectively. Both clocks use the same calls to score workload, BA and attainment. We select the observed rules on the full calibration sample and score them on each full evaluation sample. The intervals for recall differences use draws with both rules present. Joint attainment uses all draws. File S5 gives the endpoint intervals, counts, all operating-point intervals and both modes of resampling.
'''
    parts = [start]
    default = result['default']
    model_order = tuple(MODEL)
    refs = ('MGH verification', 'ISRUC-I R1', 'ISRUC-I R2')
    for k, (_, ms) in enumerate(result['conditions']):
        rows = []
        for ref in refs:
            grid = 'nine_lag'
            for model in model_order:
                panel = default[grid][ref][model]
                a, d = panel['levels']
                scores = [pair(a[k][e][m][0], d[k][e][m][0]) for m in (0, 1, 2) for e in range(2)]
                opportunity = f"{panel['eligible_events']:,}/{panel['reference_events']:,}"
                rows.append(row(ref, MODEL[model], opportunity, *scores))
        heading = (r'Reference', 'Model', '$Q/R$ counts', 'Ord. $m/R$', 'Dest. $m/R$',
                   'Ord. $m/P$', 'Dest. $m/P$', 'Ord. $m/Q$', 'Dest. $m/Q$')
        parts.append(float_table(f'Nine-lag default notifications at {ms}-ms added delivery time. '
            'Rates are PSG-macro A/D percentages. Count ratios describe event support.',
            f'tab:frozen_endpoints_{ms}', tabular('llrrrrrrr', heading, rows)))
    parts.append(r'\clearpage')
    rows = []
    cap22 = result['caps']['22']['evaluation']
    for role in ('holdout', 'isruc'):
        item = cap22[role]['fixed']
        for r, ref in enumerate(result['reference_panels'][role]):
            a, d = item['layouts']['interval'][r]
            x = item['A_minus_D']['interval'][r]
            for k, (_, ms) in enumerate(result['conditions']):
                scores = [pair(a[k][m][0], d[k][m][0]) for m in (0, 2, 4, 5)]
                rows.append(row(ref, ms, *scores, est(x[k][0]), est(x[k][2])))
    parts.append(float_table(r'Frozen 22/h rules (offsets 27 and 13). Recall, precision and BA are percentages. '
        r'Totals are changes per scored edge-hour. The contrasts use fixed-rule 95\% intervals.',
        'tab:frozen_workloads', tabular('lrrrrrrr', ('Reference', 'Added ms', 'Recall A/D', 'Precision A/D', 'Total A/D',
                                                   'BA A/D', '$A-D$ recall (pp)', '$A-D$ precision (pp)'), rows)))
    rows = []
    for cap, item in sorted(result['caps'].items(), key=lambda entry: int(entry[0])):
        groups = []
        for role in ('holdout', 'isruc'):
            e = item['evaluation'][role]['reselected']
            groups.extend(est(ref[1][0]) for ref in e['A_minus_D']['interval'])
        n = item['evaluation']['holdout']['reselected']['A_minus_D']['defined_draws'][0][1][0]
        rows.append(row(cap, f'{n:,}', *groups))
    parts.append(float_table(r'Confirmed ordered recall contrasts $A-D$ (pp) with 1-ms overhead at each total cap. '
        r'Intervals repeat nominal rule selection and use only defined paired draws. At 20/h the full-sample $D$ rule is absent. '
        r'Table~\ref{tab:total_cap_transfer} gives the corresponding nominal contrasts and joint attainment.',
        'tab:delayed_cap_transfer', tabular('rrrrr', ('Cap/h', 'Defined draws', 'MGH verification', 'ISRUC-I R1', 'ISRUC-I R2'), rows)))
    return '\n'.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('aggregate/frozen_workload_clock.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    payload = args.report.read_bytes()
    if hashlib.sha256(payload).hexdigest() != REPORT_SHA:
        raise ValueError('Use the issued frozen workload and clock report')
    result = json.loads(payload)
    args.out.mkdir(parents=True)
    for file, text in (('Frozen_workload_main.tex', main_table(result)),
                       ('Frozen_workload_clock_results.tex', supplement(result))):
        (args.out/file).write_bytes(text.encode('utf-8'))


if __name__ == '__main__':
    main()
