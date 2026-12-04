"""Generate the new main and supplementary tables from cohort-level reports."""
import argparse
import json
from pathlib import Path


OBJECTIVES = ('symmetric_f1', 'confirmed_f1_shifted', 'confirmed_f1_nominal')
MODELS = dict(waveform_cnn='Waveform CNN', cnn_gru=r'CNN--GRU', spectral_attention='Spectral attention')
STATUS = {'pass': 'Pass', 'missing_rule': 'No rule', 'over_cap': 'Cap',
          'below_BA': 'BA', 'both_limits': 'Both', 'undefined_rates': 'Undefined'}


def num(x, digits=2):
    return '--' if x is None else f'{x:.{digits}f}'


def pair(a, d, digits=2):
    return ' / '.join(num(x, digits) for x in (a, d))


def interval(values):
    point, low, high = values
    if point is None:
        return '--' if low is None or high is None else f'-- [{num(low)}, {num(high)}]'
    if low is None or high is None:
        return num(point)
    rounded = [0 if abs(v) < .005 else v for v in values]
    return r'\est' + ''.join('{'+num(v)+'}' for v in rounded)


def row(*cells):
    return ' & '.join(map(str, cells)) + r' \\'


def tabular(columns, headers, rows):
    return '\n'.join((r'\begin{fitcolumns}', rf'\begin{{tabular}}{{@{{}}{columns}@{{}}}}', r'\toprule',
                      row(*headers), r'\midrule', *rows, r'\bottomrule', r'\end{tabular}', r'\end{fitcolumns}'))


def table(caption, name, columns, headers, rows):
    return '\n'.join((r'\begin{table}[!htbp]', r'\centering\small', r'\caption{'+caption+'}', r'\label{'+name+'}',
                      tabular(columns, headers, rows), r'\end{table}', ''))


def holdout_main(report):
    data = report['caps']['22']['holdout']['objectives']
    m = report['metrics'].index
    rows = []
    assert data[OBJECTIVES[0]]['offsets'] == data[OBJECTIVES[1]]['offsets'] == data[OBJECTIVES[2]]['offsets']
    item = data[OBJECTIVES[1]]
    for a, arm in enumerate(report['arms']):
        v = item['fixed']['values']['interval'][0][a]
        rows.append(row(arm, item['offsets'][a],
                        *(num(v[m(k)][0]) for k in ('symmetric_f1', 'confirmed_f1_shifted', 'recall_shifted',
                                                   'precision_shifted', 'total_per_hour', 'balanced_accuracy')),
                        f"{item['fixed']['status']['draws']['pass'][0][a]:,}"))
    return tabular('lrrrrrrrr', ('Arm', 'Offset', 'Sym. F1', 'Conf. F1', 'Conf. recall', 'Conf. prec.',
                                    'Total/h', 'BA', 'Attain'), rows) + '\n'


def selection_section(report):
    sections = [r'\clearpage', r'\section*{S29. Rule selection under a shared notification cap}',
                (r'We compared two objectives using the original common grid and the 81 offsets in S27 for each of '
                 r'waveform $A$, waveform $D$ and Markov $A$ (adjacent slots, emission power 1). Markov uses the '
                 r'Current CNN posteriors and HMC transition probabilities. The score is $2m/(R+P)$ per PSG and fit '
                 r'with $R>0$. Symmetric F1 uses one-to-one ordered pairs at inclusive $\pm60$~s on annotation '
                 r'timestamps. Confirmed F1 uses ordered pairs with post-boundary input that reach the consumer '
                 r'within 60~s and before the documented episode end. Its primary calibration uses 1~ms of added '
                 r'delivery time to exclude the second nominal slot. Nominal confirmed F1 is a sensitivity '
                 r'analysis. The MGH initial cap and floor are $P/H\le22$/h and BA $\ge65\%$. Ties prefer lower '
                 r'$P/H$, higher BA and lower offset index. We repeat the comparison at caps from 20 to 32/h. '
                 r'Full-sample rules and independently reselected rules are applied to the evaluation PSGs under '
                 r'the same cap and BA floors of 65\% in MGH and 55\% in ISRUC-I. The 1,000 draws independently '
                 r'resample MGH initial and each evaluation cohort and share weights across scores, arms and the '
                 r'two ISRUC-I references. The percentile intervals use all defined draws for each contrast. '
                 r'Attainment uses all draws. The original rules for the FC-constrained comparison are in S16.'), '']
    paired = report['paired_metrics'].index
    m = report['metrics'].index
    rows = []
    for cap in map(str, range(20, 33, 2)):
        h = report['caps'][cap]['holdout']
        s, c, n = (h['objectives'][objective] for objective in OBJECTIVES)
        for a, arm in enumerate(report['arms']):
            reselected = h['confirmed_minus_symmetric']['reselected']
            delta = reselected['all']['interval'][0][a]
            rows.append(row(cap, arm, ' / '.join('--' if r['offsets'][a] < 0 else str(r['offsets'][a])
                                                 for r in (s, c, n)),
                            h['different_offset_draws'][a], reselected['all']['defined_draws'][0][a][0],
                            interval(delta[paired('confirmed_f1_shifted')]),
                            interval(delta[paired('recall_shifted')]),
                            interval(delta[paired('total_per_hour')]),
                            f"{s['reselected']['status']['draws']['pass'][0][a]} / {c['reselected']['status']['draws']['pass'][0][a]}"))
    sections.append(table(r'MGH verification by cap and arm. Offsets are symmetric / confirmed ($+1$~ms) / confirmed '
                          r'(nominal) F1 choices on MGH initial. Differences subtract the symmetric selection from '
                          r'the $+1$-ms confirmed selection and score both with $+1$~ms. Intervals repeat calibration. '
                          r'Diff. counts different offsets among draws with both rules. Attain gives symmetric / '
                          r'confirmed draws passing both limits out of 1,000.', 'tab:s_new_selection_mgh',
                          'rlrrrrrrr', ('Cap/h', 'Arm', 'Offsets', 'Diff.', 'Defined', r'$\Delta$F1 (pp)',
                          r'$\Delta$Recall (pp)', r'$\Delta$Total/h', 'Attain'), rows))
    rows = []
    for r, ref in enumerate(report['panels']['isruc']):
        for a, arm in enumerate(report['arms']):
            data = report['caps']['22']['isruc']['objectives'][OBJECTIVES[1]]
            levels = data['fixed']['values']['interval'][r][a]
            rows.append(row(ref, arm, interval(levels[m('recall_shifted')]), interval(levels[m('precision_shifted')]),
                            num(levels[m('total_per_hour')][0]), num(levels[m('balanced_accuracy')][0]),
                            STATUS[data['fixed']['status']['point'][r][a]],
                            data['reselected']['status']['draws']['pass'][r][a]))
    sections.append(table(r'Transfer of the three rules selected at 22/h against both ISRUC-I references. The '
                          r'objectives select identical offsets in the full calibration sample. Recall and precision '
                          r'are confirmed ordered percentages at $+1$~ms with fixed-rule intervals. Attain counts '
                          r'draws meeting both limits after repeating confirmed F1 selection. Cap and BA name '
                          r'the failed constraints.', 'tab:s_new_selection_isruc', 'llrrrrlr',
                          ('Reference', 'Arm', r'Recall (\%)', r'Precision (\%)', 'Total/h', r'BA (\%)', 'Point', 'Attain'), rows))
    rows = []
    for cap in map(str, range(20, 33, 2)):
        dat = report['caps'][cap]['isruc']['legacy']['fixed']['status']['point']
        rows.append(row(cap, *(STATUS[x] for panel in dat for x in panel)))
    sections.append(table(r'Point attainment of the original nominal confirmed recall rules on ISRUC-I. '
                          r'Cap denotes workload above the tabulated cap, BA denotes accuracy below 55\%, '
                          r'and Both denotes failure of both criteria. No rule indicates absence of an '
                          r'MGH-initial selection.', 'tab:s_legacy_failure', 'rllll',
                          ('Cap/h', 'R1 A', 'R1 D', 'R2 A', 'R2 D'), rows))
    rows = []
    for role in ('holdout', 'isruc'):
        h = report['caps']['22'][role]['objectives'][OBJECTIVES[1]]
        for r, ref in enumerate(report['panels'][role]):
            for a, arm in enumerate(report['arms']):
                night = h['workload_by_night'][r][a]
                vals = h['fixed']['values']['interval'][r][a]
                rows.append(row(ref, arm, interval(vals[m('matched_per_hour_shifted')]), num(night['median']),
                                num(night['p90']), num(night['pct_above_cap'], 1)))
    sections.append(table(r'Matched notifications per scored edge-hour at $+1$~ms and total workload across '
                          r'recordings at the 22/h operating point. Workload statistics use the mean $P/H$ across '
                          r'four fits within each PSG. The percentage above 22/h gives the fraction of PSGs '
                          r'exceeding the cohort-level cap. Matched-rate intervals hold the full-sample rules fixed.',
                          'tab:s_night_load', 'llrrrr', ('Reference', 'Arm', 'Matched/h', 'Median/h', 'P90/h', r'$>22$/h (\%)'), rows))
    return '\n'.join(sections)


def stage_section(report, previous):
    sections = [r'\clearpage', r'\section*{S30. Slot contributions, target stages and time remaining at receipt}',
                (r'The 30-s grid has a first post-boundary delivery at $+30$~s and a second at $+60$~s. With 1~ms '
                 r'overhead each second-slot candidate falls beyond the 60-s deadline. Each first-slot match '
                 r'remains eligible at $+30.001$~s because documented episode ends occur on the 30-s grid. Matches '
                 r'are unique within each destination episode and two consecutive calls cannot both enter the '
                 r'same destination. Thus confirmed recall at $+1$~ms gives the first-slot contribution and '
                 r'subtracting it from nominal recall gives the second-slot contribution. The reference opportunity '
                 r'$Q$ stays fixed. The three architectures reuse the same PSGs within a cohort. R1 and R2 '
                 r'score the same ISRUC-I recordings.'), '']
    rows = []
    for ref in ('MGH verification', 'ISRUC-I R1', 'ISRUC-I R2'):
        for model, label in MODELS.items():
            values = previous['default']['nine_lag'][ref][model]
            first = [arm[1][0][0][0] for arm in values['levels']]
            late = [arm[0][0][0][0]-early for arm, early in zip(values['levels'], first)]
            rows.append(row(ref, label, num(values['opportunity'][0]), pair(*first), pair(*late), num(late[0]-late[1])))
    sections.append(table(r'Default nine-lag scores. Opportunity is PSG-macro $Q/R$. Slot contributions give the '
                          r'percentage of all reference changes matched at each nominal delivery slot with ordered '
                          r'confirmation. Paired entries give $A$ / $D$.', 'tab:s_slot_contribution', 'llrrrr',
                          ('Reference', 'Model', r'$Q/R$ (\%)', r'$+30$~s', r'$+60$~s', r'Late $A-D$ (pp)'), rows))
    sections.extend((r'\clearpage',
                     (r'Target-stage rows below use the original common grid. They group reference changes by '
                      r'the newly scored stage. Precision by stage divides matches by all predicted entries '
                      r'into that stage and averages PSGs with both a reference and a prediction denominator '
                      r'for that stage. One stream can produce repeated notifications. A held prediction '
                      r'across a reference boundary can be correct for stage monitoring without generating an '
                      r'entry notification. Each rate is formed per PSG and fit before averaging.'), ''))
    for role in ('holdout', 'isruc'):
        for i, (ref, data) in enumerate(report['stage'][role].items()):
            rows = []
            for s, stage in enumerate(report['stages']):
                arm = [data['arms'][name]['0']['rates']['interval'][0] for name in report['arms'][:2]]
                values = [pair(*(a[task][s][metric][0] for a in arm)) for task in range(2) for metric in range(3)]
                rows.append(row(stage, f"{data['eligible'][s]:,}/{data['reference'][s]:,}",
                                num(data['opportunity']['interval'][s][0]), *values))
            sections.append(table(f'{ref}. Target-stage scores at nominal delivery for default waveform $A$ / $D$ '
                                  r'(\%). Count ratios give $Q/R$ pooled over reference entries. Opportunity is '
                                  r'PSG-macro $Q/R$. Triples of columns give overall recall, conditional recall '
                                  r'and precision for each endpoint. File S5 includes both clocks, all intervals '
                                  r'and the selected 22/h rules.', 'tab:s_stage_entry_'+role+str(i), 'lrrrrrrrr',
                                  ('Target', 'Eligible/all', 'Opp.', 'Ord. R', 'Ord. $m/Q$', 'Ord. P',
                                   'Dest. R', 'Dest. $m/Q$', 'Dest. P'), rows))
    sections.extend((r'\clearpage',
                     (r'We measure the remaining documented target time from delivery to the exclusive end of '
                      r'the current target episode. A reference switch gives an observed exit. At a support '
                      r'break or recording end the remainder is a lower bound on the time to exit. The table '
                      r'summarizes the observed-exit subset and the documented remainder. It pools matched '
                      r'notifications across PSGs and the four separate model replays. These descriptive '
                      r'distributions are conditional on obtaining a match.'), ''))
    rows = []
    for role in ('holdout', 'isruc'):
        for ref, data in report['stage'][role].items():
            for name, offsets, clock in (('Default', (0, 0), 0), ('22/h', (27, 13), 1)):
                for task, endpoint in enumerate(('Ordered', 'Destination')):
                    rs = [data['arms'][arm][str(k)]['continuation'][clock][task][0]
                          for arm, k in zip(report['arms'], offsets)]
                    rows.append(row(ref, name, endpoint, pair(*(x['observed_exit']['median_s'] for x in rs), digits=1),
                                    pair(*(x['documented']['p90_s'] for x in rs), digits=1),
                                    pair(*(x['documented']['at_most_30s_pct'] for x in rs), digits=1),
                                    pair(*(100*x['right_censored']/x['documented']['n'] for x in rs), digits=1)))
    sections.append(table(r'Remaining time at confirmed delivery for waveform $A$ / $D$. Default rules use '
                          r'nominal delivery and the 22/h rules use $+1$~ms. Median uses observed exits. '
                          r'P90 and the share at most 30~s use the documented remainder. The final column '
                          r'gives the percentage of matched deliveries with right-censored follow-up.',
                          'tab:s_remaining_time', 'lllrrrr', ('Reference', 'Rule', 'Endpoint', 'Median (s)', 'P90 (s)',
                          r'$\le30$~s (\%)', r'Censored (\%)'), rows))
    return '\n'.join(sections)


def generate(aggregate, out):
    report = json.loads((aggregate/'review_selection.json').read_bytes())
    previous = json.loads((aggregate/'frozen_workload_clock.json').read_bytes())
    assert report['primary_cap'] == 22 and tuple(report['objectives']) == OBJECTIVES
    out.mkdir(parents=True, exist_ok=False)
    (out/'Review_selection_main.tex').write_bytes(holdout_main(report).encode('utf-8'))
    content = selection_section(report) + stage_section(report, previous)
    (out/'Review_selection_results.tex').write_bytes(content.encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregate', default=Path('aggregate'), type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    generate(args.aggregate, args.out)


if __name__ == '__main__':
    main()
