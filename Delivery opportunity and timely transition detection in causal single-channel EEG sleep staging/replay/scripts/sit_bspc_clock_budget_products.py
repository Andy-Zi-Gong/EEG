"""Generate the clock-window and event-budget sections of Supplementary File S1."""
import argparse
import json
from pathlib import Path

REFERENCES = ('MGH verification', 'ISRUC-I R1', 'ISRUC-I R2')
MODELS = {'waveform_cnn': 'Waveform CNN', 'cnn_gru': 'CNN--GRU', 'spectral_attention': 'Spectral attention'}
OUTPUTS = ('Clock_window_results.tex', 'Shared_event_budget_results.tex')


def number(value, signed=False):
    if value is None:
        return '--'
    if abs(value) < 0.005:
        value = 0.
    return format(value, '+.2f' if signed else '.2f')


def interval(values):
    return r'\est{' + '}{'.join(number(value, i == 0) for i, value in enumerate(values)) + '}'


def table(caption, label, columns, headings, rows):
    return '\n'.join((r'\begin{table}[!htbp]', r'\centering\small', r'\caption{'+caption+'}',
                      r'\label{'+label+'}', r'\begin{fitcolumns}', r'\begin{tabular}{@{}'+columns+r'@{}}',
                      r'\toprule', ' & '.join(headings)+r' \\', r'\midrule',
                      *(' & '.join(row)+r' \\' for row in rows), r'\bottomrule', r'\end{tabular}',
                      r'\end{fitcolumns}', r'\end{table}', ''))


def panels(report):
    for ref in REFERENCES:
        for model, label in MODELS.items():
            yield ref, label, report['grids']['nine_lag'][ref][model]


def clock_section(report):
    levels = []
    interactions = []
    for ref, model, value in panels(report):
        prefix = (ref, model)
        vals = value['levels']
        pairs = (' / '.join(number(vals[a][w][0][0]) for a in range(2)) for w in range(7))
        levels.append((*prefix, *pairs))
        estimates = value['A_minus_D_interactions']
        interactions.append((*prefix, *(interval(estimates[i]) for i in (2, 7, 8, 9))))
    ties = []
    for ref in REFERENCES:
        value = report['grids']['original'][ref]['waveform_cnn']
        for a, layout in enumerate(('A', 'D')):
            counts = value['tie_counts'][a]
            lo, hi = [number(bound) for bound in value['tie_early_share_of_gross_pct'][a]]
            early = str(counts[0][0])+'--'+str(counts[1][0])
            tie_levels = value['tie_levels'][a]
            rematching = ' / '.join(number(bound[2][0]) for bound in tie_levels)
            assert counts[0][3] == counts[1][3]
            assert tie_levels[0][3] == tie_levels[1][3]
            ties.append((ref, f'${layout}$', early, lo+' / '+hi, rematching,
                         number(tie_levels[0][3][0])))
    start = r'''\clearpage
\section*{S21. Clock, candidate windows and symmetric assignment ties}

On the nine-lag grid we rescore the same ordered pairs on the same blocks and denominators. The sequence in Table~\ref{tab:s_window_controls_levels} first replaces annotation offsets with delivery offsets at $\pm60$~s, then narrows the window to $(-30,30]$~s and shifts it to $(0,60]$~s. Both symmetric rules admit five grid positions. The narrower windows admit $\{0,30\}$ and $\{30,60\}$~s, respectively.

At zero overhead $a_j=e_j$, so the positive delivery window already requires post-boundary input. Adding 1~ms admits the boundary-input call under delivery only and leaves only exact ordered edges under strict scoring. Table~\ref{tab:s_window_controls_interaction} compares three endpoint conventions and the 1-ms sensitivity using the original 10,000 paired PSG draws. File S5 gives the complete contrasts and absolute recall, precision, F1 and unmatched rates.
'''
    levels_caption = (r'Ordered recall on the nine-lag grid (adjacent / displaced, \%). Column 1 uses the annotation offset. '
                      r'Columns 2--7 use delivery offsets in seconds relative to the reference. The superscript $*$ marks '
                      r'post-boundary input and $\dagger$ marks 1~ms of additional delivery delay.')
    interaction_caption = (r'Changes in $A-D$ ordered recall, in pp with marginal paired 95\% intervals. '
                           r'Each of the first three comparisons shifts the width-matched delivery window 30~s forward '
                           r'at zero overhead. The last comparison adds 1~ms at the strict 60-s deadline.')
    audit = r'''On the original waveform grid we minimize and maximize the early count among optimal symmetric assignments. Gross exclusion sums matches with $a_j\le b$ or $a_j=b+90$~s. Table~\ref{tab:s_assignment_ties} gives the counts, the ratio of PSG-macro early and gross rates, and rematching gains at both solutions. File S5 also audits ties on the nine-lag grid.
'''
    return '\n'.join((start,
        table(levels_caption, 'tab:s_window_controls_levels', 'llrrrrrrr',
              ('Reference', 'Architecture', r'$1:\,\pm60$', r'$2:\,\pm60$', r'$3:\,(-30,30]$',
               r'$4:\,(0,60]$', r'$5:\,4^*$', r'$6:\,4^\dagger$', r'$7:\,4^{*\dagger}$'), levels),
        table(interaction_caption, 'tab:s_window_controls_interaction', 'llrrrr',
              ('Reference', 'Architecture', r'$(-30,30]\to(0,60]$', r'$[-30,30)\to[0,60)$',
               r'$[-30,30]\to[0,60]$', r'Strict, 1~ms'), interactions),
        audit,
        table(r'Symmetric assignment audit on the original waveform grid. Early matches are summed across the four seeds. '
              r'The share (\%) and rematching gain (pp) are evaluated at the minimum / maximum early-count solutions. '
              r'The symmetric minus deadline gaps (pp) agree at both solutions.',
              'tab:s_assignment_ties', 'llrrrr',
              ('Reference', 'Layout', 'Early matches', 'Early share', 'Rematched', 'Net gap'), ties)))


def budget_section(report):
    metrics, attainment = [], []
    caps = sorted(report['caps'], key=int)
    for cap in caps:
        row = report['caps'][cap]
        fit = row['selection']
        offsets = ' / '.join(str(i) if i >= 0 else '--' for i in fit['offset_indices'])
        fitted = ' / '.join(str(n) for n in fit['feasible_draws'])
        evaluations = []
        for role in ('holdout', 'isruc'):
            sampled = row['cohorts'][role]['reselected']
            for r, ref in enumerate(report['panels'][role]):
                evaluations.append(' / '.join(str(n) for n in sampled['joint_attainment_draws'][r]))
                if cap not in ('18', '22', '24'):
                    continue
                arms = sampled['layouts']['interval'][r]
                both = ' / '.join('Yes' if ok else 'No' for ok in sampled['joint_attainment'][r])
                measures = [' / '.join(number(a[0][m][0]) for a in arms) for m in range(5)]
                delayed = ' / '.join(number(a[1][1][0]) for a in arms)
                metrics.append((cap, ref, *measures, delayed, both))
        attainment.append((cap, offsets, fitted, *evaluations))
    minimum_a, minimum_d = map(number, report['initial_min_unmatched_at_ba_floor'])
    start = r'''\clearpage
\section*{S22. Selection under a common unmatched-event cap}

On the original waveform grid, the candidate bank contains the same 81 offsets for each layout described in Section S20. We maximize nominal strict 60-s ordered recall separately for $A$ and $D$ on MGH initial. Each offset must have $U\le c$ and BA $\ge65\%$, where $c$ is the shared cap in unmatched events per scored edge-hour. Ties favor lower $U$, then higher BA and then lower offset index. The primary cap is 18/h. We also test 16, 20, 22 and 24/h. Both evaluation cohorts use the MGH initial offsets. At either delivery delay, evaluation requires the same $U$ cap and BA floors of 65\% for MGH and 55\% for ISRUC-I. A shared cap bounds each layout's burden. The realized burdens may differ.

At nominal full-epoch cadence, a correct ordered pair at the scored edge or one epoch later qualifies, and neither can compete with its neighbor for a match with the same directed pair. The supplied count bank gives both counts per rule. Adding 1~ms to delivery with the same offsets leaves only the exact ordered pairs eligible. BA and prediction counts stay fixed. The budget is evaluated on the revised matched counts at each delay.
'''
    summary = (f'Among offsets meeting the BA floor on MGH initial, the smallest attainable $U$ was {minimum_a}/h for '
               f'$A$ and {minimum_d}/h for $D$. Table~\\ref{{tab:s_budget_selection}} gives the selection and joint '
               'attainment counts. Infeasible arms remain undefined. File S5 gives absolute rates and paired contrasts '
               'with 95\\% percentile intervals, defined-draw counts and rule frequencies for every cap. Intervals '
               'with reselection use 1,000 two-sample draws as in S20. Observed rules also receive fixed-rule intervals '
               'on the same evaluation draws. If an observed rule is unavailable, any reselection quantiles summarize '
               'only the draws with defined rates. Joint attainment uses all 1,000 draws.\n')
    return '\n'.join((start, summary,
        table(r'Observed performance after MGH initial selection. Rates are $A$ / $D$. Recall, precision, F1 and BA '
              r'are percentages. The column $U_{+1}$ gives the unmatched rate after adding 1~ms to the same calls. '
              r'Both shows joint observed attainment at 0 / 1~ms. A dash denotes an infeasible offset.',
              'tab:s_budget_rates', 'rlrrrrrrr',
              ('Cap/h', 'Evaluation', 'Recall', '$U$/h', 'Precision', 'F1', 'BA', r'$U_{+1}$/h', 'Both'), metrics),
        table(r'Observed offset indices, selection and joint attainment. Fitted draws reports the count with a '
              r'feasible rule per arm, as $A$ / $D$. Evaluation entries are counts with both arms attaining '
              r'both limits at 0 / 1~ms. All counts use the 1,000 draws with rule reselection.',
              'tab:s_budget_selection', 'rrrrrr',
              ('Cap/h', 'Offset indices', 'Fitted draws', 'MGH verification', 'ISRUC-I R1', 'ISRUC-I R2'), attainment)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clock', type=Path, default=Path('aggregate/clock_components.json'))
    parser.add_argument('--budget', type=Path, default=Path('aggregate/event_budget.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for source, name, renderer in zip((args.clock, args.budget), OUTPUTS, (clock_section, budget_section)):
        report = json.loads(source.read_text(encoding='utf-8'))
        with (args.out/name).open('w', encoding='utf-8', newline='\n') as dest:
            dest.write(renderer(report))


if __name__ == '__main__':
    main()
