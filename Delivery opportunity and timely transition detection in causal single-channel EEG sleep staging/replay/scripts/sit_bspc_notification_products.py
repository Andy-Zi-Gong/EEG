"""Render the fixed-rule burden plot and stage-at-delivery tables from aggregate data."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

FILES = ('stage_at_delivery', 'notification_budget', 'global_strata', 'notification_replay')
MODELS = {'waveform_cnn': 'Waveform CNN', 'cnn_gru': 'CNN--GRU', 'spectral_attention': 'Spectral attention'}
REFS = ('MGH verification', 'ISRUC-I R1', 'ISRUC-I R2')


def interval(v):
    return r'\est{' + '}{'.join(f'{x:.2f}' for x in v) + '}'


def pair(a, d):
    return ' / '.join('--' if x is None else f'{x:.2f}' for x in (a, d))


def row(*entries):
    return ' & '.join(str(v) for v in entries) + r' \\'


def table(caption, label, columns, header, body):
    return '\n'.join([r'\begin{table}[!htbp]', r'\centering\small', r'\caption{' + caption + '}',
                     r'\label{' + label + '}', r'\begin{fitcolumns}', r'\begin{tabular}{@{}' + columns + '@{}}',
                     r'\toprule', row(*header), r'\midrule', *body,
                     r'\bottomrule', r'\end{tabular}', r'\end{fitcolumns}', r'\end{table}'])


def cells(report, grid, ref, model):
    return report['panels'][grid][ref][model]


def stage_sections(report):
    nominal, timed = [], []
    for grid in ('nine_lag', 'original'):
        for ref in REFS:
            for model in MODELS:
                if model not in report['panels'][grid][ref]:
                    continue
                d = cells(report, grid, ref, model)
                a, b = d['levels']
                label = MODELS[model] if grid == 'nine_lag' else 'Original CNN'
                def value(condition, endpoint, metric):
                    return pair(a[condition][endpoint][metric][0], b[condition][endpoint][metric][0])
                nominal.append(row(ref, label, value(0,0,0), value(0,1,0), value(0,2,0), value(0,1,1), value(0,1,2),
                                   value(0,1,3), value(0,1,4), interval(d['A_minus_D'][0][1][0])))
                timed.append(row(ref, label, '/'.join(f'{v:,}' for v in d['changes_by_stratum']),
                                 value(1,1,0), value(2,1,0),
                                 pair(d['confirmed_recall_by_stratum'][0][0][1][0],
                                      d['confirmed_recall_by_stratum'][1][0][1][0]),
                                 ' / '.join(f'{s:.2f}' for s in d['deadline_minus_symmetric_A_minus_D_by_seed'])))
    text = r'''\clearpage
\section*{S23. Recovery while the reference stage is ongoing}
We require the post-boundary input and 60-s delivery conditions of Section S17. Within the same contiguous scored block, follow the destination from the reference change to the end of its run. Under the half-open scored intervals, a pair delivered at the next reference transition is ineligible for that run. Missing labels, nonconsecutive support and the last scored cell end observation. The confirmed endpoint requires delivery before the end of documented follow-up. The possible endpoint additionally admits a pair whose target status at delivery is censored. Both apply their candidate masks before maximizing match count and then minimizing total absolute delay. The reference events, predictions and exposure are identical across endpoints. Bounds apply to the number of matches, recall, precision and F1, with the direction reversed for unmatched burden.

The duration table counts reference changes once per scoring panel. Its classes are one 30-s epoch with observed exit, documented continuation into a second epoch and indeterminate duration. Full 30-s calls have no opportunity to confirm the first class because the earliest eligible delivery occurs at its end. We keep those changes in the full recall denominator. Conditional recall for the second class attributes each matched reference to its class after assignment and averages only PSGs with that class. Intervals use shared PSG draws as in Section S18. PSGs without reference changes contribute to hourly rates when there is exposure. Precision requires both reference and predicted changes under the study convention. File S5 gives the intervals and seed-wise count totals, which include one replay per seed on the same PSGs.
'''
    text += '\n' + table(
        r'Nominal 60-s ordered recovery by endpoint. Paired entries give $A$ / $D$. Strict, confirmed and possible recall, precision and F1 are percentages. Precision, F1 and $U$ use confirmed matches. $U$ and $P/H$ are the unmatched and total predicted changes per scored edge-hour. The final column gives the confirmed $A-D$ recall contrast (pp) with a marginal 95\% interval.',
        'tab:s_stage_delivery', 'llrrrrrrrr', ('Reference', 'Model', 'Strict', 'Confirmed', 'Possible', 'Precision', 'F1', '$U$/h', '$P/H$', '$A-D$'), nominal)
    text += '\n' + table(
        r'Duration support, extra delay and clock interaction. Counts are observed one-epoch exits / documented continuation / indeterminate. Recall columns give confirmed $A$ / $D$ percentages after adding 1~ms with the deadline held at 60~s or extended to 60.001~s. Continued gives nominal confirmed recall within documented continuations. The last column gives the four seed-wise standard $60$-s-minus-symmetric $A-D$ interactions (pp) in seed order.',
        'tab:s_stage_timing', 'llrrrrr', ('Reference', 'Model', 'Duration support', '60~s', '60.001~s', 'Continued', 'Seed interactions'), timed)
    return text + '\n'


def main_strata(report):
    h = ('Reference', 'Agreed / other $R$', 'Layout', 'Agreed gap', 'Other gap')
    lines = []
    for ref in REFS[1:]:
        d = report['panels'][ref]
        for i, layout in enumerate('AD'):
            counts = ' / '.join(f'{n:,}' for n in d['reference_changes']) if i == 0 else ''
            lines.append(row(ref if i == 0 else '', counts, f'${layout}$',
                             *[interval(v) for v in d['symmetric_minus_deadline'][i][0]]))
    return '\n'.join((r'\begin{tabular}{@{}llcrr@{}}', r'\toprule', row(*h), r'\midrule', *lines,
                      r'\bottomrule', r'\end{tabular}'))+'\n'


def operating_table(report):
    body = []
    for ref in REFS:
        for i, (cap, selected) in enumerate(report['panels'][ref].items()):
            a, d = (selected[name] for name in 'AD')
            def value(endpoint, metric):
                return pair(*(u['levels'][0][endpoint][metric][0] if u else None for u in (a,d)))
            status = ' / '.join('--' if not u else ('Yes' if u['attainment'][0][1] else 'No') for u in (a,d))
            change = selected['A_minus_D']
            body.append(row(ref if i == 0 else '', cap, value(1,4), value(1,5), value(0,0), value(1,0),
                            value(0,3), value(1,3), status, interval(change[0][1][0]) if change else '--'))
        body.append(r'\addlinespace')
    body.pop()
    caption = (r'Observed fixed-rule results on the original waveform grid. Paired entries give $A$ / $D$. '
               r'$P/H$ and $U$ give total and unmatched changes per scored edge-hour. BA, strict recall and confirmed recall are percentages. '
               r'Confirmed attainment checks the row cap and the cohort BA floor. A dash indicates no calibration offset. '
               r'The confirmed recall contrast uses held-out draws for fixed rules.')
    return r'''\clearpage
\section*{S24. Fixed operating points for current-stage monitoring}
We transport the observed MGH initial offsets from Section S22 and score the new endpoint on those same calls. The initial selector used strict ordered recall and illustrative unmatched-change caps. The present intervals condition on the observed offsets. They use the same 1,000 evaluation-PSG draws as the fixed-rule analysis of Section S22, with no reselection by the new endpoint. Cases without an initial rule remain undefined. Balanced accuracy and the total predicted-change rate stay fixed when the scoring endpoint changes. Confirmed unmatched events include all predicted changes that do not receive confirmed credit. The cap applies to each layout separately. File S5 shows precision, F1, the censoring-inclusive bound and results after 1~ms of added delay.
''' + '\n' + table(caption, 'tab:s_notification_budget', 'lrrrrrrrcr',
                    ('Reference', 'Cap/h', '$P/H$', 'BA', 'Strict', 'Confirmed', r'$U_{\rm strict}$/h',
                     r'$U_{\rm conf}$/h', 'Attainment', '$A-D$ (pp)'), body) + '\n'


def audit_tables(strata, replay):
    status = []
    for ref in REFS[1:]:
        d = strata['panels'][ref]
        for i, layout in enumerate('AD'):
            for s, name in enumerate(('Agreed', 'Other')):
                lo, hi = (extreme[s][0] for extreme in d['gap_tie_extremes'][i])
                status.append(row(ref, layout, name, f"{d['recall'][i][0][0][s][0]:.2f}",
                                  f"{d['recall'][i][0][1][s][0]:.2f}", interval(d['symmetric_minus_deadline'][i][0][s]),
                                  f'{lo:.2f}--{hi:.2f}'))
    streams = []
    for name in ('A_30s', 'D_30s', 'A_15s'):
        d = replay['streams'][name]
        for i, L in enumerate(replay['deadlines_ms']):
            nom, real = [clock[i][1] for clock in d['levels']]
            cell = [pair(nom[k][0], real[k][0]) for k in (0,1,3)]
            short = d['matched_by_stratum'][1][i][1][0]
            streams.append(row(f'${name[0]}$, {d["hop_ms"]//1000}~s', L//1000, *cell,
                               f'{real[4][0]:.2f}', interval(d['measured_minus_nominal'][i][1][0]), short))
    return r'''\clearpage
\section*{S25. Global agreement strata and timed current-stage recovery}
Within each reference we assign the original-grid predictions to all ordered changes before distributing the matches across strata. ``Agreed'' means the same two stages in the same order on the same scored boundary. The two strata exactly partition each reference's matches. Our deterministic assignment uses chronological rows and columns within each group. After locking cardinality and total offset, we vary ties to minimize and maximize the number of agreed anchors matched. The largest and smallest point gaps combine the appropriate extrema across both clocks. The separately matched subset scores in Section S19 may use a prediction in both strata. File S5 reproduces those scores and gives both methods.
''' + '\n' + table(
        r'Waveform recall by agreement after global assignment. Recall is in percent. Gaps between the clocks are in pp with marginal paired 95\% intervals. The tie range bounds the point gap across optimal assignments. Both references score the same 97 PSGs.',
        'tab:s_global_agreement', 'lc lrrrr'.replace(' ', ''), ('Reference','Layout','Stratum','Symmetric','Strict','Gap (pp)','Tie range'), status) + '\n' + r'''
The three streams share 3,247 reference changes over 172.63 scored edge-hours. Of these, 1,309 have an observed exit at the end of the first target epoch, 1,924 continue and 14 have indeterminate duration on the scoring support. Measured elapsed times come from the archived local consumer trace for one seed on 24 MGH PSGs. The 15-s stream uses the parent 30-s annotations. The new endpoint uses the measured time and continuity of the same destination episode.
''' + '\n' + table(
        r'Confirmed current-stage recovery on the same calls. Paired entries give nominal / measured delivery. Recall and precision are percentages. $U$ and $P/H$ give unmatched and total changes per scored edge-hour. Recall change is measured minus nominal (pp) with marginal 95\% paired intervals. Short is the measured count inside known one-epoch target runs.',
        'tab:s_timed_notification', 'lrrrrrrr', ('Stream','Deadline (s)','Recall','Precision','$U$/h','$P/H$','Recall change','Short'), streams) + '\n'


def plot(report, output):
    colors = {'A':'#126B7D', 'D':'#9A481D'}
    markers = {'A':'o', 'D':'s'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelcolor': '#252525'})
    fig, axs = plt.subplots(1,2, sharey=True, sharex=True, figsize=(6.9,3.15), layout='constrained')
    rules = {}
    for cap, row_data in report['panels'][REFS[0]].items():
        for name in 'AD':
            rule = row_data[name]
            if rule is not None:
                key = (name,rule['offset'])
                rules.setdefault(key, [[], rule['levels'][0], []])
                rules[key][0].append(cap)
                rules[key][2].append(rule['attainment'][0])
    for e, ax in enumerate(axs):
        title = ('(a) Ordered recovery within 60 s', '(b) Target still ongoing at delivery')[e]
        ax.set_title(title, fontsize=10, loc='left', pad=10)
        ax.grid(axis='y', color='#E6E6E6', linewidth=.65)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_xticks([14,16,18,20,22,24,26])
        ax.set_xlabel('Unmatched changes / scored edge-hour')
        for (name, offset), (caps, levels, status) in rules.items():
            metrics = levels[e]
            x, xl, xu = metrics[3]
            y, yl, yu = metrics[0]
            filled = any(t[e] for t in status)
            ax.errorbar(x, y, xerr=[[x-xl],[xu-x]], yerr=[[y-yl],[yu-y]], fmt=markers[name],
                        color=colors[name], markerfacecolor=colors[name] if filled else 'white', markeredgewidth=1.15,
                        markersize=5.2, ecolor=colors[name], elinewidth=.95, capsize=2, zorder=3)
            cap_text = f'{caps[0]}–{caps[-1]}' if len(caps) > 1 else caps[0]
            dx, dy = {18: (8, -9), 77: (6, 5), 51: (8, -9), 27: (7, 6)}[offset]
            ha, va = 'left', 'center'
            label = cap_text
            if e == 1:
                label += f'\nBA {metrics[5][0]:.2f}%'
                dx, dy = (8, 7) if offset != 27 else (7, 10)
                ha, va = ('right' if offset == 27 else 'left'), 'bottom'
            ax.annotate(label, (x,y), xytext=(dx,dy), textcoords='offset points', color=colors[name],
                        ha=ha, va=va, fontsize=7.5, clip_on=False)
    axs[0].set_ylabel('PSG-macro ordered recall (%)')
    axs[0].set_xlim(12.8,27.4)
    axs[0].set_ylim(11,35)
    handles = [Line2D([],[],color=colors[a],marker=markers[a],linestyle='None',label=f'{a}  {label}')
               for a,label in (('A','Adjacent'),('D','Displaced'))]
    handles.append(Line2D([],[],color='#555555',marker='o',markerfacecolor='white',linestyle='None',
                          label='No listed cap attained'))
    axs[0].legend(handles=handles, loc='lower left', frameon=False, fontsize=7.4, handlelength=1.1,
                  labelspacing=.5, borderaxespad=.75)
    fig.savefig(output, metadata={'Title':'Fixed operating points and stage continuity at delivery',
                                 'CreationDate':None, 'ModDate':None})
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--aggregate', type=Path, default=Path('aggregate'))
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = []
    for name in FILES:
        raw = (args.aggregate/f'{name}.json').read_bytes()
        print(f'{name}.json SHA-256 {hashlib.sha256(raw).hexdigest()}')
        inputs.append(json.loads(raw))
    duration, budget, strata, replay = inputs
    sections = stage_sections(duration) + operating_table(budget) + audit_tables(strata, replay)
    for name, text in (('Stage_at_delivery_results.tex', sections),
                       ('ISRUC_reference_strata.tex', main_strata(strata))):
        with (args.out/name).open('w', encoding='utf-8', newline='\n') as handle:
            handle.write(text)
    plot(budget, args.out/'Figure_3.pdf')


if __name__ == '__main__':
    main()
