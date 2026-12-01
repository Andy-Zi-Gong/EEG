"""Generate main-paper and supplementary tables, vector figures and tidy CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts import sit_bspc_round2_score as score


MARK = 'SIT_BSPC_round2_'
DATE = '_20261201'
STAGES = score.r2.STAGES
LABEL = {'mgh_original5': 'MGH original', 'mgh_original7': 'MGH original (restricted)',
         'mgh_factorial': 'MGH factorial', 'mgh_refit5': 'MGH FIT16 refits',
         'mgh_refit7': 'MGH FIT16 refits (restricted)', 'hmc_original5': 'HMC original',
         'hmc_original7': 'HMC original (restricted)', 'hmc_factorial': 'HMC factorial',
         'mgh_hmc_source': 'MGH HMC-source'}
ARMS = {'CNN_current': 'Current', 'CNN_near': 'Adjacent', 'CNN_displaced': 'Displaced', 'vote3': 'Vote',
        'near_pair': 'Near, spacing 1', 'near_gap': 'Near, spacing 2',
        'far_pair': 'Far, spacing 1', 'far_gap': 'Far, spacing 2'}
GROUP = dict(all='All', run2_3='2--3 epochs', run4_6='4--6 epochs', run7plus=r'$\geq 7$ epochs',
             run7plus_strict=r'Strict $\geq 7$', censored='Censored', far_both_old='Both displaced cells old',
             within_sleep='Within sleep interval', n1n2_far_new='At least one displaced cell N2',
             n1n2_far_known_not_new='Both known, neither N2', n1n2_far_unknown='Unknown, no known N2')
OBS = {'false_cut': 'False cuts on stable edges', 'exact_miss': 'Exact misses on true edges',
       'f1_exact_any': 'Exact boundary F1, undirected', 'f1_exact_typed': 'Exact boundary F1, typed',
       'f1_tol_any': r'$\pm1$ boundary F1, undirected', 'f1_tol_typed': r'$\pm1$ boundary F1, typed'}


def dest(out, name, ext):
    return out/(MARK+name+DATE+'.'+ext)


def num(x, n=2):
    if x is None:
        return '--'
    value = f'{x:.{n}f}'
    return value[1:] if value.startswith('-') and float(value) == 0 else value


def est(x, n=2):
    y = [num(v, n) for v in x]
    return r'\est{'+ '}{'.join(y) + '}' if x[1] is not None else y[0]


def direction(k, tex=False):
    a, b = divmod(int(k), 5)
    return STAGES[a]+(r'$\to$' if tex else ' to ')+STAGES[b]


def tab(headers, rows, col=None):
    lines = [r'\begin{tabular}{'+(col or 'l'+'r'*(len(headers)-1))+'}', r'\toprule',
             ' & '.join(headers)+r' \\', r'\midrule']
    lines.extend(' & '.join(map(str, row))+r' \\' for row in rows)
    return '\n'.join([*lines, r'\bottomrule', r'\end{tabular}', ''])


def write(out, name, text):
    with dest(out, name, 'tex').open('w', encoding='ascii', newline='\n') as f:
        f.write(text)


def csv_out(out, name, header, rows):
    with dest(out, name, 'csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def col_stats(x, j):
    return (*x['record'][j], *x['crossed'][j][1:])


def absolute(v, a):
    x, y = v['groups']['all'], v['staging']
    return (num(y['record_ba'][a]), num(y['record_macro_f1'][a]), num(y['pooled_f1'][a][1]),
            *map(num, x['levels'][a]))


def export(out, a, inp, fit, stamps):
    views = a['views']
    summ, seed, level, context, stages, stage_seed, sequence, seq_counts, bridge, seq_diff = ([] for _ in range(10))

    def contrast_row(name, scope, group, k, obj, contrasts=None):
        context.append([name, scope, group, k, obj['events'], obj['records']])
        for c, x in (obj['contrasts'] if contrasts is None else contrasts).items():
            for i, outcome in enumerate(score.r2.OUTCOMES):
                summ.append([name, scope, group, k, c, outcome, obj['events'], obj['records'], *col_stats(x, i)])
                for j, s in enumerate(views[name]['seeds']):
                    seed.append([name, scope, group, k, c, outcome, s, *x['seed_record'][j][i], x['loo'][j][i]])
        for arm, vals in zip(views[name]['arms'], obj['levels']):
            level.append([name, scope, group, k, arm, obj['events'], obj['records'], *vals])

    for name, v in views.items():
        for k, x in v['groups'].items():
            contrast_row(name, 'group', k, '', x)
        for g, directions in v['directions'].items():
            for k, x in directions.items():
                contrast_row(name, 'direction', g, direction(k), x)
        for k, x in v['omit'].items():
            contrast_row(name, 'omit_direction', 'all', direction(k), x)
        for group, x in v['moderation'].items():
            for j, o in enumerate(score.r2.OUTCOMES):
                bridge.append([name, 'long_minus_short', group, o, x['records'], x.get('pairs'), x['long_events'],
                               x['short_events'], *col_stats(x, j)])
        for i, arm in enumerate(v['arms']):
            x = v['staging']
            stages.append([name, arm, 'all', x['record_ba'][i], x['record_macro_f1'][i], '', '', ''])
            for j, label in enumerate(STAGES):
                stages.append([name, arm, label, '', '', *[x['pooled_'+k][i][j] for k in ('precision', 'recall', 'f1')]])
            for s, m in zip(v['seeds'], x['matrices_by_seed'][i]):
                stage_seed.extend([name, arm, s, r, p, m[j][k]] for j, r in enumerate(STAGES) for k, p in enumerate(STAGES))
        if 'sequence' not in v:
            continue
        for k, x in v['sequence']['metrics'].items():
            sequence.extend([name, arm, k, x['records'], val] for arm, val in zip(v['arms'], x['levels']))
            for contrast, d in x['contrasts'].items():
                seq_diff.append([name, k, contrast, x['records'], *col_stats(d, 0)])
        for arm, matrix in zip(v['arms'], v['sequence']['raw_counts']):
            for s, z in zip(v['seeds'], matrix):
                stable, true, predicted, false, *m = z
                for k, j in zip(('exact_any', 'exact_typed', 'tol_any', 'tol_typed'), m):
                    seq_counts.append([name, arm, s, k, stable, true, predicted, false, j, true-j, predicted-j])
    for cohort, rows in a['bridge'].items():
        for group, x in rows.items():
            for c, d in x.items():
                for j, o in enumerate(score.r2.OUTCOMES):
                    bridge.append([cohort, group, c, o, d['records'], '', '', '', *col_stats(d, j)])
    for arm, x in a['source_comparison'].items():
        for j, metric in enumerate(('balanced_accuracy', 'macro_f1')):
            bridge.append(['mgh', 'hmc_minus_fit16', arm, metric, x['records'], '', '', '', *col_stats(x, j)])
    cols = ('point_pp', 'record_low', 'record_high', 'crossed_low', 'crossed_high')
    cat = ('view', 'scope', 'group', 'direction')
    csv_out(out, 'effects', (*cat, 'contrast', 'outcome', 'events', 'records', *cols), summ)
    csv_out(out, 'seed_effects', (*cat, 'contrast', 'outcome', 'seed', 'point_pp', 'record_low', 'record_high', 'omit_seed_point_pp'), seed)
    csv_out(out, 'rates', (*cat, 'arm', 'events', 'records', 'new_pct', 'old_pct', 'other_pct'), level)
    csv_out(out, 'support', (*cat, 'events', 'records'), context)
    csv_out(out, 'staging', ('view', 'arm', 'class', 'record_ba_pct', 'record_macro_f1_pct', 'pooled_precision_pct', 'pooled_recall_pct', 'pooled_f1_pct'), stages)
    csv_out(out, 'confusions', ('view', 'arm', 'seed', 'reference', 'prediction', 'cells'), stage_seed)
    csv_out(out, 'boundary_rates', ('view', 'arm', 'metric', 'records', 'record_mean_pct'), sequence)
    csv_out(out, 'boundary_counts', ('view', 'arm', 'seed', 'match_rule', 'stable_edges', 'true', 'predicted', 'false_cuts',
             'matched', 'missed', 'unmatched_predictions'), seq_counts)
    csv_out(out, 'boundary_effects', ('view', 'metric', 'contrast', 'records', *cols), seq_diff)
    csv_out(out, 'comparisons', ('view_or_cohort', 'scope', 'comparison', 'outcome', 'records', 'record_direction_pairs',
             'long_events', 'short_events', *cols), bridge)
    x = a['trace']
    csv_out(out, 'trace', ('record', 'physical_cell', 'minute_from_start', 'reference', *views['mgh_original5']['arms']),
            ([x['record'], i+x['first_cell'], .5*(i+x['first_cell']), STAGES[y], *[STAGES[l[i]] for l in x['original']]]
             for i, y in enumerate(x['reference'])))
    csv_out(out, 'hmc_training', ('model', 'epoch', 'loss', 'updates_attempted', 'amp_skipped'),
            ([k, j, loss, stamp['training']['updates_attempted'], stamp['training']['amp_skipped']]
             for k, stamp in sorted(stamps.items()) for j, loss in enumerate(stamp['training']['source_losses'], 1)))
    csv_out(out, 'hmc_train_support', ('record', 'complete_cells', 'qualified_cells', 'train_labels', *STAGES),
            ([r['record'], r['n_full'], r['n_waves'], r['labels'], *r['counts']] for r in fit['source']['records']))
    score.require(a['trace'] is not None and a['trace']['record'] == inp['roster']['mgh'][0], 'reference-only trace from first roster record')


def main_tables(out, a, fit, stamps):
    v = a['views']
    rows = [[label, ARMS[arm], *absolute(v[name], i)] for name, label in [('mgh_original5', 'Original FIT16'),
            ('mgh_refit5', 'FIT16 refits'), ('mgh_hmc_source', 'HMC-source')]
            for i, arm in enumerate(v[name]['arms']) if name != 'mgh_refit5' or i in (1, 2)]
    write(out, 'performance_table', tab(['Source fit', 'Arm', 'BA', 'Macro F1', 'N1 F1', 'New', 'Old', 'Other'], rows, 'llrrrrrr'))
    rows = []
    for cohort in ('mgh', 'hmc'):
        for g, label in [('all', 'All'), ('run7plus', r'$\geq7$'), ('run7plus_strict', r'Strict $\geq7$')]:
            p, q, f = [v[cohort+'_'+view]['groups'][g] for view in ('original5', 'original7', 'factorial')]
            rows.append([cohort.upper(), label, f"{p['events']:,} / {q['events']:,}",
                         est(p['contrasts']['adj_disp']['record'][1]), est(q['contrasts']['adj_disp']['record'][1]),
                         est(f['contrasts']['spacing1']['crossed'][1]), est(f['contrasts']['spacing2']['crossed'][1])])
    write(out, 'bridge_table', tab(['Cohort', 'Switches', r'$N_5$ / $N_7$', 'Original, 5', 'Original, 7', 'Factorial, 1', 'Factorial, 2'], rows, 'llrrrrr'))
    rows = []
    for key in ('false_cut', 'exact_miss', 'f1_exact_any', 'f1_exact_typed', 'f1_tol_any', 'f1_tol_typed'):
        o = v['mgh_original5']['sequence']['metrics'][key]
        ref = v['mgh_refit5']['sequence']['metrics'][key]['contrasts']['adj_disp']['crossed'][0]
        h = v['mgh_hmc_source']['sequence']['metrics'][key]['contrasts']['adj_disp']['crossed'][0]
        rows.append([OBS[key], *map(num, o['levels']), est(ref), est(h)])
    write(out, 'boundary_table', tab(['Metric', 'Current', 'Adj.', 'Disp.', 'Vote', r'FIT16 refit $\Delta$', r'HMC source $\Delta$'], rows, 'lrrrrrr'))
    ctx = fit['context']
    stats = list(stamps.values())
    numbers = {'SourceTrainLabels': f"{fit['source']['n_train']:,}", 'SourceTrainEpochs': f"{fit['source']['n_waves']:,}",
               'SourceTrainSeconds': num(fit['wall_s'], 0), 'SourceTrainRms': num(ctx['rms_uv'], 2),
               'SourceTrainUpdates': f"{stats[0]['training']['updates_attempted']:,}",
               'SourceTrainSkips': str(sum(x['training']['amp_skipped'] for x in stats)),
               'SourceBAAdj': num(v['mgh_hmc_source']['staging']['record_ba'][0]),
               'SourceBADisp': num(v['mgh_hmc_source']['staging']['record_ba'][1]),
               'SourceBAAdjGain': est(a['source_comparison']['CNN_near']['crossed'][0]),
               'SourceBADispGain': est(a['source_comparison']['CNN_displaced']['crossed'][0]),
               'RefitMatched': est(v['mgh_refit5']['moderation']['matched_direction']['crossed'][1]),
               'SourceMatched': est(v['mgh_hmc_source']['moderation']['matched_direction']['crossed'][1]),
               'TraceStart': str(a['trace']['first_cell']), 'TraceID': a['trace']['record']}
    write(out, 'numbers', '\n'.join('\\newcommand{\\'+key+'}{'+val+'}' for key, val in numbers.items())+'\n')


def supplement(out, a):
    v = a['views']
    blocks = [r'\section*{S23. Evaluation-grid bridge}',
              r'Entries are differences between near-minus-far wrong-old contrasts (pp). Restriction changes only evaluation rows. Model comparisons subtract the restricted original from the factorial result on the same seven-cell grid. These comparisons use independent seed draws and the same recording draws. All intervals below are crossed, including the two-seed original for sensitivity.', '']
    rows = []
    for c, grids in a['bridge'].items():
        for g, x in grids.items():
            rows.append([c.upper(), GROUP[g], x['original7minus5']['records'], est(x['original7minus5']['crossed'][1]),
                         est(x['refit7minus5']['crossed'][1]) if 'refit7minus5' in x else '--',
                         *[est(x['factorial_'+k+'_minus_original']['crossed'][1]) for k in ('spacing1', 'spacing2', 'mean')]])
    blocks.extend([r'\begin{fitcolumns}', tab(['Cohort', 'Switches', 'PSGs', 'Grid, original', 'Grid, refits',
                   'Same lag', 'Spacing 2', 'Mean'], rows, 'llrrrrrr'), r'\end{fitcolumns}'])
    blocks.extend(['', r'\section*{S24. Run length, direction controls and conditional composition}',
                   r'$N$ counts events, not events times seeds. All intervals here resample both PSGs and paired seeds; original-fit rows are sensitivity intervals with two seeds, distinct from the recording-only analysis in the main text. Wake$\to$N1 omissions remove all such events, including Wake inside the sleep interval. Long-minus-short rows compare groups within PSG; direction-weighted rows use identical pair weights in both groups. CSVs provide the remaining views and outcomes.', ''])
    for name in ('mgh_original5', 'hmc_original5', 'mgh_refit5', 'mgh_hmc_source'):
        b = v[name]
        selected = [(GROUP[k], b['groups'][k], 'adj_disp') for k in ('all', 'run2_3', 'run4_6', 'run7plus', 'run7plus_strict', 'censored', 'within_sleep')]
        selected += [('Without Wake'+r'$\to$'+'N1', b['omit']['1'], 'primary'),
                     *[(direction(k, True), b['directions']['all'][str(k)], 'primary') for k in (1, 7)]]
        rows = [[label, f"{x['events']:,}", x['records'], *[est(z) for z in x['contrasts'][k]['crossed']]] for label, x, k in selected]
        for g, m in b['moderation'].items():
            rows.append(['Long minus short'+(' (matched direction)' if g == 'matched_direction' else ''), '--', m['records'], *map(est, m['crossed'])])
        blocks.extend([r'\noindent\begin{minipage}{\linewidth}', r'\textbf{'+LABEL[name]+r'}\par', r'\small\begin{fitcolumns}',
                       tab(['Subset or contrast', '$N$', 'PSGs', 'New', 'Old', 'Other'], rows), r'\end{fitcolumns}',
                       r'\end{minipage}\par\smallskip', ''])
    blocks.extend([r'\newpage', r'\section*{S25. Factorial uncertainty over fits}',
        r'In each row, the four estimates share the same recording support. Omission columns recompute the mean across the three remaining seeds. These are points, not confidence limits.', ''])
    for name in ('mgh_factorial', 'hmc_factorial'):
        rows = []
        for g in ('all', 'run7plus', 'run7plus_strict'):
            for k in ('spacing1', 'spacing2', 'mean', 'interaction'):
                x = v[name]['groups'][g]['contrasts'][k]
                rows.append([GROUP[g], k.capitalize(), *[num(y[1]) for y in x['seeds']], *[num(y[1]) for y in x['loo']]])
        blocks.extend([r'\textbf{'+LABEL[name]+r'}\par', tab(['Subset', 'Shift', *[f'Seed {i}' for i in range(3, 7)],
                       *[f'Omit {i}' for i in range(3, 7)]], rows, 'llrrrrrrrr'), ''])
    blocks.extend([r'\newpage', r'\section*{S26. Sequence-level boundary outcomes}',
        r'Missed percentages use true boundaries; unmatched percentages use predicted boundaries; F1 uses their sum. Counts pool across recordings and seed replicates, whereas rates weight recordings equally. Match types are exact stage pair (typed) and any change (undirected). Full per-seed counts and all paired effects are in the boundary CSVs.', ''])
    for name in ('mgh_original5', 'hmc_original5', 'mgh_refit5', 'mgh_hmc_source'):
        b = v[name]
        rows = []
        for i, arm in enumerate(b['arms']):
            stable, true, predicted, false, *matches = np.sum(b['sequence']['raw_counts'][i], axis=0)
            for policy, m in zip(('Exact', 'Exact typed', r'$\pm1$', r'$\pm1$ typed'), matches):
                rows.append([ARMS[arm], policy, f'{true:,}', f'{predicted:,}', f'{m:,}', f'{true-m:,}', f'{predicted-m:,}'])
        blocks.extend([r'\noindent\textbf{'+LABEL[name]+r'}\par', r'{\small', tab(['Arm', 'Match', 'True', 'Predicted', 'Matched', 'Missed', 'Unmatched'], rows, 'llrrrrr'), '}', ''])
    blocks.extend([r'\newpage', r'\section*{S27. Repeatable direction summary}',
                   r'Each contrast uses all supported recordings within that direction. Limits are omitted below 20 recordings. The archived and two new comparison series use the same reference events. Supplementary CSVs also give the stratified direction estimates, censored events and error allocation when a displaced cell is already N2.', ''])
    rows = []
    for k in score.DIRECTIONS:
        z = [v[n]['directions']['all'][str(k)] for n in ('mgh_original5', 'mgh_refit5', 'mgh_hmc_source')]
        rows.append([direction(k, True), f"{z[0]['events']:,}", z[0]['records'],
                     est(z[0]['contrasts']['primary']['record'][1]), *[est(x['contrasts']['primary']['crossed'][1]) for x in z[1:]]])
    blocks.extend([tab(['Direction', 'Events', 'PSGs', 'Original', 'FIT16 refits', 'HMC-source'], rows), ''])
    write(out, 'supplement_tables', '\n'.join(blocks))


BLUE, ORANGE, GREEN, INK = '#21669a', '#b45221', '#277c65', '#20272f'


def save(out, tag, fig):
    fig.savefig(dest(out, tag, 'pdf'), metadata={'CreationDate': None, 'ModDate': None, 'Creator': 'Matplotlib'},
                facecolor='white')
    plt.close(fig)


def point(ax, x, y, color, marker='o', fill=True):
    m, lo, hi = x
    if m is None:
        return
    if lo is not None:
        ax.plot([lo, hi], [y, y], color=color, lw=1.15, solid_capstyle='round')
    ax.plot(m, y, marker=marker, ms=4.4, mew=.9, mec=color, mfc=color if fill else 'white', linestyle='none')


def axis_theme(ax):
    ax.axvline(0, color='#7a8793', ls='--', lw=1, zorder=-1)
    ax.xaxis.grid(True, color='#e5ebee', lw=.7)
    ax.set_axisbelow(True)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.spines['bottom'].set_color('#a0aab3')
    ax.tick_params(axis='y', length=0)


def figures(out, a):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42})
    views = a['views']
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.85), sharey=True)
    groups = ['all', 'run2_3', 'run4_6', 'run7plus', 'run7plus_strict']
    for ax, title, names in zip(axs, ('MGH target', 'HMC target'),
                               (('mgh_original5', 'mgh_refit5', 'mgh_hmc_source'), ('hmc_original5', None, None))):
        ax.set_title(title, fontsize=11, loc='left', fontweight='bold', pad=9)
        for j, (name, c, mark, legend) in enumerate(zip(names, [BLUE, ORANGE, GREEN], ['o', 's', 'D'],
                                                     ['Original FIT16', 'FIT16 refits', 'HMC-source fit'])):
            if name is None:
                continue
            for i, g in enumerate(groups):
                off = (j-1)*.19 if names[1] else 0
                b = views[name]['groups'][g]['contrasts']['adj_disp']
                point(ax, b['record' if j == 0 else 'crossed'][1], i+off, c, mark)
            ax.plot([], [], label=legend, color=c, marker=mark, ms=4, lw=1)
        axis_theme(ax)
        ax.set_yticks(range(len(groups)), ['All first switches', '2–3 epochs', '4–6 epochs', '≥7 epochs', 'Strict ≥7'])
        ax.set_ylim(len(groups)-.55, -.5)
        ax.set_xlim(-7, 11)
    fig.subplots_adjust(left=.22, right=.985, bottom=.26, top=.88, wspace=.16)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.text(.60, .12, 'Change in wrong-old rate (percentage points)', ha='center', va='center')
    fig.legend(handles, labels, frameon=False, loc='lower center', bbox_to_anchor=(.59, -.005), ncol=3, fontsize=8.5)
    save(out, 'runlength', fig)

    fig, ax = plt.subplots(figsize=(7.0, 5.7))
    keys = score.DIRECTIONS
    for j, (name, c, mark, legend) in enumerate(zip(('mgh_original5', 'mgh_refit5', 'mgh_hmc_source'),
                    [BLUE, ORANGE, GREEN], ['o', 's', 'D'], ['Original FIT16', 'FIT16 refits', 'HMC-source fit'])):
        v = views[name]['directions']['all']
        for i, k in enumerate(keys):
            e = v[str(k)]['contrasts']['primary']['record' if j == 0 else 'crossed'][1]
            point(ax, e, i+(j-1)*.23, c, mark, fill=e[1] is not None)
        ax.plot([], [], label=legend, color=c, marker=mark, ms=4, lw=1)
    ax.set_yticks(range(len(keys)), [direction(k).replace(' to ', ' → ') for k in keys]); ax.set_ylim(len(keys)-.4, -.7)
    for k in (1, 7):
        ax.axhspan(keys.index(k)-.5, keys.index(k)+.5, color='#eef4f7', lw=0, zorder=-3)
    axis_theme(ax)
    for i, k in enumerate(keys):
        g = views['mgh_original5']['directions']['all'][str(k)]
        ax.text(1.035, i, f"{g['events']:,} / {g['records']}", transform=ax.get_yaxis_transform(), va='center', fontsize=8)
    ax.text(1.035, 1.022, 'Events / PSGs', transform=ax.transAxes, ha='left', fontsize=8, fontweight='bold')
    ax.set_xlabel('Change in wrong-old rate (percentage points)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.012), ncol=3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=.16, right=.83, bottom=.092, top=.925)
    save(out, 'directions', fig)

    trace = a['trace']
    fig, axs = plt.subplots(4, 1, figsize=(7, 3.35), sharex=True)
    height = np.array([4, 2, 1, 0, 3])
    y = np.array(trace['reference'])
    ts = np.arange(len(y)+1)*.5
    red = np.flatnonzero((y[:-1] == 0) & (y[1:] == 1))+1
    teal = np.flatnonzero((y[:-1] == 1) & (y[1:] == 2))+1
    for ax, series, text, c in zip(axs, [y, *np.asarray(trace['original'])[:3]],
                                  ['Reference', 'Current', 'Adjacent', 'Displaced'], [INK, '#666d72', BLUE, ORANGE]):
        ax.stairs(height[series], ts, baseline=None, color=c, linewidth=1.15)
        for i in red:
            ax.axvline(ts[i], color='#bd4051', lw=.8, ls='--', alpha=.72, zorder=-1)
        for i in teal:
            ax.axvline(ts[i], color=GREEN, lw=.8, ls=':', alpha=.8, zorder=-1)
        ax.text(1.014, .5, text, color=c, fontweight='bold', transform=ax.transAxes, va='center', ha='left', fontsize=8.5)
        ax.set_yticks(range(5), ['N3', 'N2', 'N1', 'REM', 'W']); ax.set_ylim(-.35, 4.35); ax.set_xlim(0, 30)
        ax.yaxis.grid(True, color='#e5ebee', lw=.5); ax.tick_params(axis='y', labelsize=7.4, length=0)
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#c5cfd7')
    axs[-1].set_xlabel('Minutes from segment start')
    fig.subplots_adjust(left=.085, right=.87, bottom=.145, top=.98, hspace=.30)
    save(out, 'hypnogram', fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('score', 'input', 'fit', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--fit-sha256', required=True)
    args = parser.parse_args()
    doc = score.io.json_checked(args.score, args.sha256)
    inp = score.io.json_checked(args.input, doc['input_sha256'])
    score.require(inp['hmc_fit_sha256'] == args.fit_sha256, 'same source fit used for scoring and products')
    fit, stamps = score.data.hfit.validate(args.fit, args.fit_sha256)
    args.out.mkdir(parents=True, exist_ok=True)
    export(args.out, doc, inp, fit, stamps)
    main_tables(args.out, doc, fit, stamps)
    supplement(args.out, doc)
    figures(args.out, doc)
    print('Wrote revision tables, figures, and CSVs.', flush=True)


if __name__ == '__main__':
    main()
