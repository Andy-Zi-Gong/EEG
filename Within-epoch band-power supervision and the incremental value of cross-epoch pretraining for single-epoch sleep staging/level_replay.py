"""Replay the level control tables from sealed anonymous confusions and held-out MAE."""
import csv

import numpy as np

import level_stats as stats

NAMES = {'sc29': 'SC29', 'gx36m': 'GX36M', 'clock0': 'AMRI, first sample', 'clock30': 'AMRI, +30 s'}
RECEIPT_KEYS = ('mean', 'width', 'ci95', 'n', 'positive', 'negative', 'seed_means')


def table(out, name, specification, header, rows):
    with (out / f'{name}.tex').open('w', encoding='utf-8') as file:
        file.write(f'\\begin{{tabular}}{{{specification}}}\n\\toprule\n')
        for i, row in enumerate((header, *rows)):
            file.write(' & '.join(row) + r' \\' + '\n')
            if not i:
                file.write('\\midrule\n')
        file.write('\\bottomrule\n\\end{tabular}\n')


def check(actual, expected):
    if set(actual) != set(RECEIPT_KEYS) or set(expected) != set(RECEIPT_KEYS):
        raise ValueError('Unexpected level estimate fields')
    for key in RECEIPT_KEYS:
        a, b = actual[key], expected[key]
        if key == 'seed_means':
            assert set(a) == set(b)
            a, b = [a[str(s)] for s in stats.SEEDS], [b[str(s)] for s in stats.SEEDS]
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10, err_msg=key)


def score_row(summary, name, budget, interval):
    return [NAMES[name], budget, *(interval(summary['contrasts'][term]) for term in stats.CONTRASTS)]


def write_level(data, out, terminal, amri, read_json, require, interval, signed):
    receipt = read_json(data / 'level_scores.json')
    trained = read_json(data / 'level_training.json')
    require(tuple(receipt['arms']) == stats.ARMS and tuple(receipt['seeds']) == stats.SEEDS
            and tuple(receipt['budgets']) == stats.BUDGETS, 'Level contrast axes')
    require(receipt['primary'] == ['sc29', '1%', 'E_minus_L']
            and receipt['small_margin_pp'] == stats.SMALL_PP, 'Level analysis protocol')
    with np.load(data / 'level_counts.npz', allow_pickle=False) as records:
        require(set(records.files) == set(stats.COHORTS), 'Level replay grids')
        summaries = {}
        for name in stats.COHORTS:
            counts = records[name]
            summaries[name] = stats.summarize(name, counts)
            # The same reference occurrences must contribute to every matched estimate.
            margins = counts[0, :, 0].sum(axis=(1, 3, 5))
            for budget_index, budget in enumerate(stats.BUDGETS):
                archived = amri if name.startswith('clock') else terminal
                np.testing.assert_array_equal(margins[:, budget_index], archived[f'{name}_{budget}'].margins)
    header = ('Cohort / alignment', 'Support', '$E-L$', '$L$ increment', '$E$ increment')
    main, full, by_seed, csv_rows = [], [], [], []
    macros = {}
    prefix = dict(sc29='Sc', gx36m='Gx', clock0='Amri', clock30='AmriShift')
    labels = dict(E_minus_L='EL', L_minus_AP='L', E_minus_AP='E')
    for name, budgets in summaries.items():
        participant_n = stats.COHORTS[name][0]
        for budget, result in budgets.items():
            saved = receipt['levels'][name][budget]
            require(all(saved[k] == result[k] for k in ('query_occurrences', 'within_small_margin')),
                    'Level control query coverage and margin')
            budget_label = r'$\sim$1\%' if budget == '1%' else r'0\%'
            name_budget = f'{name}_{budget}'
            anchor = (amri if name.startswith('clock') else terminal)[name_budget]
            for group in ('absolute', 'contrasts'):
                for key, value in result[group].items():
                    check(value, saved[group][key])
                    require(participant_n == value['n'], 'Level participant count')
                    baseline = {'absolute': {arm: anchor.scores[arm] for arm in stats.ARMS[:2]},
                                'contrasts': {'E_minus_AP': anchor.effects['E_with_P']}}[group].get(key)
                    if baseline is not None:
                        fields = lambda v, seed_key: [v['mean'], *v['ci95'], *(v[seed_key][str(s)] for s in stats.SEEDS)]
                        np.testing.assert_allclose(fields(value, 'seed_means'), fields(baseline, 'by_seed'),
                                                  rtol=0, atol=1e-10, err_msg=f'{name_budget} {key}')
                    csv_rows.append([name, budget, group, key, value['n'], value['mean'], *value['ci95'], value['width'],
                                     value['positive'], value['negative'], *value['seed_means'].values()])
            full.append(score_row(result, name, budget_label, interval))
            if budget == '0%':
                macros[f'Level{prefix[name]}ELZero'] = interval(result['contrasts']['E_minus_L'])
            else:
                main.append([f'{NAMES[name]} ({participant_n})', *full[-1][2:]])
                for term, label in labels.items():
                    value = result['contrasts'][term]
                    macros[f'Level{prefix[name]}{label}'] = interval(value)
                    macros[f'Level{prefix[name]}{label}Point'] = f'${signed(value["mean"])}$'
                macros[f'Level{prefix[name]}Absolute'] = f'{result["absolute"]["A_P_L"]["mean"]:.2f}'
            by_seed.append([NAMES[name], budget_label, *(
                ' / '.join(f'${signed(result["contrasts"][term]["seed_means"][str(seed)])}$' for seed in stats.SEEDS)
                for term in stats.CONTRASTS)])
    table(out, 'level_primary', '@{}lccc@{}', ('Cohort ($n$)', *header[2:]), main)
    table(out, 'level_effects', '@{}lcccc@{}', header, full)
    table(out, 'level_seeds', '@{}lcccc@{}', header, by_seed)

    errors, improvement, held_reference = [], [], None
    descriptors = ('Slow envelope ratio', 'Slow power ratio')
    for seed in stats.SEEDS:
        held = trained['validation'][str(seed)]
        achieved, baseline = map(np.asarray, (held['model_mae'], held['median_mae']))
        require(achieved.shape == baseline.shape == (2, 2) and np.isfinite(achieved).all()
                and (achieved >= 0).all() and np.isfinite(baseline).all() and (baseline > 0).all(), 'Level MAE shape')
        require(len(held['windows_by_night']) == 20 and min(held['windows_by_night']) > 0, 'VAL10 waveform windows')
        if held_reference is None:
            held_reference = held['windows_by_night']
        require(held['windows_by_night'] == held_reference, 'Same held-out windows per seed')
        improvement.extend((100. * (1 - achieved / baseline)).ravel())
        for side, label in enumerate(('Left', 'Right')):
            errors.append([str(seed), label, *(f'{array[side, d]:.3f}' for d in range(len(descriptors))
                                             for array in (achieved, baseline))])
    table(out, 'level_validation', '@{}llrrrr@{}', ('Seed', 'Endpoint', 'Envelope (head)', 'FIT median',
                                                  'Power (head)', 'FIT median'), errors)
    macros.update(LevelHeldWindows=f'{sum(held_reference):,}', LevelHeldMin=f'{min(improvement):.0f}',
                  LevelHeldMax=f'{max(improvement):.0f}')
    with (out / 'level_values.tex').open('w', encoding='utf-8') as output:
        for key, value in macros.items():
            output.write(f'\\newcommand{{\\{key}}}{{{value}}}\n')
    with (out / 'level_estimates.csv').open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(['grid', 'budget', 'group', 'term', 'n', 'estimate', 'lower95', 'upper95', 'width95',
                         'participants_positive', 'participants_negative', *[f'seed_{s}' for s in stats.SEEDS]])
        writer.writerows(csv_rows)
    return summaries
