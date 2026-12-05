"""Rebuild same-grid reference scores and stage diagnostics from anonymous counts."""
import csv
from hashlib import sha256

import numpy as np

import level_stats as level
from level_replay import NAMES, table
from replay import STAGES, interval, read_json, require, resamples, signed


ARMS = (*level.ARMS, 'Rich46Ridge', 'SupervisedMSCNN')
AP, E, L, RICH, CNN = ARMS
COMPARISONS = {'E-L': (E, L), 'E-Rich46': (E, RICH), 'E-CNN': (E, CNN)}
CALIBRATION_NAMES = ('$A+P$', '$A+P+E$', '$A+P+L$', 'Rich46', 'CNN')
REFERENCES = (('E-Rich46', 'Rich'), ('E-CNN', 'Cnn'))
STAGE_MACROS = dict(W='Wake', N1='NOne', N2='NTwo', N3='NThree', REM='Rem')
REM = STAGES.index('REM')


def estimate(values):
    """Values already average any fitted seeds, directions and eligible draws within person."""
    require(values.ndim == 1 and len(values) and np.isfinite(values).all(), 'finite participant values')
    low, high = np.percentile(values[resamples(len(values))].mean(axis=1), (2.5, 97.5))
    return dict(mean=float(values.mean()), ci95=[float(low), float(high)], n=len(values))


def cell_rates(native, practical, name):
    established = level.participant_ba(native, name)
    reference = native[0, :, 0].sum(axis=-1)
    expected = (len(ARMS) - len(level.ARMS), *native.shape[1:2], *native.shape[3:])
    require(practical.shape == expected and practical.dtype == np.int64 and (practical >= 0).all(),
            f'{name}: one count array per reference')
    np.testing.assert_array_equal(practical.sum(axis=-1), np.broadcast_to(reference, practical.shape[:-1]))
    totals = np.maximum(reference, 1)
    native_recall = (native.diagonal(axis1=-2, axis2=-1) / totals[None, :, None]).mean(axis=2)
    practical_recall = practical.diagonal(axis1=-2, axis2=-1) / totals
    rates = np.concatenate((native_recall, practical_recall)) * 100.
    weights = (reference > 0).sum(axis=-1)
    contributions = rates / weights[None, ..., None]
    ba = contributions.sum(axis=-1).mean(axis=(2, 4))
    np.testing.assert_allclose(ba[:len(level.ARMS)], established.mean(axis=2), rtol=0, atol=1e-10)
    np.testing.assert_array_equal(reference[:, :, 0], reference[:, :, 1])
    return ba, rates, contributions, reference[:, :, 0]


def stage_participants(values, mask):
    """Selected cell means, with a separate validity mask for the participants."""
    n_cells = mask.sum(axis=(1, 2))
    return (values * mask).sum(axis=(2, 3)) / np.maximum(n_cells, 1), n_cells > 0


def stage_by_model(rates, mask):
    values, keep = stage_participants(rates, mask)
    means = dict(zip(ARMS, (estimate(row[keep]) for row in values)))
    diffs = {name: estimate((values[ARMS.index(high)]-values[ARMS.index(low)])[keep])
             for name, (high, low) in COMPARISONS.items()}
    return means, diffs


def amri_coverage(source, supports, reference, rates, practical, native, name):
    people, directions, draws, stages = reference.shape
    require(directions == 1 and source.shape == (people, stages) and supports.shape == (people, draws, stages),
            f'{name}: AMRI stage coverage axes')
    require(source.dtype == supports.dtype == np.int64 and (source >= 0).all() and (supports >= 0).all()
            and (source.sum(axis=1) > 0).all(), 'integer label counts')
    target = reference[:, 0] + supports
    np.testing.assert_array_equal(target, np.broadcast_to(target[:, :1], target.shape))
    np.testing.assert_array_equal(supports.sum(axis=-1), np.broadcast_to(
        np.maximum(target[:, :1].sum(axis=-1) // 100, 1), (people, draws)))
    eligible = reference[:, 0] > 0
    absent = source[:, None, :] == 0
    missing = eligible & absent
    in_support = supports > 0
    # Count predictions separately from label availability. Ridge scores can be signed.
    native_predicted = native.sum(axis=-2).sum(axis=(0, 2))[:, 0]
    practical_predicted = practical.sum(axis=-2).sum(axis=0)[:, 0]
    predictions = native_predicted + practical_predicted
    unsupported = [int(predictions[:, b][excluded].sum()) for b, excluded in enumerate(
        (np.broadcast_to(absent, (people, draws, stages)), absent & ~in_support))]
    stage_rows = []
    for j, stage in enumerate(STAGES):
        stage_rows.append([NAMES[name], stage, str(int((source[:, j] == 0).sum())),
                           str(int(missing[:, :, j].any(axis=1).sum())), str(int(missing[:, :, j].sum())),
                           str(int((missing & in_support)[:, :, j].sum()))])
    choices = (
        ('Source REM', eligible[:, :, REM] & ~absent[:, :, REM]),
        ('No source REM', missing[:, :, REM]),
        (r'\quad Support REM', (missing & in_support)[:, :, REM]),
        (r'\quad No support REM', (missing & ~in_support)[:, :, REM]),
    )
    summaries = {}
    for group, mask in choices:
        n, cells = int(mask.any(axis=1).sum()), int(mask.sum())
        if cells:
            by_budget = []
            for b in range(len(level.BUDGETS)):
                values, keep = stage_participants(rates[:, :, :, b, :, REM], mask[:, None, :])
                by_budget.append(dict(zip(ARMS, (estimate(row[keep]) for row in values))))
        else:
            by_budget = [{} for _ in level.BUDGETS]
        summaries[group] = dict(n=n, cells=cells, budgets=by_budget)
    return stage_rows, summaries, unsupported


def write_practical(data, out, terminal, amri, levels):
    receipt = read_json(data/'practical_receipt.json')
    count_file = data/'practical_counts.npz'
    require(receipt['counts_sha256'] == sha256(count_file.read_bytes()).hexdigest()
            and tuple(receipt['identity']['arms']) == ARMS[len(level.ARMS):]
            and tuple(receipt['identity']['budgets']) == level.BUDGETS
            and receipt['identity']['cnn_seed'] == 20261204 and receipt['reference_marginals_equal'],
            'sealed reference receipts')
    records, primary, comparators, calibrations = [], [], [], []
    stage_absolute, stage_effects, stage_references = [], [], []
    stage_coverage, rem_table, parts = [], [], []
    macros = {}

    def add(name, budget, outcome, term, result):
        records.append([name, budget, outcome, term, result['n'], result['mean'], *result['ci95']])
        return result

    with np.load(data/'level_counts.npz', allow_pickle=False) as native_file, np.load(count_file, allow_pickle=False) as ref_file:
        require(set(ref_file.files) == set(level.COHORTS) | {f'clock{i}_{kind}' for i in (0, 30) for kind in ('source', 'support')},
                'reference count keys')
        for name in level.COHORTS:
            native, practical = native_file[name], ref_file[name]
            require(practical.size // 25 == receipt['confusion_matrices'][name], f'{name}: matrix count')
            ba, rates, contributions, reference = cell_rates(native, practical, name)
            prefix = dict(sc29='Sc', gx36m='Gx', clock0='Amri', clock30='Shift')[name]
            for b, budget in enumerate(level.BUDGETS):
                absolute = {arm: add(name, budget, 'BA', arm, estimate(v[:, b])) for arm, v in zip(ARMS, ba)}
                delta = {term: add(name, budget, 'BA difference', term,
                                   estimate(ba[ARMS.index(high), :, b] - ba[ARMS.index(low), :, b]))
                         for term, (high, low) in COMPARISONS.items()}
                anchor = (amri if name.startswith('clock') else terminal)[f'{name}_{budget}']
                for arm in level.ARMS:
                    np.testing.assert_allclose(absolute[arm]['mean'], levels[name][budget]['absolute'][arm]['mean'],
                                               rtol=0, atol=1e-10)
                np.testing.assert_allclose(delta['E-L']['ci95'], levels[name][budget]['contrasts']['E_minus_L']['ci95'],
                                           rtol=0, atol=1e-10)
                support = r'$\sim$1\%' if b else r'0\%'
                vals = [absolute[arm]['mean'] for arm in ARMS]
                vals.insert(1, anchor.scores['A_P_B']['mean'])
                primary.append([f'{NAMES[name]} ({len(reference)})' if not b else '', support,
                                *(f'{v:.2f}' for v in vals)])
                comparators.append([NAMES[name], support, interval(delta['E-Rich46']), interval(delta['E-CNN'])])
                code = 'One' if b else 'Zero'
                for term, suffix in REFERENCES:
                    macros[f'Pr{prefix}{suffix}{code}'] = interval(delta[term])
                for arm, suffix in zip(ARMS, ('Spectral', 'Change', 'Level', 'Hand', 'Supervised')):
                    macros[f'Pr{prefix}{suffix}{code}'] = f'{absolute[arm]["mean"]:.2f}'
                stage_a, stage_d, by_stage = [], [], []
                stage_refs = {term: [] for term, _ in REFERENCES}
                for j, stage in enumerate(STAGES):
                    eligible = reference[..., j] > 0
                    means, diffs = stage_by_model(rates[:, :, :, b, :, j], eligible)
                    for arm, row in means.items():
                        add(name, budget, f'{stage} recall', arm, row)
                    for term, row in diffs.items():
                        add(name, budget, f'{stage} recall difference', term, row)
                    stage_a.append(f'{means[E]["mean"]:.1f}/{means[L]["mean"]:.1f} ({means[E]["n"]})')
                    stage_d.append(interval(diffs['E-L'], digits=1))
                    for term, refs in stage_refs.items():
                        refs.append(f'${signed(diffs[term]["mean"], 1)}$')
                    stem = f'Pr{prefix}{STAGE_MACROS[stage]}{code}'
                    macros[stem+'Delta'] = interval(diffs['E-L'])
                    macros[stem+'E'] = f'{means[E]["mean"]:.1f}'
                    macros[stem+'L'] = f'{means[L]["mean"]:.1f}'
                    component = (contributions[ARMS.index(E), :, :, b, :, j] -
                                 contributions[ARMS.index(L), :, :, b, :, j]).mean(axis=(1, 2))
                    by_stage.append(add(name, budget, 'E-L BA component', stage, estimate(component)))
                np.testing.assert_allclose(sum(row['mean'] for row in by_stage), delta['E-L']['mean'], atol=1e-10, rtol=0)
                stage_absolute.append([NAMES[name], support, *stage_a])
                stage_effects.append([NAMES[name], support, *stage_d])
                stage_references.extend([NAMES[name] if i == 0 else '', support if i == 0 else '',
                                         label, *stage_refs[term]]
                                        for i, (term, label) in enumerate((('E-Rich46', 'Rich46'), ('E-CNN', 'CNN'))))
                if name.startswith('clock'):
                    parts.append([NAMES[name], support, *(f'${signed(row["mean"])}$' for row in by_stage),
                                  f'${signed(delta["E-L"]["mean"])}$'])
                    for stage, row in zip(STAGES, by_stage):
                        macros[f'Pr{prefix}{STAGE_MACROS[stage]}Part{code}'] = f'${signed(row["mean"])}$'
            increments = [add(name, '1%-0%', 'BA difference', arm, estimate(v[:, 1]-v[:, 0]))
                          for arm, v in zip(ARMS, ba)]
            calibrations.append([NAMES[name], *(interval(est) for est in increments)])
            if name.startswith('clock'):
                coverage, cohorts, unsupported = amri_coverage(ref_file[f'{name}_source'], ref_file[f'{name}_support'],
                                                               reference, rates, practical, native, name)
                stage_coverage.extend(coverage)
                print(f'{name}: predicted occurrences for stages absent from allowed labels = {unsupported}')
                for i, (group, info) in enumerate(cohorts.items()):
                    row = [NAMES[name] if i == 0 else '', group, str(info['n']), str(info['cells'])]
                    for b, (budget, scores) in enumerate(zip(level.BUDGETS, info['budgets'])):
                        for arm, result in scores.items():
                            add(name, budget, 'REM recall '+group.replace(r'\quad ', ''), arm, result)
                        row.extend(f'{scores[arm]["mean"]:.1f}' if scores else '--' for arm in (E, L))
                        if name == 'clock0' and scores:
                            macros[f'PrRemGroup{chr(65+i)}{("Zero", "One")[b]}'] = f'{scores[E]["mean"]:.1f}'
                    rem_table.append(row)
                if name == 'clock0':
                    macros.update(PrNoSourceRem=coverage[REM][2], PrNoSourceRemQuery=coverage[REM][3],
                                  PrNoSourceRemCells=coverage[REM][4], PrNoSourceRemSupport=coverage[REM][5])
    table(out, 'practical_absolute', '@{}llrrrrrr@{}',
          ('Cohort ($n$)', 'Support', '$A+P$', '$+B$', '$+E$', '$+L$', 'Rich46', 'CNN'), primary)
    table(out, 'practical_contrasts', '@{}llrr@{}', ('Grid', 'Support', '$E$ arm $-$ Rich46', '$E$ arm $-$ CNN'), comparators)
    table(out, 'practical_calibration', '@{}lrrrrr@{}', ('Grid', *CALIBRATION_NAMES), calibrations)
    table(out, 'practical_stage_recall', '@{}llrrrrr@{}', ('Grid', 'Support', *STAGES), stage_absolute)
    table(out, 'practical_stage_contrasts', '@{}llrrrrr@{}', ('Grid', 'Support', *STAGES), stage_effects)
    table(out, 'practical_stage_references', '@{}lllrrrrr@{}', ('Grid', 'Support', 'Reference', *STAGES), stage_references)
    table(out, 'practical_rem_coverage', '@{}llrrrrrr@{}', ('Grid', 'Stratum', '$n$', 'Cells', '$E_0$', '$L_0$', '$E_1$', '$L_1$'), rem_table)
    table(out, 'practical_amri_coverage', '@{}llrrrr@{}', ('Grid', 'Stage', 'Absent', 'Query $n$', 'Eligible cells', 'Support cells'), stage_coverage)
    table(out, 'practical_amri_ba_parts', '@{}llrrrrrr@{}', ('Grid', 'Support', *STAGES, 'Total'), parts)
    (out/'practical_values.tex').write_text(''.join(f'\\newcommand{{\\{key}}}{{{value}}}\n' for key, value in macros.items()),
                                          encoding='utf-8')
    with (out/'practical_estimates.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['grid', 'budget', 'outcome', 'term', 'n', 'estimate', 'lower95', 'upper95'])
        writer.writerows(records)
    print(f'{len(records)} reference and stage estimates verified against same-grid counts.')
