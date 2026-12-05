"""HMC v1.1 anonymous stage pairs: B minus E with and without the P target.

The revised BSPC report already published two anonymous count tables for the clock-verified
HMC v1.1 assessment on the same 151 participants, the same two original native seeds and the
same matched 30 s epochs:

- `data/followup/hmc/anonymous_counts.npz` holds arms A, A+P, A+B, A+P+B and Rich46Ridge;
- `data/new_analysis/hmc/anonymous_counts.npz` holds the added arms A+E and A+P+E.

This runner reads only those two tables. It verifies the arm order, the seed order and the
shared reference against the published receipts (`export.json`, `summary.json`) before any
estimate is formed, then reports the five requested B-E stage pairs:

1. `B_minus_E_with_P`      A+P+B minus A+P+E   (B-E with the P target present)
2. `B_minus_E_without_P`   A+B   minus A+E     (B-E without the P target)
3. `B_with_P`              A+P+B minus A+P     (adding B with P)
4. `B_without_P`           A+B   minus A       (adding B without P)
5. `I_P_BE`                (1) minus (2)       (direct difference of the two B-E contrasts)

Every contrast is measured on BA, on the five reference-stage recalls, and on the five true-REM
destinations (the conditional shares of reference REM epochs predicted as W, N1, N2, N3, REM;
the REM-to-REM share is the REM recall).

Estimand and statistics (the archived HMC convention, unchanged):

- All rates are per participant and per seed; a paired contrast is high minus low on the same
  participant and seed.
- BA averages, within a participant, the recalls of the reference stages that participant
  actually contains, so a participant without N3 does not lose a stage from the denominator.
- A per-stage recall averages only over participants with at least one reference epoch of that
  stage, and a REM destination averages only over participants with at least one reference REM
  epoch. The paired interval is therefore conditional on that stage being present, which is why
  the paired `n` is 150 for REM and 149 for N3 but 151 for BA.
- A point estimate is the mean over contributing participants of the participant value averaged
  over the two fixed seeds.
- The interval is a pointwise percentile interval from 20000 participant resamples with
  replacement, drawn with `numpy.random.RandomState(20261124)`; the second archived seed
  20261130 is reported alongside it. Draws depend only on the seed and the number of
  contributing participants, so a rerun reproduces every bound exactly.

Only anonymous tables are read and only anonymous aggregates are written: arm names, stage
names, seeds, counts and percentages. No record identifier, waveform, per-epoch prediction or
roster mapping is opened or produced.

Run from the unpacked revised report archive, with the report root as input:

    python -B experiment/scripts/sit_bspc_jepa_hmc_stage_pairs.py --report-root . --out data/stage_pairs

From the original checkout:

    python -B scripts/sit_bspc_jepa_hmc_stage_pairs.py \
        --report-root reports/SIT_BSPC_JEPA_revised_20261204 \
        --out reports/SIT_BSPC_JEPA_optimized_20261204/data/stage_pairs
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SCHEMA = 'sit-bspc-jepa-hmc-stage-pairs-v1'
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
REM = STAGES.index('REM')
NATIVE_ARMS = ('A', 'A_P', 'A_B', 'A_P_B', 'Rich46Ridge')
ADDED_ARMS = ('A_E', 'A_P_E')
ARMS = NATIVE_ARMS + ADDED_ARMS
SEEDS = (20261120, 20261124)
DRAWS = 20000
BOOTSTRAP_SEEDS = (20261124, 20261130)
SEALED_EPOCHS = 134512
FOLLOWUP = ('data/followup/hmc/export.json', 'data/followup/hmc/anonymous_counts.npz',
            'data/followup/hmc/summary.json')
EXTENSION = ('data/new_analysis/hmc/export.json', 'data/new_analysis/hmc/anonymous_counts.npz',
             'data/new_analysis/hmc/summary.json')
NATIVE_FOUR = ('A', 'A_P', 'A_B', 'A_P_B')
# Each HMC contrast as signed arms: high minus low, or a difference of two such differences.
CONTRASTS = (
    dict(name='B_minus_E_with_P', terms=(('A_P_B', 1), ('A_P_E', -1)),
         label='A+P+B minus A+P+E (B minus E, P present)'),
    dict(name='B_minus_E_without_P', terms=(('A_B', 1), ('A_E', -1)),
         label='A+B minus A+E (B minus E, no P)'),
    dict(name='B_with_P', terms=(('A_P_B', 1), ('A_P', -1)),
         label='A+P+B minus A+P (adding B, P present)'),
    dict(name='B_without_P', terms=(('A_B', 1), ('A', -1)),
         label='A+B minus A (adding B, no P)'),
    dict(name='I_P_BE', terms=(('A_P_B', 1), ('A_P_E', -1), ('A_B', -1), ('A_E', 1)),
         label='(B minus E, P present) minus (B minus E, no P)'),
)
METRICS = tuple([('BA', 'BA')]
                + [(f'{stage} recall', 'RECALL') for stage in STAGES]
                + [(f'REM to {stage}', 'DESTINATION') for stage in STAGES])
KIND = dict(METRICS)
CONDITIONING = {
    'BA': 'all participants; recalls of the reference stages the participant contains',
    'RECALL': 'participants with at least one reference epoch of this stage',
    'DESTINATION': 'participants with at least one reference REM epoch',
}
NOTES = (
    'Anonymous aggregate of the published HMC v1.1 count tables only; no record identifier, '
    'waveform, per-epoch prediction or roster mapping is read or written.',
    'BA averages the recalls of the reference stages present in each participant; a stage recall '
    'or a REM destination averages only over participants with that reference stage present, so '
    'its paired n is 150 for REM and 149 for N3 while BA keeps 151.',
    'Both tables share one reference per participant, so the stage denominators are identical '
    'across arms, across seeds and across both B-E contrasts.',
    'Pointwise percentile intervals from 20000 participant resamples at bootstrap seed 20261124; '
    'the second archived seed 20261130 is reported alongside it.',
    'HMC v1.1 is a single-night external diagnostic cohort, so these are transfer estimates on '
    'matched 30 s epochs and not in-database results.',
)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load_table(report, paths):
    """Read one published count table and its two receipts, and pin the bytes."""
    export_path, counts_path, summary_path = (report/path for path in paths)
    export, summary = load_json(export_path), load_json(summary_path)
    with np.load(counts_path, allow_pickle=False) as saved:
        need(list(saved.files) == ['counts'], ('single anonymous counts array', paths[1], list(saved.files)))
        counts = saved['counts']
    pin = digest(counts_path)
    need(pin == export['counts_sha256'] == summary['counts_sha256'],
         ('published counts digest', paths[1], pin, export['counts_sha256'], summary['counts_sha256']))
    need(counts.dtype == np.int64 and (counts >= 0).all() and counts.ndim == 5,
         ('counts geometry', paths[1], counts.dtype, counts.shape))
    return dict(counts=counts, export=export, summary=summary, sha256=pin, paths=paths,
                export_sha256=digest(export_path), summary_sha256=digest(summary_path))


def native_table_checks(table):
    """Arm order, seed order, stage order and the deterministic control of the original table."""
    export, counts = table['export'], table['counts']
    need(export['schema'] == 'sit-bspc-jepa-review-hmc-v1', 'review HMC export schema')
    need(list(export['axes']['arms']) == list(NATIVE_ARMS), ('followup arm order', export['axes']['arms']))
    need(list(export['axes']['stages']) == list(STAGES), 'followup stage order')
    need(list(export['axes']['order']) == ['participant_slot', 'arm', 'seed', 'reference_stage',
                                           'predicted_stage'], 'followup axes order')
    need(counts.shape == (151, len(NATIVE_ARMS), len(SEEDS), 5, 5), ('followup counts shape', counts.shape))
    need(np.array_equal(counts[:, ARMS.index('Rich46Ridge'), 0], counts[:, ARMS.index('Rich46Ridge'), 1]),
         'the deterministic Rich46 readout shares both seed slots')
    need(any('slot order' in note for note in export['notes']), 'followup export states its slot order')


def added_table_checks(table):
    """Arm order, seed order, stage order and the parent slot-order statement of the added table."""
    export, counts = table['export'], table['counts']
    need(export['schema'] == 'sit-bspc-jepa-hmc-endpoint-extension-v1', 'endpoint extension export schema')
    need(list(export['axes']['arms']) == list(ADDED_ARMS), ('added arm order', export['axes']['arms']))
    need(list(export['axes']['stages']) == list(STAGES), 'added stage order')
    need(list(export['axes']['order']) == ['participant_slot', 'arm', 'seed', 'reference_stage',
                                           'predicted_stage'], 'added axes order')
    need(tuple(int(seed) for seed in export['axes']['seeds']) == SEEDS,
         ('added seed order', export['axes']['seeds']))
    need(counts.shape == (151, len(ADDED_ARMS), len(SEEDS), 5, 5), ('added counts shape', counts.shape))
    need(str(export['parent']['slot_order']).startswith('ascending sealed prediction payload digest'),
         'added export declares the shared slot order of the two earlier exports')


def assemble(report):
    """The seven-arm table on one shared participant slot order, with its verified reference."""
    native, added = load_table(report, FOLLOWUP), load_table(report, EXTENSION)
    native_table_checks(native)
    added_table_checks(added)
    need(native['export']['notes'][0].startswith('Counts only')
         and added['export']['notes'][0].startswith('Counts only'), 'counts-only exports')
    counts = np.concatenate([native['counts'], added['counts']], axis=1)
    truth = counts.sum(-1)
    shared = truth[:, :1, 0][:, :1, None, :]
    need(np.array_equal(truth, np.broadcast_to(shared, truth.shape)),
         'one reference per participant shared by every arm and seed')
    native_reference = native['counts'].sum(-1)[:, 0, 0]
    added_reference = added['counts'].sum(-1)[:, 0, 0]
    need(np.array_equal(native_reference, added_reference),
         'the two published tables share the same participant reference and slot order')
    need(int(native_reference.sum()) == SEALED_EPOCHS, ('sealed scored-epoch total', int(native_reference.sum())))
    need(len(counts) == 151, ('participant count', len(counts)))
    return dict(counts=counts, native=native, added=added, reference=native_reference)


def rates(counts):
    """Per-participant rates in percent with exact per-seed numerators and denominators."""
    truth = counts.sum(-1)
    n = truth[:, 0]
    diag = counts.diagonal(axis1=-2, axis2=-1)
    predicted = counts.sum(-2)
    present = n > 0
    divide = lambda a, b: np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan, dtype=np.float64),
                                    where=b > 0)
    recall = 100*divide(diag, n[:, None])
    precision = 100*divide(diag, predicted)
    ba = np.nansum(recall, axis=-1)/present.sum(-1)[:, None]
    accuracy = 100*divide(diag.sum(-1), n.sum(-1)[:, None])
    macro = 100*np.divide(2*diag, n[:, None] + predicted, out=np.zeros(diag.shape),
                          where=(n[:, None] + predicted) > 0).mean(-1)
    destination = 100*divide(counts[..., REM, :], n[:, None, :, REM][..., None])
    return dict(truth=truth, n=n, diag=diag, predicted=predicted, present=present, recall=recall,
                precision=precision, ba=ba, accuracy=accuracy, macro=macro,
                destination=destination, weights=truth[:, 0, 0].sum(-1), counts=counts)


def draws(seed, n, cache=None):
    """The archived draw: a fresh RandomState per call, so indices depend only on (seed, n)."""
    key = (seed, n)
    if cache is not None and key in cache:
        return cache[key]
    sample = np.random.RandomState(seed).randint(n, size=(DRAWS, n))
    if cache is not None:
        cache[key] = sample
    return sample


def paired(values, weights=None, cache=None):
    """Participant bootstrap at the declared seeds; values are (participant, seed) percent.

    Identical arithmetic to the archived HMC scorer: a participant is dropped when either seed
    value is undefined, the point estimate is the mean over participants of the seed-averaged
    participant value, and each interval is the pointwise 2.5/97.5 percentile over resamples.
    """
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values).all(axis=1)
    values = values[valid]
    n = int(len(values))
    if not n:
        return dict(n=0)
    person = values.mean(axis=1)
    intervals, weighted = {}, {}
    for seed in BOOTSTRAP_SEEDS:
        sample = draws(seed, n, cache)
        intervals[str(seed)] = np.quantile(person[sample].mean(axis=1), [.025, .975]).tolist()
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64)[valid]
            need(np.all(w > 0), 'positive participant weights')
            chosen = w[sample]
            weighted[str(seed)] = np.quantile((person[sample]*chosen).sum(axis=1)/chosen.sum(axis=1),
                                              [.025, .975]).tolist()
    block = dict(n=n, mean=float(person.mean()), by_seed=values.mean(axis=0).tolist(),
                 ci95=intervals[str(BOOTSTRAP_SEEDS[0])], intervals=intervals,
                 ci95_bootstrap_seed=int(BOOTSTRAP_SEEDS[0]), bootstrap_draws=DRAWS,
                 people_positive=int((person > 0).sum()), people_negative=int((person < 0).sum()),
                 unit='percentage points, participant-paired')
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)[valid]
        block['epoch_weighted'] = dict(mean=float(np.average(person, weights=w)),
                                       ci95=weighted[str(BOOTSTRAP_SEEDS[0])], intervals=weighted,
                                       weights='reference epochs of each participant')
    return block


def reproduction_checks(composite, cache):
    """Replay the published summaries so arm order, seed order and slot pairing are proved."""
    checks = []

    def compare(name, got, want, note):
        got = np.asarray(got, dtype=np.float64).ravel()
        want = np.asarray(want, dtype=np.float64).ravel()
        need(got.shape == want.shape, ('replay shape', name, got.shape, want.shape))
        gap = float(np.max(np.abs(got - want))) if got.size else 0.
        need(gap <= 1e-9, ('replay value', name, gap, got.tolist(), want.tolist()))
        checks.append(dict(check=name, scalars=int(got.size), max_abs_difference=gap, matches=True, note=note))

    # 1. The original table reproduces the followup summary: arm order, seed order, stage order.
    native = composite['native']
    four = rates(native['counts'])
    published = native['summary']['metrics']
    need(native['summary']['participants'] == 151
         and [int(seed) for seed in native['summary']['seeds']] == list(SEEDS)
         and list(native['summary']['arms']) == list(NATIVE_ARMS), 'followup summary scope')
    reference = four['truth'][:, 0, 0]
    compare('followup stage_denominators',
            [*reference.sum(0).tolist(), *(reference > 0).sum(0).tolist()],
            [*published['stage_denominators']['pooled'],
             *published['stage_denominators']['participants']], 'published stage support')
    compare('followup epochs_per_participant',
            [int(four['n'].sum(-1).min()), float(np.median(four['n'].sum(-1))),
             int(four['n'].sum(-1).max())],
            [published['stage_denominators']['epochs_per_participant'][key]
             for key in ('minimum', 'median', 'maximum')], 'reference epochs per participant')
    metrics = dict(BA=four['ba'], Accuracy=four['accuracy'], **{'Macro F1': four['macro']})
    for j, stage in enumerate(STAGES):
        metrics[f'{stage} recall'] = four['recall'][..., j]
        metrics[f'{stage} precision'] = four['precision'][..., j]
    for metric, values in metrics.items():
        for a, arm in enumerate(NATIVE_ARMS):
            want = published[metric]['absolute'][arm]
            got = paired(values[:, a], cache=cache)
            compare(f'followup {metric} {arm}',
                    [got['mean'], *got['ci95'], *got['by_seed'], got['n']],
                    [want['mean'], *want['ci95'], *want['by_seed'], want['n']], 'absolute level')
    for name, high, low in (('B_with_P', 'A_P_B', 'A_P'), ('B_without_P', 'A_B', 'A')):
        hi, lo = ARMS.index(high), ARMS.index(low)
        want = published['BA']['contrasts'][f'{high}_minus_{low}']
        got = paired(four['ba'][:, hi] - four['ba'][:, lo], four['weights'], cache=cache)
        compare(f'followup BA contrast {name}',
                [got['mean'], *got['ci95'], *got['by_seed'], got['epoch_weighted']['mean'], got['n']],
                [want['mean'], *want['ci95'], *want['by_seed'], want['epoch_weighted']['mean'], want['n']],
                'published paired contrast')
        for j, stage in enumerate(STAGES):
            stage_want = want['stage_recall'][stage]
            stage_got = paired(four['recall'][:, hi, :, j] - four['recall'][:, lo, :, j], cache=cache)
            compare(f'followup {stage} recall contrast {name}',
                    [stage_got['mean'], *stage_got['ci95'], *stage_got['by_seed'], stage_got['n']],
                    [stage_want['mean'], *stage_want['ci95'], *stage_want['by_seed'], stage_want['n']],
                    'published stage effect')
    gap = ((four['ba'][:, ARMS.index('A_P_B')] - four['ba'][:, ARMS.index('A_P')])
           - (four['ba'][:, ARMS.index('A_B')] - four['ba'][:, ARMS.index('A')]))
    want = published['BA']['contrasts']['interaction']
    got = paired(gap, four['weights'], cache=cache)
    compare('followup BA interaction',
            [got['mean'], *got['ci95'], *got['by_seed'], got['epoch_weighted']['mean'], got['n']],
            [want['mean'], *want['ci95'], *want['by_seed'], want['epoch_weighted']['mean'], want['n']],
            'published P by B interaction')

    # 2. The seven-arm table reproduces the endpoint-extension summary, which spans both tables.
    summary = composite['added']['summary']
    seven = composite['scored']
    need(summary['participants'] == 151 and [int(seed) for seed in summary['seeds']] == list(SEEDS)
         and list(summary['arms']) == list(ARMS), 'extension summary scope')
    reference = seven['truth'][:, 0, 0]
    compare('extension stage_denominators',
            [*reference.sum(0).tolist(), *(reference > 0).sum(0).tolist()],
            [*summary['stage_denominators']['pooled'],
             *summary['stage_denominators']['participants']], 'stage support of the seven-arm table')
    compare('extension epochs_per_participant',
            [int(seven['n'].sum(-1).min()), float(np.median(seven['n'].sum(-1))),
             int(seven['n'].sum(-1).max())],
            [summary['stage_denominators']['epochs_per_participant'][key]
             for key in ('minimum', 'median', 'maximum')], 'reference epochs per participant')
    for arm in ADDED_ARMS:
        a = ARMS.index(arm)
        published_arm = summary['absolute'][arm]
        blocks = dict(BA=seven['ba'], Accuracy=seven['accuracy'], Macro_F1=seven['macro'])
        for j, stage in enumerate(STAGES):
            blocks[f'{stage} recall'] = seven['recall'][..., j]
            blocks[f'{stage} precision'] = seven['precision'][..., j]
        for metric, values in blocks.items():
            want = published_arm[metric]
            got = paired(values[:, a], cache=cache)
            compare(f'extension {metric} {arm}', [got['mean'], *got['ci95'], *got['by_seed'], got['n']],
                    [want['mean'], *want['ci95'], *want['by_seed'], want['n']], 'absolute level')
        for j, stage in enumerate(STAGES):
            compare(f'extension {stage} support {arm}',
                    [int(seven['n'][:, 0, j].sum()), int(seven['present'][:, 0, j].sum())],
                    [published_arm[f'{stage} reference_epochs'],
                     published_arm[f'{stage} reference_participants']], 'stage denominators')
    for name, (high, low) in summary['contrast_arms'].items():
        hi, lo = ARMS.index(high), ARMS.index(low)
        want = summary['contrasts'][name]
        got = paired(seven['ba'][:, hi] - seven['ba'][:, lo], seven['weights'], cache=cache)
        compare(f'extension BA contrast {name}',
                [got['mean'], *got['ci95'], *got['by_seed'], got['epoch_weighted']['mean'], got['n']],
                [want['mean'], *want['ci95'], *want['by_seed'], want['epoch_weighted']['mean'], want['n']],
                'published paired contrast across both tables')
        for j, stage in enumerate(STAGES):
            got_stage = paired(seven['recall'][:, hi, :, j] - seven['recall'][:, lo, :, j], cache=cache)
            want_stage = want['stage_recall'][stage]
            compare(f'extension {stage} recall contrast {name}',
                    [got_stage['mean'], *got_stage['ci95'], *got_stage['by_seed'], got_stage['n']],
                    [want_stage['mean'], *want_stage['ci95'], *want_stage['by_seed'], want_stage['n']],
                    'published stage effect')
            got_precision = paired(seven['precision'][:, hi, :, j] - seven['precision'][:, lo, :, j])
            compare(f'extension {stage} precision contrast {name}',
                    [got_precision['mean'], *got_precision['ci95']],
                    [want['stage_precision'][stage]['mean'], *want['stage_precision'][stage]['ci95']],
                    'published precision effect')
    interactions = (('I_P_B', (('A_P_B', 'A_P'), ('A_B', 'A'))),
                    ('I_P_E', (('A_P_E', 'A_P'), ('A_E', 'A'))),
                    ('I_P_BE', (('A_P_B', 'A_P_E'), ('A_B', 'A_E'))))
    for name, (first, second) in interactions:
        want = summary['interactions'][name]
        at = lambda metric, arm: metric[:, ARMS.index(arm)]
        gap = (at(seven['ba'], first[0]) - at(seven['ba'], first[1])
               - at(seven['ba'], second[0]) + at(seven['ba'], second[1]))
        got = paired(gap, seven['weights'], cache=cache)
        compare(f'extension BA interaction {name}',
                [got['mean'], *got['ci95'], *got['by_seed'], got['epoch_weighted']['mean'], got['n']],
                [want['mean'], *want['ci95'], *want['by_seed'], want['epoch_weighted']['mean'], want['n']],
                'published interaction across both tables')
        for j, stage in enumerate(STAGES):
            gap = (at(seven['recall'], first[0])[:, :, j] - at(seven['recall'], first[1])[:, :, j]
                   - at(seven['recall'], second[0])[:, :, j] + at(seven['recall'], second[1])[:, :, j])
            got_stage = paired(gap, cache=cache)
            want_stage = want['stage_recall'][stage]
            compare(f'extension {stage} recall interaction {name}',
                    [got_stage['mean'], *got_stage['ci95'], *got_stage['by_seed'], got_stage['n']],
                    [want_stage['mean'], *want_stage['ci95'], *want_stage['by_seed'], want_stage['n']],
                    'published stage interaction')
    for arm, entry in summary['directed_rem'].items():
        a = ARMS.index(arm)
        need(entry['arm'] == arm and entry['reference_stage'] == 'REM', 'directed REM receipt names its arm')
        compare(f'extension REM recall against Rich46 {arm}',
                [paired(seven['destination'][:, a, :, REM] - seven['destination'][:, ARMS.index('Rich46Ridge'), :, REM],
                        cache=cache)['mean']],
                [entry['recall_gap']['mean']], 'published REM recall gap against Rich46')
        for d, stage in enumerate(STAGES):
            want = entry['absolute'][arm][f'REM to {stage}']
            got = paired(seven['destination'][:, a, :, d], cache=cache)
            compare(f'extension REM to {stage} {arm}',
                    [got['mean'], *got['ci95'], *got['by_seed'], got['n']],
                    [want['mean'], *want['ci95'], *want['by_seed'], want['n']],
                    'published true-REM destination')
    return checks


def contrast_metrics(seven, contrast, cache):
    """Every requested metric for one contrast, with exact per-seed numerators and denominators."""
    n, diag, counts = seven['n'], seven['diag'], seven['counts']
    weights = seven['weights']
    terms = contrast['terms']
    names = tuple(dict.fromkeys(arm for arm, _ in terms))

    def arms_for(metric):
        kind = KIND[metric]
        table = {}
        for arm in names:
            a = ARMS.index(arm)
            if kind == 'BA':
                table[arm] = (seven['ba'][:, a], None, None)
            elif kind == 'RECALL':
                j = STAGES.index(metric[:-len(' recall')])
                table[arm] = (seven['recall'][:, a, :, j], diag[:, a, :, j],
                              np.broadcast_to(n[:, :, j], (len(n), len(SEEDS))))
            else:
                d = STAGES.index(metric[len('REM to '):])
                table[arm] = (seven['destination'][:, a, :, d], counts[:, a, :, REM, d],
                              np.broadcast_to(n[:, :, REM], (len(n), len(SEEDS))))
        return table

    blocks = {}
    for metric, kind in METRICS:
        table = arms_for(metric)
        value = sum(sign*table[arm][0] for arm, sign in terms)
        block = paired(value, weights if kind == 'BA' else None, cache=cache)
        block.update(metric=metric, conditioning=CONDITIONING[kind],
                     absolute_definition=('BA within a participant is the mean over the reference stages '
                                          'present of that stage recall' if kind == 'BA' else
                                          'hits over the participant reference denominator of that stage'))
        per_seed = {}
        for s, seed in enumerate(SEEDS):
            detail = {}
            for arm in names:
                arm_value, arm_hits, arm_den = table[arm]
                column = arm_value[:, s]
                finite = np.isfinite(column)
                entry = dict(participants=int(finite.sum()))
                if arm_hits is None:
                    entry['macro_pct'] = float(column[finite].mean())
                    entry['epoch_weighted_pct'] = float(np.average(column[finite], weights=weights[finite]))
                    entry['reference_epochs'] = int(n[finite, s].sum())
                else:
                    hits, den = arm_hits[:, s], arm_den[:, s]
                    entry['macro_pct'] = float(column[finite].mean())
                    entry['hits'] = int(hits.sum())
                    entry['occurrences'] = int(den.sum())
                    entry['pooled_pct'] = (100.*float(hits.sum())/float(den.sum())) if den.sum() else None
                detail[arm] = entry
            detail['contrast_macro_pp'] = float(np.nanmean(value[:, s]))
            detail['contributing_participants'] = int(np.isfinite(value[:, s]).sum())
            per_seed[str(seed)] = detail
        block['per_seed'] = per_seed
        blocks[metric] = block
    for name, block in blocks.items():
        need(block['n'] > 0, ('defined contrast', contrast['name'], name))
    need(abs(blocks['REM to REM']['mean'] - blocks['REM recall']['mean']) < 1e-9,
         ('the REM-to-REM destination is the REM recall', contrast['name']))
    return blocks


def condensed(block):
    return dict(mean=block['mean'], ci95=block['ci95'], by_seed=block['by_seed'], n=block['n'],
                people_positive=block['people_positive'], people_negative=block['people_negative'])


def build(report):
    cache = {}
    composite = assemble(report)
    composite['scored'] = rates(composite['counts'])
    replay = reproduction_checks(composite, cache)
    seven = composite['scored']
    truth, n = seven['truth'], seven['n']
    published = composite['added']['summary']
    denominators = dict(
        reference_epochs_per_stage=truth[:, 0, 0].sum(0).tolist(),
        reference_participants_per_stage=(truth[:, 0, 0] > 0).sum(0).tolist(),
        reference_epochs_per_seed=dict((str(seed), truth[:, 0, s].sum(0).tolist())
                                       for s, seed in enumerate(SEEDS)),
        reference_participants_per_seed=dict((str(seed), (truth[:, 0, s] > 0).sum(0).tolist())
                                             for s, seed in enumerate(SEEDS)),
        epochs_per_participant=dict(minimum=int(n.sum(-1).min()), median=float(np.median(n.sum(-1))),
                                    maximum=int(n.sum(-1).max())),
        scored_epochs=int(truth[:, 0, 0].sum()),
        shared_across_arms=bool(np.array_equal(truth, np.broadcast_to(truth[:, :1, 0][:, :1, None, :], truth.shape))),
        identical_across_seeds=bool(np.array_equal(truth[:, :, 0], truth[:, :, 1])),
        identical_across_tables=bool(np.array_equal(composite['native']['counts'].sum(-1)[:, 0, 0],
                                                    composite['added']['counts'].sum(-1)[:, 0, 0])),
        unit='reference epochs and participants of the shared HMC v1.1 matched epochs')
    contrasts = {}
    for contrast in CONTRASTS:
        blocks = contrast_metrics(seven, contrast, cache)
        contrasts[contrast['name']] = dict(
            label=contrast['label'], terms=[[arm, sign] for arm, sign in contrast['terms']],
            metrics=blocks)
    headline = []
    for contrast in CONTRASTS:
        blocks = contrasts[contrast['name']]['metrics']
        ba = blocks['BA']
        headline.append(f"{contrast['name']} ({contrast['label']}): BA {ba['mean']:+.2f} pp "
                        f"[{ba['ci95'][0]:+.2f}, {ba['ci95'][1]:+.2f}] n={ba['n']} "
                        f"seeds {ba['by_seed'][0]:+.2f}/{ba['by_seed'][1]:+.2f}")
        headline.append(f"{contrast['name']} stage recall: " + '; '.join(
            f"{stage} {blocks[stage + ' recall']['mean']:+.2f} "
            f"[{blocks[stage + ' recall']['ci95'][0]:+.2f},{blocks[stage + ' recall']['ci95'][1]:+.2f}] "
            f"n={blocks[stage + ' recall']['n']}" for stage in STAGES))
        headline.append(f"{contrast['name']} true REM destinations: " + '; '.join(
            f"REM->{stage} {blocks['REM to ' + stage]['mean']:+.2f} "
            f"[{blocks['REM to ' + stage]['ci95'][0]:+.2f},{blocks['REM to ' + stage]['ci95'][1]:+.2f}]"
            for stage in STAGES))
    payload = dict(
        schema=SCHEMA,
        analysis='HMC v1.1 anonymous stage pairs for B minus E with and without the P target',
        description=('Participant-macro paired B-E contrasts on the matched HMC v1.1 epochs of the revised '
                     'BSPC report, computed from the two published anonymous count tables only.'),
        inputs=dict(
            native_table=dict(path=composite['native']['paths'][1], sha256=composite['native']['sha256'],
                              export_path=composite['native']['paths'][0],
                              export_sha256=composite['native']['export_sha256'],
                              summary_path=composite['native']['paths'][2],
                              summary_sha256=composite['native']['summary_sha256'],
                              schema=composite['native']['export']['schema']),
            added_table=dict(path=composite['added']['paths'][1], sha256=composite['added']['sha256'],
                             export_path=composite['added']['paths'][0],
                             export_sha256=composite['added']['export_sha256'],
                             summary_path=composite['added']['paths'][2],
                             summary_sha256=composite['added']['summary_sha256'],
                             schema=composite['added']['export']['schema']),
            parent_prescore_sha256=composite['added']['export']['parent']['prescore_sha256'],
            review_prescore_sha256=composite['added']['export']['parent']['review_prescore_sha256'],
            runner_sha256=digest(Path(__file__)), numpy=np.__version__),
        design=dict(
            participants=int(len(seven['counts'])), seeds=[int(seed) for seed in SEEDS],
            stages=list(STAGES), arms=list(ARMS),
            arm_order='A, A_P, A_B, A_P_B, Rich46Ridge, A_E, A_P_E on the published slot order',
            unit='percent for rates, percentage points for paired differences',
            contrasts=dict((contrast['name'], contrast['label']) for contrast in CONTRASTS),
            estimand=dict(
                participant_value='the paired high-minus-low rate of one participant at one seed',
                point_estimate='mean over contributing participants of the two-seed mean',
                interval=(f'pointwise 2.5/97.5 percentile of {DRAWS} participant resamples with replacement '
                          f'at bootstrap seed {BOOTSTRAP_SEEDS[0]}; seed {BOOTSTRAP_SEEDS[1]} reported alongside'),
                BA=('mean over the reference stages present in the participant, so every participant '
                    'contributes the stages it does contain and the paired n stays 151'),
                stage_recall=('hits over the reference epochs of that stage, only for participants with at '
                              'least one such epoch; the paired interval is conditional on stage presence'),
                rem_destination=('conditional share of reference REM epochs predicted as each stage, only for '
                                 'participants with at least one reference REM epoch'),
                denominator_note=('the reference is shared by every arm and both seeds, so high and low arm '
                                  'denominators are identical within a contrast'))),
        stage_denominators=denominators,
        contrasts=contrasts,
        reproduction=dict(
            verified=len(replay), failed=0,
            already_published=dict(
                BA_B_minus_E_with_P=condensed(published['contrasts']['B_minus_E_with_P']),
                BA_B_minus_E_without_P=condensed(published['contrasts']['B_minus_E_without_P']),
                BA_I_P_BE=condensed(published['interactions']['I_P_BE']),
                note=('The revised extension summary already publishes the BA and stage-recall blocks of '
                      'contrasts 1, 2 and 5. The true-REM destination shares of the B-E pairs, the exact '
                      'per-seed numerators and denominators, and this dedicated table are new here.')),
            checks=replay),
        headline=headline,
        notes=list(NOTES),
    )
    return payload


def tex(payload):
    """Compact table fragment for the five B-E stage pairs."""
    label = {'B_minus_E_with_P': r'$B-E$, $P$ present',
             'B_minus_E_without_P': r'$B-E$, no $P$',
             'B_with_P': r'add $B$, $P$ present',
             'B_without_P': r'add $B$, no $P$',
             'I_P_BE': r'difference of the two $B-E$'}

    def cell(block):
        return f'${block["mean"]:+.2f}$ [${block["ci95"][0]:+.2f}$, ${block["ci95"][1]:+.2f}$]'

    names = [contrast['name'] for contrast in CONTRASTS]
    lines = [r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule',
             r'Paired difference (pp) & BA & W & N1 & N2 & N3 & REM \\', r'\midrule']
    for name in names:
        metrics = payload['contrasts'][name]['metrics']
        cells = ' & '.join(cell(metrics[metric]) for metric in
                           ('BA', *(f'{stage} recall' for stage in STAGES)))
        lines.append(f'{label[name]} & {cells} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', '', r'\begin{tabular}{@{}lrrrrr@{}}', r'\toprule',
              r'Reference REM to (\%) & W & N1 & N2 & N3 & REM \\', r'\midrule']
    for name in names:
        metrics = payload['contrasts'][name]['metrics']
        cells = ' & '.join(cell(metrics[f'REM to {stage}']) for stage in STAGES)
        lines.append(f'{label[name]} & {cells} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', '']
    first = payload['contrasts']['B_minus_E_with_P']['metrics']
    lines.append(f"% HMC v1.1, {payload['design']['participants']} participants, seeds "
                 f"{payload['design']['seeds'][0]} and {payload['design']['seeds'][1]}; paired n = "
                 f"{first['BA']['n']} for BA, {first['N3 recall']['n']} for N3 recall and "
                 f"{first['REM recall']['n']} for REM recall and the REM destinations.")
    return '\n'.join(lines)


def main():
    parser = ArgumentParser(description='HMC v1.1 anonymous B-E stage pairs from the revised report.')
    parser.add_argument('--report-root', type=Path,
                        default=Path('reports/SIT_BSPC_JEPA_revised_20261204'),
                        help='root of the revised report (or of its unpacked archive)')
    parser.add_argument('--out', type=Path,
                        default=Path('reports/SIT_BSPC_JEPA_optimized_20261204/data/stage_pairs'),
                        help='output folder for stage_pairs.json and stage_pairs.tex')
    parser.add_argument('--no-tex', action='store_true')
    args = parser.parse_args()
    report = args.report_root.resolve()
    need(report.is_dir(), ('report root', str(report)))
    payload = build(report)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out/'stage_pairs.json'
    target.write_bytes((json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True,
                                   allow_nan=False) + '\n').encode('ascii'))
    print('STAGE_PAIRS_JSON_SHA256=' + digest(target), flush=True)
    if not args.no_tex:
        fragment = out/'stage_pairs.tex'
        with fragment.open('w', encoding='utf-8', newline='\n') as handle:
            handle.write(tex(payload) + '\n')
        print('STAGE_PAIRS_TEX_SHA256=' + digest(fragment), flush=True)
    for line in payload['headline']:
        print(line, flush=True)
    print('replayed published scalars:', payload['reproduction']['verified'], flush=True)


if __name__ == '__main__':
    main()
