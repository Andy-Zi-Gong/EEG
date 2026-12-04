"""Compare phase-balanced EEG history schedules with identical epoch marginals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round10_bundle as r10_release
from scripts import sit_bspc_round10_layouts as layouts
from scripts import sit_bspc_round12_fusion as fusion
from scripts import sit_bspc_round12_score as scoring

r10, r11, io = fusion.r10, fusion.r11, fusion.io
PLAN = Path('decisions/SIT_BSPC_round13_schedules_20261203.md')
PIN = '165d17e611b83989ddeb0cfb1743c9b660cdbe450a48a2789953de474459867e'
FIT_PIN = r10_release.PINS['layout_fit/fit.json']
LAYOUT = dict(zip(r10.LAYOUT_NAMES, r10.LAYOUTS))
ORDERS = {'fixed': ('GG', 'DD'), 'alternating': ('GD', 'DG'),
          'forward': ('GIDF', 'IDFG', 'DFGI', 'FGID'),
          'reverse': ('GFDI', 'FDIG', 'DIGF', 'IGFD')}
REGRESSION_METRICS = ('false_cut', 'miss', 'wrong_pair', 'correct_pair', 'typed_f1', 'ba')


def binding():
    io.require(io.file_sha(PLAN) == PIN, 'Locked layout schedule design')
    return dict(protocol_sha256=PIN, layout_fit_sha256=FIT_PIN,
                schedule_code_sha256=io.file_sha(Path(__file__)))


def count_inputs(evidence, role):
    root = evidence/'round10'
    stamp = io.json_checked(root/'layout_score.json', r10_release.PINS['layout_score.json'])
    stem = root/'layout_counts'/role
    meta = io.json_checked(stem.with_suffix('.json'), stamp['input_counts'][role])
    original, r11_meta, r11_pin = fusion.original_bank(evidence, role)
    io.require(meta['scored'] == r11_meta['scored'] and meta['fit_sha256'] == FIT_PIN and
               io.file_sha(stem.with_suffix('.npz')) == meta['layout_counts_sha256'], 'Signed layout and policy support')
    return stem.with_suffix('.npz'), original, meta['scored'], stamp['input_counts'][role], r11_pin


def open_cohort(args):
    args.isruc_prediction = args.evidence/'round10/isruc_prediction'
    args.isruc_sha256 = fusion.ISRUC_SCORE_STREAM
    return fusion.inputs.Cohort(args)


def frozen_logits(ids, axis, posterior, heads, layout):
    cells = r10.slots(ids, axis, posterior, LAYOUT[layout])
    return np.stack([r10.r5.logits(p, head) for p, head in zip(cells, heads)])


def check_fixed(raw_counts, support, original_rates, layout):
    r13_indices = [r11.PANELS.index(name) for name in REGRESSION_METRICS]
    r10_indices = [layouts.LAYOUT_METRICS.index(name) for name in REGRESSION_METRICS]
    actual = r11.rates(raw_counts, support)[:, 0][..., r13_indices]
    expected = original_rates[:, r10.LAYOUT_NAMES.index(layout), :, :][..., r10_indices]
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-9)


def overlap(origin, destination):
    return len({k+1 for k in LAYOUT[origin]} & set(LAYOUT[destination]))


def scheduled(axis, calls, order):
    out = np.empty_like(calls[order[0]])
    phase = axis % len(order)
    for index, letter in enumerate(order):
        known = phase == index
        out[..., known] = calls[letter][..., known]
    return out


def schedule_counts(axis, calls, contexts, orders):
    observations = np.array([np.stack([r11.count(context, scheduled(axis, calls, order))
                                       for context in contexts]) for order in orders])
    result = observations.sum(axis=0)
    io.require(result.max(initial=0) <= np.iinfo(np.uint16).max, 'Schedule counts fit uint16')
    return result.astype(np.uint16)


def measure_row(cohort, item, heads, legacy, support):
    index, name = item
    refs, ids, axis, posterior, _ = cohort.one(name)
    contexts = tuple(r11.contexts(axis, refs))
    np.testing.assert_array_equal(np.stack([c[-1] for c in contexts]), support[index])
    letters = 'GIDF'
    calls = {}
    for letter in letters:
        z = frozen_logits(ids, axis, posterior, heads, letter)
        offsets = r11.OFFSETS if letter in 'GD' else r11.OFFSETS[:1]
        calls[letter] = r10.intercepts(r10.normalize(z), offsets)
        check_fixed(np.stack([r11.count(c, calls[letter][:1]) for c in contexts]), support[index],
                    legacy[index], letter)
    defaults = {letter: value[:1] for letter, value in calls.items()}
    result = {name: schedule_counts(axis, calls if name in ('fixed', 'alternating') else defaults,
                                    contexts, orders) for name, orders in ORDERS.items()}
    for first, second in (('fixed', 'alternating'), ('forward', 'reverse')):
        keep = [0, 2, *range(6, 16)]
        np.testing.assert_array_equal(result[first][..., keep], result[second][..., keep])
    return result


def tally(args):
    stamp = binding()
    heads = layouts.fit_heads(args.evidence/'round10/layout_fit', FIT_PIN)
    old10, old11, names, pin10, pin11 = count_inputs(args.evidence, args.role)
    cohort = open_cohort(args)
    io.require(cohort.names == names, 'Original PSG split')
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out/args.role
    io.require(not stem.with_suffix('.npz').exists() and not stem.with_suffix('.json').exists(), 'New schedule count paths')
    with np.load(old10, allow_pickle=False) as before, np.load(old11, allow_pickle=False) as support_bank:
        reference, support = before['layouts'], support_bank['support']
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(lambda item: measure_row(cohort, item, heads, reference, support), enumerate(names)):
            rows.append(row)
            if len(rows) % 64 == 0 or len(rows) == len(names):
                print(f'{args.role}: {len(rows)}/{len(names)} verified schedule counts', flush=True)
    counts = {k: np.stack([row[k] for row in rows]) for k in ORDERS}
    digest = io.npz_atomic(stem.with_suffix('.npz'), **counts, support=support)
    print(io.json_atomic(stem.with_suffix('.json'), dict(stamp, role=args.role, scored=names,
                        bank_sha256=digest, original_layout_counts_sha256=pin10, original_policy_counts_sha256=pin11)),
          flush=True)


def schedule_rates(counts, support, phases):
    reports = scoring.rate_bank(counts, phases*support)
    return scoring.r10.average(reports, -2)


def selection(evidence, counts, out):
    io.require(not out.exists(), 'New schedule score path')
    stamp, values, digests = binding(), {}, {}
    rng = np.random.default_rng(20261230)
    samples = {}
    for role in r10.ROLES:
        stem = counts/role
        path = stem.with_suffix('.npz')
        meta = io.json_checked(stem.with_suffix('.json'))
        _, _, names, pin10, pin11 = count_inputs(evidence, role)
        io.require(all(meta[k] == v for k, v in stamp.items()) and meta['scored'] == names and
                   meta['role'] == role and meta['original_layout_counts_sha256'] == pin10 and
                   meta['original_policy_counts_sha256'] == pin11 and meta['bank_sha256'] == io.file_sha(path),
                   'Checked schedule banks')
        with np.load(path, allow_pickle=False) as bank:
            values[role] = {arm: schedule_rates(bank[arm], bank['support'], len(orders))
                            for arm, orders in ORDERS.items()}
        digests[role] = io.file_sha(stem.with_suffix('.json'))
        samples[role] = scoring.r11_score.weights(len(names), rng)
    initial = scoring.r11_score.curves(values['discovery']['fixed'][:, 0], samples['discovery'])
    common = scoring.r11_score.select(initial, 18., 65., objective='max_correct')
    result = dict(stamp, metrics=scoring.METRICS, input_counts=digests,
                  orders=ORDERS, reuse={name: [[overlap(a, b) for a, b in zip(order[-1]+order[:-1], order)]
                                              for order in orders] for name, orders in ORDERS.items()},
                  common_mgh_offset=scoring.describe('fixed', common[0]), resampled_offsets=scoring.bins(common),
                  calibration_rates=scoring.r10.pack(initial[0, common[0]]) if common[0] >= 0 else None, comparisons={})
    variants = (('default', 'fixed', 'alternating', np.zeros_like(common)), ('common_mgh', 'fixed', 'alternating', common),
                ('reverse_cycle', 'forward', 'reverse', np.zeros_like(common)))
    for key, first, second, choices in variants:
        result['comparisons'][key] = {}
        for role in r10.ROLES:
            if key == 'common_mgh' and role == 'discovery':
                continue
            a, b = [scoring.adjustment_rates(values[role][arm], choices, samples[role]) for arm in (first, second)]
            a_fixed, b_fixed = [scoring.adjustment_rates(values[role][arm], np.full_like(choices, choices[0]), samples[role])
                                for arm in (first, second)]
            floor = scoring.FLOORS[role]
            result['comparisons'][key][role] = {first: scoring.summarize(a, floor, a_fixed),
                second: scoring.summarize(b, floor, b_fixed),
                'difference': scoring.differences(a, b, a_fixed, b_fixed, floor)}
    print('Schedule score SHA256', io.json_atomic(out, result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='command', required=True)
    counter = modes.add_parser('count')
    fusion.inputs.cli(counter)
    score = modes.add_parser('score')
    for flag in ('evidence', 'counts', 'out'):
        score.add_argument(f'--{flag}', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'count':
        tally(args)
    else:
        selection(args.evidence, args.counts, args.out)


if __name__ == '__main__':
    main()
