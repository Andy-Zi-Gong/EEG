"""Recount the post hoc 6/h difference between paired N2 cadence contrasts.

Inputs: the delivered S5/S6 archives and authorized, sealed timing banks.
Only group summaries are written. The scoring rule, admission mask, stager,
gates, stored delays and bootstrap design come from the frozen analysis.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

CAP = '6'
PRIMARY, SENSITIVITY = 60024, 60000
METRIC = 'confirmed_recall_pct'
COUNTS = ('eligible', 'matches', 'sent', 'with_reserve')
S5 = 'Supplementary_File_S5_Replay.zip'
S6 = 'Supplementary_File_S6_N2_budget.zip'
SCORER_PIN = '6556d1d82daeeec35598175c6b4b08eb1c67e160d8d75b958ada28e73fe1a944'
REPORTS = {
    'N2_budget_extension_results.json': '6be249322aaeae97b81eca0d4750fdf4ef6ac5f9bfc0b392682b866a83a37b0b',
    'external/N2_external_results.json': 'cf72af1694e6302e2f65741e551b5e89cdbd1269d2f52e6cd2cc3c81e212bd2e',
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def aggregate(bank, episodes, draws, gates, expected, n_entries, base):
    den = np.array([len(e[0].start) for e in episodes])
    require(den.sum() == n_entries, 'Reproduce the sealed reference-entry count')
    by_deadline = {}
    for d in (PRIMARY, SENSITIVITY):
        anchor = expected[str(d)]
        rates = []
        for j, hop in enumerate(base.CADENCES_S):
            ref = anchor['levels'][str(hop)]
            rows = [base.count_matches(stream[j], ep[j], d, gates[str(hop)]['interval_s'])
                    for stream, ep in zip(bank, episodes)]
            require({k: sum(row[k] for row in rows) for k in COUNTS} == ref['counts'],
                    'Reproduce the published counts in every cell')
            each = np.stack([row['rates'] for row in rows])
            np.testing.assert_array_equal(np.isfinite(each[:, base.METRICS.index(METRIC)]), den > 0)
            verify_summary(base.estimate(each, draws), ref['metrics'])
            rates.append(each)
        paired = rates[1] - rates[0]
        verify_summary(base.estimate(paired, draws), anchor['paired_15s_minus_30s'])
        by_deadline[d] = paired
    diff = by_deadline[SENSITIVITY] - by_deadline[PRIMARY]
    paired_sensitivity = expected[str(SENSITIVITY)]['paired_15s_minus_30s'][METRIC]
    paired_primary = expected[str(PRIMARY)]['paired_15s_minus_30s'][METRIC]
    out = base.estimate(diff, draws)[METRIC]
    np.testing.assert_allclose(out['mean'], paired_sensitivity['mean'] - paired_primary['mean'], rtol=0, atol=1e-12)
    return dict(n_entries=int(n_entries), n_psgs=len(den), sensitivity_delta_pp=paired_sensitivity,
                primary_delta_pp=paired_primary, difference_pp=out)


def verify_summary(observed, expected):
    for metric, published in expected.items():
        rescored = observed[metric]
        if published is None:
            require(rescored is None, 'Same defined metrics')
            continue
        require(rescored['supported_psgs'] == published['supported_psgs'], 'Same support')
        keys = ('mean', 'low', 'high')
        np.testing.assert_allclose([rescored[k] for k in keys], [published[k] for k in keys], rtol=0, atol=1e-12)


def read_inputs(supp, scratch):
    with ZipFile(supp / S6) as z:
        def member(name, pin):
            data = z.read(name)
            require(sha256(data).hexdigest() == pin, f'SHA-256 mismatch: {name}')
            return data

        mgh, ext = (json.loads(member(name, pin)) for name, pin in REPORTS.items())
        gates = json.loads(member('N2_budget_extension_frozen.json', mgh['frozen_sha256']))
        local = json.loads(member('external/N2_external_frozen.json', ext['isruc_frozen_sha256']))
        anchor = json.loads(member('N2_budget_frozen.json', gates['legacy_frozen_sha256']))
        require(ext['mgh_gates_sha256'] == local['mgh_gates_sha256'] == mgh['frozen_sha256'], 'Same MGH freeze')
        recorder_pin = '6ccf2dbd33a969cc34701d39b15fa52f976ce0811e30004c8666f63cf97d2b8b'
        files = {'score_n2_budget.py': gates['legacy_scorer_sha256'], 'N2_budget_protocol.md': anchor['protocol_sha256'],
                 'external/score_external.py': ext['scorer_sha256'], 'external/N2_external_protocol.md': ext['protocol_sha256'],
                 'external/N2_external_hsl_amendment.md': ext['hsl_amendment_sha256'],
                 'external/record_external.py': recorder_pin}
        for name, pin in files.items():
            path = scratch / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(member(name, pin))
    require(gates['choices'][CAP] == anchor['choices'], 'Original 6/h gates')
    return mgh, ext, gates, local


def recount(args, scratch):
    mgh, ext, gates, local = read_inputs(args.supplements, scratch)
    seal_file = args.mgh_traces / 'sealed.json'
    raw = seal_file.read_bytes()
    require(sha256(raw).hexdigest() == mgh['verification_trace_sha256'] == gates['verification_trace_sha256'], 'Frozen MGH bank')
    seal = json.loads(raw)
    with ZipFile(args.supplements / S5) as z:
        for n, pin in (('score_ordered_transitions.py', seal['scorer_code_sha256']),
                       ('sit_bspc_stage_at_delivery.py', SCORER_PIN)):
            name = f'scripts/{n}'
            data = z.read(name)
            require(sha256(data).hexdigest() == pin, f'SHA-256 mismatch: {name}')
            (scratch / 'scripts').mkdir(exist_ok=True)
            (scratch / name).write_bytes(data)
    sys.path[:0] = [str(scratch), str(scratch / 'external')]
    base = import_module('score_n2_budget')
    external = import_module('score_external')
    require(base.DEADLINES_MS == (PRIMARY, SENSITIVITY) and base.CADENCES_S == (30, 15), 'Fixed design')
    seed, n_draws = base.BOOTSTRAP_SEED, base.BOOTSTRAP_DRAWS
    require(seed == mgh['bootstrap_seed'] == ext['bootstrap_seed'] and
            n_draws == mgh['bootstrap_draws'] == ext['bootstrap_draws'], 'Same randomization design')
    names = seal['selected']
    require(len(names) == len(set(names)) == 24 and set(names) == set(seal['traces']), 'MGH verification set')
    require(seal['seed'] == gates['seed'] and seal['weights']['CNN_near_20261215'] == gates['weights_sha256'], 'Same HMC model')
    bank = [base.load_pair(args.mgh_traces, n, seal['traces'][n], verification=True) for n in names]
    draws = np.random.default_rng(seed).integers(len(names), size=(n_draws, len(names)))
    out = dict(mgh_verification={'primary': aggregate(bank, [external.episodes_for_pair(p) for p in bank],
                draws, gates['choices'][CAP], mgh['by_ceiling'][CAP], mgh['n2_entries'], base)})
    out['mgh_verification']['primary']['n_participants'] = len(names)

    i = external.read_seal(args.isruc_traces, ext['isruc_trace_sha256'], 'isruc')
    h = external.read_seal(args.hsl_traces, ext['hsl_trace_sha256'], 'hsl')
    require(i['weights_sha256'] == h['weights_sha256'] == local['weights_sha256'] == gates['weights_sha256'], 'Same transferred fit')
    require(local['trace_sha256'] == ext['isruc_trace_sha256'] and local['protocol_sha256'] == ext['protocol_sha256'], 'Frozen local gate')
    _, holdout = external.isruc_split(i['selected'])
    require(sha256('\n'.join(holdout).encode('ascii')).hexdigest() == local['ordered_verification_keys_sha256'], 'Frozen local holdout')
    i_traces = {n: external.load_trace(args.isruc_traces, n, i) for n in i['selected']}
    h_traces = {n: external.load_trace(args.hsl_traces, n, h) for n in h['selected']}
    for key, names, traces, seal, g in (
        ('isruc_mgh_transfer', i['selected'], i_traces, i, gates),
        ('isruc_local_holdout', holdout, i_traces, i, local),
        ('hsl_mgh_transfer', h['selected'], h_traces, h, gates),
    ):
        published = ext['evaluation_sets'][key]
        people, draws = external.bootstrap(names, seal)
        require((len(names), people) == (published['n_psgs'], published['n_participants']), 'Same external clusters')
        require(seal['reference_names'] == list(published['refs']), 'Same external references')
        out[key] = {}
        for r, label in enumerate(seal['reference_names']):
            bank = [external.pair(traces[n], r) for n in names]
            ref = published['refs'][label]
            result = aggregate(bank, [external.episodes_for_pair(p) for p in bank], draws, g['choices'][CAP],
                               ref['clocks']['measured'][CAP], ref['counts']['n2_entries'], base)
            result['n_participants'] = people
            out[key][label] = result
    return dict(schema_version=1, analysis='post hoc; fixed model and gates; measured receipt',
                definition='(R15-R30) at 60000 ms minus (R15-R30) at 60024 ms; PSG-macro percentage points',
                bootstrap=dict(level='participant', shared_across_all_four_cells=True, draws=n_draws, seed=seed,
                               interval='pointwise 2.5th and 97.5th percentiles', hsl_keep_both_nights=True),
                ceiling_per_h=int(CAP), primary_deadline_ms=PRIMARY, sensitivity_deadline_ms=SENSITIVITY,
                published_aggregate_pins=REPORTS, evaluation_sets=out)


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ('supplements', 'mgh-traces', 'isruc-traces', 'hsl-traces', 'out'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    args = parser.parse_args()
    output = args.out / 'N2_paired_deadline_contrast.json'
    csv_file = output.with_suffix('.csv')
    require(not output.exists() and not csv_file.exists(), 'Choose a new output directory or back up existing outputs')
    with TemporaryDirectory(prefix='cmpb-deadline-') as tmp:
        report = recount(args, Path(tmp))
    args.out.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
    with csv_file.open('x', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('comparison', 'reference', 'psgs', 'participants', 'N2_entries',
                         'primary_60_024_delta_pp', 'sensitivity_60_000_delta_pp', 'difference_pp', 'low_pp', 'high_pp'))
        for key, refs in report['evaluation_sets'].items():
            for ref, r in refs.items():
                d = r['difference_pp']
                writer.writerow((key, ref, r['n_psgs'], r['n_participants'], r['n_entries'], r['primary_delta_pp']['mean'],
                                 r['sensitivity_delta_pp']['mean'], d['mean'], d['low'], d['high']))
                print(f'{key} {ref}: {d["mean"]:+.2f} [{d["low"]:.2f}, {d["high"]:.2f}] pp')


if __name__ == '__main__':
    main()
