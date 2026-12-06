"""Extract distinct nominal and measured ordered endpoints from the unchanged S5."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

S5_PIN = '8a7f20f727ae19b5b12ecc650477833abf9bbc0dc9956de003d44cebd6c98773'


def unpack_points(archive):
    pins = {}
    with ZipFile(archive) as z:
        def read(name):
            raw = z.read('aggregate/' + name)
            pins[name] = sha256(raw).hexdigest()
            return raw
        clock = json.loads(read('clock_metrics.json'))
        cadence = json.loads(read('cadence_recheck.json'))
        strata = json.loads(read('cadence_opportunity_strata.json'))
        targets = list(csv.DictReader(read('destination_notifications.csv').decode('utf-8').splitlines()))
    assert strata['cadence_recheck_sha256'] == pins['cadence_recheck.json']
    assert cadence['endpoint'] == 'confirmed ordered' == strata['endpoint']
    assert clock['clocks'] == ['symmetric', 'post_boundary_input']
    assert cadence['psgs'] == strata['psgs'] == 24 and cadence['receipt_sha256'] == strata['receipt_sha256']
    assert cadence['seed'] == strata['fitted_seed'] and cadence['bootstrap_seed'] == clock['bootstrap_seed']
    panels = {}
    for site, models in clock['nine_lag'].items():
        lev = models['waveform_cnn']
        support = lev['support']
        cells = [r for r in targets if r['grid'] == 'nine_lag' and r['reference'] == site and
                 r['model'] == 'waveform_cnn' and r['added_ms'] == '0']
        def target_read(dest, metric, layout):
            row, = [r for r in cells if (r['destination'], r['metric'], r['layout']) == (dest, metric, layout)]
            return [float(row[k]) for k in ('estimate', 'ci95_low', 'ci95_high')], int(row['reference_events'])
        r, den = target_read('all', 'ordered', 'A')
        assert den == support['changes']
        recall = [s[clock['metrics'].index('recall')] for s in lev['levels'][clock['layouts'].index('A')]]
        panels[site] = dict(psgs=support['psgs'], entries=den, recall_pct=[*recall, r],
                            stages={v: {'opportunity_pct': target_read(v, 'clock_opportunity', 'both')[0],
                                        'ordered_recall_pct': target_read(v, 'ordered', 'A')[0],
                                        'entries': target_read(v, 'ordered', 'A')[1]}
                                    for v in ('W', 'N1', 'N2', 'N3', 'R')})
    clock_idx = cadence['clocks'].index('measured_delivery')
    deadline_idx = cadence['deadlines_ms'].index(60000)
    cells = [cadence['streams'][v] for v in ('A_15s_decimated', 'A_15s')]
    strata_exact = [r for r in strata['rows'] if r['deadline_ms'] == 60000]
    assert {c['reference_changes'] for c in cells} == {sum(s['reference_changes'] for s in strata_exact)} == {3247}
    return dict(S5_sha256=S5_PIN, S5_aggregate_sha256=pins,
                fixed_grid_nominal=dict(recall_order=['symmetric', 'post-entry by deadline', 'before documented end'],
                                        deadline_ms=60000, nominal=True, adjacent_waveform_fits=4, cohorts=panels),
                timed_ungated=dict(psgs=cadence['psgs'], entries=cells[0]['reference_changes'], deadline_ms=60000,
                                   seed=cadence['seed'], timing_seal_sha256=cadence['receipt_sha256'],
                                   measured_levels_30_15=[dict(zip(cadence['metrics'], c['levels'][clock_idx][deadline_idx])) for c in cells],
                                   paired_15_minus_30=dict(zip(cadence['metrics'],
                                       cadence['contrasts']['fine_minus_decimated'][clock_idx][deadline_idx])),
                                   opportunities_pooled_30_15=[c['eligible'][clock_idx][deadline_idx] for c in cells],
                                   opportunity_strata=strata_exact))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--s5', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert sha256(a.s5.read_bytes()).hexdigest() == S5_PIN
    with a.out.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(unpack_points(a.s5), f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
