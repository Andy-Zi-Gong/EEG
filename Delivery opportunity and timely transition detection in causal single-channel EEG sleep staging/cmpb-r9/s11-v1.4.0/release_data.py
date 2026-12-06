"""Collect published, aggregate-only cells for the revised N2 figures and tables."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

COHORTS = ('mgh', 'isruc', 'isruc_local', 'hsl')
LABELS = dict(mgh='MGH timed verification', isruc='ISRUC-I R1 transfer',
              isruc_local='ISRUC-I R1 local holdout', hsl='Tsukuba HSL (affine)', isruc_r2='ISRUC-I R2 transfer')
DEADLINES = ('60000', '60024')
RESERVES = ('0', '15', '30', '60')
DELAYS = ('0', '10', '50', '100', '250', '500')
S10 = 'Supplementary_File_S10_Extended_Replay_Validation.zip'
S9 = 'Supplementary_File_S9_Reporting_and_Timing_Audits.zip'
S8 = 'Supplementary_File_S8_Paired_Deadline_Contrast.zip'
BASE_PREFIX = 'CMPB_Submission/'


def digest(content):
    return sha256(content).hexdigest()


def read_pack(z, suffix):
    name, = [m for m in z.namelist() if m.startswith(BASE_PREFIX + '03_Supplements/') and m.endswith(suffix)]
    return z.read(name)


def load_member(raw, member):
    with ZipFile(BytesIO(raw)) as package:
        out = package.read(member)
        if 'MANIFEST.json' in package.namelist():
            assert json.loads(package.read('MANIFEST.json'))['sha256'][member] == digest(out)
        return out


def projection(s8, s9, s10, older_cells):
    clinical = json.loads(load_member(s10, 'results/N2_replay_sensitivity.json'))
    full = json.loads(load_member(s10, 'results/MGH_full_fixed_delay.json'))
    paired = json.loads(load_member(s8, 'N2_paired_deadline_contrast.json'))['evaluation_sets']
    common = json.loads(load_member(s9, 'N2_common_gate.json'))['groups']
    scoring = json.loads(load_member(s9, 'N2_reporting_comparison.json'))['groups']
    source = clinical['cohorts']
    historic = list(csv.DictReader(StringIO(older_cells.decode('utf-8'))))
    assert len(historic) == 24
    assert full['profile']['all_verification']['n'] == 192
    assert full['profile']['all_verification']['n2_entries']['total'] == 7526
    assert full['timed_15s_disagreements_first_fit'] == 0 and full['timed_15s_calls_first_fit'] == 41537
    groups = {}
    for key in (*COHORTS, 'isruc_r2'):
        v = source[key]
        summary = {f: v[f] for f in ('psgs', 'people', 'entries', 'censored_entries', 'hours', 'fine_calls',
                                     'fine_calls_over_24ms', 'fine_delay_ms', 'nightly_workload', 'gates_s_30_15')}
        summary['analyses'] = {}
        for deadline in DEADLINES:
            cell = v['analyses'][deadline]
            measured = cell['measured']
            assert measured['entries'] == v['entries']
            assert measured['sent_30_15'] == v['analyses']['60000']['measured']['sent_30_15']
            if 'delay' in cell:
                assert cell['delay']['cap_at_24']['matches_30_15'] == measured['matches_30_15']
            assert cell['reserve_s']['0']['contrast_pp'] == measured['contrast_pp']
            prior = measured['matches_30_15']
            for r in RESERVES:
                current = cell['reserve_s'][r]['matches_30_15']
                assert all(p >= c for p, c in zip(prior, current))
                prior = current
            fields = ('measured', 'observed_exit_only', 'reserve_s', 'delay', 'receipt_gate')
            summary['analyses'][deadline] = {f: cell[f] for f in fields if f in cell}
        if 'matched_mean_workload' in v:
            summary['matched_mean_workload'] = v['matched_mean_workload']
        groups[key] = summary
    for key in ('mgh', 'isruc', 'hsl'):
        exact, extended = (groups[key]['analyses'][d] for d in DEADLINES)
        assert exact['delay']['0']['matches_30_15'] == extended['measured']['matches_30_15']
        for delay in DELAYS[1:]:
            assert exact['delay'][delay]['matches_30_15'] == exact['measured']['matches_30_15']
            expected = extended if int(delay) <= 24 else exact
            assert extended['delay'][delay]['matches_30_15'] == expected['measured']['matches_30_15']
    original_fig_labels = dict(mgh='MGH verification', isruc='ISRUC-I R1 transfer',
                               isruc_local='ISRUC-I R1 holdout', hsl='Tsukuba HSL')
    for key, label in original_fig_labels.items():
        for deadline in DEADLINES:
            match, = [row for row in historic if row['cohort'] == label and int(row['ceiling_per_h']) == 6
                      and row['deadline_ms'] == deadline]
            value = groups[key]['analyses'][deadline]['measured']['contrast_pp']
            for what, source_field in (('mean', 'delta'), ('low', 'low'), ('high', 'high')):
                assert isclose(value[what], float(match[f'recall_{source_field}_pp']), abs_tol=1e-11)
    for key, label in (('mgh', 'MGH verification'), ('isruc', 'ISRUC-I R1 transfer')):
        groups[key]['scoring_rule'] = scoring[label]
        groups[key]['common_75'] = {d: common[label][d]['fixed_gates']['75']['paired'] for d in DEADLINES}
        for d in DEADLINES:
            for i, hop in enumerate(('30', '15')):
                a = scoring[label][d]['levels'][hop]['counts']
                assert a['confirmed'] == groups[key]['analyses'][d]['measured']['matches_30_15'][i]
                assert a['deadline_only'] - a['confirmed'] == a['deadline_only_but_not_confirmed_observed_exit']
                assert a['deadline_only_but_not_confirmed_censor_bound'] == 0
    return dict(schema_version=1, revised_lead_deadline_ms=60000, frozen_s6_deadline_ms=60024,
                input_archive_sha256={S8: digest(s8), S9: digest(s9), S10: digest(s10)},
                groups=groups, full_mgh=full, paired_deadline=paired,
                annotation=clinical['annotator_agreement'], other_ceilings=historic)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--supplements', required=True, type=Path)
    parser.add_argument('--other-ceilings', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    inputs = [(args.supplements / n).read_bytes() for n in (S8, S9, S10)]
    data = projection(*inputs, args.other_ceilings.read_bytes())
    with args.out.open('w', encoding='utf-8', newline='\n') as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
