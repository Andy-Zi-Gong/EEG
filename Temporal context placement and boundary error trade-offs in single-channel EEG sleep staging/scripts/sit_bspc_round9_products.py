"""Export stage results for the manuscript, supplement and numerical archive."""
import argparse
from pathlib import Path

from scripts import sit_bspc_round9_stages as s
from scripts.sit_bspc_round7_products import fmt, interval
from scripts.sit_bspc_round8_products import DISPLAY
from scripts.sit_bspc_round8_products import write_csv as csv8, write_table as table8

# Keep the Round 9 filenames distinct without changing the earlier product generator.
def export_csv(out, name, headings, rows):
    csv8(out, name, headings, rows)
    (out/f'SIT_BSPC_round8_{name}_20261201.csv').rename(out/f'SIT_BSPC_round9_{name}_20261201.csv')


def export_table(out, name, spec, headings, rows):
    table8(out, name, spec, headings, rows)
    (out/f'SIT_BSPC_round8_{name}_20261201.tex').rename(out/f'SIT_BSPC_round9_{name}_20261201.tex')


def tables(score, out):
    panels = [panel for role in ('holdout', 'isruc') for panel in score['cohorts'][role]]
    objectives = {'min_miss': 'Min. miss', 'max_correct': 'Max. correct'}
    modes = {'within': 'Within', 'transport': 'Transport'}
    main = []
    supp = {mode: [] for mode in modes}
    for panel in panels:
        show_panel = panel['name']
        for setting in panel['settings']:
            if setting['cap'] != 18:
                continue
            objective = objectives[setting['objective']]
            mode = setting['mode']
            ba = [arm['metrics'][1][0] for arm in setting['arms']]
            contrast = setting['contrasts']['adjacent_minus_current'][1]
            main.append([show_panel,modes[mode],objective,*map(fmt,ba),interval(contrast)])
            show_panel = ''
            for i, (label, arm) in enumerate(zip(DISPLAY, setting['arms'])):
                result = [x[0] for x in arm['metrics']]
                supp[mode].append([panel['name'] if i == 0 else '',objective if i == 0 else '', label,
                    fmt(arm['false_cut']),fmt(result[1]),*[f'{fmt(x)} / {fmt(y)}' for x,y in zip(result[2:7],result[7:12])],
                    fmt(result[12])])
    export_table(out,'stage_main','lllrrrrr',['Panel','Analysis','Objective','Raw C','Fitted C','$A$','$D$',r'BA $A-$Fitted C'],main)
    for mode, rows in supp.items():
        export_table(out,'stage_'+mode,'lllrrrrrrrr',['Panel','Objective','Arm','Cuts','BA',*s.STAGES,'Largest'],rows)


def exports(score, out):
    rows = []
    reference = []
    for panels in score['cohorts'].values():
        for panel in panels:
            name = panel['name']
            for stage, cells, psgs, summary in zip(s.STAGES,panel['stage_support'],panel['stage_psgs'],panel['reference_share']):
                reference.append([name,stage,cells,psgs,*summary])
            for arm, metrics in zip(s.c.ARMS,panel['default']):
                rows.extend([name,'default','','',arm,'level',metric,*triple,None,None,None,None]
                            for metric,triple in zip(s.METRICS,metrics))
            for setting in panel['settings']:
                prefix = [name,setting['mode'],setting['objective'],setting['cap']]
                for arm in setting['arms']:
                    draws = (('level', arm['metrics']), ('minus_default', arm['delta_default']))
                    for kind, rates in draws:
                        rows.extend([*prefix,arm['arm'],kind,metric,*triple,arm['false_cut'],*arm['selection']]
                                    for metric,triple in zip(s.METRICS,rates))
                for name_pair, rates in setting['contrasts'].items():
                    rows.extend([*prefix,name_pair,'paired',metric,*triple,None,None,None,None]
                                for metric,triple in zip(s.METRICS,rates))
    limits = ('estimate','lower95','upper95')
    export_csv(out,'stages',['panel','mode','objective','cap_pct','arm_or_pair','contrast','metric',*limits,
                             'selected_cuts_pct','low_index','high_index','high_probability'],rows)
    export_csv(out,'reference_stages',['panel','stage','cells','psgs',*limits],reference)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = s.io.json_checked(args.score, args.sha256)
    s.io.require(all(report[key] == value for key,value in s.context().items()), 'Stage result receipt')
    args.out.mkdir(parents=True, exist_ok=False)
    tables(report, args.out)
    exports(report, args.out)
