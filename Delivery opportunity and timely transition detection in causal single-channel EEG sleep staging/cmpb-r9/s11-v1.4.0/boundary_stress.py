"""Run S9's existing hypothetical boundary shifts at the revised exact deadline."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from r4_boundary import clinical

S9 = 'Supplementary_File_S9_Reporting_and_Timing_Audits.zip'


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ('supplements','mgh-traces','isruc-traces','hsl-traces','parity-reference','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    a = p.parse_args()
    reference = a.parity_reference.read_bytes()
    published = json.loads(reference)['cohorts']
    archive = a.supplements/S9
    with TemporaryDirectory(prefix='cmpb-boundary-stress-') as tmp:
        work = Path(tmp)
        with ZipFile(archive) as z:
            pins = json.loads(z.read('MANIFEST.json'))['sha256']
            for n in ('r2_boundary_shift.py','r2_deadline_sweep.py','R2_boundary_shift.json'):
                raw = z.read(n)
                assert sha256(raw).hexdigest()==pins[n]
                (work/n).write_bytes(raw)
        historical = json.loads((work/'R2_boundary_shift.json').read_bytes())
        sys.path.insert(0,str(work))
        shifts = import_module('r2_boundary_shift')
        assert shifts.PRIMARY == historical['deadline_ms'] == 60024
        base, external, bank = clinical.load_banks(a,work/'inputs')
        result = dict(schema_version=1, lead_deadline_ms=60000, s9_sha256=sha256(archive.read_bytes()).hexdigest(),
                      parity_reference_sha256=sha256(reference).hexdigest(), shift_definitions=historical['definition'],
                      bootstrap=historical['bootstrap'], cohorts={})
        for key, historical_key in (('mgh','mgh_verification'),('isruc','isruc_r1_transfer')):
            pairs, people, draws, gate_values, _, entries = bank[key]
            gates = {hop:{'interval_s':g} for hop,g in zip(('30','15'),gate_values)}
            episodes = [external.episodes_for_pair(pair) for pair in pairs]
            blocks = [[shifts.scored_support_blocks(pair[i]) for pair in pairs] for i in (0,1)]
            cells = {}
            for variant in shifts.VARIANTS:
                for offset in shifts.OFFSETS_MS:
                    name = f'{variant}/{offset}'
                    moved, guards = shifts.shifted_state(episodes,blocks,variant,offset)
                    shifts.PRIMARY = 60024
                    old_cell = shifts.shift_cell(base,pairs,episodes,moved,draws,gates,variant,offset,guards)
                    assert old_cell == historical['cohorts'][historical_key]['cells'][name], (key,name)
                    shifts.PRIMARY = 60000
                    new_cell = shifts.shift_cell(base,pairs,episodes,moved,draws,gates,variant,offset,guards)
                    if offset==0:
                        expected = published[key]['analyses']['60000']['measured']
                        assert [new_cell[h]['pooled']['matches'] for h in ('30','15')] == expected['matches_30_15']
                        assert [new_cell[h]['pooled']['eligible'] for h in ('30','15')] == expected['reachable_30_15']
                    cells[name] = new_cell
            result['cohorts'][key] = dict(n_psgs=len(pairs),n_participants=people,n2_entries=entries,
                                          offsets_ms=list(shifts.OFFSETS_MS),cells=cells)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
    for key,g in result['cohorts'].items():
        cs = g['cells']
        effects = {k:v['delta_15_minus_30_pp']['mean'] for k,v in cs.items()}
        print(key, 'min/max cells', min(effects,key=effects.get),min(effects.values()),max(effects,key=effects.get),max(effects.values()))
        print('15-s cases',[(k,round(v,2)) for k,v in effects.items() if k.endswith('/15000') or k.endswith('/-15000')])


if __name__=='__main__':
    main()
