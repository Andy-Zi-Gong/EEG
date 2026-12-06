"""Verify the offline examples, conformance tests and plotted aggregates in S11."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def invoke(args, cwd):
    subprocess.run([sys.executable, '-B', *map(str, args)], cwd=cwd, check=True)


def verify(out):
    manifest = json.loads((HERE/'MANIFEST.json').read_bytes())
    for name, expected in manifest['sha256'].items():
        assert sha256((HERE/name).read_bytes()).hexdigest() == expected, name
    out.mkdir(parents=True, exist_ok=False)
    demo, validation = HERE/'demo', HERE/'validation'
    examples = [
        (demo, ['replay_demo.py', 'examples/two_entries.csv', '--deadline-ms', '60000', '60024'], 'examples/expected.json'),
        (validation, ['schedule_audit.py', 'example_missing_outputs.csv', '--deadline-ms', '60000'], 'expected_missing_outputs.json'),
    ]
    for target in ('N2', 'N3'):
        dest = out / ('target_' + target + '.json')
        invoke(['score_stage_target.py', '--target', target, '--out', dest], demo)
        assert json.loads(dest.read_bytes()) == json.loads((demo / f'examples/expected_target_{target}.json').read_bytes())
    for folder, args, reference in examples:
        dest = out/(Path(args[0]).stem+'.json')
        invoke([*args, '--out', dest], folder)
        actual, expected = (json.loads(p.read_bytes()) for p in (dest, folder/reference))
        for packet in (actual, expected):
            # The submitted runtime version is reproducibility metadata, not an endpoint.
            if isinstance(packet.get('software'), dict):
                packet['software'].pop('python', None)
        assert actual == expected, args[0]
    invoke(['-m', 'unittest', 'discover', '-s', 'tests', '-q'], demo)
    invoke(['-m', 'unittest', 'test_schedule_audit', 'test_revision_counts', '-q'], validation)
    invoke(['-m', 'unittest', 'test_r4_boundary', '-q'], HERE)
    invoke(['render_n2.py', '--data', 'results/N2_replay_summary.json', '--grid', 'results/workload_grid.csv',
            '--out', out/'figures'], HERE)
    invoke(['-m', 'unittest', 'test_timing_sensitivity', '-q'], HERE)
    invoke(['render_timing.py', '--data', 'results/N2_timing_sensitivity.json',
            '--out', out/'figures/FigS9.pdf'], HERE)
    invoke(['-m', 'unittest', 'test_stage_case', '-q'], HERE)
    invoke(['render_framework_evidence.py', '--data', 'results/All_stage_evidence.json',
            '--out', out/'figures/Fig05_AllStage.pdf'], HERE)
    invoke(['-m', 'unittest', 'test_deadline_sweep', '-q'], HERE)
    invoke(['test_stage_agreement.py'], HERE)
    invoke(['render_deadline_scan.py', '--data', 'results/N2_deadline_scan.csv',
            '--out', out/'figures/Fig03_Deadline_Scan.pdf'], HERE)
    invoke(['-m', 'unittest', 'test_phase_control', '-q'], HERE)
    print(f'Verified {len(manifest["sha256"])} files, synthetic fixtures, and nine vector figures')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    verify(a.out.resolve())


if __name__ == '__main__':
    main()
