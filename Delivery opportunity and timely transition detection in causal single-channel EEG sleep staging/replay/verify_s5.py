"""Verify package checksums and compare selected numerical replays."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ('schedules.json', 'operating_points.json', 'edges_holdout.json',
           'edges_isruc.json', 'decision_clock.json', 'waveform_matched.json',
           'calibration_contrast.json', 'post_boundary_typed.json', 'calibrated_deadline.json',
           'operating_sensitivity.json', 'rule_selection.json', 'rater_agreement.json',
           'equal_objective.json', 'symmetric_comparison.json', 'metric_clock.json', 'transition_transfer.json',
           'clock_metrics.json', 'stream_timing.json', 'clock_components.json', 'event_budget.json',
           'stage_at_delivery.json', 'notification_budget.json', 'global_strata.json', 'notification_replay.json',
           'destination_workload.json', 'frozen_workload_clock.json',
           'review_selection.json', 'cadence_recheck.json',
           'cadence_opportunity_strata.json', 'cadence_opportunity_strata.csv')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, help='Directory with freshly computed reports')
    parser.add_argument('--reports', choices=REPORTS, nargs='+', default=REPORTS)
    args = parser.parse_args()
    manifest = (ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in manifest:
        expected, name = line.split('  ', 1)
        if sha(ROOT/name) != expected:
            raise SystemExit(f'Supplement checksum mismatch: {name}')
    print(f'Verified {len(manifest)} supplement files')
    if args.replay is not None:
        for name in args.reports:
            if sha(args.replay/name) != sha(ROOT/'aggregate'/name):
                raise SystemExit(f'Replay checksum mismatch: {name}')
            print(f'Byte identical: {name}')


if __name__ == '__main__':
    main()
