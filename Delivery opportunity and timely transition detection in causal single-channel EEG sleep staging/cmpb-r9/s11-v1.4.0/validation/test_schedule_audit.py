"""Tests for the independent N2 schedule-opportunity audit.

Run with ``python -B -m unittest test_schedule_audit -v`` from this directory.
"""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import schedule_audit

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / 'example_missing_outputs.csv'
LEGACY = HERE / 'examples' / 'two_entries.csv'
if not LEGACY.exists():
    LEGACY = HERE.parent / 'toolkit' / 'examples' / 'two_entries.csv'
FIELDS = ('cutoff_ms', 'received_ms', 'reference', 'prediction')
LEGACY_SHA256 = '09cb7c81b6cbb3d08994f1c84994d04bc3449a39109c5576e625134c41968e82'

# The published S7 fixture, copied so that conformance does not depend on a sibling directory.
# Its SHA-256 must equal the trace fingerprint in the S7 expected report.
LEGACY_ROWS = [
    (30000, 30010, 0, 0), (45000, 45010, 2, 2), (60000, 60010, 2, 0), (75000, 75010, 1, 1),
    (90000, 90010, 1, 1), (105000, 105010, 2, 1), (120000, 120010, 2, 1), (135000, 135010, 2, 2),
    (150000, 150024, 2, 2), (165000, 165010, 2, 2), (180000, 180010, 2, 2), (195000, 195010, 3, 3),
    (210000, 210010, 3, 3), (225000, 225010, 0, 2), (240000, 240010, 0, 0), (255000, 255010, 0, 0),
    (270000, 270010, 0, 0),
]
# One N2 epoch [30000, 60000) followed by a documented exit at 60000, with zero-latency receipts.
EXIT_ROWS = [
    (30000, 30000, 0, 0), (45000, 45000, 2, 2), (60000, 60000, 2, 2), (75000, 75010, 1, 1),
    (90000, 90010, 1, 1),
]
# A support seam whose two edges stay on shared 30-s cutoffs and whose interior calls are empty.
GAP_ROWS = [
    (30000, 30010, 0, 0), (45000, 45010, 2, 2), (60000, 60010, 2, 2), (75000, 75010, 2, 2),
    (90000, 90010, 2, 2), (105000, None, None, None), (120000, None, None, None),
    (135000, None, None, None), (150000, None, None, None), (165000, None, None, None),
    (180000, 180010, 1, 1),
]


class AuditCase(unittest.TestCase):
    """Write fixtures into a temporary directory and audit them."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def trace(self, rows, header=FIELDS, name='trace.csv'):
        path = self.folder / name
        with path.open('w', encoding='utf-8', newline='') as destination:
            writer = csv.writer(destination, lineterminator='\n')
            writer.writerow(header)
            writer.writerows([('' if cell is None else cell) for cell in row] for row in rows)
        return path

    def report(self, path, deadlines=(60000,), delay=0):
        return schedule_audit.evaluate(path, deadlines, delay)

    def cadence(self, path, deadline='60000', cadence='15', delay=0):
        return self.report(path, (int(deadline),), delay)['deadlines_ms'][deadline][cadence]


class LegacyConformance(AuditCase):
    """The audit must reproduce the frozen S7 fixture without importing that software."""

    def test_copy_reproduces_the_published_trace_fingerprint(self):
        self.assertEqual(sha256(self.trace(LEGACY_ROWS).read_bytes()).hexdigest(), LEGACY_SHA256)

    def test_counts_reproduce_the_published_s7_report(self):
        report = self.report(self.trace(LEGACY_ROWS), (60000, 60024))
        self.assertEqual(report['trace_sha256'], LEGACY_SHA256)
        published = {
            '60000': {'15': (2, 2, 3, 2, 1), '30': (2, 1, 1, 0, 1)},
            '60024': {'15': (2, 2, 3, 2, 1), '30': (2, 1, 1, 1, 0)},
        }
        for deadline, table in published.items():
            tier = report['deadlines_ms'][deadline]
            for cadence, expected in table.items():
                counts = tier[cadence]['counts']
                observed = (counts['reference_entries'], counts['delivery_opportunities'],
                            counts['alerts'], counts['confirmed'], counts['unmatched'])
                self.assertEqual(observed, expected, (deadline, cadence))
                self.assertAlmostEqual(counts['scored_edge_hours'], 4 / 60)
                self.assertAlmostEqual(tier[cadence]['rates']['unmatched_per_hour'],
                                       counts['unmatched'] / (4 / 60))
            self.assertEqual(tier['cadence_strata']['delivered'],
                             {'both': 1, 'only_15s': 1, 'only_30s': 0, 'neither': 0})

    def test_entry_windows_and_receipts_reproduce_the_published_ledger(self):
        report = self.report(self.trace(LEGACY_ROWS), (60000, 60024))
        fine = report['deadlines_ms']['60000']['15']['entries']
        self.assertEqual([(row['entry_ms'], row['documented_end_ms'], row['exit_observed']) for row in fine],
                         [(30000, 60000, True), (90000, 180000, True)])
        self.assertEqual([row['alert_receipt_ms'] for row in fine], [45010, 135010])
        self.assertEqual([row['documented_remaining_ms'] for row in fine], [14990, 44990])
        coarse = report['deadlines_ms']['60024']['30']['entries']
        self.assertFalse(coarse[0]['delivered'])
        self.assertEqual(coarse[1]['alert_receipt_ms'], 150024)
        self.assertEqual(coarse[1]['documented_remaining_ms'], 29976)

    def test_counts_stay_nested_and_consistent(self):
        report = self.report(self.trace(LEGACY_ROWS), (60000, 60024))
        for deadline in ('60000', '60024'):
            for cadence in ('15', '30'):
                counts = report['deadlines_ms'][deadline][cadence]['counts']
                self.assertLessEqual(counts['confirmed'], counts['delivery_opportunities'])
                self.assertLessEqual(counts['delivery_opportunities'], counts['schedule_opportunities'])
                self.assertLessEqual(counts['schedule_opportunities'], counts['reference_entries'])
                self.assertEqual(counts['unmatched'], counts['alerts'] - counts['confirmed'])
                self.assertEqual(counts['schedule_only'],
                                 counts['schedule_opportunities'] - counts['delivery_opportunities'])
                self.assertEqual(counts['undelivered_edges'],
                                 counts['planned_edges'] - counts['delivered_edges'])

    def test_bundled_s7_fixture_is_read_unchanged(self):
        report = self.report(LEGACY, (60000, 60024))
        self.assertEqual(report['trace_sha256'], LEGACY_SHA256)
        counts = report['deadlines_ms']['60000']['15']['counts']
        self.assertEqual((counts['reference_entries'], counts['delivery_opportunities'], counts['alerts']),
                         (2, 2, 3))

    def test_opportunity_does_not_depend_on_the_issued_label(self):
        silent = [(cutoff, received, reference, 0) for cutoff, received, reference, _ in LEGACY_ROWS]
        before = self.report(self.trace(LEGACY_ROWS), (60000,))
        after = self.report(self.trace(silent, name='silent.csv'), (60000,))
        for cadence in ('15', '30'):
            first = before['deadlines_ms']['60000'][cadence]['counts']
            second = after['deadlines_ms']['60000'][cadence]['counts']
            self.assertEqual((first['reference_entries'], first['schedule_opportunities'],
                              first['delivery_opportunities']),
                             (second['reference_entries'], second['schedule_opportunities'],
                              second['delivery_opportunities']))
            self.assertEqual((second['alerts'], second['confirmed'], second['unmatched']), (0, 0, 0))
            self.assertIsNone(after['deadlines_ms']['60000'][cadence]['rates']['precision_pct'])


class MissingOutputExample(AuditCase):
    """A planned call without an output keeps its entry and its nominal opportunity."""

    def test_example_retains_entries_and_nominal_opportunity(self):
        report = self.report(EXAMPLE)
        self.assertEqual(report['input']['output_missing_rows'], 2)
        counts = report['deadlines_ms']['60000']['15']['counts']
        self.assertEqual((counts['reference_entries'], counts['schedule_opportunities'],
                          counts['delivery_opportunities'], counts['confirmed'], counts['unmatched']),
                         (2, 2, 1, 1, 0))
        self.assertEqual(counts['schedule_only'], 1)
        self.assertEqual(counts['delivered_edges'], 8)
        self.assertEqual(report['deadlines_ms']['60000']['opportunity_strata'],
                         {'both': 1, 'schedule_only': 1, 'delivery_only': 0, 'neither': 0})

    def test_example_ledger_shows_which_entry_lost_its_delivery(self):
        ledger = self.report(EXAMPLE)['deadlines_ms']['60000']['15']['entries']
        self.assertEqual([row['entry_ms'] for row in ledger], [30000, 150000])
        self.assertEqual([row['scheduled'] for row in ledger], [True, True])
        self.assertEqual([row['delivered'] for row in ledger], [True, False])
        self.assertEqual([row['scheduled_cutoff_ms'] for row in ledger], [45000, 165000])
        self.assertEqual(ledger[1]['delivered_cutoff_ms'], None)

    def test_example_coarse_grid_keeps_a_slot_that_produced_nothing(self):
        counts = self.report(EXAMPLE)['deadlines_ms']['60000']['30']['counts']
        self.assertEqual((counts['reference_entries'], counts['schedule_opportunities'],
                          counts['delivery_opportunities'], counts['delivered_edges']), (2, 1, 0, 4))

    def test_example_shares_entries_and_exposure_across_cadences(self):
        tier = self.report(EXAMPLE)['deadlines_ms']['60000']
        self.assertEqual(tier['shared'], {'reference_entries': 2, 'scored_edge_hours': 0.05,
                                          'planned_edges_15s': 12, 'planned_edges_30s': 6})
        self.assertEqual(tier['cadence_strata']['scheduled'],
                         {'both': 1, 'only_15s': 1, 'only_30s': 0, 'neither': 0})


class WindowBoundaries(AuditCase):
    """Deadline equality is inclusive and the documented exit is exclusive."""

    def test_deadline_is_inclusive_at_equality(self):
        report = self.report(self.trace(EXIT_ROWS), (15000, 14999))
        inside = report['deadlines_ms']['15000']['15']
        outside = report['deadlines_ms']['14999']['15']
        self.assertEqual((inside['counts']['delivery_opportunities'], inside['counts']['confirmed']), (1, 1))
        self.assertEqual(inside['entries'][0]['delivered_receipt_ms'], 45000)
        self.assertEqual(inside['rates']['conditional_recall_pct'], 100.0)
        self.assertEqual((outside['counts']['delivery_opportunities'], outside['counts']['confirmed']), (0, 0))
        self.assertIsNone(outside['rates']['conditional_recall_pct'])
        self.assertEqual(outside['counts']['alerts'], 1)
        self.assertEqual(outside['counts']['unmatched'], 1)

    def test_last_edge_of_an_entry_is_never_credited(self):
        ledger = self.cadence(self.trace(EXIT_ROWS), '600000')['entries'][0]
        self.assertTrue(ledger['delivered'])
        self.assertEqual(ledger['delivered_cutoff_ms'], 45000)
        self.assertEqual(ledger['delivered_receipt_ms'], 45000)

    def test_arrival_at_the_documented_exit_creates_no_delivery_opportunity(self):
        rows = [
            (30000, 30010, 0, 0), (45000, None, 2, None), (60000, None, 2, None),
            (75000, 75010, 2, 2), (90000, 90000, 2, 2), (105000, 105010, 1, 1),
            (120000, 120010, 1, 1),
        ]
        tier = self.cadence(self.trace(rows), '600000')
        self.assertEqual((tier['counts']['reference_entries'], tier['counts']['schedule_opportunities'],
                          tier['counts']['delivery_opportunities'], tier['counts']['confirmed']), (1, 1, 0, 0))
        self.assertEqual(tier['counts']['schedule_only'], 1)
        self.assertEqual(tier['counts']['delivered_edges'], 3)
        self.assertEqual(tier['entries'][0]['scheduled_cutoff_ms'], 45000)
        self.assertFalse(tier['entries'][0]['delivered'])

    def test_censored_entry_ends_at_the_last_scored_call(self):
        counts = self.cadence(self.trace(GAP_ROWS))['counts']
        ledger = self.cadence(self.trace(GAP_ROWS))['entries']
        self.assertEqual(counts['reference_entries'], 1)
        self.assertEqual(counts['censored_entries'], 1)
        self.assertEqual((ledger[0]['entry_ms'], ledger[0]['documented_end_ms']), (30000, 90000))
        self.assertFalse(ledger[0]['exit_observed'])


class SupportAndAlignment(AuditCase):
    """Gaps censor rather than bridge, and misaligned input is refused, not repaired."""

    def test_gap_censors_and_creates_no_cross_gap_edge(self):
        tier = self.report(self.trace(GAP_ROWS))['deadlines_ms']['60000']
        self.assertEqual(tier['15']['counts']['planned_edges'], 4)
        self.assertEqual(tier['30']['counts']['planned_edges'], 2)
        self.assertAlmostEqual(tier['shared']['scored_edge_hours'], 60 / 3600)
        self.assertEqual(tier['15']['counts']['delivery_opportunities'], 1)
        self.assertEqual(self.report(self.trace(GAP_ROWS))['input']['unscored_rows'], 5)

    def test_gap_that_only_breaks_the_fine_grid_is_refused(self):
        rows = [
            (30000, 30010, 0, 0), (45000, 45010, 2, 2), (60000, 60010, 2, 2), (75000, 75010, 2, 2),
            (90000, 90010, 2, 2), (105000, None, None, None), (120000, 120010, 2, 2),
            (135000, 135010, 2, 2), (150000, 150010, 2, 2), (165000, 165010, 2, 2),
            (180000, 180010, 2, 2),
        ]
        with self.assertRaisesRegex(ValueError, 'do not share reference entries and scored exposure'):
            self.report(self.trace(rows))

    def test_block_must_end_at_a_shared_cutoff(self):
        rows = [
            (30000, 30010, 0, 0), (45000, 45010, 2, 2), (60000, 60010, 2, 2), (75000, 75010, 2, 2),
            (90000, 90010, 2, 2), (105000, 105010, 2, 2), (120000, None, None, None),
            (135000, 135010, 2, 2), (150000, 150010, 2, 2), (165000, 165010, 2, 2),
            (180000, 180010, 2, 2),
        ]
        with self.assertRaisesRegex(ValueError, 'shared with the 30-s stream'):
            self.report(self.trace(rows))

    def test_halves_must_share_their_label(self):
        rows = [(30000, 30010, 0, 0), (45000, 45010, 2, 2), (60000, 60010, 3, 3),
                (75000, 75010, 3, 3), (90000, 90010, 3, 3)]
        with self.assertRaisesRegex(ValueError, 'must carry the same label'):
            self.report(self.trace(rows))

    def test_unsupported_eeg_flag_breaks_the_block(self):
        rows = [(30000, 30010, 0, 0, 1), (45000, 45010, 2, 2, 1), (60000, 60010, 2, 2, 0),
                (75000, 75010, 2, 2, 1), (90000, 90010, 2, 2, 1)]
        with self.assertRaisesRegex(ValueError, 'shared with the 30-s stream'):
            self.report(self.trace(rows, header=FIELDS + ('eeg_supported',)))


class Denominators(AuditCase):
    """Every zero denominator becomes null instead of an error."""

    def test_recording_without_n2_entries_reports_null_rates(self):
        rows = [(cutoff, cutoff + 10, 0, 0) for cutoff in range(30000, 120001, 15000)]
        report = self.report(self.trace(rows))
        counts = report['deadlines_ms']['60000']['15']['counts']
        self.assertEqual(counts['reference_entries'], 0)
        self.assertGreater(counts['scored_edge_hours'], 0)
        rates = report['deadlines_ms']['60000']['15']['rates']
        for name in ('schedule_opportunity_pct', 'delivery_opportunity_pct', 'conditional_recall_pct',
                     'confirmed_recall_pct', 'precision_pct'):
            self.assertIsNone(rates[name], name)
        self.assertEqual((rates['alerts_per_hour'], rates['unmatched_per_hour']), (0.0, 0.0))
        json.dumps(report, allow_nan=False)

    def test_no_valid_output_keeps_nominal_opportunity(self):
        rows = [(cutoff, None, reference, None) for cutoff, reference in
                ((30000, 0), (45000, 2), (60000, 2), (75000, 1), (90000, 1))]
        tier = self.cadence(self.trace(rows))
        counts = tier['counts']
        self.assertEqual((counts['reference_entries'], counts['schedule_opportunities'],
                          counts['delivery_opportunities'], counts['alerts'], counts['confirmed'],
                          counts['delivered_edges']), (1, 1, 0, 0, 0, 0))
        self.assertEqual(tier['rates']['schedule_opportunity_pct'], 100.0)
        self.assertEqual(tier['rates']['delivery_opportunity_pct'], 0.0)
        self.assertIsNone(tier['rates']['conditional_recall_pct'])
        self.assertIsNone(tier['rates']['precision_pct'])

    def test_zero_exposure_reports_null_workload(self):
        rows = [(30000, 30010, 2, 2), (90000, 90010, 2, 2)]
        tier = self.cadence(self.trace(rows))
        self.assertEqual((tier['counts']['planned_edges'], tier['counts']['scored_edge_hours']), (0, 0.0))
        self.assertIsNone(tier['rates']['alerts_per_hour'])
        self.assertIsNone(tier['rates']['schedule_opportunity_pct'])


class InputValidation(AuditCase):
    """Malformed or ambiguous input is refused with an actionable message."""

    def test_grid_receipt_and_label_errors(self):
        cases = [
            ([(30000, 30010, 0, 0), (40000, 40010, 0, 0)], 'multiple of 15000'),
            ([(30000, 29999, 0, 0), (45000, 45010, 0, 0)], 'at or after cutoff'),
            ([(30000, 30010, 9, 0), (45000, 45010, 0, 0)], 'reference must be 0..4'),
            ([(30000, 30010, 0, 9), (45000, 45010, 0, 0)], 'prediction must be 0..4'),
            ([(30000, 30010, 0, None), (45000, 45010, 0, 0)], 'provide both received_ms and prediction'),
            ([(30000, 45100, 0, 0), (45000, 45010, 0, 0)], 'must not decrease'),
            ([(30000, 61000, 0, 0), (45000, None, 2, None), (60000, 60010, 2, 2)], 'must not decrease'),
            ([(30000, 30010, 0, 0)], 'At least two planned calls'),
        ]
        for rows, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.report(self.trace(rows))

    def test_readiness_flag_must_be_binary(self):
        rows = [(30000, 30010, 0, 0, 2), (45000, 45010, 0, 0, 1)]
        with self.assertRaisesRegex(ValueError, 'eeg_supported must be 0 or 1'):
            self.report(self.trace(rows, header=FIELDS + ('eeg_supported',)))

    def test_header_must_match_the_documented_columns(self):
        with self.assertRaisesRegex(ValueError, 'Use the header'):
            self.report(self.trace(LEGACY_ROWS, header=('epoch', 'reference', 'prediction')))

    def test_positive_design_delay_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'zero pre-fixed design delay'):
            self.report(self.trace(LEGACY_ROWS), delay=30)

    def test_repeated_or_nonpositive_deadline_is_refused(self):
        for deadlines in ((60000, 60000), (0,), (-1,)):
            with self.subTest(deadlines=deadlines):
                with self.assertRaises(ValueError):
                    self.report(self.trace(LEGACY_ROWS), deadlines)


class CommandLine(AuditCase):
    """The documented command line works and never overwrites a report."""

    def run_cli(self, *arguments):
        return subprocess.run([sys.executable, '-B', str(HERE / 'schedule_audit.py')] + list(arguments),
                              cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def test_cli_prints_the_report(self):
        done = self.run_cli(str(EXAMPLE), '--deadline-ms', '60000')
        self.assertEqual(done.returncode, 0, done.stderr)
        report = json.loads(done.stdout)
        self.assertEqual(report['deadlines_ms']['60000']['15']['counts']['schedule_opportunities'], 2)

    def test_cli_writes_a_new_file_and_refuses_to_overwrite(self):
        target = self.folder / 'report.json'
        first = self.run_cli(str(EXAMPLE), '--deadline-ms', '60000', '--out', str(target))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout, '')
        written = json.loads(target.read_text(encoding='utf-8'))
        self.assertEqual(written['trace_sha256'], schedule_audit.fingerprint(EXAMPLE))
        second = self.run_cli(str(EXAMPLE), '--out', str(target))
        self.assertEqual(second.returncode, 2)
        self.assertIn('exists', second.stderr.lower())

    def test_cli_refuses_a_positive_design_delay(self):
        done = self.run_cli(str(EXAMPLE), '--design-delay-ms', '10')
        self.assertEqual(done.returncode, 2)
        self.assertIn('zero pre-fixed design delay', done.stderr.lower())


if __name__ == '__main__':
    unittest.main()
