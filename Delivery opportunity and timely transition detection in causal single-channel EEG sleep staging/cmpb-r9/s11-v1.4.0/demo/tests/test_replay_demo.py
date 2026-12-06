import csv
import json
from pathlib import Path
import tempfile
import unittest

from replay_demo import DEFAULT_TRACE, FIELDS, evaluate


class ReplayDemoTests(unittest.TestCase):
    def fixture(self, transform):
        with DEFAULT_TRACE.open(newline='') as source:
            rows = list(csv.DictReader(source))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / 'calls.csv'
        with path.open('w', newline='') as dst:
            writer = csv.DictWriter(dst, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(transform(rows))
        return path

    def test_exact_and_extended_deadlines_on_identical_exposure(self):
        data = evaluate(DEFAULT_TRACE)['deadlines_ms']
        for deadline, expected in [('60000', 0), ('60024', 1)]:
            with self.subTest(deadline=deadline):
                c, f = (data[deadline]['cadence_seconds'][hop] for hop in ('30', '15'))
                self.assertEqual((c['reference_entries'], c['eligible'], c['confirmed'], c['sent']), (2, 1, expected, 1))
                self.assertEqual((f['reference_entries'], f['eligible'], f['confirmed'], f['sent']), (2, 2, 2, 3))
                self.assertEqual(f['unmatched'], 1)
                self.assertAlmostEqual(c['scored_edge_hours'], 4 / 60)
                self.assertEqual(c['scored_edge_hours'], f['scored_edge_hours'])
                self.assertEqual(data[deadline]['opportunity_strata'], {'both': 1, 'only_15s': 1, 'neither': 0})
                self.assertIsNone(c['entries'][0]['matched_receipt_ms'])
                self.assertEqual(f['entries'][0]['matched_receipt_ms'], 45010)
        self.assertEqual(data['60024']['cadence_seconds']['30']['entries'][1]['matched_receipt_ms'], 150024)
        self.assertEqual(data['60000']['recall_difference_pp'], 100)
        self.assertEqual(data['60024']['recall_difference_pp'], 50)

    def test_refractory_interval_alters_matches_not_opportunity(self):
        data = evaluate(DEFAULT_TRACE, gates_s={30: 0, 15: 100})['deadlines_ms']['60024']['cadence_seconds']['15']
        self.assertEqual((data['eligible'], data['confirmed'], data['sent']), (2, 1, 2))
        self.assertEqual(data['sent_cutoffs_ms'], [45000, 225000])

    def test_exact_exit_is_not_confirmed(self):
        def transform(rows):
            rows[1]['received_ms'] = '60000'
            return rows
        data = evaluate(self.fixture(transform), (60000,))['deadlines_ms']['60000']['cadence_seconds']['15']
        self.assertFalse(data['entries'][0]['eligible'])
        self.assertFalse(data['entries'][0]['matched'])

    def test_gaps_censor_and_do_not_create_cross_gap_edges(self):
        path = self.fixture(lambda rows: rows[:3] + rows[10:])
        data = evaluate(path)['deadlines_ms']['60024']['cadence_seconds']
        self.assertEqual([data[h]['reference_entries'] for h in ('30', '15')], [1, 1])
        self.assertEqual([data[h]['entries'][0]['exit_observed'] for h in ('30', '15')], [False, False])
        self.assertEqual([data[h]['entries'][0]['documented_end_ms'] for h in ('30', '15')], [60000, 60000])
        self.assertEqual([data[h]['confirmed'] for h in ('30', '15')], [0, 1])
        self.assertAlmostEqual(data['15']['scored_edge_hours'], 120 / 3600)

    def test_undefined_rates_are_serialized_as_null(self):
        def transform(rows):
            for row in rows:
                row['reference'] = '0'
            return rows
        data = evaluate(self.fixture(transform))
        self.assertIsNone(data['deadlines_ms']['60000']['recall_difference_pp'])
        json.dumps(data, allow_nan=False)

    def test_invalid_support_and_noncausal_receipt_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'shared 30-s cutoff'):
            evaluate(self.fixture(lambda rows: rows[1:]))
        def transform(rows):
            rows[0]['received_ms'] = '29999'
            return rows
        with self.assertRaisesRegex(ValueError, 'at or after cutoff'):
            evaluate(self.fixture(transform))

    def test_duplicate_alert_is_not_a_second_match(self):
        def transform(rows):
            rows[5]['prediction'] = '2'
            return rows
        data = evaluate(self.fixture(transform))['deadlines_ms']['60024']['cadence_seconds']['15']
        self.assertIn(135000, data['sent_cutoffs_ms'])
        self.assertEqual(data['entries'][1]['matched_cutoff_ms'], 105000)
        self.assertEqual((data['eligible'], data['confirmed'], data['sent'], data['unmatched']), (2, 2, 4, 2))


if __name__ == '__main__':
    unittest.main()
