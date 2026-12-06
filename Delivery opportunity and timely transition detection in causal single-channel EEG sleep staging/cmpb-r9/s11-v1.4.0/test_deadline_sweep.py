"""Synthetic checks for the first-receipt threshold and the aggregate scan."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from deadline_sweep import ANCHORS, MISSING, first_thresholds, scan, scan_points
from stage_case import base

HERE = Path(__file__).resolve().parent


class DeadlineScanTest(unittest.TestCase):
    def setUp(self):
        # Two blocks: cutoffs 15..90 s and 150..240 s. Both contain
        # a predicted N2 entry. The gate remains in effect across the gap.
        axis = np.array([0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15])
        reference = np.zeros(len(axis), dtype=int)
        calls = np.array([0, 0, 2, 2, 0, 0, 0, 2, 2, 0, 0, 0, 0])
        self.stream = base.Stream(axis, reference, calls, np.ones(len(axis), dtype=np.int64), 15000)
        self.episodes = base.Episodes(np.array([29970, 90000, 150000, 195000]),
                                      np.array([60001, 150000, 180000, 210001]),
                                      np.array([True, False, True, False]), 165000, 4)

    def test_inclusive_deadline_and_exclusive_exit(self):
        stream, episodes = self.stream, self.episodes
        q, c, m, sent = first_thresholds(stream, episodes, 150, base.admitted)
        np.testing.assert_array_equal(q, [31, MISSING, 15001, MISSING])
        np.testing.assert_array_equal(c, [15031, MISSING, 15001, MISSING])
        np.testing.assert_array_equal(m, [15031, MISSING, MISSING, MISSING])
        self.assertEqual(sent, 1)
        for deadline in (1, 15000, 15001, 15030, 15031, 60000, 120000):
            frozen = base.count_matches(stream, episodes, deadline, 150)
            self.assertEqual((frozen['eligible'], frozen['matches'], frozen['sent']),
                             (int((q <= deadline).sum()), int((m <= deadline).sum()), sent))

    def test_strata_and_workload(self):
        arms = tuple(first_thresholds(self.stream, self.episodes, g, base.admitted) for g in (150, 0))
        records = [(self.episodes.edge_ms, arms)]
        points = scan_points({'demo': records})
        result, curve = scan(records, points, np.zeros((5, 1), dtype=int))
        self.assertIn(15031, points)
        self.assertEqual(curve[15000]['matches'], [0, 0])
        self.assertEqual(curve[15031]['matches'], [1, 2])
        self.assertEqual(curve[15031]['contrast_pp'], [25.0]*3)
        for deadline in ANCHORS:
            self.assertEqual(result['anchors'][str(deadline)]['miss_partition_30_15'], [[2, 0, 1], [2, 0, 0]])
        self.assertEqual(result['sent_30_15'], [1, 2])

    def test_shipped_aggregates(self):
        root = HERE / 'results'
        packet = json.loads((root/'N2_deadline_scan.json').read_bytes())
        with (root/'N2_deadline_scan.csv').open(encoding='utf-8', newline='') as file:
            rows = list(csv.DictReader(file))
        for key, cohort in packet['cohorts'].items():
            block = [r for r in rows if r['cohort'] == key]
            self.assertEqual(len(block), packet['exact_grid_points'])
            for index, hop in enumerate((30, 15)):
                v = np.array([int(r[f'matches_{hop}']) for r in block])
                q = np.array([int(r[f'reachable_{hop}']) for r in block])
                self.assertTrue(np.all(np.diff(v) >= 0))
                self.assertTrue(np.all(np.diff(q) >= 0))
                self.assertTrue(np.all((v <= q) & (q <= cohort['entries'])))
                self.assertTrue(np.all(v <= cohort['sent_30_15'][index]))
            for deadline, state in cohort['anchors'].items():
                row, = [r for r in block if r['deadline_ms'] == deadline]
                self.assertEqual(state['matches'], [int(row[f'matches_{h}']) for h in (30, 15)])
                self.assertEqual(state['reachable'], [int(row[f'reachable_{h}']) for h in (30, 15)])
                self.assertEqual(state['contrast_pp'], [float(row[c]) for c in ('delta_pp', 'low_pp', 'high_pp')])


if __name__ == '__main__':
    unittest.main()
