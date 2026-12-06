"""Conformance of the configurable target and independent recount."""
from pathlib import Path
import unittest

import numpy as np

from stage_case import independent_recount, select_gates, scorer

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / 'two_targets.csv'
if not FIXTURE.is_file():
    FIXTURE = HERE / 'demo/examples/two_targets.csv'


class StageCaseTest(unittest.TestCase):
    def test_change_only_target(self):
        n2, n3 = [scorer.evaluate(FIXTURE, stage, 60000, (0, 0)) for stage in ('N2', 'N3')]
        self.assertEqual(n2['trace_sha256'], n3['trace_sha256'])
        for packet in (n2, n3):
            self.assertEqual([r['reference_entries'] for r in packet['cadence_seconds'].values()], [1, 1])
            self.assertEqual([r['scored_edge_hours'] for r in packet['cadence_seconds'].values()], [1/24, 1/24])
        self.assertEqual([r['confirmed'] for r in n2['cadence_seconds'].values()], [1, 1])
        self.assertEqual([r['confirmed'] for r in n3['cadence_seconds'].values()], [0, 1])
        self.assertEqual(n3['opportunity_strata']['only_15s'], 1)

    def test_exclusive_exit_and_post_entry(self):
        streams, eps = scorer.configure_pair(tuple(scorer.demo.load_pair(FIXTURE).values()), 'N3')
        self.assertEqual(eps[0].start.tolist(), [30000])
        self.assertEqual(eps[0].end.tolist(), [60000])
        for pair in ((streams[0], [], []), (streams[1], [0], [0])):
            _, _, observed, slot, hit, _, _, _ = independent_recount(pair[0], 60000, 0)
            self.assertEqual((observed, slot, hit), ([True], pair[1], pair[2]))

    def test_empty_target(self):
        result = scorer.evaluate(FIXTURE, 'REM', 60000, (0, 0))
        self.assertIsNone(result['recall_difference_pp'])
        self.assertTrue(all(x['scored_edge_hours'] > 0 for x in result['cadence_seconds'].values()))

    def test_selection_ceiling_and_shortest_tie(self):
        n = len(scorer.base.GRID_S)
        rates = np.broadcast_to(np.array([[2, 1.5, 1.5] + [1.] * (n - 3), [3, 3, 1.5] + [1.] * (n - 3)]), (3, 2, n))
        kept = select_gates(rates, 1.5)
        self.assertEqual((kept['30']['interval_s'], kept['15']['interval_s']), (15, 30))
        with self.assertRaises(ValueError):
            select_gates(rates, .5)


if __name__ == '__main__':
    unittest.main()
