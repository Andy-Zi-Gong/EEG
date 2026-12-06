"""Synthetic checks for the readout-phase control: construction, credit rule and oracles."""
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase_control as pc


def admitted(cutoffs, interval_ms):
    """Stand-in for the sealed refractory helper (same rule, independent code)."""
    if interval_ms == 0:
        return np.arange(len(cutoffs))
    keep, last = [], -interval_ms
    for index, cutoff in enumerate(np.asarray(cutoffs)):
        if cutoff - last >= interval_ms:
            last = cutoff
            keep.append(index)
    return np.asarray(keep, dtype=int)


def trace_of(axis, calls, ns, start, end):
    return pc.build_trace(np.asarray(axis, dtype=np.int64), np.asarray(calls), np.asarray(ns),
                          np.asarray(start, dtype=np.int64), np.asarray(end, dtype=np.int64))


class TestBlocks(unittest.TestCase):
    def test_gaps_split_blocks(self):
        self.assertEqual(len(pc.native_blocks(np.arange(10, 24))), 1)
        self.assertEqual(len(pc.native_blocks(np.r_[np.arange(10, 18), np.arange(20, 30)])), 2)
        self.assertEqual(len(pc.native_blocks(np.array([10, 11, 12]))), 0)

    def test_window_counts_bounds_and_interleaving(self):
        axis = np.arange(10, 22)                      # odd epochs 11..21 -> K = 5
        block, = pc.native_blocks(axis)
        window = pc.block_window(axis, block)
        intervals = window['intervals']
        self.assertEqual(intervals, 5)
        self.assertEqual(window['native']['right'].size, intervals - 1)
        self.assertEqual(window['half']['right'].size, intervals - 1)
        t0, t1 = window['t0'], window['t1']
        self.assertEqual(int(t1 - t0), (intervals - 1) * pc.PERIOD_MS)
        for phase in pc.PHASES:
            cut = (axis[window[phase]['right']] + 1) * pc.EPOCH_MS
            self.assertTrue(np.all(cut > t0) and np.all(cut <= t1))
            prior = (axis[window[phase]['prior']] + 1) * pc.EPOCH_MS
            np.testing.assert_array_equal(cut - prior, pc.PERIOD_MS)   # real call 30 s earlier
        native = (axis[window['native']['right']] + 1) * pc.EPOCH_MS
        half = (axis[window['half']['right']] + 1) * pc.EPOCH_MS
        np.testing.assert_array_equal(half, native - pc.EPOCH_MS)   # half emission leads by 15 s

    def test_missing_half_epoch_drops_block(self):
        axis = np.array([14, 15, 17, 18, 19])          # epoch 16 absent: half phase incomplete
        block, = pc.native_blocks(axis)
        self.assertIsNone(pc.block_window(axis, block))
        self.assertIsNone(trace_of(axis, np.zeros(axis.size), np.full(axis.size, 2_000_000), [], []))


class TestConstruction(unittest.TestCase):
    def setUp(self):
        self.axis = np.arange(10, 22)
        self.calls = np.full(self.axis.size, pc.N2)
        self.ns = np.full(self.axis.size, 2_000_000)

    def test_roster_exposure_and_symmetry(self):
        trace = trace_of(self.axis, self.calls, self.ns, [14 * pc.EPOCH_MS], [20 * pc.EPOCH_MS])
        self.assertEqual(trace['native']['cutoff'].size, trace['half']['cutoff'].size)
        self.assertEqual(int(np.sum(trace['t1'] - trace['t0'])), 4 * pc.PERIOD_MS)
        self.assertEqual(trace['entry_start'].size, 1)
        self.assertFalse(trace['censored'][0])
        self.assertEqual(int(trace['entry_start'][0]), 14 * pc.EPOCH_MS)

    def test_end_clipped_and_flagged(self):
        trace = trace_of(self.axis, self.calls, self.ns, [14 * pc.EPOCH_MS], [int(self.axis[-1] + 40) * pc.EPOCH_MS])
        self.assertTrue(trace['censored'][0])
        self.assertEqual(int(trace['entry_end'][0]), int(trace['t1'][0]))

    def test_entry_outside_window_is_excluded(self):
        trace = trace_of(self.axis, self.calls, self.ns, [9 * pc.EPOCH_MS], [12 * pc.EPOCH_MS])
        self.assertEqual(trace['entry_start'].size, 0)


class TestCredit(unittest.TestCase):
    """An entry at an even epoch with N2 starting exactly there: half credits at 15 s, native at 30 s."""

    def build(self, end=None):
        axis = np.arange(10, 26)
        calls = np.zeros(axis.size, dtype=int)
        calls[18 - 10:] = pc.N2                          # N2 documented from epoch 18 on
        start = [18 * pc.EPOCH_MS]
        end = [24 * pc.EPOCH_MS] if end is None else [end]
        return trace_of(axis, calls, np.full(axis.size, 2_000_000), start, end)

    def arrival_at(self, trace, phase, cutoff):
        index = int(np.flatnonzero(trace[phase]['cutoff'] == cutoff)[0])
        return int(trace[phase]['arrival'][index])

    def test_phase_offsets_and_inclusive_deadline(self):
        trace = self.build()
        entry = int(trace['entry_start'][0])                     # epoch 18, an even (annotation) epoch
        half = self.arrival_at(trace, 'half', 19 * pc.EPOCH_MS)   # even epoch 18 emission
        native = self.arrival_at(trace, 'native', 20 * pc.EPOCH_MS)  # odd epoch 19 emission
        self.assertEqual(half - entry, pc.EPOCH_MS + 2)
        self.assertEqual(native - entry, pc.PERIOD_MS + 2)
        rows = pc.score(trace, pc.EPOCH_MS + 2, 75, admitted)
        self.assertEqual(rows['half']['matches'], 1)     # first half-phase emission credited
        self.assertEqual(rows['native']['matches'], 0)   # native emission is one epoch later
        rows = pc.score(trace, pc.EPOCH_MS + 1, 75, admitted)
        self.assertEqual(rows['half']['matches'], 0)     # deadline exclusive below the arrival
        rows = pc.score(trace, pc.PERIOD_MS + 2, 75, admitted)
        self.assertEqual(rows['native']['matches'], 1)

    def test_receipt_at_documented_end_is_excluded(self):
        trace = self.build(end=18 * pc.EPOCH_MS + pc.EPOCH_MS + 2)   # end exactly at the half arrival
        rows = pc.score(trace, pc.EPOCH_MS + 2, 75, admitted)
        self.assertEqual(rows['half']['matches'], 0)
        self.assertEqual(rows['half']['opportunity'], 0)

    def test_gate_suppresses_and_zero_gate_does_not(self):
        axis = np.r_[np.arange(10, 26), np.arange(30, 44)]
        calls = np.zeros(axis.size, dtype=int)
        for epoch in (17, 34, 38):            # native alert, then two half alerts 60 s apart
            calls[int(np.flatnonzero(axis == epoch)[0])] = pc.N2
        trace = trace_of(axis, calls, np.full(axis.size, 2_000_000), [], [])
        for phase in pc.PHASES:
            grid = trace[phase]
            alert = (grid['source'] != pc.N2) & (grid['destination'] == pc.N2)
            self.assertGreaterEqual(int(alert.sum()), 1, phase)
            self.assertEqual(int(pc.gate_mask(admitted, grid['cutoff'], alert, 0).sum()),
                             int(alert.sum()), phase)
            self.assertLessEqual(int(pc.gate_mask(admitted, grid['cutoff'], alert, 75).sum()),
                                 int(alert.sum()), phase)
        half = trace['half']
        half_alert = (half['source'] != pc.N2) & (half['destination'] == pc.N2)
        self.assertEqual(int(half_alert.sum()), 2)
        self.assertEqual(int(pc.gate_mask(admitted, half['cutoff'], half_alert, 75).sum()), 1)



class TestOracles(unittest.TestCase):
    def setUp(self):
        axis = np.arange(10, 30)
        calls = np.zeros(axis.size, dtype=int)
        calls[1::4] = pc.N2
        calls[6:10] = pc.N2
        self.axis = axis
        self.calls = calls
        self.trace = trace_of(axis, calls, np.full(axis.size, 3_000_000),
                              [14 * pc.EPOCH_MS, 18 * pc.EPOCH_MS], [16 * pc.EPOCH_MS, 29 * pc.EPOCH_MS])

    def test_scalar_recount_matches_vectorised(self):
        for deadline in (15000, 30002, 60000):
            rows = pc.score(self.trace, deadline, 75, admitted)
            for phase in pc.PHASES:
                row = rows[phase]
                self.assertEqual((row['opportunity'], row['matches'], row['alerts']),
                                 pc.brute(self.trace, deadline, 75, admitted, phase))

    def test_translated_grid_matches_direct_stream(self):
        odd = self.axis % 2 == 1
        translated = pc.grid_from_epochs(self.axis[odd], self.calls[odd], np.full(int(odd.sum()), 3_000_000))
        coarse_axis = self.axis[odd] // 2
        right = np.flatnonzero(np.diff(coarse_axis) == 1) + 1
        self.assertEqual(translated['cutoff'].size, right.size)
        np.testing.assert_array_equal(translated['cutoff'], (coarse_axis[right] + 1) * pc.PERIOD_MS)
        self.assertTrue(np.all(np.diff(translated['cutoff']) == pc.PERIOD_MS))


class TestAggregation(unittest.TestCase):
    """Bootstrap alignment, zero-entry retention and stratum support."""

    @staticmethod
    def record(entries, exposure_h, native_hit, half_hit, native_reach, half_reach):
        def cell(deadline):
            out = {}
            for phase, hit, reach in (('native', native_hit, native_reach), ('half', half_hit, half_reach)):
                out[phase] = dict(opportunity=int(np.sum(reach)), matches=int(np.sum(hit)),
                                  alerts=int(len(hit)), reach=np.asarray(reach, dtype=bool),
                                  hit=np.asarray(hit, dtype=bool))
            return out
        cells = {deadline: cell(deadline) for deadline in pc.DEADLINES}
        return dict(entries=entries, exposure_h=exposure_h, blocks=1, dropped_blocks=0,
                    censored=np.zeros(entries, dtype=bool),
                    off_grid=0, cutoffs=(4, 4), cells=cells)

    @staticmethod
    def draws_for(size):
        draws = np.zeros((8, size), dtype=int)
        for row in range(8):
            draws[row] = [(row + offset) % size for offset in range(size)]
        return draws

    def build(self):
        return self.draws_for(2), self.record(2, 1.0, [1, 1], [1, 1], [1, 1], [1, 1]), \
            self.record(0, 1.0, [], [], [], [])

    def test_zero_entry_record_kept_in_workload_and_dropped_from_recall(self):
        draws, full, empty = self.build()
        result = pc.summarise([full, empty], draws, 2)
        self.assertEqual(result['records'], 2)
        self.assertEqual(result['records_with_entries'], 1)
        self.assertGreater(result['exposure_h'], 1.9)                 # both records retained
        level = result['60000']['levels']['native']
        self.assertEqual(level['alerts'], 2)                          # workload counts both records
        self.assertTrue(np.isfinite(level['recall_pct'][0]))          # recall only from the full record
        self.assertAlmostEqual(level['recall_pct'][0], 100.0)
        for key in ('both', 'native_only', 'half_only', 'neither'):
            self.assertTrue(np.isfinite(result['60000']['strata'][key]['pp'][0]))

    def test_stratum_support_matches_recall_support(self):
        draws, full, empty = self.build()
        result = pc.summarise([full, empty], draws, 2)
        contributions = [result['60000']['strata'][key]['pp'][0] for key in
                         ('neither', 'native_only', 'half_only', 'both')]
        self.assertAlmostEqual(sum(contributions), result['60000']['contrast_pp'][0])

    def test_bootstrap_requires_the_archived_roster(self):
        draws, full, empty = self.build()
        result = pc.summarise([full, empty], draws, 2)
        self.assertEqual(result['bootstrap']['retained_records'], 2)
        with self.assertRaises(ValueError):
            pc.summarise([full], draws, 2)
        with self.assertRaises(ValueError):
            pc.summarise([full, empty], self.draws_for(3), 2)


if __name__ == '__main__':
    unittest.main()
