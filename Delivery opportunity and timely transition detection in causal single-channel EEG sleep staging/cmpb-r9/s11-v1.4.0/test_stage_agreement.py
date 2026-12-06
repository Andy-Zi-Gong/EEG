"""Synthetic fixture and unit tests for the R8 stage-agreement addendum.

Small, self-contained, no sealed archive and no recording data: every expected value below is
hand-computed, so a convention change cannot pass silently.  Runs under pytest or directly
(`python test_stage_agreement.py`).
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_agreement as r8  # noqa: E402

STAGE_MS = 30000


@dataclass(frozen=True)
class Stream:
    """Minimal stand-in for the sealed `Stream` (same end-labelling contract)."""
    axis: np.ndarray
    reference: np.ndarray
    calls: np.ndarray
    step: int

    @property
    def ends(self):
        return (self.axis + 1) * self.step


def stream(axis, reference, calls, step=STAGE_MS):
    return Stream(np.asarray(axis, np.int64), np.asarray(reference, np.int64),
                  np.asarray(calls, np.int64), step)


def fine_from(coarse_axis, reference, calls, gap_positions=()):
    """Two 15-s half rows per 30-s epoch, as the sealed loaders derive them."""
    fine_axis, fine_reference, fine_calls = [], [], []
    for position, epoch in enumerate(coarse_axis):
        if position in gap_positions:
            fine_axis.extend([2 * epoch + 1])
            fine_reference.extend([reference[position]])
            fine_calls.extend([calls[position]])
            continue
        fine_axis.extend([2 * epoch, 2 * epoch + 1])
        fine_reference.extend([reference[position]] * 2)
        fine_calls.extend([calls[position]] * 2)
    return stream(fine_axis, fine_reference, fine_calls, 15000)


# ------------------------------------------------------------------------ metric conventions

HAND = np.array([[2, 1, 0, 0, 0],
                 [0, 3, 1, 0, 0],
                 [0, 0, 4, 1, 0],
                 [0, 0, 1, 3, 0],
                 [0, 0, 0, 0, 2]], dtype=np.int64)


def test_metrics_match_hand_computation():
    result = r8.single(HAND)
    assert result['rows'] == 18 and result['hit'] == 14
    assert result['support'] == [3, 4, 5, 4, 2]
    assert result['predicted'] == [2, 4, 6, 4, 2]
    assert result['accuracy_pct'] == 100 * 14 / 18
    # recall per class: 2/3, 3/4, 4/5, 3/4, 2/2
    for got, want in zip(result['recall_pct'], [66.66666666666666, 75.0, 80.0, 75.0, 100.0]):
        assert abs(got - want) < 1e-9
    # precision per class: 2/2, 3/4, 4/6, 3/4, 2/2
    for got, want in zip(result['precision_pct'], [100.0, 75.0, 66.66666666666666, 75.0, 100.0]):
        assert abs(got - want) < 1e-9
    # F1: 0.8, 0.75, 8/11, 0.75, 1.0  -> macro over the five supported classes
    macro = np.mean([0.8, 0.75, 8 / 11, 0.75, 1.0])
    assert abs(result['macro_f1_pct'] - 100 * macro) < 1e-9
    assert abs(result['balanced_accuracy_pct'] - 100 * np.mean([2 / 3, 3 / 4, 4 / 5, 3 / 4, 1.0])) < 1e-9
    # kappa: p_o = 14/18, p_e = 72/324
    assert abs(result['cohen_kappa'] - (14 / 18 - 72 / 324) / (1 - 72 / 324)) < 1e-12


def test_unpredicted_supported_class_scores_zero_not_missing():
    conf = np.zeros((5, 5), dtype=np.int64)
    conf[2, 2], conf[3, 2] = 5, 3          # N3 has support, is never predicted
    result = r8.single(conf)
    assert result['support'][3] == 3 and result['predicted'][3] == 0
    assert result['precision_pct'][3] == 0.0
    assert result['recall_pct'][3] == 0.0
    assert result['f1_pct'][3] == 0.0
    # macro averages run over reference-supported classes only: N2 (0.7692...) and N3 (0)
    assert abs(result['macro_f1_pct'] - 100 * np.mean([2 * 5 / 8 * 1.0 / (5 / 8 + 1.0), 0.0])) < 1e-9
    assert abs(result['balanced_accuracy_pct'] - 50.0) < 1e-9


def test_absent_reference_class_is_excluded_from_macro():
    conf = np.zeros((5, 5), dtype=np.int64)
    conf[2, 2], conf[2, 3] = 6, 2          # no REM in the reference at all
    result = r8.single(conf)
    assert result['support'][4] == 0 and result['predicted'][4] == 0
    assert result['recall_pct'][4] is None and result['f1_pct'][4] is None
    assert abs(result['macro_f1_pct'] - 100 * (2 * 0.75 * 1.0 / 1.75)) < 1e-9   # N2 only
    assert result['matrix'][4] == [0, 0, 0, 0, 0]                # row retained in the matrix


def test_kappa_undefined_for_single_class_and_empty():
    one = np.zeros((5, 5), dtype=np.int64)
    one[2, 2] = 4
    assert r8.single(one)['cohen_kappa'] is None
    empty = r8.single(np.zeros((5, 5), dtype=np.int64))
    assert empty['accuracy_pct'] is None and empty['macro_f1_pct'] is None and empty['cohen_kappa'] is None


def test_pooled_matrix_conserves_counts():
    matrices = np.stack([HAND, np.roll(HAND, 1, axis=0)])
    block = r8.summarize(matrices, np.random.default_rng(1).integers(2, size=(50, 2)))
    assert block['rows'] == int(matrices.sum())
    assert sum(block['pooled_support']) == block['rows'] == sum(block['pooled_predicted'])
    assert np.array_equal(np.asarray(block['pooled_matrix']), matrices.sum(axis=0))


# -------------------------------------------------------------- sample, alignment, label join


def test_sample_rows_is_one_row_per_consecutive_epoch():
    axis = [10, 11, 12, 15, 16, 17]
    rows = r8.sample_rows(axis, r8.PRIMARY)
    assert rows.tolist() == [1, 2, 4, 5]           # three epochs per block, gaps not bridged
    all_rows = r8.sample_rows(axis, r8.SENSITIVITY)
    assert all_rows.tolist() == [0, 1, 2, 3, 4, 5]
    reference = [0, 0, 2, 3, 3, 3]
    calls = [0, 2, 2, 3, 3, 4]
    edges, changes, naive = r8.recount(axis, reference, calls)
    assert edges == len(rows) == 4 and np.array_equal(naive, rows)
    assert changes == [0, 0, 1, 0, 0]             # one W->N2 entry, nothing else on scored rows
    assert r8.confusion(np.asarray(reference)[rows], np.asarray(calls)[rows]).tolist()[2][2] == 1


def test_end_labelling_rejects_a_begin_off_by_one():
    coarse = stream([4, 5, 6], [1, 1, 1], [1, 1, 1])
    assert coarse.ends.tolist() == [150000, 180000, 210000]
    fine = Stream(np.arange(8, 14, dtype=np.int64), [1] * 6, [1] * 6, 15000)
    assert r8.check_stream(coarse, fine)[0] == 2
    for broken, spoiled_fine in ((Stream(coarse.axis - 1, coarse.reference, coarse.calls, coarse.step), fine),
                                 (coarse, Stream(fine.axis - 1, fine.reference, fine.calls, fine.step)),
                                 (Stream(coarse.axis, coarse.reference, coarse.calls, 15000), fine)):
        try:
            r8.check_stream(broken, spoiled_fine)
        except (ValueError, AssertionError):
            continue
        raise AssertionError('begin labelling, a shifted fine grid or a wrong step must be refused')


def test_half_epoch_label_disagreement_is_refused():
    coarse = stream([4, 5], [0, 2], [0, 2])
    fine = Stream(np.array([8, 9, 10, 11]), np.array([0, 0, 2, 2]), np.array([0, 0, 2, 2]), 15000)
    assert r8.check_stream(coarse, fine) == (1, 2)   # one scored edge, two half-epoch pairs checked
    spoiled = Stream(fine.axis, np.array([0, 0, 2, 4]), fine.calls, fine.step)
    try:
        r8.check_stream(coarse, spoiled)
    except (ValueError, AssertionError):
        return
    raise AssertionError('a 30-s annotation that differs between its halves must be refused')


def test_recount_reproduces_a_sealed_style_join():
    """Fixture in the archive's own convention: coarse is the odd half-step, runs are odd-to-odd."""
    axis = [9, 10, 11, 12, 13, 14, 15, 21, 22, 23]     # two supported runs with a gap at 16..20
    reference = [1, 1, 1, 2, 2, 2, 2, 4, 4, 4]         # constant within each 30-s epoch
    calls = [1, 1, 1, 2, 2, 2, 2, 4, 4, 3]
    coarse = stream([4, 5, 6, 7, 10, 11], [1, 1, 2, 2, 4, 4], [1, 1, 2, 2, 4, 3])
    edges, halves = r8.check_stream(coarse, Stream(np.asarray(axis, np.int64), reference, calls, 15000))
    assert edges == 4 and halves == 4                  # 4 scored 30-s epochs, 4 half-epoch pairs checked
    fine_edges = int(np.count_nonzero(np.diff(axis) == 1))
    assert 15000 * fine_edges == 30000 * edges         # equal exposure across the two schedules
    rows = r8.sample_rows(coarse.axis, r8.PRIMARY)
    assert rows.tolist() == [1, 2, 3, 5]               # first epoch of each run is outside the sample
    _, changes, naive = r8.recount(coarse.axis, coarse.reference, coarse.calls)
    assert np.array_equal(naive, rows) and changes == [0, 0, 1, 0, 0]
    matrix = r8.confusion(np.asarray(coarse.reference)[rows], np.asarray(coarse.calls)[rows])
    result = r8.single(matrix)
    assert abs(result['accuracy_pct'] - 75.0) < 1e-12      # 3 of the 4 scored epochs are correct
    assert result['support'] == [0, 1, 2, 0, 1] and result['predicted'] == [0, 1, 2, 1, 0]


def test_interval_reports_support_and_skips_undefined_psgs():
    values = np.array([50.0, np.nan, 70.0])
    draws = np.random.default_rng(7).integers(3, size=(2000, 3))
    summary = r8.interval(values, draws)
    assert summary['mean'] == 60.0 and summary['supported_psgs'] == 2
    assert summary['low'] < summary['mean'] < summary['high']
    assert r8.interval(np.array([np.nan, np.nan]), np.array([[0, 1]])) is None


def test_pooled_matrices_are_aggregate_only():
    """No identifier, signal or per-recording payload may appear in a written block."""
    block = r8.summarize(np.stack([HAND]), np.random.default_rng(2).integers(1, size=(20, 1)))
    text = repr(block)
    for forbidden in ('tr0', 'tr1', '.npz', 'person', 'path', 'signal'):
        assert forbidden not in text


if __name__ == '__main__':
    failures = 0
    for name, function in sorted(globals().items()):
        if name.startswith('test_') and callable(function):
            try:
                function()
                print(f'PASS {name}')
            except Exception as error:                      # noqa: BLE001
                failures += 1
                print(f'FAIL {name}: {type(error).__name__}: {error}')
    raise SystemExit(1 if failures else 0)
