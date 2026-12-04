import numpy as np

from scripts import sit_bspc_operating_sensitivity as s
from scripts.sit_bspc_deadline_cost_counts import count_panel


def sequence(ref, calls, axis=None):
    if axis is None:
        axis = np.arange(len(ref))
    return count_panel(np.asarray(axis), np.asarray(ref), np.asarray(calls, dtype=np.uint8))


def test_exact_miss_late_match_and_false_cut_can_overlap():
    row, support = sequence([0, 1, 1], [0, 0, 1])
    assert row[:6].tolist() == [1, 1, 1, 1, 1, 0]
    assert row[-2:].tolist() == [1, 1]
    values = s.values(row[None, None, None, :], support)[0, 0]
    want = dict(recall30=0, recall60=100, precision60=100, false_cut_h=60, overlap_h=60,
                unmatched_h=0, overlap_share_of_false_cuts=100, overlap_share_of_late=100)
    for metric, rate in want.items():
        assert values[s.METRIC[metric]] == rate


def test_late_match_on_a_changing_edge_and_unmatched_wrong_pairs():
    row, support = sequence([0, 1, 2, 2], [0, 0, 1, 0])
    assert row[:6].tolist() == [1, 1, 2, 1, 2, 0]
    assert row[-2:].tolist() == [1, 0]
    values = s.values(row[None, None, None, :], support)[0, 0]
    assert values[s.METRIC['unmatched_h']] == 40
    row, support = sequence([0, 1], [0, 2])
    assert row[1] == 0
    assert s.values(row[None, None, None, :], support)[0, 0, s.METRIC['unmatched_h']] == 120


def test_unknown_stages_physical_gaps_and_early_predictions():
    for ref, calls, axis in [([0, 1, -1, 1, 1], [0, 0, 0, 0, 1], None),
                             ([0, 1, 1, 1], [0, 0, 1], [0, 1, 3]),
                             ([0, 0, 1], [0, 1, 1], None)]:
        row, _ = sequence(ref, calls, axis)
        assert row[2] == 1 and row[5] == 0 and row[-2:].tolist() == [0, 0]


def test_random_counts_match_scalar_valid_pair_enumeration():
    rng = np.random.default_rng(814)
    for _ in range(250):
        ref = rng.integers(-1, 5, size=48)
        axis = np.flatnonzero(rng.random(48) > .1)
        calls = rng.integers(0, 5, size=len(axis))
        labels = dict(zip(axis, ref[axis]))
        predictions = dict(zip(axis, calls))
        edges = {t for t in axis[1:] if t-1 in labels and min(labels[t-1], labels[t]) >= 0}
        p = {t: (predictions[t-1], predictions[t]) for t in edges if predictions[t-1] != predictions[t]}
        ref_pairs = {t: (labels[t-1], labels[t]) for t in edges if labels[t-1] != labels[t]}
        late = [(t, t+1) for t, pair in ref_pairs.items() if p.get(t+1) == pair]
        exact = [(t, t) for t, pair in ref_pairs.items() if p.get(t) == pair]
        for endpoint in (0, 1):
            assert len({match[endpoint] for match in exact+late}) == len(exact+late)
        row, _ = sequence(ref, calls, axis)
        assert row[4] == len(p) and row[5] == len(exact)
        assert row[-2:].tolist() == [len(late), sum(t not in ref_pairs for _, t in late)]


def test_no_reference_changes_do_not_remove_scored_exposure():
    row, support = sequence([1, 1, 1], [0, 1, 0])
    v = s.values(row[None, None, None, :], support)[0, 0]
    assert np.isnan(v[s.METRIC['precision60']])
    assert np.isnan(v[s.METRIC['overlap_share_of_late']])
    assert v[s.METRIC['unmatched_h']] == 120


def test_selector_caps_ranking_and_infeasible_draw():
    first = np.array([[[17.0, 40, 35, 66], [17.0, 30, 30, 68], [17.0, 32, 99, 64]]])
    second = np.array([[[16.5, 40, 15, 66], [17.9, 30, 30, 68], [19.0, 32, 99, 66]]])
    np.testing.assert_array_equal(s.select(first, second, 17, 18)[0], [[0, 0]])
    np.testing.assert_array_equal(s.select(first, second, 18, 19)[0], [[1, 1]])
    np.testing.assert_array_equal(s.select(first, second, 16, 16)[0], [[-1, -1]])
    np.testing.assert_array_equal(s.select(first, second, np.nan, np.nan)[0], [[-1, -1]])
