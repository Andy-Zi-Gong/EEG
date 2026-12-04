import numpy as np

from scripts import sit_bspc_calibrated_deadline as deadline


def test_vector_counts_match_the_original_ordered_assignments_on_gapped_clocks():
    rng = np.random.default_rng(814)
    for _ in range(60):
        n = rng.integers(1, 38)
        axis = np.flatnonzero(rng.random(n) > 0.1)
        first = rng.integers(-1, 5, size=n)
        second = rng.integers(0, 5, size=n)
        second[~(first >= 0)] = -1
        second[::2] = first[::2]
        calls = rng.integers(0, 5, size=(2, 4, len(axis)), dtype=np.uint8)
        for ref2 in (None, second):
            present = deadline.ordered_counts(axis, first, calls, ref2)
            original = deadline.prior.post_boundary_counts(axis, first, calls, ref2)
            for a, b in zip(present, original):
                np.testing.assert_array_equal(a, b)


def test_agreement_restricts_only_anchors_and_does_not_allow_crossing_an_unknown_stage():
    axis = np.arange(8)
    first = np.array([0, 1, -1, 0, 1, 1, 1, 1])
    second = np.array([0, 1, -1, 2, 1, 1, 1, 1])
    calls = np.array([0, 0, 1, 0, 1, 0, 1, 1])
    assert deadline.ordered_counts(axis, first, calls)[2].tolist() == [1, 1]
    support, predicted, matches = deadline.ordered_counts(axis, first, calls, second)
    assert support == 1 and predicted == 3 and matches.tolist() == [0, 0]


def test_deadline_rates_average_seeds_after_forming_ratios():
    support = np.array([[2]])
    cuts = np.array([[[[ [1, 20, 0] ]]]])
    matches = np.array([[[[[[1, 1], [1, 2], [0, 0]]]]]])
    rates = deadline.metric_values(support, cuts, matches)[0, 0, 0, 0]
    np.testing.assert_allclose(rates[:, 0], np.array([1, 1.5])/3*100)
    np.testing.assert_allclose(rates[:, 1], np.array([1.05, 1.1])/2*100)
