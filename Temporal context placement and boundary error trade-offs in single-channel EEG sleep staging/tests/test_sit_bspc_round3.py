"""Checks for newly introduced boundary, support and control paths."""
import numpy as np

from scripts import sit_bspc_round3_core as c
from scripts import sit_bspc_round3_counts as data
from scripts import sit_bspc_round3_score as score
from scripts import sit_bspc_reviewer2_score as prior


def test_composition_priority_and_partition():
    far = np.array([[1, 1], [1, 2], [1, 3], [3, 4], [2, -1]])
    np.testing.assert_array_equal(c.history_class(far, np.ones(5), np.full(5, 2)), np.arange(5))


def test_run_class_matches_prior_with_gaps_and_prefix():
    rng = np.random.default_rng(42)
    labels = np.repeat(rng.integers(-1, 5, 50), rng.integers(1, 12, 50)).astype(np.int8)
    axis = np.arange(6, len(labels))
    t, old, new, group, direction, hist = c.first_switches(axis, labels)
    np.testing.assert_array_equal(prior.set_membership(labels, t)[1:5].argmax(axis=0), group)
    assert np.all(old != new) and np.all(hist[group == 2] == 0)
    assert np.all(direction == 5*old+new)
    assert c.first_switches(np.arange(4), np.array([1, 1, 2, 2]))[-1].tolist() == [4]


def test_signed_matching_and_gap():
    k = np.zeros(3, dtype=int)
    c.signed_matches([2, 5, 8, 12], [1, 5, 9], k)
    np.testing.assert_array_equal(k, [1, 1, 1])
    k[:] = 0
    c.signed_matches([3, 4], [4], k)
    np.testing.assert_array_equal(k, [0, 0, 1])
    y = np.array([1, 2, 1, 1])
    p = np.array([1, 1, 1, 2])
    got = c.sequence(y, np.array([10, 11, 13, 14]), p[None, None])[0, 0]
    np.testing.assert_array_equal(got, [1, 1, 1, 0, 1, 0, 0, 0, 1])


def test_smoothing_is_causal_and_hard_ties_use_current():
    probs = np.eye(5)[np.array([[0, 1, 2, 3, 3, 2]])]
    rows = np.array([[0,1,2], [3,4,5]])
    vote, sweep = c.smoothing(probs, rows)
    np.testing.assert_array_equal(vote, [[2, 3]])
    np.testing.assert_array_equal(sweep[0], [[2, 2]])
    np.testing.assert_array_equal(sweep[-1], [[0, 3]])
    np.testing.assert_array_equal(c.smoothing(probs[:, :3], rows[:1])[1], sweep[:, :, :1])


def test_spectrum_and_history_only_distances():
    t = np.arange(3000)/100
    waves = np.stack([np.sin(2*np.pi*(2 if k in (0, 1, 6) else 10)*t) for k in range(7)])
    root = c.spectra(waves)
    near, far = c.lag_distances(root, np.arange(7), np.array([6]))[0]
    assert near > .999 and far < 1e-6
    np.testing.assert_allclose(np.square(root).sum(axis=1), 1, rtol=1e-6)


def test_tally_uses_common_known_support_and_counts_timeout():
    labels = np.array([4, 4, 4, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3], dtype=np.int8)
    ids = np.arange(len(labels))
    axis = ids[6:]
    out = dict(ids=ids, axis=axis, sqrt_power=np.eye(5)[labels].astype(np.float32),
               probability=np.tile(np.eye(5)[labels][None], (4, 1, 1)))
    for k, seeds in data.SEEDS.items():
        p = np.tile(labels[axis], (2, len(seeds), 1)).astype(np.uint8)
        p[1, :, 4:7] = 1
        out[k] = p
    rows, _ = data.tally(labels, out)
    np.testing.assert_array_equal(rows['hmc_cnn__first'][:, 0], [[2,0,0], [1,1,0]])
    np.testing.assert_array_equal(rows['hmc_cnn__wait'][:, 0], [[2,0,0,0], [1,0,0,1]])
    assert rows['hmc_cnn__composition'][2, 7, 0, 1, 0, 1] == 1
    assert rows['hmc_cnn__trajectory'][0, 0, 2, 0] == 2
    np.testing.assert_array_equal(rows['hmc_cnn__epoch'][0, 0], rows['control__epoch'][0, 0])


def test_direction_matching_normalizes_within_record_then_between_records():
    table = np.zeros((3, 4, 25, 5, 2, 1, 3), dtype=np.int32)
    # One matched pair per recording. Long-minus-short is -100 and +100 pp.
    for i, n in [(0, 2), (1, 6)]:
        table[i, 2, 7, 0, :, 0, 0] = n
        table[i, 0, 7, 0, :, 0, 0] = n
    table[0, 0, 7, 0, 0, 0] = [0, 2, 0]
    table[1, 2, 7, 0, 0, 0] = [0, 6, 0]
    table[2, 2, 1, 0, :, 0, 0] = 50
    table[2, 0, 7, 0, :, 0, 0] = 100
    result, (eligible, paired) = score.moderate(table, old_old=True)
    np.testing.assert_array_equal(eligible, [True, True, False])
    np.testing.assert_array_equal(paired[:, 0, 0], [-100., 100.])
    assert result['psg']['record'][0, 0] == 0.
    assert result['event_weighted']['record'][0, 0] == 50.
    assert result['support']['pairs'] == 2
    assert result['support']['short_events'] == 8
