"""CPU replay for the matched level comparison from anonymous confusions."""
import numpy as np

ARMS = ('A_P', 'A_P_E', 'A_P_L')
SEEDS = (20261120, 20261124, 20261203)
BUDGETS = ('0%', '1%')
COHORTS = {'sc29': (29, 2), 'gx36m': (15, 1), 'clock0': (13, 1), 'clock30': (13, 1)}
CONTRASTS = {'E_minus_L': (1, 2), 'L_minus_AP': (2, 0), 'E_minus_AP': (1, 0)}
DRAWS = 20
BOOT_DRAWS, BOOT_SEED = 20_000, 20261124
SMALL_PP = 0.50


def participant_ba(counts, cohort):
    people, directions = COHORTS[cohort]
    expected = (len(ARMS), people, len(SEEDS), directions, len(BUDGETS), DRAWS, 5, 5)
    if counts.shape != expected or counts.dtype != np.int64 or (counts < 0).any():
        raise ValueError(f'{cohort}: unexpected confusion matrix layout')
    support = counts.sum(-1)
    np.testing.assert_array_equal(support, np.broadcast_to(support[:1, :, :1, :, :1], support.shape),
                                  err_msg=f'{cohort}: shared reference marginals')
    present = (support > 0).sum(-1)
    if not present.min():
        raise ValueError(f'{cohort}: empty query')
    hits = counts.diagonal(axis1=-2, axis2=-1)
    recall = hits / np.maximum(support, 1)
    return (recall.sum(axis=-1) / present).mean(axis=(3, 5)) * 100.


def estimate(values, resamples):
    participant_means = values.mean(axis=1)
    low, high = np.percentile(participant_means[resamples].mean(axis=1), [2.5, 97.5])
    return dict(mean=float(participant_means.mean()), ci95=[float(low), float(high)], width=float(high - low),
                seed_means=dict(zip(map(str, SEEDS), values.mean(axis=0).tolist())), n=len(values),
                positive=int((participant_means > 1e-10).sum()), negative=int((participant_means < -1e-10).sum()))


def summarize(cohort, counts):
    ba = participant_ba(counts, cohort)
    n = ba.shape[1]
    resamples = np.random.RandomState(BOOT_SEED).randint(n, size=(BOOT_DRAWS, n))
    summaries = {}
    for i, budget in enumerate(BUDGETS):
        v = ba[..., i]
        absolute = {arm: estimate(values, resamples) for arm, values in zip(ARMS, v)}
        effects = {name: estimate(v[a]-v[b], resamples) for name, (a, b) in CONTRASTS.items()}
        low, high = effects['E_minus_L']['ci95']
        summaries[budget] = dict(absolute=absolute, contrasts=effects,
                                 within_small_margin=bool(low >= -SMALL_PP and high <= SMALL_PP),
                                 query_occurrences=int(counts[0, :, 0, :, i].sum()))
    return summaries
