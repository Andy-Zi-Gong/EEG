"""Evaluate the locked 97.5% two-sided replication criterion from sealed ISRUC counts."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round6_score as score


def run(args):
    previous = score.io.json_checked(args.score, args.score_sha256)
    score.c.verify(previous)
    cohort = previous['cohorts']['isruc']
    receipt, counts = score.load(args.counts, 'isruc', cohort['receipt_sha256'])
    rng = np.random.default_rng(score.c.BOOT_SEED)
    for role in ('discovery', 'holdout'):
        score.weights(previous['cohorts'][role]['coverage']['scored'], rng)
    w = score.weights(len(receipt['scored']), rng)
    values = score.metric_arrays(counts, 'wave')[..., :2].mean(axis=-2)
    point, draws = score.summary.draws(values[:, :, 0]-values[:, :, 1], w)
    earlier = np.array([row['wave']['delta'][:2] for row in cohort['references']])
    np.testing.assert_allclose(score.summary.summarize(point, draws), earlier, rtol=1e-12, atol=1e-12)
    lower, upper = np.percentile(draws, [1.25, 98.75], axis=0)
    interval = np.stack([point, lower, upper], axis=-1)
    replicated = bool((upper[:, 0] < 0).all() and (lower[:, 1] > 0).all())
    score.io.require(not args.out.exists(), 'Preserve prior criterion calculation')
    pin = score.io.json_atomic(args.out, dict(score.c.protocol(), role='isruc',
        score_sha256=args.score_sha256, counts_receipt_sha256=cohort['receipt_sha256'],
        confidence=.975, bootstrap_seed=score.c.BOOT_SEED, n_draws=len(w),
        axes=['reference', 'metric', 'point_lower_upper'], metrics=['false_cut','exact_miss'],
        intervals=interval.tolist(), replicated=replicated, code_sha256=score.io.file_sha(Path(__file__))))
    print(np.round(interval, 4))
    print(f'Replicated={replicated}\nREPLICATION_SHA256={pin}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--counts', type=Path, required=True)
    p.add_argument('--score', type=Path, required=True)
    p.add_argument('--score-sha256', required=True)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())
