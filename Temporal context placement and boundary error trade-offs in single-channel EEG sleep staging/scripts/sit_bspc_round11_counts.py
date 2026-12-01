"""Count complete policy outcomes and check the shared R10 policy subset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round10_counts as prior
from scripts import sit_bspc_round11_core as c
from scripts import sit_bspc_round11_fit as fit

io = c.io
R10_COUNTS = dict(discovery='0df12a69698e3f974303989205403558305dc7351c8439207c3a44beb2d64bc4',
                  holdout='7f7993e43e447451ea5acc93eebffc42ae937ad9544d32b438c535e0b702be65',
                  isruc='fcf038273309a67e4e6765b8c57d3161e15ded64d7da184343b86e45cb3d0770')
SAME_ARMS = c.ARMS[:6]


def count_subject(cohort, name, parameters):
    refs, ids, axis, probability, logits = cohort.one(name)
    contexts = tuple(c.contexts(axis, refs))
    counts = {arm:[] for arm in c.ARMS}
    for arm, scores in c.score_batches(ids, axis, probability, logits, parameters):
        io.require(np.isfinite(scores).all(), 'Finite stage scores')
        calls = c.r10.intercepts(c.r10.normalize(scores), c.OFFSETS)
        counts[arm].append(np.stack([c.count(context, calls) for context in contexts]))
    support = np.stack([context[-1] for context in contexts])
    values = {arm:np.concatenate(batches, axis=1) for arm,batches in counts.items()}
    for arm, item in values.items():
        io.require(item.shape == (len(refs), c.n_candidates(arm), len(c.r10.r5.SEEDS), len(c.COLUMNS)) and
                   item.min() >= 0 and item.max() <= np.iinfo(np.uint16).max and
                   (item[...,3]+item[...,5] <= item[...,2]).all() and
                   (item[...,11:16].sum(axis=-1) == support[:,None,None,:5].sum(axis=-1)).all(),
                   f'Valid count bank for {name} {arm}')
        values[arm] = item.astype(np.uint16)
    return dict(values, support=support)


def run(args):
    binding = c.binding()
    parameters = fit.load(args.fit, args.fit_sha256)
    cohort = prior.Cohort(args)
    slip = args.r10_counts/f'{args.role}.json'
    path = slip.with_suffix('.npz')
    r10 = io.json_checked(slip, R10_COUNTS[args.role])
    io.require(cohort.names == r10['scored'] and io.file_sha(path) == r10['bank_sha256'], 'Identical R10 count support')
    with np.load(path, allow_pickle=False) as old:
        subset = {}
        for arm in SAME_ARMS:
            idx = c.r10.ranges(arm, 'normalized')
            subset[arm] = old[arm][:,:,idx]
        old_support = old['stage_support']
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out/args.role
    io.require(not dest.with_suffix('.json').exists() and not dest.with_suffix('.npz').exists(), 'New bank paths')
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = pool.map(lambda name:count_subject(cohort, name, parameters), cohort.names)
        for j, row in enumerate(jobs):
            np.testing.assert_array_equal(row['support'][:,:5], old_support[j])
            for arm in SAME_ARMS:
                np.testing.assert_array_equal(row[arm][:,c.subset_indices(arm),:,:c.r10.N_COUNTS], subset[arm][j])
            records.append(row)
            if (j+1) % 32 == 0 or j+1 == len(cohort.names):
                print(f'{args.role}: {j+1}/{len(cohort.names)} calibrated score banks', flush=True)
    arrays = {key:np.stack([row[key] for row in records]) for key in records[0]}
    pin = io.npz_atomic(dest.with_suffix('.npz'), **arrays)
    receipt = dict(binding, **prior.audit(cohort), fit_sha256=args.fit_sha256, bank_sha256=pin,
                   r10_counts_sha256=R10_COUNTS[args.role], columns=c.COLUMNS,
                   counts_code_sha256=io.file_sha(Path(__file__)))
    print(args.role.upper()+'_ROUND11_COUNTS_SHA256='+io.json_atomic(dest.with_suffix('.json'), receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    prior.cli(parser)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--fit-sha256', required=True)
    parser.add_argument('--r10-counts', type=Path, required=True)
    run(parser.parse_args())
