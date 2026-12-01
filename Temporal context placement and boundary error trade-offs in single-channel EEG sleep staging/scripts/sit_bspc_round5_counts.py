"""Score the frozen fusion policy sweep on the same MGH boundary opportunities."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import sit_bspc_round3_counts as prior
from scripts import sit_bspc_round4_counts as r4
from scripts import sit_bspc_round5_core as c

io = c.io
OLD_COUNTS = dict(discovery='1e8a0d9930b685f86aee2a754b900bf082069cc2a2e29b9d44df3fb90d209585',
                  holdout='f5846a9bb54476fcb28fa20222e991f7a260b43cbf16b7e0a9f310b507ec207a')


def audit_archived(archive, i, w):
    io.require(np.array_equal(w['stage'], archive['stage'][i, :2]) and
               np.array_equal(w['edges'], archive['edges'][i, :2]) and
               np.array_equal(w['matches'], archive['matches'][i, :2, ..., 1, :].sum(axis=-1)) and
               np.array_equal(w['old'], archive['switch'][i, :2, ..., 1].sum(axis=(2, 3, 4))) and
               np.array_equal(w['switches'], archive['switch'][i, :2].sum(axis=(2, 3, 4, 5))),
               'Recovered original waveform counts, including typed and tolerant cardinality')


def one(task):
    name, i, old_dir, old_stamp, new_dir, receipt, raw, sums, archive, old_audit = task
    old = prior.load_row(old_dir, name, old_stamp)
    axis = old['axis']
    f = new_dir/(name+'.npz')
    io.require(io.file_sha(f) == receipt['sha256'] and old_stamp['sha256'] == receipt['old_sha256'],
               'Exact paired reference-free score payload')
    with np.load(f, allow_pickle=False) as t:
        outputs, history = t['readouts'], t['history']
        n = len(axis)
        io.require(np.array_equal(t['axis'], axis) and outputs.shape == history.shape == (2, 4, n, 5) and
            outputs.dtype == history.dtype == np.float32 and np.isfinite(outputs).all() and (history >= 0).all() and
            np.allclose(history.sum(axis=-1), 1.), 'Compatible causal score tensors')
    labels, audit = prior.get_labels(raw, name, old_stamp, sums)
    io.require(audit == old_audit, 'Exact reference alignment audit')
    wave = c.tally(axis, labels, old['hmc_cnn'])
    audit_archived(archive, i, wave)
    fusion = c.tally(axis, labels, np.stack([c.policy_calls(out, past) for out, past in zip(outputs, history)]))
    io.require(np.array_equal(fusion['stage'].sum(axis=-1),
                              np.broadcast_to(wave['stage'].sum(axis=-1)[:, None], (2, len(c.GAMMA), 4, 5))) and
               np.array_equal(fusion['edges'][..., [0, 2]],
                              np.broadcast_to(wave['edges'][..., [0, 2]][:, None], (2, len(c.GAMMA), 4, 2))),
               'Identical reference samples for every policy')
    return {f'{name}_{key}': v for name, result in (('wave', wave), ('fusion', fusion)) for key,v in result.items()}


def run(role, raw, evidence, prediction, pin, out, workers):
    plan, start = c.protocol(), perf_counter()
    new = io.json_checked(prediction/'sealed.json', pin)
    c.verify_binding(new)
    old_dir = evidence/'round3'/role
    old = io.json_checked(old_dir/'sealed.json', r4.R3[role])
    root = evidence/'round4/counts'
    old_count = root/f'legacy_{role}'
    meta = io.json_checked(old_count.with_suffix('.json'), OLD_COUNTS[role])
    io.require(new['role'] == role and new['previous_sha256'] == r4.R3[role] and new['target_reference_reads'] == 0 and
               new['target_optimization_updates'] == 0 and meta['prior_sha256'] == r4.R3[role] and
               len(new['rows']) == len(old['rows']) == len(meta['rows']) == 192 and
               list(new['rows']) == list(old['rows']) == [x['name'] for x in meta['rows']] and
               io.file_sha(old_count.with_suffix('.npz')) == meta['counts_sha256'], 'Complete preregistered MGH roster')
    for name in old['rows']:
        io.require(io.file_sha(old_dir/(name+'.npz')) == old['rows'][name]['sha256'] and
                   io.file_sha(prediction/(name+'.npz')) == new['rows'][name]['sha256'],
                   'Verify both prediction sets before annotation reads')
    with np.load(old_count.with_suffix('.npz'), allow_pickle=False) as x:
        archive = {k: x[k] for k in ('stage', 'edges', 'matches', 'switch')}
    out.mkdir(parents=True, exist_ok=True)
    stamp = out/(role+'.json')
    io.require(not stamp.exists(), 'Do not overwrite a completed count receipt')
    _, sums, _, _ = io.catalog(raw, fetch=True)
    tasks = [(name, i, old_dir, old['rows'][name], prediction, new['rows'][name], raw, sums, archive, meta['rows'][i]['audit'])
             for i, name in enumerate(old['rows'])]
    result = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start_idx in range(0, len(tasks), workers):
            result.extend(pool.map(one, tasks[start_idx:start_idx+workers]))
            if len(result) % 24 < workers:
                print(f'{role}: {len(result)}/192 scored ({perf_counter()-start:.1f} s)', flush=True)
    counts = io.npz_atomic(out/(role+'.npz'), **{k: np.stack([x[k] for x in result]) for k in result[0]})
    digest = io.json_atomic(stamp, dict(plan, role=role, rows=list(old['rows']), old_counts_sha256=OLD_COUNTS[role],
        prediction_sha256=pin, fit_sha256=new['fit_sha256'], counts_sha256=counts, policies=c.GAMMA.tolist(),
        checked_original_records=len(result), code_sha256={p.name: io.file_sha(p) for p in (Path(__file__), Path(c.__file__))}))
    print(role.upper()+'_FUSION_COUNTS_SHA256='+digest, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('raw', 'evidence', 'prediction', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--prediction-sha256', required=True)
    p.add_argument('--cohort', choices=c.ROLES, required=True)
    p.add_argument('--workers', type=int, default=4, choices=range(1, 7))
    a = p.parse_args()
    run(a.cohort, a.raw, a.evidence, a.prediction, a.prediction_sha256, a.out, a.workers)
