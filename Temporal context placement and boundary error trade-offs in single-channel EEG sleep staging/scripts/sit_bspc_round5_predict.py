"""Seal reference-free fusion score tensors using issued per-epoch MGH scores."""
import argparse
from pathlib import Path

import numpy as np

from scripts import sit_bspc_round3_counts as prior
from scripts import sit_bspc_round4_counts as r4
from scripts import sit_bspc_round5_core as c

io = c.io


def load_models(path, pin):
    fit = io.json_checked(path/'fit.json', pin)
    c.verify_binding(fit)
    names = {f'fusion_{a}_{s}' for a in range(len(c.LAYOUTS)) for s in c.SEEDS}
    io.require(set(fit['models']) == names and fit['n_train'] == 127904 and fit['target_files_read'] == 0,
               'Complete HMC fusion fit')
    models = {}
    for key, row in fit['models'].items():
        f = path/(key+'.npz')
        io.require(io.file_sha(f) == row['weights_sha256'] and row['updates'] == 5000 and
                   len(row['source_losses']) == 20 and row['parameters'] == c.PARAMETERS, 'Full finite source fit')
        with np.load(f, allow_pickle=False) as w:
            models[key] = dict(w)
        z = models[key]
        io.require(z.keys() == c.WEIGHTS.keys() and
                   all(v.shape == c.WEIGHTS[k] and v.dtype == np.float32 and np.isfinite(v).all()
                       for k, v in z.items()), 'Finite learned weights')
    return fit, models


def record_scores(ids, axis, p, models):
    readouts, history = [], []
    for arm, lags in enumerate(c.LAYOUTS):
        ix = c.r4.physical_positions(ids, axis, lags)
        x = p[:, ix]
        readouts.append(np.stack([c.logits(x[j], models[f'fusion_{arm}_{s}']) for j, s in enumerate(c.SEEDS)]))
        history.append(x[:, :, :2].mean(axis=-2, dtype=np.float32))
    return dict(axis=axis, readouts=np.stack(readouts), history=np.stack(history))


def predict(evidence, fit_path, pin, out):
    plan = c.protocol()
    _, models = load_models(fit_path, pin)
    for role in c.ROLES:
        issued = evidence/'round3'/role
        roster = io.json_checked(issued/'sealed.json', r4.R3[role])
        io.require(len(roster['rows']) == 192 and roster['binding']['role'] == role, 'Registered MGH cohort')
        dest = out/role
        dest.mkdir(parents=True, exist_ok=False)
        results = {}
        for name, row in roster['rows'].items():
            record = prior.load_row(issued, name, row)
            arrays = record_scores(record['ids'], record['axis'], record['probability'], models)
            results[name] = dict(sha256=io.npz_atomic(dest/(name+'.npz'), **arrays), old_sha256=row['sha256'])
        digest = io.json_atomic(dest/'sealed.json', dict(plan, role=role, fit_sha256=pin,
            previous_sha256=r4.R3[role], clock='original matched physical MGH axis',
            target_reference_reads=0, target_optimization_updates=0, rows=results,
            code_sha256={p.name: io.file_sha(p) for p in (Path(__file__), Path(c.__file__))}))
        print(f'{role.upper()}_FUSION_PREDICTIONS_SHA256={digest}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('evidence', 'fit', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--fit-sha256', required=True)
    a = p.parse_args()
    predict(a.evidence, a.fit, a.fit_sha256, a.out)
