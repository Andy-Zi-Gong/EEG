"""Paired exact annotation agreement and scoring on unchanged N2 timelines."""
import numpy as np


def episodes_agreement(r1, r2):
    shared, i, j = np.intersect1d(r1.start, r2.start, assume_unique=True, return_indices=True)
    observed = r1.exit_observed[i] & r2.exit_observed[j]
    exact = observed & (r1.end[i] == r2.end[j])
    exit1, exit2 = r1.end[r1.exit_observed], r2.end[r2.exit_observed]
    exit_agreed = np.intersect1d(exit1, exit2, assume_unique=True).size
    return (len(r1.start), len(r2.start), len(shared), len(exit1), len(exit2), exit_agreed,
            int(observed.sum()), int(exact.sum())), (i, j, exact)


def hit_flags(base, stream, ep, deadline, gate):
    mapping, _ = base.eligible_edges(stream, ep, deadline)
    candidate = stream.candidate_edges
    sent = candidate[base.admitted(stream.ends[candidate], gate * 1000)]
    flag = np.zeros(len(ep.start), dtype=bool)
    targets = mapping[sent]
    flag[targets[targets >= 0]] = True
    return flag


def dice(total_a, total_b, common):
    return 2 * common / (total_a + total_b) if total_a + total_b else None


def summarize(base, streams_r1, streams_r2, draws, gates, deadlines):
    from clinical_sensitivity import recall_packet, estimate, percent

    assert len(streams_r1) == len(streams_r2) > 0
    rows, flags = [], []
    counts = np.zeros((len(deadlines), len(streams_r1), 2, 5), dtype=int)
    for r, pairs in enumerate(zip(streams_r1, streams_r2)):
        for a, b in zip(*pairs):
            for k in ('axis', 'calls', 'elapsed_ns'):
                np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
        eps = [[base.reference_episodes(s) for s in pair] for pair in pairs]
        for pair in eps:
            for k in ('start', 'end', 'exit_observed'):
                np.testing.assert_array_equal(getattr(pair[0], k), getattr(pair[1], k))
        row, (ix, jx, exact) = episodes_agreement(eps[0][0], eps[1][0])
        rows.append(row)
        for d, deadline in enumerate(deadlines):
            for h, gate in enumerate(gates):
                x, y = [hit_flags(base, t[h], e[h], deadline, gate) for t, e in zip(pairs, eps)]
                u, v = x[ix], y[jx]
                assert np.array_equal(u[exact], v[exact]), 'Identical observed episodes give identical strict hits'
                counts[d, r, h] = (u[exact].sum(), (u & v).sum(), (u | v).sum(), u.sum(), v.sum())
    den = np.asarray(rows, dtype=int)
    n1, n2, common, e1, e2, shared_exits, observed_pair, exact_pair = map(int, den.sum(axis=0))
    for d, deadline in enumerate(deadlines):
        exact = recall_packet(den[:, 7], counts[d, :, :, 0].T, draws)
        shared = {label: recall_packet(den[:, 2], counts[d, :, :, k].T, draws)
                  for k, label in enumerate(('both', 'either', 'r1', 'r2'), start=1)}
        flags.append(dict(deadline_ms=deadline, exact_complete=exact, shared_entry=shared))
    return dict(n_psgs=len(rows), entry_counts_r1_r2=[n1, n2], exact_shared_entries=common,
                entry_dice=dice(n1, n2, common), observed_exit_counts_r1_r2=[e1, e2],
                exact_shared_observed_exit_times=shared_exits, observed_exit_dice=dice(e1, e2, shared_exits),
                shared_entries_both_exits_observed=observed_pair, exact_entry_and_observed_exit=exact_pair,
                scores={str(v['deadline_ms']): v for v in flags})
