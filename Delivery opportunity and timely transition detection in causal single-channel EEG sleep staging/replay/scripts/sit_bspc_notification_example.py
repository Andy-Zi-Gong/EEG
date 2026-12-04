"""Run five synthetic notification examples with exact expected scores."""
import json

import numpy as np

from scripts import score_ordered_transitions as scorer
from scripts import sit_bspc_destination_counts as counts
from scripts import sit_bspc_stage_at_delivery as delivery


# Labels: W=0, N1=1, N2=2. Each tuple contains epochs, reference, predictions.
EXAMPLES = {
    'deadline_equality': ([0, 1, 2, 3, 4], [0, 1, 1, 1, 0], [0, 0, 1, 1, 1]),
    'known_exit_at_delivery': ([0, 1, 2, 3], [0, 1, 0, 0], [0, 1, 1, 1]),
    'gap_censors_followup': ([0, 1, 3, 4, 5], [0, 1, 1, 1, 0], [0, 1, 1, 1, 1]),
    'symmetric_assignment_tie': ([0, 1, 2, 3, 4], [0, 1, 0, 1, 1], [0, 0, 1, 1, 1]),
    'different_source_same_destination': ([0, 1, 2], [0, 1, 1], [2, 1, 1]),
}

# columns: R, P, Q, symmetric, strict, confirmed, possible, destination confirmed.
EXPECTED = {
    'deadline_equality': ([2, 1, 1, 1, 1, 1, 1, 1], [2, 1, 1, 1, 0, 0, 0, 0]),
    'known_exit_at_delivery': ([2, 1, 1, 1, 1, 0, 0, 0], [2, 1, 1, 1, 1, 0, 0, 0]),
    'gap_censors_followup': ([2, 1, 0, 1, 1, 0, 1, 0], [2, 1, 0, 1, 1, 0, 1, 0]),
    'symmetric_assignment_tie': ([3, 1, 1, 1, 1, 0, 0, 0], [3, 1, 1, 1, 0, 0, 0, 0]),
    'different_source_same_destination': ([1, 1, 1, 0, 0, 0, 0, 1], [1, 1, 1, 0, 0, 0, 0, 1]),
}


def examples():
    summary = {}
    metrics = ('reference_changes', 'notifications', 'opportunity', 'symmetric_ordered', 'strict_ordered',
               'confirmed_ordered', 'censoring_inclusive_ordered', 'confirmed_destination')
    for name, (axis, ref, pred) in EXAMPLES.items():
        exact, _, endpoints = delivery.evaluate(axis, ref, pred, counts.CONDITIONS)
        support, stage_matches = counts.confirmed_counts(axis, ref, pred)
        r, q = support.sum(axis=-1)
        if name == 'symmetric_assignment_tie':
            event = scorer.events(axis, ref, pred)
            group, = scorer.candidate_groups(event)
            np.testing.assert_array_equal(group.offset, [[30000], [-30000]])
            assert np.abs(group.offset).sum() == 60000
        rows = []
        for i, ((deadline, extra), (strict, confirmed, possible)) in enumerate(zip(counts.CONDITIONS,
                                                                                 endpoints.sum(axis=-1))):
            assert confirmed == stage_matches[i, 0].sum()
            values = [int(x) for x in (r, exact[2], q, exact[3], strict, confirmed, possible, stage_matches[i, 1].sum())]
            assert values == EXPECTED[name][i], (name, values)
            rows.append(dict(deadline_ms=deadline, extra_delivery_ms=extra, **dict(zip(metrics, values))))
        summary[name] = dict(epoch=axis, reference=ref, prediction=pred, results=rows)
    return summary


if __name__ == '__main__':
    print(json.dumps(examples(), indent=2))
