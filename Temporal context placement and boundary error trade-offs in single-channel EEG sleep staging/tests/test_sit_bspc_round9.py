import numpy as np
import pytest

from scripts import sit_bspc_round9_stages as stages


def test_missing_stage_preserves_ba_and_output_share():
    matrix = np.zeros((5, 5), dtype=int)
    matrix[0, 0] = 3
    matrix[0, 2] = 1
    matrix[1, 1] = 2
    values = dict(zip(stages.METRICS, stages.stage_metrics(matrix)))
    assert values['accuracy'] == pytest.approx(100 * 5/6)
    assert values['ba'] == 87.5
    assert values['recall_N1'] == 100
    assert np.isnan(values['recall_N2'])
    assert values['predicted_N2'] == pytest.approx(100 / 6)
    assert values['largest_predicted_share'] == 50


def test_whole_psg_mixture_averages_endpoints_before_concentration():
    matrices = np.zeros((1, 2, 5, 5), dtype=int)
    matrices[0, 0, 0, 0] = 4
    matrices[0, 1, 0, 1] = 4
    metrics = stages.stage_metrics(matrices)
    selected = dict(zip(stages.METRICS, stages.mix(metrics, [0, 5], (0, 5, 0.25))[0]))
    assert selected['accuracy'] == selected['ba'] == 75
    assert selected['predicted_W'] == 75
    assert selected['predicted_N1'] == 25
    assert selected['largest_predicted_share'] == 100
    assert np.isnan(stages.mix(metrics, [0, 5], (-1, -1, None))).all()
