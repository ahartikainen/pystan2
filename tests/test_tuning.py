import numpy as np
import pytest

from pystan._tuning import SamplingTuning, metric_array, step_array


def test_metric_validation():
    np.testing.assert_array_equal(metric_array("diag_e", [1, 2], 3, 2), [[1, 2]] * 3)
    np.testing.assert_array_equal(metric_array("dense_e", None, 2, 2), [np.eye(2)] * 2)
    for metric, value in [
        ("diag_e", [1, 0]),
        ("diag_e", [1, np.nan]),
        ("dense_e", [[1, 2], [2, 1]]),
        ("dense_e", [[1, 1], [0, 1]]),
        ("unit_e", [1, 2]),
        ("diag_e", [1]),
    ]:
        with pytest.raises(ValueError):
            metric_array(metric, value, 2, 2)
    with pytest.raises(ValueError):
        step_array([1, 0], 2)
    with pytest.raises(ValueError):
        step_array([1], 2)


def test_tuning_immutable(tmp_path):
    tuning = SamplingTuning("dense_e", [[2, 0.5], [0.5, 1]], 0.25, (1, 2), ("x.1", "x.2"), "m", "d")
    with pytest.raises(ValueError):
        tuning.inverse_metric[0, 0, 0] = 7
    path = tmp_path / "metric.json"
    tuning.save(path)
    assert SamplingTuning.load(path).to_dict() == tuning.to_dict()
