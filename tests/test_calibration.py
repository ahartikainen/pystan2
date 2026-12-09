"""Test calibration statistics with exact independent simulated posterior draws."""

import numpy as np
import pytest

from benchmarks.calibration import rank_record, run, summarize


def test_exact_reference():
    report = run(replications=1000, draws=200, reference_only=True)
    assert report == run(replications=1000, draws=200, reference_only=True)
    for model in report["models"].values():
        stats = model["exact"]
        assert sum(stats["rank_counts"]) == 1000
        assert 0.84 < stats["coverage90"] < 0.96
        assert 0.95 < stats["mean_variance_ratio"] < 1.05
        assert stats["mean_error_rmse_sd"] < 0.09


def test_rank_statistics_detect_shift_and_validate():
    rng = np.random.default_rng(42)
    records = [rank_record(rng.normal(), rng.normal(3, 1, 100), 0, 1, rng) for _ in range(500)]
    result = summarize(records)
    assert result["rank_counts"][0] > 450
    assert result["coverage90"] < 0.2
    with pytest.raises(ValueError):
        rank_record(0, [0, np.nan], 0, 1, rng)
