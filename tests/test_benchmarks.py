"""Benchmark-report tests with a deterministic analytical backend."""

import json
import sys

import numpy as np
import pytest

from benchmarks import inference


def test_cold_reasons():
    info = {
        "translation": {"translation_cache_hit": False},
        "model_cache_hit": False,
        "model_object_present": False,
        "common_cache_hit": False,
        "common_artifacts_present": [],
    }
    assert inference.cold_reasons(info) == []
    info["common_artifacts_present"] = ["services.o"]
    assert len(inference.cold_reasons(info)) == 1
    info["model_object_present"] = True
    info["translation"]["translation_cache_hit"] = True
    assert len(inference.cold_reasons(info)) == 3


def test_benchmark_density_report(monkeypatch, tmp_path):
    class Bound:
        hessian_method = "autodiff"

        def __init__(self, data):
            self.X, self.y = data["X"], data["y"]

        def log_prob(self, q, *, propto=True):
            residual = self.y - self.X @ q
            lp = -0.5 * (residual @ residual + q @ q / 4)
            if not propto:
                lp -= 0.5 * (len(self.y) + len(q)) * np.log(2 * np.pi) + len(q) * np.log(2)
            return lp

        def log_density_gradient(self, q, *, out=None):
            grad = self.X.T @ (self.y - self.X @ q) - q / 4
            if out is not None:
                out[:] = grad
                return self.log_prob(q)
            return self.log_prob(q), grad

        def log_prob_batch(self, theta, *, propto=True):
            return np.array([self.log_prob(q, propto=propto) for q in theta])

        def log_density_gradient_batch(self, theta):
            return self.log_prob_batch(theta), np.stack(
                [self.log_density_gradient(q)[1] for q in theta]
            )

        def hessian_vector_product(self, q, v):
            return self.log_prob(q), -(self.X.T @ (self.X @ v) + v / 4)

    builds = []

    class Model:
        def __init__(self, *, model_code, **settings):
            cached = bool(builds)
            self.build_info = {
                "translation": {"translation_cache_hit": cached},
                "model_cache_hit": cached,
                "model_object_present": cached,
                "common_cache_hit": cached,
                "common_artifacts_present": ["services.o"] if cached else [],
                "service_builds": {},
            }
            builds.append(settings)

        def bind(self, data, *, seed):
            return Bound(data)

    monkeypatch.setattr(inference, "StanModel", Model)
    output = tmp_path / "reports" / "density.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference",
            "--stan-home",
            str(tmp_path),
            "--output",
            str(output),
            "--services",
            "lazy",
            "--lto",
            "--require-cold",
            "--skip-sampling",
            "--observations",
            "10",
            "--dimension",
            "3",
            "--points",
            "5",
            "--repeats",
            "2",
        ],
    )
    inference.main()
    result = json.loads(output.read_text())
    assert result["analytical_checks_passed"]
    assert result["uncached_selected_build"]
    assert result["builds"]["repeat"]["model_cache_hit"]
    assert all(len(times) == 2 for times in result["density_repeat_seconds"].values())
    assert len(builds) == 3 and all(b["services"] == "lazy" and b["lto"] for b in builds)
    assert "sampling_all_columns" not in result["seconds"]
    with pytest.raises(SystemExit) as exc:
        inference.main()
    assert exc.value.code == 2
