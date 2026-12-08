"""Exercise the paired harness without a real Stan source download."""

import json
import random

import numpy as np
import pytest

from benchmarks import paired


class AnalyticBound:
    def __init__(self, data, order, nonlinear=False):
        self.data = data
        self.nonlinear = nonlinear
        self.batch_workers = 1
        self.X, self.y = data["X"], data["y"]
        self.hessian_method = "autodiff" if order == "second" else "numerical"

    def log_prob(self, q, *, propto=True):
        r = self.y - self.X @ q
        lp = -0.5 * (r @ r + q @ q / 4)
        if self.nonlinear:
            lp -= 0.05 * np.sum(q**4)
        if not propto:
            lp -= 0.5 * (len(r) + len(q)) * np.log(2 * np.pi) + len(q) * np.log(2)
        return lp

    def log_density_gradient(self, q, *, propto=True, out=None):
        grad = self.X.T @ (self.y - self.X @ q) - q / 4
        if self.nonlinear:
            grad -= 0.2 * q**3
        lp = self.log_prob(q, propto=propto)
        if out is not None:
            out[:] = grad
            return lp
        return lp, grad

    def log_prob_batch(self, theta, *, propto=True):
        return np.array([self.log_prob(q, propto=propto) for q in theta])

    def log_density_gradient_batch(self, theta, *, propto=True):
        values = [self.log_density_gradient(q, propto=propto) for q in theta]
        return np.array([v[0] for v in values]), np.stack([v[1] for v in values])

    def _hessian(self, q):
        # Independent analytic oracle for the benchmark harness, not a call
        # back into the benchmark's expected-Hessian implementation.
        H = -(self.X.T @ self.X + np.eye(len(q)) / 4)
        if self.nonlinear:
            H -= np.diag(0.6 * q**2)
        return H

    def hessian_vector_product(self, q, v, *, method):
        return self.log_prob(q), self._hessian(q) @ v

    def log_density_hessian(self, q, *, method, propto=True):
        lp, grad = self.log_density_gradient(q, propto=propto)
        return lp, grad, self._hessian(q)

    def hessian_vector_products(self, q, directions, *, method, propto=True):
        return np.full(
            len(directions), self.log_prob(q, propto=propto)
        ), directions @ self._hessian(q).T

    def hessian_columns(self, q, indices, *, method):
        return self._hessian(q)[:, indices]

    def hessian_block(self, q, indices, *, method):
        return self._hessian(q)[np.ix_(indices, indices)]

    def hessian_diagonal(self, q, *, method):
        return np.diag(self._hessian(q))


def test_paired_timing():
    report = paired.paired_timing(
        {"a": (lambda: 1, 3), "b": (lambda: 2, 3)}, 3, 0.001, random.Random(1)
    )
    assert report["reference"] == "a"
    assert report["median_paired_speedup"]["a"] == 1
    assert all(set(order) == {"a", "b"} for order in report["order"])
    for rows in report["measurements"].values():
        assert len(rows) == 3
        assert all(r["seconds"] >= 0.001 and r["evaluations"] == 3 * r["calls"] for r in rows)


@pytest.mark.parametrize("comparison", ["derivatives", "batch", "curvature"])
def test_paired_reports(monkeypatch, tmp_path, comparison):
    roots = set()
    seen = set()

    def install(root, *, prepare):
        assert not prepare
        root.mkdir()
        (root / "source.txt").write_text("source")
        return root

    class Model:
        def __init__(self, *, model_code, **settings):
            root = settings["stan_home"]
            assert (root / "source.txt").exists()
            key = root, model_code
            hit = key in seen
            common = root in roots
            self.build_info = {
                "translation": {"translation_cache_hit": hit},
                "model_cache_hit": hit,
                "model_object_present": hit,
                "common_cache_hit": common,
                "common_artifacts_present": ["services.o"] if common else [],
                "service_builds": {},
            }
            self.order = settings["derivatives"]
            self.nonlinear = "-0.05" in model_code
            seen.add(key)
            roots.add(root)

        def bind(self, data, *, seed, batch_workers=1):
            bound = AnalyticBound(data, self.order, self.nonlinear)
            bound.batch_workers = batch_workers
            return bound

    monkeypatch.setattr(paired._build, "install_stan", install)
    monkeypatch.setattr(paired, "StanModel", Model)
    monkeypatch.setattr(paired.os, "process_cpu_count", lambda: 4, raising=False)
    monkeypatch.setitem(paired.SIZES, "small", (12, 3))
    output = tmp_path / "report.json"
    args = paired.parse_args(
        [
            "--comparison",
            comparison,
            "--workspace",
            str(tmp_path / "pair"),
            "--sizes",
            "small",
            "--skip-sampling",
            "--min-seconds",
            "0.001",
            "--repeats",
            "2",
            "--points",
            "3",
            "--output",
            str(output),
        ]
    )
    paired.run(args)
    report = json.loads(output.read_text())
    assert report["status"] == "complete"
    assert len(roots) == {"batch": 1, "derivatives": 2, "curvature": 3}[comparison]
    assert all(
        b["uncached_selected_build"] and b["repeat"]["model_cache_hit"]
        for b in report["builds"]["matrix"].values()
    )
    case = report["cases"]["matrix/small"]
    assert case["analytical_checks_passed"]
    if comparison == "derivatives":
        assert set(case["density"]["hvp"]["measurements"]) == {
            "first/numerical",
            "second/numerical",
            "second/autodiff",
        }
        assert "full_hessian" in case["density"]
    elif comparison == "curvature":
        assert set(case["curvature_max_abs_error"]) == {
            f"{name}/workers-{n}"
            for name in ("original", "compressed", "analytic")
            for n in (1, 2, 4)
        }
        assert (
            "original/workers-1/autodiff/scalar-loop"
            in case["density"]["hvp_batch"]["measurements"]
        )
        assert "compressed/workers-4/autodiff" in case["density"]["full_hessian"]["measurements"]
        assert (
            "compressed/workers-4/numerical" not in case["density"]["full_hessian"]["measurements"]
        )
        assert report["cases"]["nonlinear/small"]["analytical_checks_passed"]
    else:
        assert set(case["density"]) == {"log_prob_batch", "gradient_batch"}
        assert set(case["density"]["gradient_batch"]["measurements"]) == {
            "workers-1",
            "workers-2",
            "workers-4",
        }
    with pytest.raises(FileExistsError):
        paired.run(args)


def test_paired_analytic_check_detects_bad_gradient():
    data, theta, direction = paired.make_data(10, 3, 3, "matrix")
    bound = AnalyticBound(data, "second")
    paired.check_density(bound, data, theta, direction, curvature=True)
    original = bound.log_density_gradient_batch

    def bad(theta, **kw):
        lp, grad = original(theta, **kw)
        return lp, grad + 1

    bound.log_density_gradient_batch = bad
    with pytest.raises(AssertionError):
        paired.check_density(bound, data, theta, direction, curvature=True)


def test_paired_threading_budget(monkeypatch):
    monkeypatch.setattr(paired.os, "process_cpu_count", lambda: 2, raising=False)

    class Fit:
        def draws(self):
            return np.zeros((2, 1, 1))

        def method_variables(self):
            return {"divergent__": np.zeros(2), "n_leapfrog__": np.ones(2)}

    calls = []

    class Model:
        build_info = {"service_builds": {}}

        def sample(self, data, **kwargs):
            calls.append(kwargs)
            return Fit()

    args = paired.parse_args(
        ["--comparison", "threading", "--workspace", "unused", "--sampling-repeats", "2"]
    )
    result = paired.sample_pair({"threaded": Model()}, {}, args, random.Random(42))
    assert result["parallel_chains"] == 1
    assert result["threads_per_chain"] == {"threads-1": 1, "threads-2": 2}
    assert len(calls) == 6


@pytest.mark.parametrize("n, d, rank_deficient", [(50, 5, False), (10, 10, False), (50, 5, True)])
def test_qr_compression_preserves_residual_and_derivatives(n, d, rank_deficient):
    data, theta, direction = paired.make_data(n, d, 4, "matrix")
    X, y = data["X"], data["y"]
    if rank_deficient:
        X[:, -1] = X[:, 0]
    Q, R = np.linalg.qr(X, mode="reduced")
    z = Q.T @ y
    residual_ss = np.linalg.norm(y - Q @ z) ** 2
    for beta in theta:
        r = y - X @ beta
        r_reduced = z - R @ beta
        np.testing.assert_allclose(r @ r, r_reduced @ r_reduced + residual_ss, rtol=1e-12)
        np.testing.assert_allclose(X.T @ r, R.T @ r_reduced, atol=1e-12)
        np.testing.assert_allclose(X.T @ (X @ direction), R.T @ (R @ direction), atol=1e-12)
    np.testing.assert_allclose(X.T @ X, R.T @ R, atol=1e-12)


def test_curvature_report_detects_wrong_nonlinear_derivative():
    data, theta, v = paired.make_data(10, 3, 3, "nonlinear")
    bound = AnalyticBound(data, "second", nonlinear=True)
    directions = paired.curvature_directions(theta, v)
    report = paired.check_curvature(bound, data, theta, directions, nonlinear=True)
    assert report["autodiff"]["full_hessian"] == 0
    with pytest.raises(AssertionError):
        paired.check_curvature(bound, data, theta, directions, nonlinear=False)
