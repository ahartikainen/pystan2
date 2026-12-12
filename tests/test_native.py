"""Real Stan tests: opt in after preparing the pinned toolchain."""

import os

import numpy as np
import pytest

from pystan import _build
from pystan.compatibility import StanModel, StanOptimization, StanVariational, load_fit

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan toolchain not enabled"
    ),
]
NORMAL = """data { int<lower=1> N; vector[N] y; }
parameters { real mu; }
model { mu ~ normal(0, 1); y ~ normal(mu, 1); }
generated quantities { vector[N] log_lik; for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu, 1); }"""
FIXED = """generated quantities { matrix[2,3] m; array[2,3] real a;
for (i in 1:2) for (j in 1:3) { m[i,j] = 10*i+j; a[i,j] = 10*i+j; } }"""


@pytest.fixture(scope="module")
def models():
    first = StanModel(model_code=NORMAL, build_jobs=2, services="all")
    config = _build._config(first._stan_home)
    common = first._stan_home / _build._common_directory(
        config, _build._common_source_files(first._stan_home)
    )
    cached = {
        p.name: p.stat().st_mtime_ns
        for p in common.iterdir()
        if p.suffix in (".o", ".obj", ".gch", ".pch")
    }
    suffix = ".obj" if os.name == "nt" else ".o"
    assert {
        name + suffix
        for name in (
            "services",
            "sample_nuts",
            "sample_fixed",
            "optimize",
            "variational",
            "laplace",
            "pathfinder",
        )
    } <= cached.keys()
    if config[3]:
        assert any(p.endswith((".gch", ".pch")) for p in cached)
    second = StanModel(model_code=FIXED, build_jobs=2, services="all")
    repeated = StanModel(model_code=NORMAL, build_jobs=2, services="all")
    assert first.library_path == repeated.library_path
    assert cached == {
        p.name: p.stat().st_mtime_ns
        for p in common.iterdir()
        if p.suffix in (".o", ".obj", ".gch", ".pch")
    }
    return first, second


def test_sampling(models):
    model, _ = models
    kw = dict(
        data={"N": 4, "y": [0.2, 0.4, -0.3, 0.1]},
        chains=2,
        iter_warmup=102,
        iter_sampling=103,
        thin=3,
        seed=318,
        save_warmup=True,
    )
    fit = model.sample(**kw, parallel_chains=2)
    assert fit.draws().shape == (35, 2, 12)
    assert fit.num_draws_warmup == 34
    assert fit.stan_variable("log_lik").shape == (70, 4)
    assert abs(fit.stan_variable("mu").mean()) < 0.7
    assert np.isfinite(fit.draws()).all()
    np.testing.assert_array_equal(
        fit.draws(inc_warmup=True), model.sample(**kw, parallel_chains=1).draws(inc_warmup=True)
    )
    assert fit.to_datatree().posterior["mu"].shape == (2, 35)
    with pytest.raises(RuntimeError):
        model.sample(data={"N": 4, "y": [0.1]}, chains=1)


def test_fixed(models):
    _, model = models
    fit = model.sample(chains=2, iter_warmup=0, iter_sampling=5, fixed_param=True, seed=1)
    target = np.tile([[11, 12, 13], [21, 22, 23]], (10, 1, 1))
    np.testing.assert_array_equal(fit.stan_variable("m"), target)
    np.testing.assert_array_equal(fit.stan_variable("a"), target)


def test_optimize(models, tmp_path):
    model, _ = models
    events = []
    output = model.optimize(
        data={"N": 3, "y": [1.0, 1.0, 1.0]}, seed=2, threads=2, progress=events.append
    )
    assert isinstance(output, StanOptimization)
    assert output["par"]["mu"] == pytest.approx(0.75, abs=1e-5)
    assert np.isfinite(output["value"])
    assert events[-1].phase == "done" and events[-1].total is None
    assert output.to_xarray().mu.ndim == 0
    path = output.to_netcdf(tmp_path / "optimization.nc")
    restored = load_fit(path)
    assert isinstance(restored, StanOptimization)
    np.testing.assert_array_equal(restored.to_numpy(), output.to_numpy())
    assert restored.metadata == output.metadata


def test_arviz_native_file(models, tmp_path):
    import arviz as az
    import xarray as xr

    model, _ = models
    fit = model.sampling(
        data={"N": 3, "y": [0.1, 0.2, 0.3]}, chains=2, iter=80, warmup=40, n_jobs=2, seed=18
    )
    tree = fit.to_datatree(
        log_likelihood={"y": "log_lik"},
        observed_data="y",
        dims={"y": ["observation"]},
        save_warmup=True,
    )
    path = tmp_path / "native-fit.nc"
    tree.to_netcdf(path, engine="h5netcdf")
    with az.from_netcdf(path, engine="h5netcdf") as restored:
        assert restored.posterior.mu.shape == (2, 40)
        assert restored.log_likelihood.y.shape == (2, 40, 3)
        for group in tree.children:
            xr.testing.assert_equal(restored[group].to_dataset(), tree[group].to_dataset())
        assert not az.summary(restored, var_names=["mu"], kind="stats").empty


def test_density(models):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    bound = model.bind(data, seed=11)
    theta = bound.unconstrain_params({"mu": 0.5})
    lp, gradient, hessian = bound.log_density_hessian(theta)
    assert np.isfinite(lp)
    np.testing.assert_allclose(gradient, [1.0], atol=1e-10)
    np.testing.assert_allclose(hessian, [[-4.0]], atol=1e-6)
    assert bound.constrain_params(theta)["mu"] == pytest.approx(0.5)


@pytest.mark.parametrize("algorithm", ["LBFGS", "BFGS", "Newton"])
def test_optimization_accuracy(models, algorithm):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    bound = model.bind(data, seed=11)
    mode = model.optimize(data, algorithm=algorithm, seed=2, jacobian=True)
    # Stan's default stopping rules use objective/gradient/step tolerances,
    # not an absolute error in every parameter. Test the actual optimum,
    # objective loss and stationarity without changing those defaults.
    estimate = mode.create_inits()["mu"]
    assert estimate == pytest.approx(0.75, abs=5e-4)
    theta = bound.unconstrain_params(mode.create_inits())
    lp, gradient = bound.log_density_gradient(theta)
    optimum = bound.log_prob([0.75])
    assert np.isfinite(mode.lp)
    assert lp == pytest.approx(optimum, abs=5e-7, rel=0)
    np.testing.assert_allclose(gradient, [0.0], atol=2e-3, rtol=0)


def test_generated_quantities(models):
    model, _ = models
    mode = model.optimize({"N": 3, "y": [1.0, 1.0, 1.0]}, seed=2, jacobian=True)
    gq = model.generate_quantities(previous_fit=mode, seed=1)
    assert gq.stan_variable("log_lik").shape == (1, 3)
    mu = mode.stan_variable("mu")
    np.testing.assert_allclose(gq.stan_variable("mu"), [mu], atol=1e-12, rtol=0)
    expected = -0.5 * (1.0 - mu) ** 2 - 0.5 * np.log(2 * np.pi)
    np.testing.assert_allclose(gq.stan_variable("log_lik"), [[expected] * 3], atol=1e-10)


def test_laplace(models):
    model, _ = models
    mode = model.optimize({"N": 3, "y": [1.0, 1.0, 1.0]}, seed=2, jacobian=True)
    approx = model.laplace_sample(mode=mode, draws=100, seed=13)
    assert approx.draws().shape == (100, 1, 6)
    assert np.isfinite(approx.draws()).all()
    assert abs(approx.stan_variable("mu").mean() - 0.75) < 0.25


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_native_advi(models, algorithm):
    model, _ = models
    events = []
    fit = model.vi(
        {"N": 3, "y": [1.0, 1.0, 1.0]},
        algorithm=algorithm,
        iter=1000,
        draws=50,
        seed=11,
        threads=2,
        progress=events.append,
    )
    assert isinstance(fit, StanVariational)
    assert events[-1].saved == 51 and events[-1].phase == "done"
    assert fit.draws().shape == (50, 1, 7)
    assert np.isfinite(fit.stan_variable("mu")).all()
    assert fit.to_datatree().posterior.mu.shape == (50,)


def test_native_pathfinder(models):
    model, _ = models
    fit = model.pathfinder(
        {"N": 3, "y": [1.0, 1.0, 1.0]}, num_draws=60, num_elbo_draws=10, seed=31, inits={"mu": -1.5}
    )
    assert fit.draws().shape == (60, 1, 7)
    assert np.isfinite(fit.stan_variable("mu")).all()


def test_external_header_bundle(tmp_path):
    source = tmp_path / "model.stan"
    functions = tmp_path / "functions.stan"
    functions.write_text(
        "real scale_square(real x);\nreal f(real x) { return scale_square(x); }", encoding="utf-8"
    )
    source.write_text(
        "functions {\n#include functions.stan\n}\nparameters { real x; }\nmodel { target += -f(x); }",
        encoding="utf-8",
    )
    helper = tmp_path / "factor.hpp"
    helper.write_text("#pragma once\nconstexpr double factor = 2.;\n", encoding="utf-8")
    header = tmp_path / "functions.hpp"
    header.write_text(
        '#include "factor.hpp"\nnamespace pystan_model_namespace {\ntemplate<typename T> auto scale_square(const T& x, std::ostream*) { return factor*x*x; }\n}',
        encoding="utf-8",
    )
    model = StanModel(file=source, user_header=header, build_jobs=2)
    lp, grad, hess = model.bind().log_density_hessian([0.5])
    assert lp == pytest.approx(-0.5)
    np.testing.assert_allclose(grad, [-2.0])
    np.testing.assert_allclose(hess, [[-4.0]], atol=1e-6)
    bundle = model.save(tmp_path / "saved.zip")
    for file in (source, functions, helper, header):
        file.unlink()
    loaded = StanModel.load(bundle, build_jobs=2)
    assert loaded.library_path == model.library_path
    assert loaded.bind().log_prob([0.5]) == lp


def test_threaded_reduce_sum():
    model = StanModel(
        model_code="""
functions {
  real partial_sum(array[] real ys, int start, int end, real mu) {
    return normal_lpdf(ys | mu, 1);
  }
}
data { int<lower=1> N; array[N] real y; }
parameters { real mu; }
model { mu ~ normal(0, 1); target += reduce_sum(partial_sum, y, 1, mu); }
""",
        build_jobs=2,
    )
    data = {"N": 256, "y": np.linspace(-1, 1, 256)}
    events, batches = [], []
    fit = model.sample(
        data,
        chains=2,
        parallel_chains=2,
        threads_per_chain=2,
        iter_warmup=20,
        iter_sampling=15,
        thin=3,
        seed=3,
        progress=events.append,
        on_draws=batches.append,
    )
    assert np.isfinite(fit.draws()).all()
    assert fit.draws().shape == (5, 2, 8)
    for i, chain in enumerate(fit.chain_ids):
        np.testing.assert_array_equal(
            np.concatenate([b.values for b in batches if b.chain_id == chain]), fit.draws()[:, i, :]
        )
        assert any(e.chain_id == chain and e.completed == 35 for e in events)


def test_density_scalar_and_batch(models):
    model, _ = models
    bound = model.bind({"N": 3, "y": [1.0, 2.0, 3.0]})
    theta = np.array([0.25])
    for propto in [False, True]:
        for jacobian in [False, True]:
            kw = dict(propto=propto, jacobian=jacobian)
            lp, grad = bound.log_density_gradient(theta, **kw)
            assert bound.log_prob(theta, **kw) == pytest.approx(lp)
            out = np.empty_like(theta)
            assert bound.log_density_gradient(theta, out=out, **kw) == pytest.approx(lp)
            np.testing.assert_allclose(out, grad)
            lps, grads = bound.log_density_gradient_batch(np.tile(theta, (3, 1)), **kw)
            np.testing.assert_allclose(lps, lp)
            np.testing.assert_allclose(grads, np.tile(grad, (3, 1)))
            np.testing.assert_allclose(bound.log_prob_batch(np.tile(theta, (3, 1)), **kw), lp)


def test_autodiff_curvature(tmp_path):
    # Full mixed derivative, cross terms and nonlinear positive transform.
    # The second-order build is deliberately separate from first-order models.
    model = StanModel(
        model_code="""
parameters { real x; real<lower=0> y; }
model { target += -0.5 * (x*x + y*y + x*y); }
""",
        derivatives="second",
        build_jobs=2,
    )
    b = model.bind()
    parallel = model.bind(batch_workers=2)
    assert b.derivative_order == 2
    assert b.hessian_method == "autodiff"
    theta = np.array([0.3, -0.1])
    y = np.exp(theta[1])
    expected = np.array([[-1.0, -0.5 * y], [-0.5 * y, -2 * y * y - 0.5 * theta[0] * y]])
    for jacobian in [False, True]:
        kw = dict(jacobian=jacobian)
        lp, g, h = b.log_density_hessian(theta, **kw)
        assert lp == pytest.approx(b.log_prob(theta, **kw))
        np.testing.assert_allclose(h, expected, rtol=1e-10, atol=1e-10)
        _, _, numerical = b.log_density_hessian(theta, method="numerical", **kw)
        np.testing.assert_allclose(h, numerical, atol=1e-7)
        v = np.array([1.2, -0.7])
        lp2, hv = b.hessian_vector_product(theta, v, **kw)
        assert lp2 == pytest.approx(lp)
        np.testing.assert_allclose(hv, expected @ v, atol=1e-10)
        np.testing.assert_allclose(b.hessian_columns(theta, [1], **kw), expected[:, [1]])
        np.testing.assert_allclose(b.hessian_diagonal(theta, **kw), np.diag(expected))
        np.testing.assert_allclose(b.hessian_block(theta, [1, 0], **kw), expected[::-1, ::-1])
        lp_parallel, g_parallel, h_parallel = parallel.log_density_hessian(theta, **kw)
        assert lp_parallel == pytest.approx(lp)
        np.testing.assert_allclose(g_parallel, g)
        np.testing.assert_allclose(h_parallel, expected, rtol=1e-10, atol=1e-10)
        directions = np.array([v, [0.0, 0.0], -v, [1.0, 0.0], [0.0, 1.0]])
        for method in ("numerical", "autodiff"):
            lps, products = parallel.hessian_vector_products(theta, directions, method=method, **kw)
            np.testing.assert_allclose(lps, lp)
            np.testing.assert_allclose(products, directions @ expected.T, atol=1e-7)
            indices = [1, 0, 1]
            np.testing.assert_allclose(
                parallel.hessian_columns(theta, indices, method=method, **kw),
                expected[:, indices],
                atol=1e-7,
            )
            np.testing.assert_allclose(
                parallel.hessian_block(theta, indices, method=method, **kw),
                expected[np.ix_(indices, indices)],
                atol=1e-7,
            )
            np.testing.assert_allclose(
                parallel.hessian_diagonal(theta, method=method, **kw), np.diag(expected), atol=1e-7
            )
    bundle = model.save(tmp_path / "second.zip")
    assert StanModel.load(bundle, build_jobs=2).bind().derivative_order == 2


def test_autodiff_normal_id_glm():
    # Regression: Windows CRT and Stan AD overloads collide when compiling
    # normal_id_glm with fvar<var>. Use the GLM explicitly, not a scalar proxy.
    code = """
data { int<lower=1> N; int<lower=1> K; matrix[N,K] X; vector[N] y; }
parameters { vector[K] beta; }
model { target += normal_id_glm_lpdf(y | X, 0, beta, 1); beta ~ normal(0, 2); }
"""
    model = StanModel(model_code=code, derivatives="second", services="lazy", build_jobs=2)
    X = np.array([[1.0, 2.0], [-0.5, 1.0], [2.0, 0.3]])
    y = np.array([0.3, -1.2, 0.5])
    theta = np.array([0.2, -0.3])
    direction = np.array([1.2, -0.7])
    bound = model.bind(dict(N=3, K=2, X=X, y=y))
    residual = y - X @ theta
    expected_h = -X.T @ X - np.eye(2) / 4
    expected_g = X.T @ residual - theta / 4
    expected_lp = -0.5 * (residual @ residual + theta @ theta / 4)
    expected_lp -= 2.5 * np.log(2 * np.pi) + 2 * np.log(2)
    for propto in (True, False):
        kwargs = dict(propto=propto, method="autodiff")
        lp, grad, hess = bound.log_density_hessian(theta, **kwargs)
        assert lp == pytest.approx(bound.log_prob(theta, propto=propto))
        if not propto:
            assert lp == pytest.approx(expected_lp)
        np.testing.assert_allclose(grad, expected_g, atol=1e-10)
        np.testing.assert_allclose(hess, expected_h, atol=1e-10)
        lp_hvp, hvp = bound.hessian_vector_product(theta, direction, **kwargs)
        assert lp_hvp == pytest.approx(lp)
        np.testing.assert_allclose(hvp, expected_h @ direction, atol=1e-10)


def test_native_filtered_output(models):
    model, _ = models
    kw = dict(
        data={"N": 3, "y": [0.2, 0.4, -0.3]}, chains=1, iter_warmup=20, iter_sampling=8, seed=4
    )
    full = model.sample(**kw)
    filtered = model.sample(**kw, output_vars=["mu"])
    assert "log_lik" not in filtered.model_pars
    np.testing.assert_array_equal(filtered.draws(), full.draws()[:, :, :8])
    recovered = model.generate_quantities(previous_fit=filtered, seed=8)
    np.testing.assert_array_equal(recovered.variable("mu"), filtered.variable("mu"))


def test_lazy_native_services():
    # A unique source and profile let CI verify the density -> NUTS transition
    # without replacing the initial library or recompiling its model object.
    model = StanModel(
        model_code=NORMAL.replace("normal(0, 1)", "normal(0, 1.25)"), services="lazy", build_jobs=2
    )
    initial_library = model.library_path
    obj = initial_library.parent / ("model.obj" if os.name == "nt" else "model.o")
    stamp = obj.stat().st_mtime_ns
    assert model.build_info["service_variant"] == "density"
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    bound = model.bind(data, seed=2)
    before = bound.log_prob([0.5], propto=False)
    assert model.build_info["service_builds"] == {}
    fit = model.sample(data, chains=1, iter_warmup=10, iter_sampling=10, seed=5)
    assert fit.draws().shape[0] == 10
    assert model.build_info["service_builds"]["nuts"]["model_object_present"]
    assert model.library_path == initial_library
    assert obj.stat().st_mtime_ns == stamp
    assert bound.log_prob([0.5], propto=False) == before
    result = model.optimize(data, seed=3)
    assert np.isfinite(result.lp)
    assert set(model.build_info["service_builds"]) == {"nuts", "optimize"}
    assert obj.stat().st_mtime_ns == stamp


def test_lto_native_density_and_sampling():
    code = "parameters { real x; } model { x ~ normal(0, 1.7); }"
    standard = StanModel(model_code=code, services="nuts", build_jobs=2, lto=False)
    optimized = StanModel(model_code=code, services="nuts", build_jobs=2, lto=True)
    assert standard.library_path != optimized.library_path
    assert optimized.build_info["lto"]
    a, b = standard.bind(seed=2), optimized.bind(seed=2)
    for q in (-2.0, 0.0, 0.3, 5.0):
        for propto in (True, False):
            lp, grad = a.log_density_gradient([q], propto=propto)
            actual_lp, actual_grad = b.log_density_gradient([q], propto=propto)
            assert actual_lp == pytest.approx(lp, rel=1e-12, abs=1e-12)
            np.testing.assert_allclose(actual_grad, grad, rtol=1e-12, atol=1e-12)
    fit = optimized.sample(chains=1, iter_warmup=20, iter_sampling=20, seed=3)
    assert np.isfinite(fit.draws()).all()
    assert optimized.build_info["service_builds"] == {}


def test_default_nuts_and_deferred_optimization(monkeypatch):
    monkeypatch.delenv("PYSTAN_SERVICES", raising=False)
    model = StanModel(model_code=NORMAL, build_jobs=2)
    assert model.build_info["service_variant"] == "nuts"
    data = {"N": 2, "y": [0.1, 0.3]}
    bound = model.bind(data)
    lp = bound.log_prob([0.0])
    fit = model.sample(data, chains=1, iter_warmup=20, iter_sampling=20, seed=13)
    assert np.isfinite(fit.draws()).all()
    assert model.build_info["service_builds"] == {}
    obj = model.library_path.parent / ("model.obj" if os.name == "nt" else "model.o")
    stamp = obj.stat().st_mtime_ns
    result = model.optimize(data, seed=13)
    info = model.build_info["service_builds"]["optimize"]
    assert info["model_object_present"]
    if info["model_cache_hit"]:
        assert info["model_object_reused"] is None
        assert info["native_tasks"] == []
        assert info["native_command_seconds"] == 0.0
    else:
        assert info["model_object_reused"] is True
    assert obj.stat().st_mtime_ns == stamp
    assert bound.log_prob([0.0]) == lp
    assert result is not None


@pytest.mark.parametrize("workload", ["scalar", "vector", "matrix", "threaded"])
def test_paired_benchmark_models(workload):
    from benchmarks import paired

    model = StanModel(model_code=paired.model_code(workload), services="lazy", build_jobs=2)
    data, theta, direction = paired.make_data(20, 3, 3, workload)
    paired.check_density(model.bind(data, seed=42), data, theta, direction, curvature=False)


def test_parallel_native_density_batches(models):
    model, _ = models
    data = {"N": 5, "y": [0.1, 0.3, -0.5, 0.0, 0.8]}
    serial = model.bind(data, seed=13)
    parallel = model.bind(data, seed=13, batch_workers=3)
    theta = np.linspace(-2, 2, 29).reshape(-1, 1)
    for propto in (True, False):
        kw = {"propto": propto, "jacobian": True}
        np.testing.assert_array_equal(
            parallel.log_prob_batch(theta, **kw), serial.log_prob_batch(theta, **kw)
        )
        lp, grad = parallel.log_density_gradient_batch(theta, **kw)
        ref_lp, ref_grad = serial.log_density_gradient_batch(theta, **kw)
        np.testing.assert_array_equal(lp, ref_lp)
        np.testing.assert_array_equal(grad, ref_grad)


@pytest.mark.parametrize("workload", ["matrix", "nonlinear"])
def test_specialized_exact_curvature(workload):
    from benchmarks import paired

    models = {
        name: StanModel(
            **paired.curvature_model_options(workload, name),
            derivatives="second",
            services="lazy",
            build_jobs=2,
        )
        for name in ("original", "compressed", "analytic")
    }
    # Tall and square designs, including a rank-deficient tall design. No
    # inverse of R is required; the original parameters are not transformed.
    for n, rank_deficient in [(20, False), (3, False), (20, True)]:
        data, theta, direction = paired.make_data(n, 3, 3, workload)
        if rank_deficient:
            data["X"][:, 2] = data["X"][:, 0]
        directions = paired.curvature_directions(theta, direction)
        for name, model in models.items():
            bound = model.bind(data, seed=42, batch_workers=2 if name == "original" else 1)
            paired.check_density(
                bound, data, theta, direction, curvature=True, nonlinear=workload == "nonlinear"
            )
            paired.check_curvature(
                bound, data, theta, directions, nonlinear=workload == "nonlinear"
            )


def test_analytic_glm_nonlinear_chain_rule():
    from benchmarks import paired

    options = paired.curvature_model_options("matrix", "analytic")
    # Deliberately pass a nonlinear expression to the external function. Both
    # the value and tangent operands must propagate their adjoints correctly.
    options["model_code"] = options["model_code"].replace(
        "gaussian_unit_loglik(beta, X, y)", "gaussian_unit_loglik(exp(beta), X, y)"
    )
    model = StanModel(**options, derivatives="second", services="lazy", build_jobs=2)
    data, theta, direction = paired.make_data(12, 3, 3, "matrix")
    X, y = data["X"], data["y"]
    bound = model.bind(data)
    for q in theta:
        b = np.exp(q)
        g_b = X.T @ (y - X @ b)
        expected_g = b * g_b - q / 4
        expected_h = -(b[:, None] * (X.T @ X)) * b[None, :] + np.diag(b * g_b - 0.25)
        _, grad, hess = bound.log_density_hessian(q, method="autodiff")
        np.testing.assert_allclose(grad, expected_g, atol=1e-10)
        np.testing.assert_allclose(hess, expected_h, atol=1e-10)
        _, hv = bound.hessian_vector_product(q, direction, method="autodiff")
        np.testing.assert_allclose(hv, expected_h @ direction, atol=1e-10)


def test_sampling_profile(models):
    model, _ = models
    kw = dict(
        data={"N": 4, "y": [0.2, 0.4, -0.3, 0.1]},
        chains=1,
        iter_warmup=25,
        iter_sampling=30,
        thin=3,
        seed=613,
    )
    baseline = model.sample(**kw)
    fit = model.sample(**kw, profile=True)
    np.testing.assert_array_equal(fit.draws(), baseline.draws())
    report = fit.sampling_profile
    chain = report["chains"][1]
    assert all(value >= 0 for value in chain.values())
    assert chain["service_seconds"] >= chain["storage_seconds"]
    assert chain["warmup_seconds"] > 0 and chain["sampling_seconds"] > 0


@pytest.mark.parametrize("tp,gq", [(False, False), (True, False), (False, True), (True, True)])
def test_skip_output_blocks(tp, gq):
    model = StanModel(
        model_code="""
parameters { real x; }
transformed parameters { real twice = 2*x; }
model { x ~ normal(0, 1); }
generated quantities { real triple = 3*x; }
"""
    )
    kw = dict(chains=1, iter_warmup=20, iter_sampling=20, seed=92, inits=0)
    full = model.sample(**kw)
    fit = model.sample(**kw, save_transformed=tp, save_generated=gq, profile=True)
    assert set(fit.model_pars) == {"x"} | ({"twice"} if tp else set()) | (
        {"triple"} if gq else set()
    )
    np.testing.assert_array_equal(fit["x"], full["x"])
    for name in fit.model_pars:
        np.testing.assert_array_equal(fit[name], full[name])
    assert fit.sampling_profile["chains"][1]["forward_calls"] > 0
    assert fit.sampling_profile["chains"][1]["output_calls"] > 0
    restored = model.generate_quantities(previous_fit=fit, seed=1)
    np.testing.assert_allclose(restored["triple"], 3 * fit["x"])


def test_skip_generated_execution():
    model = StanModel(
        model_code="""
parameters { real x; }
model { x ~ normal(0, 1); }
generated quantities { real y = 0; reject("must not run"); }
"""
    )
    fit = model.sample(
        chains=1, iter_warmup=0, iter_sampling=3, inits=0, seed=2, save_generated=False
    )
    assert set(fit.model_pars) == {"x"}
    assert "must not run" not in " ".join(fit.messages)


@pytest.mark.parametrize("metric", ["diag_e", "unit_e", "dense_e"])
@pytest.mark.parametrize("warmup", [0, 60])
def test_native_metric(metric, warmup):
    model = StanModel(
        model_code="""
parameters { vector[2] x; }
model { x[1] ~ normal(0, 1); x[2] ~ normal(0.9*x[1], 0.3); }
"""
    )
    fit = model.sample(
        chains=2, iter_warmup=warmup, iter_sampling=25, metric=metric, seed=18, inits=0
    )
    assert fit["x"].shape == (25, 2, 2)
    assert np.isfinite(fit.draws()).all()
    if metric != "diag_e":
        assert model.build_info["service_builds"]["nuts_" + metric.split("_")[0]]
    if warmup:
        assert all("Step size = " in s for s in fit.get_adaptation_info())


@pytest.mark.parametrize(
    "metric,inv",
    [("diag_e", [1.25, 0.3]), ("dense_e", [[1.25, 0.1], [0.1, 0.3]]), ("unit_e", None)],
)
def test_reuse_native_tuning(metric, inv):
    model = StanModel(model_code="parameters { vector[2] x; } model { x ~ normal(0, 1); }")
    kw = dict(
        chains=2,
        iter_warmup=60,
        iter_sampling=25,
        metric=metric,
        inverse_metric=inv,
        step_size=[0.1, 0.2],
        inits=0,
        seed=19,
    )
    fit = model.sample(**kw)
    assert np.isfinite(fit.inverse_metric).all() and (fit.step_size > 0).all()
    repeated = model.sample(
        chains=2,
        iter_warmup=0,
        iter_sampling=5,
        tuning=fit.tuning,
        inits=fit.last_position,
        seed=20,
    )
    np.testing.assert_array_equal(repeated.inverse_metric, fit.inverse_metric)
    np.testing.assert_array_equal(repeated.step_size, fit.step_size)
    np.testing.assert_allclose(
        repeated.draws()[:, :, repeated.column_names.index("stepsize__")],
        np.broadcast_to(fit.step_size[None, :], (5, 2)),
    )


@pytest.mark.parametrize("method", ["hessian", "pathfinder"])
def test_native_approximate_initialization(models, method):
    model, _ = models
    fit = model.sample(
        {"N": 3, "y": [0.1, 0.2, 0.3]},
        chains=2,
        iter_warmup=60,
        iter_sampling=20,
        metric="diag_e",
        seed=734,
        initialization=method,
        profile=True,
    )
    assert fit.initialization_info["method"] == method
    assert fit.initialization_info["seconds"] >= 0
    assert fit["mu"].shape == (20, 2)
    assert np.isfinite(fit.draws()).all()
    assert fit.tuning.inverse_metric.shape == (2, 1)


def test_background_native_inference(models):
    """The actual Stan model runs through the same asynchronous job as the dashboard."""
    import asyncio

    from pystan._notebook import _Job, _restart_options

    model, _ = models
    data = {"N": 4, "y": [0.2, 0.4, -0.3, 0.1]}
    options = dict(chains=2, iter_warmup=100, iter_sampling=20, parallel_chains=2, seed=318)

    async def run():
        job = _Job(asyncio.get_running_loop(), model.sample, data, options, "mu", 5)
        fit = await job.wait()
        synchronous = model.sample(data, **options)
        np.testing.assert_array_equal(fit.draws(), synchronous.draws())
        events, tails, missing = job.snapshot()
        assert not missing
        for index, chain in enumerate(fit.chain_ids):
            assert events[chain].phase == "done"
            np.testing.assert_array_equal([v for _, v in tails[chain]], fit["mu"][-5:, index])
        restart = _Job(
            asyncio.get_running_loop(),
            model.sample,
            data,
            _restart_options(fit, options, 10),
            None,
            5,
        )
        second = await restart.wait()
        assert second.num_draws_sampling == 10 and second.num_draws_warmup == 0
        np.testing.assert_array_equal(second.inverse_metric, fit.inverse_metric)

    asyncio.run(run())


@pytest.mark.parametrize("algorithm", ["LBFGS", "BFGS", "Newton"])
def test_native_optimizer_history(models, algorithm):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(data=data, algorithm=algorithm, seed=11, jacobian=True, iter=30)
    fit = model.optimize(**kwargs, save_history=True)
    plain = model.optimize(**kwargs)
    assert 2 <= len(fit.history_array) <= 31
    np.testing.assert_array_equal(fit.history_array[-1], fit.to_numpy())
    np.testing.assert_array_equal(fit.to_numpy(), plain.to_numpy())
    assert fit.history.mu.isel(iteration=-1).item() == fit.variable("mu")
    assert fit.history.lp__.isel(iteration=-1).item() == fit.lp


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_native_advi_history(models, algorithm):
    model, _ = models
    kwargs = dict(
        data={"N": 3, "y": [1.0, 1.0, 1.0]},
        algorithm=algorithm,
        iter=60,
        eval_elbo=10,
        adapt_engaged=False,
        draws=10,
        seed=11,
    )
    fit = model.vi(**kwargs)
    plain = model.vi(**kwargs, save_history=False)
    assert 1 <= len(fit.history_array) <= 6
    np.testing.assert_array_equal(
        fit.history.iteration, np.arange(1, len(fit.history_array) + 1) * 10
    )
    assert np.isfinite(fit.history.elbo).all()
    np.testing.assert_array_equal(fit.draws(), plain.draws())


@pytest.mark.native
def test_native_structured_histories(models):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(num_draws=60, num_elbo_draws=10, seed=31, inits={"mu": -1.5})
    fit = model.pathfinder(data, save_history=True, **kwargs)
    plain = model.pathfinder(data, save_history=False, **kwargs)
    np.testing.assert_array_equal(fit.draws(), plain.draws())
    assert fit.history.iteration[0] == 0
    assert fit.history.sizes["record"] >= 2
    assert np.isfinite(fit.history.center.values[1:]).any()
    kwargs = dict(mode={"mu": 0.5}, draws=20, seed=42, jacobian=True)
    laplace = model.laplace_sample(data, save_history=True, **kwargs)
    plain = model.laplace_sample(data, save_history=False, **kwargs)
    np.testing.assert_array_equal(laplace.draws(), plain.draws())
    assert laplace.history.hessian.shape == (1, 1)
    assert laplace.history.hessian.item() < 0
    assert laplace.history.mode.item() == 0.5


@pytest.mark.native
def test_native_independent_restarts(models):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(runs=2, seed=12, inits=[{"mu": -1.5}, {"mu": 3.0}], save_history=True)
    runs = model.optimize_restarts(data, parallel_runs=2, **kwargs)
    serial = model.optimize_restarts(data, parallel_runs=1, **kwargs)
    assert runs.seeds == serial.seeds
    for i in runs:
        np.testing.assert_array_equal(runs[i].to_numpy(), serial[i].to_numpy())
        assert runs[i].converged
        assert runs[i].variable("mu") == pytest.approx(0.75, abs=1e-4)
    assert runs.best.converged
    vi = model.vi_restarts(data, runs=2, parallel_runs=2, seed=12, draws=20, iter=1000)
    assert len(vi) == 2 and vi[1].draws().shape == (20, 1, 7)
    with pytest.raises(ValueError, match="no automatic best"):
        _ = vi.best


def test_native_sampling_session_and_disk(models, tmp_path):
    model, _ = models
    data = {"N": 4, "y": [0.2, 0.4, -0.3, 0.1]}
    kwargs = dict(chains=1, iter_warmup=100, iter_sampling=13, thin=3, save_warmup=True, seed=41)
    expected = model.sample(data, **kwargs)
    with model.session(data, **kwargs, draws_path=tmp_path / "draws.npy") as run:
        assert run.advance(7).boundaries == 7
        assert run.advance(97).boundaries == 104
        actual = run.finish()
    np.testing.assert_array_equal(actual.draws(inc_warmup=True), expected.draws(inc_warmup=True))
    np.testing.assert_array_equal(actual.inverse_metric, expected.inverse_metric)
    np.testing.assert_array_equal(actual.step_size, expected.step_size)


@pytest.mark.parametrize("method", ["optimize", "vi"])
def test_native_service_session(models, method):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(iter=50, seed=42, save_history=True)
    if method == "vi":
        kwargs.update(eval_elbo=10, draws=15, adapt_engaged=False)
    expected = getattr(model, method)(data, **kwargs)
    with model.session(data, method=method, **kwargs) as run:
        if run.status.state == "paused":
            run.advance(1)
        actual = run.finish()
    if method == "optimize":
        np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
        np.testing.assert_array_equal(actual.history_array, expected.history_array)
    else:
        np.testing.assert_array_equal(actual.draws(), expected.draws())
        np.testing.assert_array_equal(
            actual.history_array[:, [0, 2]], expected.history_array[:, [0, 2]]
        )


def test_accepted_initialization(models):
    model, _ = models
    kw = dict(
        data={"N": 2, "y": [0.1, 0.3]},
        chains=2,
        iter_warmup=20,
        iter_sampling=10,
        seed=32,
        inits=[{"mu": -0.5}, {"mu": 0.75}],
    )
    fit = model.sample(**kw)
    assert fit.get_inits() == [{"mu": -0.5}, {"mu": 0.75}]
    np.testing.assert_array_equal(fit.initial_unconstrained, [[-0.5], [0.75]])
    no_init = model.sample(**kw, save_initial=False)
    np.testing.assert_array_equal(fit.draws(), no_init.draws())
    assert no_init.initial_unconstrained is None


@pytest.mark.parametrize("metric", ["diag_e", "unit_e", "dense_e"])
@pytest.mark.parametrize("warmup", [0, 80])
def test_native_static_hmc(models, metric, warmup):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    fit = model.sample(
        data,
        algorithm="static",
        metric=metric,
        int_time=0.8,
        step_size=0.15,
        chains=2,
        iter_warmup=warmup,
        iter_sampling=400,
        seed=310,
        inits=0,
        save_warmup=True,
    )
    assert fit.draws().shape == (400, 2, 9)
    assert np.isfinite(fit.draws()).all()
    assert fit.tuning.metric == metric
    assert (fit.step_size > 0).all()
    assert "treedepth__" not in fit.column_names
    np.testing.assert_array_equal(fit.method_variables()["int_time__"], 0.8)
    # Broad smoke bounds; detailed calibrated checks run independently.
    assert abs(fit.stan_variable("mu").mean() - 0.75) < 0.3
    assert 0.2 < fit.stan_variable("mu").std() < 0.9


def test_native_multipath_pathfinder(models):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    fit = model.pathfinder(
        data,
        num_paths=3,
        num_draws=200,
        num_multi_draws=350,
        num_elbo_draws=25,
        seed=765,
        threads=2,
    )
    assert fit.draws().shape == (350, 1, 7)
    assert np.isfinite(fit.draws()).all()
    assert set(fit.method_variables()["path__"].ravel()).issubset({1, 2, 3})
    assert abs(fit.stan_variable("mu").mean() - 0.75) < 0.2
    assert 0.25 < fit.stan_variable("mu").std() < 0.8
    assert fit.to_datatree().posterior.mu.dims == ("sample",)


def test_multichain_session_equivalence(models):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(
        chains=2, parallel_chains=2, iter_warmup=80, iter_sampling=30, save_warmup=True, seed=71
    )
    expected = model.sample(data, **kwargs)
    with model.session(data, **kwargs) as session:
        assert session.advance(17).boundaries == 17
        assert session.advance(78).boundaries == 95
        actual = session.finish()
    np.testing.assert_array_equal(actual.draws(inc_warmup=True), expected.draws(inc_warmup=True))
    np.testing.assert_array_equal(actual.inverse_metric, expected.inverse_metric)
    np.testing.assert_array_equal(actual.step_size, expected.step_size)


def test_native_disk_histories_and_approximation_batches(models, tmp_path):
    from pystan.compatibility import PartialInference, open_history

    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    options = (
        ("optimize", {"iter": 30, "jacobian": True}),
        ("vi", {"iter": 60, "eval_elbo": 10, "adapt_engaged": False, "draws": 15}),
        ("pathfinder", {"num_draws": 60, "num_elbo_draws": 10, "inits": {"mu": -1.5}}),
        ("laplace_sample", {"draws": 20, "mode": {"mu": 0.75}}),
    )
    for method, kwargs in options:
        run = getattr(model, method)
        expected = run(data, seed=31, save_history=True, **kwargs)
        batches = []
        path = tmp_path / f"{method}.npy"
        callback = {} if method == "optimize" else {"on_draws": batches.append}
        actual = run(
            data, seed=31, history_path=path, on_history=batches.append, **kwargs, **callback
        )
        history = open_history(path)
        np.testing.assert_array_equal(history.values, actual.history_array)
        # ADVI elapsed wall time is not deterministic across runs.
        cols = [0, 2] if method == "vi" else slice(None)
        np.testing.assert_array_equal(
            actual.history_array[:, cols], expected.history_array[:, cols]
        )
        partial = PartialInference(batches)
        np.testing.assert_array_equal(
            next(iter(partial.histories.values())).values, actual.history_array
        )
        if method != "optimize":
            np.testing.assert_array_equal(partial.approximations[1].values, actual.draws()[:, 0])
            np.testing.assert_array_equal(actual.draws(), expected.draws())
        else:
            np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())


def test_native_partial_session_cancel(models, tmp_path):
    from pystan.compatibility import read_partial

    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    journal = tmp_path / "journal"
    with model.session(
        data,
        chains=2,
        parallel_chains=2,
        iter_warmup=40,
        iter_sampling=20,
        save_warmup=True,
        seed=42,
        batch_directory=journal,
    ) as session:
        session.advance(45)
        partial = session.cancel_and_collect()
    assert partial.state == "cancelled"
    recovered = read_partial(journal)
    assert set(recovered.chains) == {1, 2}
    for stream in recovered.chains.values():
        assert stream.num_warmup == 40
        assert stream.num_rows == 45


@pytest.mark.parametrize("resample", [True, False])
def test_native_multipath_histories_and_proposals(models, tmp_path, resample):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(
        num_paths=3,
        num_draws=80,
        num_elbo_draws=10,
        max_lbfgs_iters=100,
        psis_resample=resample,
        num_multi_draws=100 if resample else None,
        seed=765,
        threads=1,
    )
    plain = model.pathfinder(data, **kwargs)
    fit = model.pathfinder(data, history_path=tmp_path / "history.npy", **kwargs)

    # Serial native work should generate identical numerical rows, but allow
    # the asynchronous writer to vary row order across independent paths.
    def sorted_rows(values):
        matrix = values[:, 0, :]
        return matrix[np.lexsort(matrix.T)]

    np.testing.assert_array_equal(sorted_rows(fit.draws()), sorted_rows(plain.draws()))
    assert set(fit.history.path.values) == {1, 2, 3}
    for path in range(1, 4):
        assert fit.history_for_path(path).iteration.values[0] == 0
    assert fit.is_raw_proposals is (not resample)
    if not resample:
        np.testing.assert_array_equal(np.unique(fit.draw_path_ids, return_counts=True)[1], [80] * 3)
        assert np.isfinite(fit.log_importance_ratio).all()
        assert "posterior" not in fit.to_datatree().children
    from pystan.compatibility import open_history

    np.testing.assert_array_equal(open_history(tmp_path / "history.npy").values, fit.history_array)


def test_native_parallel_raw_pathfinder_without_target_density(models):
    model, _ = models
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    fit = model.pathfinder(
        data,
        num_paths=3,
        num_draws=40,
        num_elbo_draws=10,
        max_lbfgs_iters=100,
        psis_resample=False,
        calculate_lp=False,
        save_history=True,
        seed=765,
        threads=2,
    )
    assert fit.draws().shape == (120, 1, 7)
    np.testing.assert_array_equal(np.unique(fit.draw_path_ids, return_counts=True)[1], [40] * 3)
    assert set(fit.history.path.values) == {1, 2, 3}
    assert np.isnan(fit.log_importance_ratio).any()
    assert np.isfinite(fit.stan_variable("mu")).all()


@pytest.mark.parametrize("algorithm", ["LBFGS", "BFGS"])
def test_native_optimizer_evaluation_capture(models, algorithm):
    model = models[0]
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(
        algorithm=algorithm,
        seed=42,
        inits={"mu": -3.0},
        init_alpha=10.0,
        save_history=True,
        jacobian=True,
    )
    baseline = model.optimize(data, **kwargs)
    fit = model.optimize(data, **kwargs, save_evaluations=True)
    np.testing.assert_array_equal(fit.optimized_params_np, baseline.optimized_params_np)
    np.testing.assert_array_equal(fit.history_array, baseline.history_array)
    evaluations = fit.evaluation_history
    ok = evaluations.status.values == 0
    assert np.any(~evaluations.accepted.values)
    np.testing.assert_allclose(
        evaluations.gradient.values[ok, 0],
        3 - 4 * evaluations.position.values[ok, 0],
        rtol=1e-12,
        atol=1e-12,
    )
    assert evaluations.position.values[evaluations.accepted.values][-1, 0] == fit["mu"]
    assert not fit.trace_truncated


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_native_advi_state_capture(models, algorithm):
    model = models[0]
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(
        algorithm=algorithm,
        seed=33,
        inits={"mu": 0.0},
        adapt_engaged=False,
        eta=0.1,
        iter=17,
        eval_elbo=100,
        draws=10,
    )
    baseline = model.vi(data, **kwargs)
    fit = model.vi(data, **kwargs, save_state=True, state_stride=5)
    np.testing.assert_array_equal(fit.draws(), baseline.draws())
    assert fit.state_history.iteration.values.tolist() == [0, 5, 10, 15, 17]
    np.testing.assert_allclose(fit.state_history["mean"][-1, 0], fit.variational_mean["mu"])
    assert np.isfinite(fit.state_covariance()).all()
    assert fit.state_covariance()[0, 0] > 0


def test_native_newton_evaluations(models):
    model = models[0]
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(algorithm="Newton", seed=42, inits={"mu": -3.0}, jacobian=True, save_history=True)
    plain = model.optimize(data, **kwargs)
    fit = model.optimize(data, **kwargs, save_evaluations=True)
    np.testing.assert_array_equal(fit.optimized_params_np, plain.optimized_params_np)
    np.testing.assert_array_equal(fit.history_array, plain.history_array)
    ds = fit.evaluation_history
    ok = ds.status.values == 0
    np.testing.assert_allclose(ds.gradient.values[ok, 0], 3 - 4 * ds.position.values[ok, 0])
    np.testing.assert_allclose(ds.position.values[ds.accepted.values][-1, 0], fit["mu"])


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_native_advi_eta_history(models, algorithm):
    model = models[0]
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(
        algorithm=algorithm,
        seed=42,
        inits={"mu": 0.0},
        adapt_iter=50,
        iter=20,
        eval_elbo=10,
        draws=10,
        save_state=True,
    )
    plain = model.vi(data, **kwargs)
    fit = model.vi(data, **kwargs, save_eta_history=True)
    np.testing.assert_array_equal(fit.draws(), plain.draws())
    np.testing.assert_array_equal(fit.trace_array, plain.trace_array)
    eta = fit.eta_adaptation
    assert 1 <= eta.sizes["eta_trial"] <= 5
    assert eta.selected.sum().item() == 1
    assert eta.selected_eta.item() == fit.state_history.eta[0].item()


@pytest.mark.parametrize("paths", [1, 3])
def test_native_pathfinder_approximation_history(models, paths):
    model = models[0]
    data = {"N": 3, "y": [1.0, 1.0, 1.0]}
    kwargs = dict(
        num_paths=paths, num_draws=80, num_elbo_draws=10, max_lbfgs_iters=100, seed=765, threads=1
    )
    plain = model.pathfinder(data, **kwargs)
    fit = model.pathfinder(data, **kwargs, save_matrices=True)

    def sorted_rows(values):
        matrix = values[:, 0, :]
        return matrix[np.lexsort(matrix.T)]

    np.testing.assert_array_equal(sorted_rows(fit.draws()), sorted_rows(plain.draws()))
    for p in np.unique(fit.approximation_history.path):
        ds = fit.approximation_for_path(p)
        assert ds.iteration.values[0] == 0
        assert np.isfinite(ds.elbo).any()
        assert np.any(ds.became_best.values == 1)
    valid = np.flatnonzero(np.isfinite(fit.approximation_history["rank"]))
    assert len(valid) and fit.approximation_covariance(valid[-1])[0, 0] > 0


@pytest.mark.parametrize("algorithm", ["LBFGS", "BFGS"])
@pytest.mark.parametrize("split", [0, 7])
def test_native_explicit_optimizer_checkpoint(tmp_path, algorithm, split):
    """Use a curved target and a tiny L-BFGS buffer to exercise buffer wrap."""
    code = """parameters { vector[2] x; }
    model { target += -square(1-x[1])-100*square(x[2]-square(x[1])); }"""
    model = StanModel(model_code=code, build_jobs=2, services="optimize")
    initial = {"x": [-1.2, 1.0]}
    options = dict(
        algorithm=algorithm,
        seed=42,
        history_size=3,
        tol_obj=0,
        tol_grad=0,
        tol_param=0,
        tol_rel_obj=0,
        tol_rel_grad=0,
    )
    with model.optimizer(initial=initial, **options) as continuous:
        continuous.advance(12)
        expected = continuous.state
        checkpoint = continuous._native.checkpoint()
        fit = continuous.result()
    with model.optimizer(initial=initial, **options) as part:
        if split:
            part.advance(split)
        saved = part._native.checkpoint()
        path = part.save(tmp_path / "state.zip")
    with model.load_checkpoint(path) as restored:
        assert restored._native.checkpoint() == saved
        restored.advance(12 - split)
        assert restored._native.checkpoint() == checkpoint
        np.testing.assert_array_equal(restored.state.position, expected.position)
        np.testing.assert_array_equal(restored.state.gradient, expected.gradient)
        assert restored.state.evaluations == expected.evaluations
        assert restored.state.lp == expected.lp
    ordinary = model.optimize(inits=initial, iter=12, **options)
    np.testing.assert_array_equal(ordinary["x"], fit["x"])


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
@pytest.mark.parametrize("adapt", [False, True])
def test_native_explicit_advi_checkpoint(models, tmp_path, algorithm, adapt):
    model = models[0]
    data = {"N": 3, "y": [0.2, 0.4, -0.3]}
    options = dict(
        initial={"mu": 0.0},
        seed=42,
        algorithm=algorithm,
        eta=0.1,
        adapt_engaged=adapt,
        adapt_iter=50,
        eval_elbo=5,
        grad_samples=2,
        elbo_samples=20,
    )
    with model.variational_session(data, **options) as baseline:
        baseline.advance(20)
        state = baseline._native.checkpoint()
        fit = baseline.result(draws=12, seed=3)
        assert baseline._native.checkpoint() == state
    with model.variational_session(data, **options) as session:
        session.advance(7)
        saved = session._native.checkpoint()
        path = session.save(tmp_path / "vi.zip")
        session.result(draws=2, seed=8)
        assert session._native.checkpoint() == saved
    with model.load_checkpoint(path) as restored:
        assert restored._native.checkpoint() == saved
        restored.advance(13)
        assert restored._native.checkpoint() == state
        np.testing.assert_array_equal(restored.result(draws=12, seed=3).draws(), fit.draws())


@pytest.mark.parametrize("metric", ["diag_e", "unit_e", "dense_e"])
@pytest.mark.parametrize("split", [0, 7])
def test_native_explicit_sampler_checkpoint(tmp_path, metric, split):
    # RNG-generated quantities test the same-stream consumption, not merely
    # equality of the final unconstrained position.
    code = """parameters { vector[2] x; }
    model { x ~ normal(0, 1); }
    generated quantities { real y = normal_rng(x[1], 1); }"""
    model = StanModel(model_code=code, build_jobs=2, services="all")
    inverse = {"diag_e": [0.8, 1.2], "unit_e": None, "dense_e": [[0.8, 0.1], [0.1, 1.2]]}
    options = dict(
        initial={"x": [0.1, -0.2]},
        seed=42,
        metric=metric,
        inverse_metric=inverse[metric],
        stepsize=0.2,
        stepsize_jitter=0.1,
    )
    with model.sampler(**options) as baseline:
        fit = baseline.advance(20)
        expected = baseline._native.checkpoint()
    with model.sampler(**options) as session:
        first = session.advance(split) if split else None
        saved = session._native.checkpoint()
        path = session.save(tmp_path / "nuts.zip")
    with model.load_checkpoint(path) as restored:
        assert restored._native.checkpoint() == saved
        second = restored.advance(20 - split)
        assert restored._native.checkpoint() == expected
        actual = np.concatenate([first.draws(), second.draws()]) if split else second.draws()
        np.testing.assert_array_equal(actual, fit.draws())


@pytest.mark.parametrize("metric", ["diag_e", "unit_e", "dense_e"])
@pytest.mark.parametrize("warmup", [10, 30, 40, 100])
def test_native_adaptive_nuts_checkpoint(tmp_path, metric, warmup):
    """Check every critical window boundary and compare the ordinary service."""
    import xarray as xr

    code = """parameters { vector[2] x; }
    model { x[1] ~ normal(0, 0.5); x[2] ~ normal(0.7*x[1], 2); }
    generated quantities { real y = normal_rng(x[1], 1); }"""
    model = StanModel(model_code=code, build_jobs=2, services="all")
    initial = {"x": [0.1, -0.2]}
    # 10 tests Stan's no-metric-estimation case, 30 the shortened/default
    # schedule, 40 the window boundaries at 10 and 35, and 100 the final
    # stretched window with nominal size larger than the total warmup.
    buffers = (75, 50, 25) if warmup < 40 else (5, 5, 5) if warmup == 40 else (0, 0, 60)
    opts = dict(
        initial=initial,
        seed=42,
        chain_id=3,
        metric=metric,
        stepsize=0.2,
        stepsize_jitter=0.1,
        num_warmup=warmup,
        adapt_init_buffer=buffers[0],
        adapt_term_buffer=buffers[1],
        adapt_window=buffers[2],
    )
    with model.sampler(**opts) as baseline:
        warm = baseline.warmup()
        tuning = baseline.state
        fit = baseline.advance(8)
        state = baseline._native.checkpoint()
    splits = {0, 1, warmup - 1, warmup, warmup + 3}
    if warmup == 40:
        splits.update([5, 9, 10, 11, 34, 35, 36])
    if warmup == 100:
        splits.update([59, 60, 61])
    for split in sorted(splits):
        path = tmp_path / f"state-{split}.zip"
        with model.sampler(**opts) as partial:
            count = min(split, warmup)
            before = partial.warmup(count) if count else None
            posterior1 = partial.advance(split - warmup) if split > warmup else None
            saved = partial._native.checkpoint()
            partial.save(path)
        with model.load_checkpoint(path) as restored:
            assert restored._native.checkpoint() == saved
            after = restored.warmup() if split < warmup else None
            assert restored.state.step_size == tuning.step_size
            np.testing.assert_array_equal(restored.state.inverse_metric, tuning.inverse_metric)
            posterior2 = restored.advance(8 - max(split - warmup, 0))
            assert restored._native.checkpoint() == state
            for name in warm.children:
                pieces = [b[name].to_dataset() for b in (before, after) if b is not None]
                combined = xr.concat(pieces, dim="draw")
                xr.testing.assert_identical(combined, warm[name].to_dataset())
            draws = posterior2.draws()
            if posterior1 is not None:
                draws = np.concatenate([posterior1.draws(), draws], axis=0)
            np.testing.assert_array_equal(draws, fit.draws())
    # Zero init radius avoids RNG consumption by the ordinary service's
    # random initialization. Generated quantities are saved in both runs.
    ordinary = model.sample(
        chains=1,
        chain_ids=[3],
        seed=42,
        inits=initial,
        init_radius=0,
        iter_warmup=warmup,
        iter_sampling=8,
        save_warmup=True,
        metric=metric,
        step_size=0.2,
        control={
            "stepsize_jitter": 0.1,
            "adapt_init_buffer": buffers[0],
            "adapt_term_buffer": buffers[1],
            "adapt_window": buffers[2],
        },
    )
    np.testing.assert_array_equal(ordinary.draws(), fit.draws())
    ordinary_tree = ordinary.to_datatree(log_likelihood=False)
    for name in warm.children:
        for var in warm[name].data_vars:
            np.testing.assert_array_equal(warm[name][var], ordinary_tree[name][var])
    np.testing.assert_array_equal(ordinary.step_size, fit.step_size)
    np.testing.assert_array_equal(ordinary.inverse_metric, fit.inverse_metric)
    if metric == "diag_e" and warmup == 40:
        import subprocess
        import sys

        from pystan._checkpoint import read_checkpoint

        # Reload a real model in a new interpreter, reusing the exact binary.
        output = tmp_path / "cross-process.zip"
        script = """
import sys
from pystan.compatibility import StanModel
model = StanModel(model_code=sys.argv[1], build_jobs=2, services='all')
with model.load_checkpoint(sys.argv[2]) as session:
    session.warmup()
    session.advance(8)
    session.save(sys.argv[3])
"""
        subprocess.run(
            [sys.executable, "-c", script, code, str(tmp_path / "state-9.zip"), str(output)],
            check=True,
        )
        assert read_checkpoint(output)[1] == state


@pytest.mark.parametrize("metric", ["diag_e", "unit_e", "dense_e"])
@pytest.mark.parametrize("warmup", [0, 40])
def test_native_explicit_static_checkpoint(tmp_path, metric, warmup):
    """The actual static leapfrog count survives adaptation and restoration."""
    import xarray as xr

    code = """parameters { vector[2] x; }
    model { x[1] ~ normal(0, 0.5); x[2] ~ normal(0.7*x[1], 2); }
    generated quantities { real y = normal_rng(x[1], 1); }"""
    model = StanModel(model_code=code, build_jobs=2, services="all")
    options = dict(
        algorithm="hmc",
        metric=metric,
        initial={"x": [0.1, -0.2]},
        seed=42,
        chain_id=3,
        stepsize=0.2,
        stepsize_jitter=0.1,
        int_time=0.7,
        num_warmup=warmup,
        adapt_init_buffer=5,
        adapt_term_buffer=5,
        adapt_window=5,
    )
    with model.sampler(**options) as baseline:
        warm = baseline.warmup() if warmup else None
        tuning = baseline.state
        fit = baseline.advance(8)
        state = baseline._native.checkpoint()
    splits = {0, warmup, warmup + 3}
    if warmup:
        splits.update([1, 9, 10, 34, 35, 39])
    for split in sorted(splits):
        with model.sampler(**options) as session:
            count = min(split, warmup)
            before = session.warmup(count) if count else None
            posterior1 = session.advance(split - warmup) if split > warmup else None
            saved = session._native.checkpoint()
            path = session.save(tmp_path / f"static-{split}.zip")
        with model.load_checkpoint(path) as restored:
            assert restored._native.checkpoint() == saved
            after = restored.warmup() if split < warmup else None
            assert restored.state.leapfrog_steps == tuning.leapfrog_steps
            assert restored.state.step_size == tuning.step_size
            np.testing.assert_array_equal(restored.state.inverse_metric, tuning.inverse_metric)
            posterior2 = restored.advance(8 - max(split - warmup, 0))
            assert restored._native.checkpoint() == state
            if warmup:
                for name in warm.children:
                    pieces = [b[name].to_dataset() for b in (before, after) if b is not None]
                    xr.testing.assert_identical(
                        xr.concat(pieces, dim="draw"), warm[name].to_dataset()
                    )
            actual = posterior2.draws()
            if posterior1 is not None:
                actual = np.concatenate([posterior1.draws(), actual])
            np.testing.assert_array_equal(actual, fit.draws())


@pytest.mark.parametrize("jacobian", [False, True])
def test_native_explicit_newton_checkpoint(tmp_path, jacobian):
    code = """parameters { real<lower=0> x; }
    model { target += -square(x-2) - 0.1*pow(x-2,4); }"""
    model = StanModel(model_code=code, build_jobs=2, services="all")
    options = dict(algorithm="Newton", initial={"x": 3.0}, seed=42, jacobian=jacobian)
    with model.optimizer(**options) as baseline:
        baseline.advance(10)
        state = baseline._native.checkpoint()
        fit = baseline.result()
        position = baseline.state.position
        lp, grad = model.bind(seed=42).log_density_gradient(
            position, jacobian=jacobian, propto=True
        )
        np.testing.assert_allclose(baseline.state.lp, lp, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(baseline.state.gradient, grad, rtol=1e-10, atol=1e-10)
    for split in (0, 2):
        with model.optimizer(**options) as session:
            if split:
                session.advance(split)
            path = session.save(tmp_path / f"newton-{split}.zip")
        with model.load_checkpoint(path) as restored:
            restored.advance(10 - split)
            assert restored._native.checkpoint() == state
            np.testing.assert_array_equal(restored.result()["x"], fit["x"])


@pytest.mark.parametrize("algorithm", ["nuts", "hmc"])
def test_native_explicit_sampler_collection(tmp_path, algorithm):
    code = """parameters { vector[2] x; }
    model { x[1] ~ normal(0, 0.5); x[2] ~ normal(0.7*x[1], 2); }
    generated quantities { real y = normal_rng(x[1], 1); }"""
    model = StanModel(model_code=code, build_jobs=2, services="all")
    options = dict(
        algorithm=algorithm,
        chain_ids=[3, 5],
        initials=[{"x": [0.1, -0.2]}, {"x": [0.3, 0.4]}],
        seed=42,
        stepsize=[0.1, 0.2],
        num_warmup=40,
        adapt_init_buffer=5,
        adapt_term_buffer=5,
        adapt_window=5,
    )
    with model.samplers(**options, parallel_chains=1) as baseline:
        baseline.warmup()
        expected = baseline.advance(8)
        state = [s._native.checkpoint() for s in baseline._sessions]
    with model.samplers(**options, parallel_chains=2) as session:
        session.warmup(9)
        path = session.save(tmp_path / "chains.zip")
    with model.load_checkpoint(path) as restored:
        restored.warmup()
        first = restored.advance(3, draws_path=tmp_path / "first.npy")
        second = restored.advance(5, draws_path=tmp_path / "second.npy")
        np.testing.assert_array_equal(
            np.concatenate([first.draws(), second.draws()]), expected.draws()
        )
        assert [s._native.checkpoint() for s in restored._sessions] == state
        assert tuple(restored.chain_ids) == (3, 5)


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
@pytest.mark.parametrize("split", [1, 50, 51])
def test_native_deferred_eta_checkpoint(models, tmp_path, algorithm, split):
    """Deferred adaptation should follow eager Stan adaptation on a finite model."""
    model = models[0]
    data = {"N": 3, "y": [0.2, 0.4, -0.3]}
    options = dict(
        initial={"mu": 0.0},
        seed=42,
        algorithm=algorithm,
        eta=0.1,
        adapt_iter=50,
        eval_elbo=5,
        grad_samples=2,
        elbo_samples=20,
    )
    with model.variational_session(data, **options) as eager:
        eager_eta = eager.state.eta
        eager.advance(20)
        eager_fit = eager.result(draws=12, seed=3)
    with model.variational_session(data, **options, defer_adaptation=True) as baseline:
        baseline.adapt()
        assert baseline.state.eta == eager_eta
        baseline.advance(20)
        expected = baseline._native.checkpoint()
        fit = baseline.result(draws=12, seed=3)
        np.testing.assert_array_equal(fit.draws(), eager_fit.draws())
    with model.variational_session(data, **options, defer_adaptation=True) as session:
        session.adapt(split)
        assert session.state.adapting and session.state.iteration == 0
        saved = session._native.checkpoint()
        path = session.save(tmp_path / "vi-eta.zip")
    with model.load_checkpoint(path) as restored:
        assert restored._native.checkpoint() == saved
        restored.adapt()
        restored.advance(20)
        assert restored._native.checkpoint() == expected
        np.testing.assert_array_equal(restored.result(draws=12, seed=3).draws(), fit.draws())


@pytest.mark.parametrize("dimension", [1, 8])
def test_native_explicit_pathfinder_checkpoint(tmp_path, dimension):
    # Non-quadratic density, and both dense and low-rank Taylor factors.
    code = """data { int<lower=1> K; } parameters { vector[K] x; }
    model { x ~ normal(0, 1); target += -0.05 * dot_self(square(x)); }
    generated quantities { real y = normal_rng(x[1], 1); }"""
    model = StanModel(model_code=code, build_jobs=2, services="all")
    data = {"K": dimension}
    opts = dict(
        initial=np.linspace(-2, 2, dimension), seed=42, history_size=2, num_elbo_draws=25, path_id=3
    )
    with model.pathfinder_session(data, **opts) as baseline:
        state = baseline.advance(6)
        assert state.has_approximation
        assert state.full == (dimension == 1)
        assert np.all(np.linalg.eigvalsh(state.covariance()) > 0)
        expected = baseline._native.checkpoint()
        fit = baseline.result(draws=40, seed=123)
        assert baseline._native.checkpoint() == expected
    with model.pathfinder_session(data, **opts) as session:
        session.advance(1)
        saved = session._native.checkpoint()
        path = session.save(tmp_path / "pathfinder.zip")
    with model.load_checkpoint(path) as restored:
        assert restored._native.checkpoint() == saved
        restored.advance(5)
        assert restored._native.checkpoint() == expected
        np.testing.assert_array_equal(restored.result(draws=40, seed=123).draws(), fit.draws())


def test_native_explicit_pathfinder_collection(models, tmp_path):
    model = models[0]
    data = {"N": 3, "y": [0.2, 0.4, -0.3]}
    opts = dict(
        num_paths=3, path_ids=[3, 5, 7], initials=[[2.0], [-1.0], [1.0]], seed=42, num_elbo_draws=25
    )
    with model.pathfinders(data, **opts, parallel_paths=1) as baseline:
        baseline.advance(5)
        expected = [s._native.checkpoint() for s in baseline._sessions]
        proposals = baseline.result(draws=80, seed=123)
        fit = baseline.result(draws=80, seed=123, psis_resample=True, num_multi_draws=100)
        assert [s._native.checkpoint() for s in baseline._sessions] == expected
        assert proposals.is_raw_proposals and not fit.is_raw_proposals
        assert len(fit.draw_path_ids) == 100
        assert np.isin(fit["mu"], proposals["mu"]).all()
    with model.pathfinders(data, **opts, parallel_paths=3) as session:
        session.advance(1)
        path = session.save(tmp_path / "paths.zip")
    with model.load_checkpoint(path) as restored:
        restored.advance(4)
        assert [s._native.checkpoint() for s in restored._sessions] == expected
        actual = restored.result(
            draws=80,
            seed=123,
            psis_resample=True,
            num_multi_draws=100,
            draws_path=tmp_path / "psis.npy",
            proposal_path=tmp_path / "proposals.npy",
        )
        np.testing.assert_array_equal(actual.draws(), fit.draws())


@pytest.mark.parametrize("algorithm", ["nuts", "hmc"])
@pytest.mark.parametrize("rolling", [False, True])
@pytest.mark.parametrize("native_trace_limit", [None, 100000])
def test_native_checkpoint_run_sampling(models, tmp_path, algorithm, rolling, native_trace_limit):
    """The transaction layer must not alter real Stan transitions or output."""
    from pystan._checkpoint import read_checkpoint
    from pystan.compatibility import CheckpointRetention, EvaluationKind

    model = models[0]
    data = {"N": 3, "y": [0.2, 0.4, -0.3]}
    options = dict(
        chain_ids=[3, 5],
        initials=[[0.2], [-0.3]],
        seed=42,
        algorithm=algorithm,
        num_warmup=40,
        stepsize=0.1,
        adapt_init_buffer=5,
        adapt_term_buffer=5,
        adapt_window=5,
    )
    with model.samplers(data, parallel_chains=1, **options) as baseline:
        warmup = baseline._warmup(40, raw_fit=True).draws()
        posterior = baseline.advance(8).draws()
        expected = read_checkpoint(baseline.save(tmp_path / "baseline.zip"))[1]
    directory = tmp_path / "run"
    policy = CheckpointRetention(keep_last=1, keep_initial=False) if rolling else None
    with model.checkpoint_run(
        directory, data, parallel_chains=2, retention=policy, **options
    ) as run:
        run.warmup(9, block_size=4, native_trace_limit=native_trace_limit)
    with model.resume_run(directory) as run:
        run.warmup(block_size=7, native_trace_limit=native_trace_limit)
        run.advance(3, block_size=2, native_trace_limit=native_trace_limit)
    events = []
    with model.resume_run(directory, on_progress=events.append) as run:
        run.advance(5, block_size=3, native_trace_limit=native_trace_limit)
        fit = run.fit()
        assert fit.chain_ids == (3, 5)
        assert fit.num_draws_warmup == 40
        np.testing.assert_array_equal(
            fit.draws(inc_warmup=True), np.concatenate((warmup, posterior))
        )
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        assert [event.phase for event in events] == ["posterior", "posterior"]
        for j, chain in enumerate(fit.chain_ids):
            traces = [t for t in run.iter_diagnostics(phase="posterior") if t.task_id == chain]
            rows = np.concatenate([t.values for t in traces])
            np.testing.assert_array_equal(rows[:, 0], np.arange(41, 49))
            np.testing.assert_array_equal(rows[:, 1:], posterior[:, j, : rows.shape[1] - 1])
        if native_trace_limit is not None:
            for j, chain in enumerate(fit.chain_ids):
                batches = [t for t in run.iter_evaluations(phase="posterior") if t.task_id == chain]
                assert batches and not any(t.truncated for t in batches)
                rows = np.concatenate([t.values for t in batches])
                leaves = rows[rows[:, 1] == EvaluationKind.LEAPFROG]
                assert set(leaves[:, 0]) == set(range(41, 49))
                assert np.isfinite(leaves[:, 5]).all()
                if algorithm == "nuts":
                    counts = [(leaves[:, 0] == i).sum() for i in range(41, 49)]
                    np.testing.assert_array_equal(
                        counts, posterior[:, j, fit.column_names.index("n_leapfrog__")]
                    )
                    assert EvaluationKind.NUTS_EXPANSION in rows[:, 1]
                else:
                    assert set(rows[:, 1]) == {EvaluationKind.LEAPFROG}
            assert all(e.evaluations for e in events)
        else:
            assert not list(run.iter_evaluations())
        if rolling:
            assert run.retained_checkpoints == (run.status.committed_blocks,)
            assert run.verify() == run.status.committed_blocks + 1


@pytest.mark.parametrize("method", ["optimizer", "vi", "pathfinder", "pathfinders"])
@pytest.mark.parametrize("rolling", [False, True])
@pytest.mark.parametrize("trace_mode", ["block", "step", "native"])
def test_native_checkpoint_run_other_methods(models, tmp_path, method, rolling, trace_mode):
    """Compare checkpointed blocks against an uninterrupted explicit algorithm."""
    from pystan._checkpoint import read_checkpoint
    from pystan.compatibility import CheckpointRetention, EvaluationKind

    model = models[0]
    data = {"N": 3, "y": [0.2, 0.4, -0.3]}
    factory = {
        "optimizer": model.optimizer,
        "vi": model.variational_session,
        "pathfinder": model.pathfinder_session,
        "pathfinders": model.pathfinders,
    }[method]
    trace_steps = trace_mode == "step"
    native_trace_limit = 100000 if trace_mode == "native" else None
    options = {"initial": [2.0], "seed": 42}
    result_options = {} if method == "optimizer" else {"draws": 12, "seed": 3}
    if method == "vi":
        options.update(
            initial=[0.0],
            eta=0.1,
            defer_adaptation=True,
            adapt_iter=50,
            eval_elbo=5,
            grad_samples=2,
            elbo_samples=20,
        )
    if method == "pathfinders":
        options.update(initial=None, initials=[[2.0], [-1.0]], num_paths=2, parallel_paths=2)
    with factory(data, **options) as baseline:
        if method == "vi":
            baseline.adapt()
        baseline.advance(6)
        expected = read_checkpoint(baseline.save(tmp_path / "baseline.zip"))[1]
        fit = baseline.result(**result_options)
    directory = tmp_path / "run"
    policy = CheckpointRetention(keep_last=1, keep_initial=False) if rolling else None
    with model.checkpoint_run(directory, data, method=method, retention=policy, **options) as run:
        if method == "vi":
            run.adapt(
                7, block_size=3, trace_steps=trace_steps, native_trace_limit=native_trace_limit
            )
        else:
            run.advance(1, trace_steps=trace_steps, native_trace_limit=native_trace_limit)
    with model.resume_run(directory) as run:
        if method == "vi":
            run.adapt(block_size=17, trace_steps=trace_steps, native_trace_limit=native_trace_limit)
            run.advance(
                6, block_size=2, trace_steps=trace_steps, native_trace_limit=native_trace_limit
            )
        else:
            run.advance(
                5, block_size=2, trace_steps=trace_steps, native_trace_limit=native_trace_limit
            )
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        traces = list(run.iter_diagnostics(phase="advance"))
        assert traces
        assert all(t.resolution == ("step" if trace_steps else "block") for t in traces)
        if native_trace_limit is not None:
            batches = list(run.iter_evaluations(phase="advance"))
            assert batches and not any(t.truncated for t in batches)
            kinds = {int(k) for t in batches for k in t.values[:, 1]}
            required = {
                "optimizer": {EvaluationKind.OPTIMIZER_EVALUATION},
                "vi": {
                    EvaluationKind.ADVI_GRADIENT_SAMPLE,
                    EvaluationKind.ADVI_DENSITY_SAMPLE,
                    EvaluationKind.ADVI_GRADIENT,
                    EvaluationKind.ADVI_ELBO,
                },
                "pathfinder": {
                    EvaluationKind.PATHFINDER_DENSITY,
                    EvaluationKind.PATHFINDER_CANDIDATE,
                },
                "pathfinders": {
                    EvaluationKind.PATHFINDER_DENSITY,
                    EvaluationKind.PATHFINDER_CANDIDATE,
                },
            }[method]
            assert required <= kinds
            if method == "vi":
                assert list(run.iter_evaluations(phase="adapt"))
        assert run.storage().diagnostic_bytes > 0
        assert run.verify() == run.status.committed_blocks + 1
        if rolling:
            assert run.retained_checkpoints == (run.status.committed_blocks,)
            assert run.verify() == run.status.committed_blocks + 1
        actual = run.result(**result_options)
        if method == "optimizer":
            np.testing.assert_array_equal(actual.to_numpy(), fit.to_numpy())
        else:
            np.testing.assert_array_equal(actual.draws(), fit.draws())


def test_native_checkpoint_notebook(models, tmp_path):
    """The notebook must preserve real Stan's chain state across reopen/more draws."""
    import asyncio

    from pystan._checkpoint import read_checkpoint
    from pystan.compatibility import CheckpointNotebookInference

    pytest.importorskip("ipywidgets")
    model = models[0]
    data = {"N": 3, "y": [0.2, 0.4, -0.3]}
    options = dict(seed=42, chain_ids=[3, 5], num_warmup=20, parallel_chains=2)
    with model.samplers(data, **options) as baseline:
        baseline.warmup(20)
        expected = baseline.advance(8)
        expected_state = read_checkpoint(baseline.save(tmp_path / "expected.zip"))[1]

    async def exercise():
        path = tmp_path / "run"
        dashboard = CheckpointNotebookInference(
            model, path, data, steps=3, block_size=4, trace="mu", **options
        )
        try:
            dashboard.start_button.click()
            assert (await dashboard.wait()).num_draws_sampling == 3
        finally:
            await dashboard.aclose()
        reopened = CheckpointNotebookInference(
            model, path, resume=True, steps=0, block_size=2, trace="mu", trace_points=4
        )
        try:
            reopened.start()
            assert (await reopened.wait()).num_draws_sampling == 3
            reopened.more_draws(5)
            actual = await reopened.wait()
            np.testing.assert_array_equal(actual.draws(), expected.draws())
            assert actual.chain_ids == (3, 5)
            assert read_checkpoint(reopened.run.checkpoint_path)[1] == expected_state
            assert reopened.trace_snapshot()[3][-1][0] == 8
        finally:
            await reopened.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "metric,inverse_metric",
    [("unit_e", None), ("diag_e", [0.5, 1.7]), ("dense_e", [[0.8, 0.2], [0.2, 1.6]])],
)
@pytest.mark.parametrize("jitter", [0.0, 0.2])
def test_native_static_leapfrog_boundaries(tmp_path, metric, inverse_metric, jitter):
    """Use the original Stan transition as the independent numerical baseline."""
    code = """parameters { vector[2] x; }
    model { x[1] ~ normal(0, 0.5); x[2] ~ normal(0.7*x[1], 2); }
    generated quantities { real y = normal_rng(x[1], 1); }"""
    model = StanModel(model_code=code, build_jobs=2, services="all")
    options = dict(
        algorithm="static",
        metric=metric,
        inverse_metric=inverse_metric,
        initial={"x": [0.1, -0.2]},
        seed=42,
        chain_id=3,
        stepsize=0.25,
        stepsize_jitter=jitter,
        int_time=1.3,
    )
    with model.sampler(**options) as baseline:
        baseline.advance(2)
        total = baseline.state.leapfrog_steps
        expected, expected_trace = baseline.advance_traced(8, max_events=1000)
        final = baseline._native.checkpoint()
    assert total == 5
    assert expected_trace.seen == 8 * total
    for split in range(1, total + 1):
        with model.sampler(**options) as session:
            session.advance(2)
            before = session.state
            partial, first_trace = session.advance_leapfrogs_traced(split)
            assert partial.iteration == before.iteration == 2
            assert partial.trajectory_ready == (split == total)
            assert partial.position.tobytes() == before.position.tobytes()
            assert first_trace.seen == split
            saved = session._native.checkpoint()
            path = session.save(tmp_path / f"flight-{split}.zip")
        with model.load_checkpoint(path) as restored:
            assert restored.state.leapfrogs_completed == split
            assert restored._native.checkpoint() == saved
            actual, rest = restored.advance_traced(8, max_events=1000)
            assert not restored.state.trajectory_in_flight
            assert restored._native.checkpoint() == final
            # Compare the complete scalar arrays including generated quantities
            # and Hamiltonian diagnostics, not only the unconstrained position.
            assert actual.draws().tobytes() == expected.draws().tobytes()
            combined = np.concatenate([first_trace.values, rest.values])
            assert combined.tobytes() == expected_trace.values.tobytes()


def test_native_static_leapfrog_rejected_proposal(tmp_path):
    """Nonfinite in-flight potential/gradient state must survive a checkpoint."""
    model = StanModel(
        model_code="""parameters { real x; }
        model {
          if (x > 1e-8 || x < -1e-8) reject("outside the test domain");
          x ~ normal(0, 1);
        }
        generated quantities { real y = normal_rng(x, 1); }""",
        build_jobs=2,
        services="all",
    )
    options = dict(algorithm="hmc", initial=[0.0], seed=42, stepsize=1.0, int_time=3.0)
    with model.sampler(**options) as baseline:
        expected = baseline.advance(3)
        final = baseline._native.checkpoint()
        assert np.all(expected["x"] == 0)
        assert np.all(expected["accept_stat__"] == 0)
    for cursor in (1, 3):
        with model.sampler(**options) as session:
            state, trace = session.advance_leapfrogs_traced(cursor)
            assert state.iteration == 0
            assert not np.isfinite(trace.values[0, trace.columns.index("value")])
            path = session.save(tmp_path / f"rejected-{cursor}.zip")
        with model.load_checkpoint(path) as restored:
            actual = restored.advance(3)
            assert actual.draws().tobytes() == expected.draws().tobytes()
            assert restored._native.checkpoint() == final


def test_native_static_leapfrog_journal_new_process(tmp_path):
    import subprocess
    import sys

    from pystan._checkpoint import read_checkpoint
    from pystan.compatibility import CheckpointRetention

    code = """parameters { vector[2] x; }
    model { x[1] ~ normal(0, 0.5); x[2] ~ normal(0.7*x[1], 2); }
    generated quantities { real y = normal_rng(x[1], 1); }"""
    model = StanModel(model_code=code, build_jobs=2, services="all")
    options = dict(
        algorithm="static",
        seed=42,
        initial=[0.1, -0.2],
        metric="dense_e",
        stepsize=0.25,
        stepsize_jitter=0.2,
        int_time=1.3,
        inverse_metric=[[0.8, 0.2], [0.2, 1.6]],
    )
    with model.sampler(**options) as baseline:
        expected = baseline.advance(4)
        final = baseline._native.checkpoint()
    path = tmp_path / "run"
    with model.checkpoint_run(
        path, method="sampler", retention=CheckpointRetention(keep_last=1), **options
    ) as run:
        run.advance(1)
        run.advance_leapfrogs(2, native_trace_limit=10)
        assert run.fit().num_draws_sampling == 1
    script = """
import sys
from pystan.compatibility import StanModel
model = StanModel(model_code=sys.argv[1], build_jobs=2, services='all')
with model.resume_run(sys.argv[2]) as run:
    assert run.state.leapfrogs_completed == 2
    assert run.state.iteration == 1
    run.advance(3, leapfrog_block_size=2, native_trace_limit=100)
    run.verify()
"""
    subprocess.run([sys.executable, "-c", script, code, str(path)], check=True)
    with model.resume_run(path) as restored:
        assert restored.state.iteration == 4
        assert not restored.state.trajectory_in_flight
        assert restored.fit().draws().tobytes() == expected.draws().tobytes()
        assert read_checkpoint(restored.checkpoint_path)[1] == final
