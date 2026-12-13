"""Public facade and labeled result contract; native inference remains unchanged."""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import pystan
from pystan import compatibility
from pystan._modern import _binding_data
from pystan._modern_results import _wrap_result
from pystan.fit import NUTS_COLUMNS, OPT_COLUMNS, PATHFINDER_COLUMNS, VI_COLUMNS, _Layout


@pytest.fixture
def labels():
    return {"beta": ["feature"], "empty": ["zero", "width"]}, {
        "feature": ["b", "a"],
        "zero": [],
        "width": [10, 20, 30],
    }


def _draw_fit(cls=compatibility.StanMCMC, method="sample", *, warmup=2, chains=2):
    diagnostics = NUTS_COLUMNS if method == "sample" else VI_COLUMNS
    if method == "pathfinder":
        diagnostics = PATHFINDER_COLUMNS
    layout = _Layout(
        ["mu", "beta", "empty"], [(), (2,), (0, 3)], ["mu", "beta.1", "beta.2"], diagnostics
    )
    raw = np.asfortranarray(
        np.arange(6 * chains * len(layout.columns), dtype=float).reshape(6, chains, -1)
    )
    return cls(raw, layout, method=method, warmup=warmup, chain_ids=list(range(2, 2 + chains)))


def _point_fit():
    layout = _Layout(["mu", "beta"], [(), (2,)], ["mu", "beta.1", "beta.2"], OPT_COLUMNS)
    raw = np.asarray([[[1.0, 20.0, 2.0, 3.0, 4.0]]])
    return compatibility.StanOptimization(
        raw, layout, layout, jacobian=True, algorithm="LBFGS", seed=42, data={}, messages="done"
    )


def test_compatibility_and_optional_imports():
    assert compatibility.StanModel is not pystan.CompiledModel
    assert compatibility.StanModel is compatibility.load_model.__self__
    for name in ("StanModel", "StanFit", "stan", "load_fit", "sample_rmhmc"):
        assert not hasattr(pystan, name)
    from pystan.experimental import sample_rmhmc

    assert sample_rmhmc is compatibility.sample_rmhmc
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('xarray', 'arviz', 'arviz_base', 'pandas', 'h5netcdf', 'zarr'):
            raise AssertionError('optional dependency imported: ' + fullname)
sys.meta_path.insert(0, Block())
import pystan
from pystan.compatibility import StanModel
from pystan._modern import _binding_data
assert _binding_data({'y': [1, 2]}, None, None)[0] == {'y': [1, 2]}
""",
        ],
        check=True,
    )


def test_sample_shapes_labels_and_zero_copy(labels):
    pytest.importorskip("xarray")
    dims, coords = labels
    old = _draw_fit().set_labels(dims=dims, coords=coords)
    # Old permutation flag must not change modern deterministic draw ordering.
    old._legacy_defaults = True
    fit = _wrap_result(old)
    assert isinstance(fit, pystan.SampleResult)
    assert fit.chains == 2 and fit.num_draws == 4
    assert fit["mu"].shape == (2, 4)
    assert fit["beta"].shape == (2, 4, 2)
    assert fit["empty"].shape == (2, 4, 0, 3)
    assert fit.warmup["beta"].shape == (2, 2, 2)
    np.testing.assert_array_equal(fit["beta"], old.variable("beta").swapaxes(0, 1))
    assert np.shares_memory(fit["beta"], old.variable("beta"))
    assert not fit["beta"].flags.writeable
    assert fit.to_numpy("beta", copy=True).flags.writeable
    ds = fit.to_xarray()
    assert ds.beta.dims == ("chain", "draw", "feature")
    assert ds.feature.values.tolist() == ["b", "a"]
    np.testing.assert_array_equal(ds.beta.values, fit["beta"])
    assert np.shares_memory(ds.beta.values, fit["beta"])
    np.testing.assert_array_equal(fit.sample_stats["lp"], fit.to_xarray("sample_stats").lp)
    assert fit.warmup_sample_stats["lp"].shape == (2, 2)
    assert fit.summary()["empty"]["quantile"].shape == (3, 0, 3)
    assert fit.summary()["beta"]["mean"].shape == (2,)
    with pytest.raises(KeyError):
        fit["lp__"]


@pytest.mark.parametrize(
    "method,cls,result_cls",
    [
        ("advi_meanfield", compatibility.StanVariational, pystan.VariationalResult),
        ("laplace", compatibility.StanLaplace, pystan.LaplaceResult),
        ("pathfinder", compatibility.StanPathfinder, pystan.PathfinderResult),
    ],
)
def test_approximation_shapes(method, cls, result_cls, labels):
    pytest.importorskip("xarray")
    dims, coords = labels
    # Laplace has a different diagnostic schema in a real fit; its axis
    # contract is independent of the diagnostic columns used by this fixture.
    old = _draw_fit(cls, method, warmup=0, chains=1).set_labels(dims=dims, coords=coords)
    fit = _wrap_result(old)
    assert isinstance(fit, result_cls)
    assert fit["beta"].shape == (6, 2)
    assert fit["empty"].shape == (6, 0, 3)
    ds = fit.to_xarray()
    assert ds.beta.dims == ("sample", "feature")
    assert "chain" not in ds.dims
    np.testing.assert_array_equal(ds.beta, fit["beta"])
    assert old.to_xarray().beta.dims == ("sample", "feature")


def test_point_and_generated_quantity_shapes():
    pytest.importorskip("xarray")
    fit = _wrap_result(_point_fit())
    assert isinstance(fit, pystan.OptimizeResult)
    assert fit["mu"].shape == () and fit["beta"].shape == (2,)
    assert fit.objective == 1 and fit.converged
    assert fit.to_xarray().beta.dims == ("beta_dim_0",)
    old = compatibility.StanGeneratedQuantities(
        np.asfortranarray(np.ones((1, 1, 1))),
        _Layout(["y"], [()], ["y"], ()),
        method="generate_quantities",
    )
    old._source_method = "optimize"
    generated = _wrap_result(old)
    assert generated["y"].shape == () and generated.to_xarray().y.ndim == 0
    with pytest.raises(ValueError, match="no sampling distribution"):
        generated.summary()


def test_explicit_groups_and_arviz():
    pytest.importorskip("xarray")
    pytest.importorskip("arviz")
    layout = _Layout(["mu", "log_lik"], [(), (2,)], ["mu", "log_lik.1", "log_lik.2"], NUTS_COLUMNS)
    old = compatibility.StanMCMC(np.asfortranarray(np.zeros((6, 2, len(layout.columns)))), layout)
    fit = _wrap_result(old)
    assert "log_likelihood" not in fit.to_datatree().children
    arviz_result = fit.to_arviz()
    groups = arviz_result.children if hasattr(arviz_result, "children") else arviz_result.groups()
    assert "log_likelihood" not in groups
    fit.set_groups(log_likelihood={"y": "log_lik"})
    tree = fit.to_datatree()
    assert "log_lik" not in tree.posterior.data_vars
    assert tree.log_likelihood.y.shape == (2, 6, 2)
    np.testing.assert_array_equal(tree.log_likelihood.y, fit["log_lik"])


def test_modern_result_archives(tmp_path, labels):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")
    pytest.importorskip("zarr", minversion="3.0")
    dims, coords = labels
    old = _draw_fit(compatibility.StanVariational, "advi_meanfield", warmup=0, chains=1)
    old.set_labels(dims=dims, coords=coords)
    fit = _wrap_result(old)
    for filename, engine in (("fit.nc", "h5netcdf"), ("fit.zarr", "zarr")):
        path = tmp_path / filename
        fit.save(path)
        options = {"consolidated": False} if engine == "zarr" else {}
        with xr.open_datatree(path, engine=engine, **options) as tree:
            assert tree["posterior"]["beta"].dims == ("sample", "feature")
        loaded = pystan.load_result(path)
        assert isinstance(loaded, pystan.VariationalResult)
        for name in fit:
            np.testing.assert_array_equal(loaded[name], fit[name])
        xr.testing.assert_identical(loaded.to_xarray(), fit.to_xarray())
        # Old readers still recover native storage and legacy sample labels.
        restored = compatibility.load_fit(path)
        np.testing.assert_array_equal(restored.draws(), old.draws())
        assert restored.to_xarray().beta.dims == ("sample", "feature")


def _mock_model(monkeypatch):
    model = object.__new__(compatibility.StanModel)
    model.model_name = "fake"
    model.model_code = "fake code"
    layout = _Layout(["mu", "beta", "empty"], [(), (2,), (0, 3)], ["mu", "beta.1", "beta.2"], ())
    native = SimpleNamespace(
        _layout=layout,
        num_params=3,
        param_names=("mu", "beta", "empty"),
        unconstrained_param_names=("mu", "beta.1", "beta.2"),
        close=lambda: None,
    )
    calls = []

    def bind(data, **options):
        calls.append(("bind", data, options))
        return native

    monkeypatch.setattr(model, "bind", bind)
    for method, result in [
        ("sample", _draw_fit()),
        ("optimize", _point_fit()),
        (
            "variational",
            _draw_fit(compatibility.StanVariational, "advi_meanfield", warmup=0, chains=1),
        ),
        ("pathfinder", _draw_fit(compatibility.StanPathfinder, "pathfinder", warmup=0, chains=1)),
        ("laplace_sample", _draw_fit(compatibility.StanLaplace, "laplace", warmup=0, chains=1)),
    ]:

        def run(data, method=method, result=result, **options):
            calls.append((method, data, options))
            result.data = data
            return result.set_labels(dims=options["dims"], coords=options["coords"])

        monkeypatch.setattr(model, method, run)
    return pystan.CompiledModel(model), calls


def test_data_binding_and_argument_mapping(monkeypatch):
    xr = pytest.importorskip("xarray")
    model, calls = _mock_model(monkeypatch)
    data = xr.Dataset(
        {"y": ("feature", [2.0, 3.0]), "N": 2, "zero_data": (("zero", "width"), np.empty((0, 3)))},
        coords={"feature": ["b", "a"], "width": [10, 20, 30]},
    )
    posterior = model.bind(data, dims={"beta": ["feature"], "empty": ["zero", "width"]})
    assert posterior.data == {"y": [2.0, 3.0], "N": 2, "zero_data": []}
    data.y.values[0] = 100
    copy = posterior.data
    copy["y"][0] = 99
    fit = posterior.sample(draws=12, thin=3, warmup=5, threads=2, init={"mu": 1.0})
    method, values, args = calls[-1]
    assert method == "sample" and values["y"] == [2.0, 3.0]
    assert args["iter_sampling"] == 36 and args["iter_warmup"] == 5
    assert args["threads_per_chain"] == 2 and args["inits"] == {"mu": 1.0}
    ds = fit.to_xarray("observed_data", observed_data=["y", "zero_data"])
    assert ds.zero_data.shape == (0, 3)
    assert ds.feature.values.tolist() == ["b", "a"]
    mode = posterior.optimize(max_iterations=20, jacobian_adjustment=True)
    assert calls[-1][2]["iter"] == 20
    assert isinstance(mode, pystan.OptimizeResult)
    posterior.variational(draws=11, max_iterations=13)
    assert calls[-1][2]["output_samples"] == 11 and calls[-1][2]["iter"] == 13
    posterior.pathfinder(paths=3, draws=15, proposals_per_path=8, max_iterations=17)
    assert calls[-1][2]["num_paths"] == 3 and calls[-1][2]["num_multi_draws"] == 15
    assert calls[-1][2]["num_draws"] == 8 and calls[-1][2]["max_lbfgs_iters"] == 17
    posterior.laplace(mode=mode, draws=12)
    assert calls[-1][2]["mode"] is mode.native_fit
    assert mode.jacobian_adjustment
    with pytest.raises(ValueError, match="jacobian_adjustment must match"):
        posterior.laplace(mode=mode, jacobian_adjustment=False)
    posterior.laplace(optimize_options={"max_iterations": 15, "algorithm": "newton"})
    assert calls[-1][2]["optimize_kwargs"]["iter"] == 15
    with pytest.raises(TypeError, match="Use optimize_options"):
        posterior.laplace(optimize_kwargs={"iter": 10})
    with pytest.raises(TypeError):
        posterior.sample(iter_sampling=3)
    with pytest.raises(ValueError, match="Raw proposals"):
        posterior.pathfinder(psis_resample=False)
    with pytest.raises(ValueError, match="Conflicting coordinate"):
        model.bind(data, coords={"feature": ["a", "b"]})
    with pytest.raises(ValueError, match="dimension order"):
        model.bind(data, dims={"y": ["different"]})
    with pytest.raises(ValueError, match="Unknown labeled variables"):
        model.bind(data, dims={"not_a_variable": ["feature"]})
    with pytest.raises(
        ValueError, match="Conflicting dimension lengths|Coordinate.*must have length"
    ):
        model.bind(data, dims={"beta": ["width"]})
    with pytest.raises(ValueError, match="Conflicting coordinate"):
        _binding_data(
            {
                "a": xr.DataArray([1, 2], dims="i", coords={"i": [1, 2]}),
                "b": xr.DataArray([3, 4], dims="i", coords={"i": [2, 1]}),
            },
            None,
            None,
        )


@pytest.mark.native
@pytest.mark.skipif(os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled")
def test_native_modern_facade(tmp_path):
    xr = pytest.importorskip("xarray")
    code = """data { int N; vector[N] y; }
    parameters { real mu; vector[0] empty; }
    transformed parameters { real twice = 2*mu; }
    model { mu ~ normal(0,1); y ~ normal(mu,1); }
    generated quantities { real sim = normal_rng(mu,1); }
    """
    model = pystan.compile_model(code, services="lazy", derivatives="second", build_jobs=1)
    ds = xr.Dataset({"N": 2, "y": ("obs", [0.2, 0.3])}, coords={"obs": ["a", "b"]})
    pd = pytest.importorskip("pandas")
    with model.bind(
        {"N": 2, "y": pd.Series([0.2, 0.3], index=pd.Index(["a", "b"], name="obs"))}, seed=3
    ) as table_posterior:
        table_value, table_gradient = table_posterior.log_density.value_and_gradient([0.5])
    with model.bind(ds, seed=3, dims={"empty": ["empty_dim"]}, batch_workers=2) as posterior:
        x = [0.5]
        f = posterior.log_density
        lp, grad, hess = f.value_gradient_hessian(x)
        assert lp == pytest.approx(table_value)
        np.testing.assert_array_equal(grad, table_gradient)
        np.testing.assert_allclose(grad, [-1.0])
        np.testing.assert_allclose(hess, [[-3.0]])
        np.testing.assert_allclose(f.hvp(x, direction=[2.0]), [-6.0])
        np.testing.assert_allclose(f.jvp(x, direction=[2.0]), [-2.0])
        np.testing.assert_allclose(f.vjp(x, cotangent=[2.0]), [-2.0])
        np.testing.assert_allclose(f.batch([[0.5], [0.5]], method="gradient"), [[-1.0], [-1.0]])
        np.testing.assert_allclose(
            f.batch([[0.5], [0.5]], method="hvp", direction=[2.0]), [[-6.0], [-6.0]]
        )
        np.testing.assert_allclose(f.batch([[0.5], [0.5]], method="jacobian"), [[[-1.0]], [[-1.0]]])
        assert f.batch(np.empty((0, 1)), method="hessian").shape == (0, 1, 1)
        assert f(x) == pytest.approx(lp)
        fit = posterior.sample(chains=2, parallel_chains=1, warmup=10, draws=6, thin=2, seed=42)
        old = model.native_model.sample(
            posterior.data,
            chains=2,
            parallel_chains=1,
            iter_warmup=10,
            iter_sampling=12,
            thin=2,
            seed=42,
        )
        np.testing.assert_array_equal(fit["mu"], old.variable("mu").T)
        detailed = posterior.sample(
            chains=2,
            parallel_chains=1,
            warmup=10,
            draws=6,
            thin=2,
            seed=42,
            timing="detailed",
        )
        off = posterior.sample(
            chains=2,
            parallel_chains=1,
            warmup=10,
            draws=6,
            thin=2,
            seed=42,
            timing="off",
        )
        for name in fit:
            np.testing.assert_array_equal(fit[name], detailed[name])
            np.testing.assert_array_equal(fit[name], off[name])
        assert detailed.draw_timing.completed.shape == (2, 6)
        assert detailed.sampling_profile["wall_seconds"] >= 0
        assert detailed.timing["wall_seconds"] >= 0
        assert fit.draw_timing is None and fit.sampling_profile is None
        assert off.timing is None
        detailed.save(tmp_path / "timed.zip")
        timed_reload = pystan.load_result(tmp_path / "timed.zip")
        assert timed_reload.timing == detailed.timing
        assert timed_reload.draw_timing is None
        assert fit["empty"].shape == (2, 6, 0)
        with posterior.sample(
            chains=2,
            parallel_chains=1,
            warmup=10,
            draws=6,
            thin=2,
            seed=42,
            background=True,
            save_history=True,
            telemetry="detailed",
        ) as run:
            async_fit = run.result(60)
            assert run.history and run.status == "completed"
            assert run.partial_draws
            for name in fit:
                np.testing.assert_array_equal(async_fit[name], fit[name])
        expected_gq = posterior.generate_quantities(fit, seed=31)
        with posterior.generate_quantities(fit, seed=31, chunk_rows=2, background=True) as run:
            chunked_gq = run.result(60)
            for name in expected_gq:
                np.testing.assert_array_equal(chunked_gq[name], expected_gq[name])
            assert run.progress[-1].completed == 12
        np.testing.assert_array_equal(fit.to_unconstrained()[..., 0], fit["mu"])
        np.testing.assert_array_equal(fit.to_unconstrained(labeled=True).draw, fit.to_xarray().draw)
        fit.save(tmp_path / "fit.zip")
        np.testing.assert_array_equal(pystan.load_result(tmp_path / "fit.zip")["mu"], fit["mu"])
        assert fit.to_xarray("observed_data", observed_data="y").obs.values.tolist() == ["a", "b"]
        optimum = posterior.optimize(seed=42, jacobian_adjustment=True)
        assert optimum["mu"] == pytest.approx(1 / 6, abs=1e-4)
        gq = posterior.generate_quantities(optimum, seed=42)
        assert gq["sim"].shape == ()
        with posterior.generate_quantities(optimum, seed=42, background=True) as run:
            np.testing.assert_array_equal(run.result(60)["sim"], gq["sim"])
            assert run.progress[-1].phase == "done"
        model.save(tmp_path / "model.zip")
        loaded = pystan.load_model(tmp_path / "model.zip", build_jobs=1)
        assert isinstance(loaded, pystan.CompiledModel)
        assert loaded.fingerprint == model.fingerprint
        # Exercise the native services, not just argument-routing fixtures.
        vi = posterior.variational(draws=8, max_iterations=1000, seed=11)
        pf = posterior.pathfinder(paths=1, draws=8, seed=31, init={"mu": -1.5}, num_elbo_draws=5)
        la = posterior.laplace(mode=optimum, draws=8, seed=13)
        for approx, expected_type in (
            (vi, pystan.VariationalResult),
            (pf, pystan.PathfinderResult),
            (la, pystan.LaplaceResult),
        ):
            assert isinstance(approx, expected_type)
            assert approx["mu"].shape == (8,)
            assert approx["empty"].shape == (8, 0)
            assert approx.to_xarray().mu.dims == ("sample",)
            assert approx.to_unconstrained(posterior, labeled=True).dims == (
                "sample",
                "unconstrained_parameter",
            )
            assert np.isfinite(approx["mu"]).all()
        fixed = posterior.sample(
            algorithm="fixed_param", chains=1, draws=4, init={"mu": 0.1}, seed=12
        )
        assert isinstance(fixed, pystan.FixedParamResult)
        assert fixed["mu"].shape == (1, 4)
        assert fixed.chains == 1 and fixed.num_draws == 4

        # The durable interface must reproduce the real Stan stateful engine,
        # not just the bridge fixture or an ordinary service's final result.
        options = dict(
            method="sample",
            chains=2,
            parallel_chains=1,
            warmup=10,
            init=[0.1],
            seed=31,
            step_size=0.1,
        )
        with posterior.checkpoint_run(tmp_path / "whole", **options) as run:
            run.warmup()
            run.advance(8)
            whole = run.result()
        with posterior.checkpoint_run(tmp_path / "split", **options) as run:
            run.warmup(4, block_size=2)
        with posterior.resume(tmp_path / "split") as run:
            run.warmup()
            run.advance(3)
        with posterior.resume(tmp_path / "split", telemetry="trace") as run:
            run.advance(5, background=True, block_size=2)
            resumed = run.result(timeout=60)
            assert run.verify() >= 2
            assert tuple(run.iter_history())
            assert run.telemetry.evaluations
        np.testing.assert_array_equal(
            resumed.native_fit.draws(inc_warmup=True), whole.native_fit.draws(inc_warmup=True)
        )
