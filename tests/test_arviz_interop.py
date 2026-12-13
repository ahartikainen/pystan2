"""Exercise the data contract with real ArviZ, not only mocked converters."""

import builtins

import numpy as np
import pytest

import pystan.compatibility as pystan
from pystan.fit import NUTS_COLUMNS, StanFixedParam, StanMCMC, StanVariational, _Layout


@pytest.fixture
def draws():
    rng = np.random.default_rng(42)
    layout = _Layout(
        ["mu", "y_rep", "log_lik", "y_pred"],
        [(), (3,), (3,), (2,)],
        [
            "mu",
            "y_rep.1",
            "y_rep.2",
            "y_rep.3",
            "log_lik.1",
            "log_lik.2",
            "log_lik.3",
            "y_pred.1",
            "y_pred.2",
        ],
        NUTS_COLUMNS,
    )
    raw = np.asfortranarray(rng.normal(size=(470, 4, len(layout.columns))))
    raw[:, :, layout.lookup["divergent__"]] = 0
    raw[:, :, layout.lookup["treedepth__"]] = 3
    raw[:, :, layout.lookup["n_leapfrog__"]] = 7
    mu = raw[:, :, layout.lookup["mu"]]
    y = np.array([-0.5, 0.0, 0.5])
    for i, value in enumerate(y, 1):
        raw[:, :, layout.lookup[f"log_lik.{i}"]] = -0.125 * (value - mu) ** 2 - 0.5 * np.log(
            8 * np.pi
        )
        raw[:, :, layout.lookup[f"y_rep.{i}"]] = rng.integers(0, 5, size=mu.shape)
    fit = StanMCMC(raw, layout, warmup=20, chain_ids=[2, 4, 6, 8], data={"y": y.tolist()}, seed=42)
    fit._inference_settings = {"max_depth": 3, "thin": 2}
    return fit


def test_tree_without_arviz(draws, monkeypatch):
    pytest.importorskip("xarray")
    old_import = builtins.__import__

    def no_arviz(name, *args, **kwargs):
        if name == "arviz" or name.startswith("arviz_"):
            raise AssertionError("ArviZ is not required for inference_tree")
        return old_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_arviz)
    tree = pystan.inference_tree(
        draws,
        posterior_predictive="y_rep",
        predictions="y_pred",
        log_likelihood={"y": "log_lik"},
        observed_data="y",
        coords={"obs": ["a", "b", "c"]},
        dims={"y": "obs", "y_rep": ["obs"]},
        pred_coords={"obs": ["d", "e"]},
        pred_dims={"y_pred": "obs"},
        dtypes={"y_rep": np.int32},
    )
    assert tree.posterior.mu.dims == ("chain", "draw")
    np.testing.assert_array_equal(tree.posterior.chain, [2, 4, 6, 8])
    np.testing.assert_array_equal(tree.posterior.mu, draws.variable("mu").T)
    assert tree.log_likelihood.y.dims == ("chain", "draw", "obs")
    assert tree.posterior_predictive.y_rep.dtype == np.int32
    assert tree.sample_stats.reached_max_treedepth.values.all()
    assert tree.warmup_posterior.mu.shape == (4, 20)
    assert tree.predictions.y_pred.shape == (4, 450, 2)
    assert "log_lik" not in tree.posterior
    assert "y_rep" not in tree.posterior
    assert "warmup_posterior" not in draws.to_datatree(save_warmup=False)


def test_independent_prior(draws):
    pytest.importorskip("xarray")
    layout = _Layout(
        ["mu", "y_rep"], [(), (3,)], ["mu", "y_rep.1", "y_rep.2", "y_rep.3"], ("lp__",)
    )
    prior = StanFixedParam(
        np.asfortranarray(np.ones((11, 2, 5))), layout, method="fixed_param", data=draws.data
    )
    tree = pystan.inference_tree(draws, prior=prior, prior_predictive="y_rep", observed_data="y")
    assert tree.prior.mu.shape == (2, 11)
    assert tree.posterior.mu.shape == (4, 450)
    assert tree.prior_predictive.y_rep.shape == (2, 11, 3)
    assert "sample_stats_prior" in tree.children
    only = pystan.inference_tree(prior=prior, prior_predictive="y_rep", observed_data="y")
    assert "posterior" not in only.children
    assert "observed_data" in only.children
    with pytest.raises(TypeError):
        pystan.inference_tree(prior=prior, log_likelihood=True)


def test_actual_arviz(draws):
    az = pytest.importorskip("arviz")
    major = int(az.__version__.split(".")[0])
    tree = draws.to_arviz(log_likelihood={"y": "log_lik"}, observed_data="y")
    if major >= 1:
        import xarray as xr

        assert isinstance(tree, xr.DataTree)
    else:
        assert isinstance(tree, az.InferenceData)
    np.testing.assert_array_equal(tree.posterior.mu, draws.variable("mu").T)
    summary = az.summary(tree, var_names=["mu"])
    assert abs(float(summary.loc["mu", "mean"]) - draws.variable("mu").mean()) < 0.02
    assert np.isfinite(summary.select_dtypes(include="number").to_numpy(dtype=float)).all()
    loo = az.loo(tree, pointwise=True)
    assert np.isfinite(float(loo.elpd if major >= 1 else loo.elpd_loo))
    assert np.asarray(loo.pareto_k).shape == (3,)
    assert hasattr(draws.to_arviz(), "log_likelihood")
    summary_native = draws.summary(pars=["mu"], diagnostics=True)
    assert np.isfinite(summary_native["summary"]).all()
    checks = pystan.check_hmc_diagnostics(draws, pars=["mu"], verbose=False)
    assert checks == {
        "n_eff": True,
        "Rhat": True,
        "divergence": True,
        "treedepth": False,
        "energy": True,
    }


def test_independent_approximation():
    az = pytest.importorskip("arviz")
    layout = _Layout(["mu"], [()], ["mu"], ("lp__",))
    raw = np.zeros((20, 1, 2), order="F")
    raw[:, 0, 1] = np.arange(20)
    fit = StanVariational(raw, layout, method="advi_meanfield")
    assert fit.to_datatree().posterior.mu.dims == ("sample",)
    result = fit.to_arviz()
    if int(az.__version__.split(".")[0]) >= 1:
        summary = az.summary(result, kind="stats", sample_dims=["sample"])
        assert abs(float(summary.loc["mu", "mean"]) - 9.5) < 0.02
    else:
        assert result.posterior.mu.dims == ("chain", "draw")
        assert result.posterior.attrs["independent_samples"] == 1
    assert "sample_stats" not in fit.to_datatree().children


def test_actual_trace_plot(draws):
    pytest.importorskip("arviz")
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    try:
        assert draws.plot(pars=["mu"]) is not None
    finally:
        plt.close("all")


def test_migration_alias_and_legacy_storage(draws, monkeypatch):
    import sys
    from types import SimpleNamespace

    pytest.importorskip("xarray")

    def fail(**kwargs):
        raise AssertionError("Never invoke the modern migration alias")

    monkeypatch.setitem(
        sys.modules, "arviz", SimpleNamespace(__version__="1.3.0", InferenceData=fail)
    )
    assert draws.to_arviz().posterior.mu.shape == (4, 450)
    # Exercise the version dispatch and preserved group datasets even in an
    # environment without the historical optional ArviZ installation.
    monkeypatch.setitem(
        sys.modules,
        "arviz",
        SimpleNamespace(__version__="0.22.0", InferenceData=lambda **groups: groups),
    )
    groups = draws.to_arviz()
    assert groups["posterior"].mu.shape == (4, 450)
    assert groups["warmup_posterior"].mu.shape == (4, 20)
    np.testing.assert_array_equal(groups["posterior"].chain, [2, 4, 6, 8])
