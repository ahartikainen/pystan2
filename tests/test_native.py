"""Real Stan tests: opt in after preparing the pinned toolchain."""

import os

import numpy as np
import pytest

from pystan import StanModel, _build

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
    first = StanModel(model_code=NORMAL, build_jobs=2)
    config = _build._config(first._stan_home)
    common = first._stan_home / _build._common_directory(config, _build._common_source_files())
    cached = {
        p.name: p.stat().st_mtime_ns
        for p in common.iterdir()
        if p.suffix in (".o", ".obj", ".gch", ".pch")
    }
    suffix = ".obj" if os.name == "nt" else ".o"
    assert {
        name + suffix for name in ("services", "sample_nuts", "sample_fixed", "optimize")
    } <= cached.keys()
    if config[3]:
        assert any(p.endswith((".gch", ".pch")) for p in cached)
    second = StanModel(model_code=FIXED, build_jobs=2)
    repeated = StanModel(model_code=NORMAL, build_jobs=2)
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


def test_optimize(models):
    model, _ = models
    output = model.optimize(data={"N": 3, "y": [1.0, 1.0, 1.0]}, seed=2)
    assert output["par"]["mu"] == pytest.approx(0.75, abs=1e-5)
    assert np.isfinite(output["value"])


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
