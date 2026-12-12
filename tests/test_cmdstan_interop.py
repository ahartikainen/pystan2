"""Independent comparisons with actual CmdStanPy and the pinned CmdStan.

Opt-in: PYSTAN_RUN_CMDSTAN=1. Missing dependencies are failures when enabled.
"""

import os

import numpy as np
import pytest

from pystan.compatibility import StanModel, load_csv

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_CMDSTAN") != "1",
        reason="Independent CmdStan comparison not enabled",
    ),
]
CODE = """data { int<lower=1> N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; }
model { mu ~ normal(0, 1); sigma ~ lognormal(0, 0.5); y ~ normal(mu, sigma); }
"""
DATA = {"N": 4, "y": [0.2, 0.4, -0.3, 0.1]}


@pytest.fixture(scope="module")
def comparison(tmp_path_factory):
    import cmdstanpy

    model = StanModel(model_code=CODE, build_jobs=2)
    # The independent comparator has its own installation, never PyStan home.
    assert cmdstanpy.cmdstan_version() in {(2, 40), (2, 40, 0)}
    assert os.path.realpath(cmdstanpy.cmdstan_path()) != os.path.realpath(model._stan_home)
    path = tmp_path_factory.mktemp("cmdstan") / "compare.stan"
    path.write_text(CODE, encoding="utf-8")
    other = cmdstanpy.CmdStanModel(stan_file=str(path))
    return model, other, cmdstanpy


@pytest.mark.parametrize("jacobian", [False, True])
def test_density_and_gradient(comparison, jacobian):
    model, other, _ = comparison
    bound = model.bind(DATA, seed=42)
    offsets = []
    for params in ({"mu": -0.2, "sigma": 0.8}, {"mu": 1.5, "sigma": 2.0}):
        theta = bound.unconstrain_params(params)
        lp, grad = bound.log_density_gradient(theta, jacobian=jacobian)
        # Compare gradients and density differences independent of additive constants.
        expected = other.log_prob(params, DATA, jacobian=jacobian, sig_figs=17)
        values = expected.to_numpy(dtype=float)[0]
        np.testing.assert_allclose(grad, values[1:], rtol=2e-10, atol=2e-10)
        offsets.append(lp - values[0])
        restored = bound.constrain_params(theta)
        for name, value in params.items():
            np.testing.assert_allclose(restored[name], value, rtol=1e-12)
        # Independent analytic Hessian in unconstrained (mu, log sigma) coordinates.
        inv_var = 1 / params["sigma"] ** 2
        delta = np.asarray(DATA["y"]) - params["mu"]
        cross = -2 * delta.sum() * inv_var
        exact = [[-1 - len(delta) * inv_var, cross], [cross, -4 - 2 * np.sum(delta**2) * inv_var]]
        _, _, hessian = bound.log_density_hessian(theta, jacobian=jacobian)
        np.testing.assert_allclose(hessian, exact, rtol=1e-4, atol=1e-4)

    np.testing.assert_allclose(offsets[0], offsets[1], rtol=2e-10, atol=2e-10)


def test_csv_bidirectional_nuts(comparison, tmp_path):
    model, other, cmdstanpy = comparison
    options = dict(
        chains=2,
        parallel_chains=2,
        iter_warmup=100,
        iter_sampling=120,
        thin=2,
        save_warmup=True,
        seed=42,
    )
    external = other.sample(
        data=DATA, **options, sig_figs=17, show_progress=False, output_dir=str(tmp_path)
    )
    loaded = load_csv(external.runset.csv_files, data=DATA, parameter_names=["mu", "sigma"])
    np.testing.assert_array_equal(loaded.draws(inc_warmup=True), external.draws(inc_warmup=True))
    np.testing.assert_array_equal(loaded.stan_variable("mu"), external.stan_variable("mu"))
    fit = model.sample(DATA, **options)
    paths = fit.to_csv(tmp_path / "pystan")
    imported = cmdstanpy.from_csv([str(p) for p in paths], method="sample")
    np.testing.assert_array_equal(imported.draws(inc_warmup=True), fit.draws(inc_warmup=True))
    np.testing.assert_array_equal(imported.inv_metric, fit.inverse_metric)
    np.testing.assert_array_equal(imported.step_size, fit.step_size)
    np.testing.assert_array_equal(imported.stan_variable("sigma"), fit.stan_variable("sigma"))
