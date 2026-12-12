"""Analytical fixtures for initialization on the unconstrained scale."""

from types import SimpleNamespace

import numpy as np
import pytest

from pystan._initialization import _regularized_covariance, prepare_initialization


class GaussianBound:
    num_params = 2
    param_names = ("x",)
    precision = np.array([[4.0, -1.0], [-1.0, 2.0]])
    center = np.array([0.3, -0.8])

    def unconstrain_params(self, params):
        return np.asarray(params["x"], dtype=np.float64)

    def constrain_params(self, theta, *, seed):
        return {"x": theta.copy()}

    def log_density_gradient(self, theta, *, jacobian):
        delta = theta - self.center
        grad = -(self.precision @ delta)
        return 0.5 * delta @ grad, grad

    def log_density_hessian(self, theta, *, jacobian, method):
        lp, grad = self.log_density_gradient(theta, jacobian=jacobian)
        return lp, grad, -self.precision

    def hessian_diagonal(self, theta, *, jacobian, method):
        return -np.diag(self.precision)


class GaussianModel:
    def bind(self, data, *, seed):
        return GaussianBound()

    def optimize(self, data, *, seed, jacobian, **kwargs):
        assert jacobian
        return SimpleNamespace(
            converged=True, lp=0.0, create_inits=lambda: {"x": GaussianBound.center}
        )

    def pathfinder(self, data, *, seed, num_draws, **kwargs):
        values = np.random.default_rng(seed).multivariate_normal(
            GaussianBound.center, np.linalg.inv(GaussianBound.precision), size=num_draws
        )
        values[0, 0] = np.nan
        return SimpleNamespace(num_draws_sampling=num_draws, variable=lambda name: values[:, None])


@pytest.mark.parametrize("metric", ["diag_e", "dense_e", "unit_e"])
@pytest.mark.parametrize("method", ["hessian", "pathfinder"])
def test_prepare_initialization(metric, method):
    kw = dict(seed=109, chains=4, metric=metric, method=method, options=None)
    inits, inv, info = prepare_initialization(GaussianModel(), {}, **kw)
    repeated, _, _ = prepare_initialization(GaussianModel(), {}, **kw)
    assert len(inits) == 4
    points = np.stack([x["x"] for x in inits])
    np.testing.assert_array_equal(points, np.stack([x["x"] for x in repeated]))
    assert np.isfinite(points).all() and len(np.unique(points, axis=0)) == 4
    assert info["method"] == method
    if metric == "unit_e":
        assert inv is None
    elif metric == "dense_e":
        np.linalg.cholesky(inv)
        if method == "hessian":
            np.testing.assert_allclose(inv, np.linalg.inv(GaussianBound.precision))
    elif method == "hessian":
        np.testing.assert_allclose(inv, 1 / np.diag(GaussianBound.precision))
    else:
        assert (inv > 0).all()
    if method == "pathfinder":
        assert info["valid_draws"] == 199


def test_regularization_and_limit():
    cov = _regularized_covariance(np.array([[1.0, 2.0], [2.0, 1.0]]), 0.01, precision=True)
    np.linalg.cholesky(cov)
    with pytest.raises(ValueError, match="finite"):
        _regularized_covariance([np.nan], 0.01)
    with pytest.raises(ValueError, match="max_dimension"):
        prepare_initialization(
            GaussianModel(),
            {},
            seed=1,
            chains=2,
            metric="dense_e",
            method="hessian",
            options={"max_dimension": 1},
        )
    with pytest.raises(ValueError, match="Jacobian"):
        prepare_initialization(
            GaussianModel(),
            {},
            seed=1,
            chains=2,
            metric="dense_e",
            method="hessian",
            options={"service_kwargs": {"jacobian": False}},
        )
