"""Experimental RMHMC: implicit equations, numerical geometry, and sampling."""

import os

import numpy as np
import pytest

from pystan import (
    CancellationToken,
    InferenceCancelled,
    IntegrationError,
    SoftAbsMetric,
    StanModel,
    generalized_leapfrog,
    inference_tree,
    sample_rmhmc,
)
from pystan._density import BoundModel

NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan toolchain not enabled"
)


def nonseparable(q, p):
    # Independent analytical Hamiltonian with a coupled, position-dependent
    # diagonal metric. No SoftAbs implementation is used in this reference.
    a = np.array([[0.3, 0.2], [-0.1, 0.4]])
    g = np.exp(a @ q)
    ratio = p**2 / g
    return (
        0.5 * (q @ q + np.log(g).sum() + ratio.sum()),
        q + 0.5 * a.T @ (1 - ratio),
        p / g,
    )


def phase_map(hamiltonian, state, step):
    q, p, _ = generalized_leapfrog(hamiltonian, *np.split(state, 2), step, atol=1e-13, rtol=1e-13)
    return np.concatenate((q, p))


def check_geometry(hamiltonian, state, step, *, tolerance=2e-6):
    d = len(state) // 2
    out = phase_map(hamiltonian, state, step)
    np.testing.assert_allclose(phase_map(hamiltonian, out, -step), state, atol=1e-11, rtol=1e-11)
    # Momentum-flip involution, used by the actual sampler.
    flipped = out.copy()
    flipped[d:] *= -1
    backward = phase_map(hamiltonian, flipped, step)
    backward[d:] *= -1
    np.testing.assert_allclose(backward, state, atol=1e-11, rtol=1e-11)
    # Central-difference derivative of the complete phase-space map, not
    # a derivative of the Hamiltonian or an assumption of volume preservation.
    h = 2e-5
    derivative = np.column_stack(
        [
            (
                phase_map(hamiltonian, state + h * direction, step)
                - phase_map(hamiltonian, state - h * direction, step)
            )
            / (2 * h)
            for direction in np.eye(2 * d)
        ]
    )
    j = np.block([[np.zeros((d, d)), np.eye(d)], [-np.eye(d), np.zeros((d, d))]])
    np.testing.assert_allclose(np.linalg.det(derivative), 1.0, atol=tolerance, rtol=0)
    np.testing.assert_allclose(derivative.T @ j @ derivative, j, atol=tolerance, rtol=0)


@pytest.mark.parametrize("step", [0.01, 0.09, -0.15])
def test_generalized_geometry(step):
    check_geometry(nonseparable, np.array([0.3, -0.4, 0.7, -0.2]), step)


def test_implicit_equations():
    # Verify both implicit roots against the defining equations. Recover
    # p_half independently using a converged scalar/vector iteration.
    q = np.array([0.4, 0.1])
    p = np.array([0.3, -0.5])
    q0, p0 = q.copy(), p.copy()
    eps = 0.12
    q1, p1, info = generalized_leapfrog(nonseparable, q, p, eps, atol=1e-13, rtol=0)
    ph = p.copy()
    for _ in range(100):
        ph = p - eps / 2 * nonseparable(q, ph)[1]
    np.testing.assert_allclose(ph, p - eps / 2 * nonseparable(q, ph)[1], atol=1e-13)
    np.testing.assert_allclose(
        q1, q + eps / 2 * (nonseparable(q, ph)[2] + nonseparable(q1, ph)[2]), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(p1, ph - eps / 2 * nonseparable(q1, ph)[1], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(q, q0)
    np.testing.assert_array_equal(p, p0)
    assert info.residual <= 1
    assert info.momentum_iterations > 1 and info.position_iterations > 1


def test_constant_metric_reduces_to_explicit_leapfrog():
    a = np.array([[1.0, 0.3], [0.3, 2.0]])
    q, p = np.array([0.7, -0.2]), np.array([-0.5, 0.4])
    eps = 0.2

    def H(q, p):
        return 0.5 * (q @ a @ q + p @ p), a @ q, p

    ph = p - eps / 2 * a @ q
    q1 = q + eps * ph
    expected = q1, ph - eps / 2 * a @ q1
    actual = generalized_leapfrog(H, q, p, eps)
    np.testing.assert_allclose(actual[:2], expected, atol=1e-13)
    assert actual[2].momentum_iterations == 2
    assert actual[2].position_iterations == 1


def test_local_energy_error_order():
    state = np.array([0.3, -0.4, 0.7, -0.2])
    initial = nonseparable(*np.split(state, 2))[0]
    errors = []
    for h in (0.08, 0.04, 0.02):
        errors.append(
            abs(nonseparable(*np.split(phase_map(nonseparable, state, h), 2))[0] - initial)
        )
    assert 6 < errors[0] / errors[1] < 10
    assert 6 < errors[1] / errors[2] < 10


def test_solver_failure_nonfinite_and_cancellation():
    q = np.array([0.4, 0.1])
    p = np.array([0.3, -0.5])
    with pytest.raises(IntegrationError, match="momentum"):
        generalized_leapfrog(nonseparable, q, p, 0.1, max_iterations=1)
    with pytest.raises(IntegrationError, match="Nonfinite"):
        generalized_leapfrog(nonseparable, [np.nan, 0], p, 0.1)
    with pytest.raises(ValueError, match="dimension"):
        generalized_leapfrog(nonseparable, q, [1.0], 0.1)
    token = CancellationToken()
    token.request()
    with pytest.raises(InferenceCancelled):
        generalized_leapfrog(nonseparable, q, p, 0.1, cancel_token=token)


class AnalyticBound(BoundModel):
    """Use analytic log-density derivatives with the real SoftAbs force path."""

    derivative_order = 3

    def __init__(self, precision, quartic=0.0, limit=None):
        self.precision = np.asarray(precision, dtype=float)
        self.num_params = len(self.precision)
        self.unconstrained_param_names = tuple(f"x.{i + 1}" for i in range(self.num_params))
        self.quartic = quartic
        self.limit = limit

    def log_density_hessian(self, theta, **kwargs):
        q = np.asarray(theta, dtype=float)
        if self.limit is not None and np.max(np.abs(q)) > self.limit:
            raise RuntimeError("reference model rejected position")
        return (
            -0.5 * q @ self.precision @ q - self.quartic * np.sum(q**4),
            -self.precision @ q - 4 * self.quartic * q**3,
            -self.precision - np.diag(12 * self.quartic * q**2),
        )

    def third_product_batch(self, theta, direction, second_direction=None, **kwargs):
        lp, grad, _ = self.log_density_hessian(theta)
        u = np.asarray(direction)
        v = u if second_direction is None else np.asarray(second_direction)
        return (
            np.full(len(u), lp),
            np.broadcast_to(grad, u.shape),
            -24 * self.quartic * theta * u * v,
        )

    def constrain_params(self, theta, **kwargs):
        return {"x": np.asarray(theta), "empty": np.empty((0, 2))}


def test_softabs_geometry_and_force_independent_reference():
    b = AnalyticBound([[1.0, 0.3], [0.3, 1.5]], quartic=0.2)
    q = np.array([0.35, -0.6])
    p = np.array([0.9, -0.1])
    alpha = 1.2
    # Independent directional force: full Hessian directional matrices.
    lp, grad, hess = b.log_density_hessian(q)
    metric = SoftAbsMetric.from_hessian(-hess, alpha=alpha)
    vel = metric.solve(p)
    force = -grad.copy()
    for i in range(2):
        d = np.zeros((2, 2))
        d[i, i] = 24 * b.quartic * q[i]
        dG = metric.directional(d)
        force[i] += 0.5 * (np.trace(metric.solve(dG)) - vel @ dG @ vel)
    energy, dq, dp = b.softabs_hamiltonian(q, p, alpha=alpha)
    np.testing.assert_allclose(dq, force, atol=1e-12)
    np.testing.assert_allclose(dp, vel, atol=1e-12)
    assert energy == pytest.approx(-lp + 0.5 * (metric.logdet + p @ vel))
    check_geometry(lambda q, p: b.softabs_hamiltonian(q, p, alpha=alpha), np.r_[q, p], 0.08)


def test_rejected_transition_is_atomic():
    b = AnalyticBound(np.eye(1))
    fit = b.sample_rmhmc(
        initial_position=[1.0],
        chains=1,
        iter_warmup=0,
        iter_sampling=3,
        max_iterations=1,
        step_size=0.1,
        n_steps=2,
        seed=4,
    )
    np.testing.assert_array_equal(fit.unconstrained, np.ones((1, 3, 1)))
    assert fit.sample_stats["diverging"].all()
    assert not fit.sample_stats["accepted"].any()
    assert (fit.sample_stats["failure"] == "momentum").all()
    assert (fit.sample_stats["implicit_iterations"] == 1).all()
    assert (fit.sample_stats["acceptance_rate"] == 0).all()
    b = AnalyticBound(np.eye(1), limit=0.0001)
    fit = b.sample_rmhmc(chains=1, iter_warmup=0, iter_sampling=2, step_size=0.2, seed=4)
    assert (fit.sample_stats["failure"] == "model").all()
    assert (fit.unconstrained == 0).all()


def test_reverse_check_rejects_loose_solves():
    b = AnalyticBound(np.eye(1), quartic=0.2)
    fit = b.sample_rmhmc(
        initial_position=[0.6],
        chains=1,
        iter_warmup=0,
        iter_sampling=8,
        n_steps=2,
        step_size=0.15,
        solver_atol=1e-3,
        solver_rtol=0.0,
        reverse_atol=1e-12,
        reverse_rtol=0.0,
        seed=42,
    )
    failed = fit.sample_stats["failure"] == "reverse"
    assert failed.any()
    assert (fit.sample_stats["reverse_error"][failed] > 1).all()
    assert not fit.sample_stats["accepted"][failed].any()
    previous = np.concatenate(([[0.6]], fit.unconstrained[0, :-1]), axis=0)
    np.testing.assert_array_equal(fit.unconstrained[0, failed[0]], previous[failed[0]])


def test_adaptation_reproducibility_and_result_shapes():
    b = AnalyticBound(np.eye(2), quartic=0.05)
    kw = dict(
        chains=2,
        iter_warmup=20,
        iter_sampling=12,
        step_size=0.12,
        max_step_size=0.4,
        seed=9,
        n_steps=(2, 4),
        initial_position=[[0.2, -0.1], [0.3, 0.5]],
    )
    fit = sample_rmhmc(b, save_warmup=True, **kw)
    other = b.sample_rmhmc(save_warmup=False, constrain=False, **kw)
    np.testing.assert_array_equal(fit.unconstrained, other.unconstrained)
    for k in fit.sample_stats:
        np.testing.assert_array_equal(fit.sample_stats[k], other.sample_stats[k])
    assert fit.unconstrained.shape == (2, 12, 2)
    assert fit.warmup_unconstrained.shape == (2, 20, 2)
    assert other.warmup_unconstrained.shape == (2, 0, 2)
    assert fit["empty"].shape == (2, 12, 0, 2)
    assert not np.array_equal(fit.unconstrained[0], fit.unconstrained[1])
    np.testing.assert_array_equal(
        fit.sample_stats["step_size"], np.broadcast_to(fit.final_step_size[:, None], (2, 12))
    )
    assert np.all(fit.final_step_size <= 0.4 + 1e-15)
    assert (np.ptp(fit.warmup_sample_stats["step_size"], axis=1) > 0).all()
    assert not other.posterior
    xr = pytest.importorskip("xarray")
    if not hasattr(xr, "DataTree"):
        pytest.skip("xarray DataTree unavailable")
    tree = fit.to_datatree()
    np.testing.assert_array_equal(tree["posterior"]["x"], fit["x"])
    np.testing.assert_array_equal(tree["warmup_posterior"]["x"], fit.warmup_unconstrained)
    np.testing.assert_array_equal(tree["sample_stats"]["accepted"], fit.sample_stats["accepted"])
    assert tree["posterior"]["empty"].shape == (2, 12, 0, 2)
    assert "posterior" not in other.to_datatree().children
    np.testing.assert_array_equal(fit.to_xarray()["x"], fit.variable("x"))
    assert "warmup_posterior" not in inference_tree(fit, save_warmup=False).children
    np.testing.assert_array_equal(
        tree["rmhmc_tuning"]["initial_position"], fit.initial_unconstrained
    )
    assert tree["rmhmc_tuning"].attrs["n_steps_min"] == 2


def test_zero_dimensional_model():
    b = AnalyticBound(np.empty((0, 0)))
    fit = b.sample_rmhmc(chains=2, iter_warmup=0, iter_sampling=3, seed=1)
    assert fit.unconstrained.shape == (2, 3, 0)
    assert fit.sample_stats["accepted"].all()
    assert not fit.sample_stats["diverging"].any()
    assert not fit.adapt_step_size


@pytest.mark.parametrize(
    "bad",
    [
        dict(chains=0),
        dict(n_steps=0),
        dict(n_steps=(5, 2)),
        dict(step_size=0.0),
        dict(alpha=np.inf),
        dict(target_accept=1.0),
        dict(initial_position=[np.nan]),
        dict(seed=-1),
        dict(solver_atol=0.0),
    ],
)
def test_configuration_errors(bad):
    b = AnalyticBound(np.eye(1))
    with pytest.raises((ValueError, TypeError)):
        b.sample_rmhmc(**bad)


def test_lower_derivative_mode_and_invalid_initial_position():
    b = AnalyticBound(np.eye(1))
    b.derivative_order = 2
    with pytest.raises(ValueError, match="derivatives='third'"):
        b.sample_rmhmc()
    b = AnalyticBound(np.eye(1), limit=0.1)
    with pytest.raises(IntegrationError, match="reference model rejected"):
        b.sample_rmhmc(initial_position=[1.0])


def test_gaussian_sampling_moments():
    precision = np.array([[1.0, 0.4], [0.4, 1.8]])
    b = AnalyticBound(precision)
    fit = b.sample_rmhmc(
        chains=2,
        iter_warmup=100,
        iter_sampling=500,
        seed=2026,
        step_size=0.3,
        max_step_size=0.6,
        n_steps=(3, 7),
        alpha=2.0,
    )
    draws = fit.unconstrained.reshape(-1, 2)
    np.testing.assert_allclose(draws.mean(0), np.zeros(2), atol=0.16, rtol=0)
    np.testing.assert_allclose(np.cov(draws.T), np.linalg.inv(precision), atol=0.20, rtol=0)
    assert fit.sample_stats["acceptance_rate"].mean() > 0.75
    assert not fit.sample_stats["diverging"].any()


def test_nonconstant_metric_sampling_moments():
    # Proper non-Gaussian target; quadrature supplies independent moments.
    b = AnalyticBound(np.eye(1), quartic=0.2)
    x = np.linspace(-8, 8, 20001)
    density = np.exp(-(x**2) / 2 - 0.2 * x**4)
    variance = np.trapezoid(x**2 * density, x) / np.trapezoid(density, x)
    fit = b.sample_rmhmc(
        chains=2,
        iter_warmup=100,
        iter_sampling=600,
        seed=89,
        step_size=0.2,
        max_step_size=0.4,
        n_steps=(3, 7),
        alpha=1.0,
    )
    assert abs(fit.unconstrained.mean()) < 0.13
    assert abs(fit.unconstrained.var() - variance) < 0.13
    assert fit.sample_stats["acceptance_rate"].mean() > 0.7
    assert fit.sample_stats["diverging"].mean() < 0.1


@pytest.fixture(scope="module")
def native_model():
    return StanModel(
        model_code="""parameters { real x; real<lower=0> s; vector[0] empty; }
    model { target += -0.5*square(x) - 0.1*square(square(x)); s ~ exponential(1); }""",
        derivatives="third",
        services="lazy",
        build_profile="fast-build",
        build_jobs=1,
    )


@pytest.mark.native
@NATIVE
def test_native_rmhmc_geometry(native_model):
    bound = native_model.bind({}, seed=1)
    check_geometry(bound.softabs_hamiltonian, np.array([0.3, -0.1, 0.4, -0.5]), 0.07)


@pytest.mark.native
@NATIVE
def test_native_rmhmc_sampling(native_model):
    kwargs = dict(
        chains=2,
        iter_warmup=15,
        iter_sampling=20,
        save_warmup=True,
        step_size=0.15,
        max_step_size=0.3,
        n_steps=(2, 4),
        seed=8,
    )
    fit = native_model.sample_rmhmc({}, **kwargs)
    # Actual Stan transforms, including a zero-size parameter.
    np.testing.assert_allclose(fit["x"], fit.unconstrained[:, :, 0])
    np.testing.assert_allclose(fit["s"], np.exp(fit.unconstrained[:, :, 1]))
    assert fit["empty"].shape == (2, 20, 0)
    assert fit.sample_stats["accepted"].mean() > 0.5
    assert not fit.sample_stats["diverging"].any()
    expected_lp = -0.5 * fit["x"] ** 2 - 0.1 * fit["x"] ** 4 - fit["s"] + fit.unconstrained[:, :, 1]
    np.testing.assert_allclose(fit.sample_stats["lp"], expected_lp, atol=1e-10)
    np.testing.assert_array_equal(
        fit.sample_stats["step_size"], np.broadcast_to(fit.final_step_size[:, None], (2, 20))
    )
    second = native_model.bind({}, seed=8, batch_workers=2).sample_rmhmc(**kwargs)
    np.testing.assert_allclose(second.unconstrained, fit.unconstrained, atol=1e-12, rtol=1e-12)
