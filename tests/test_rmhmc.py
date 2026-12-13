"""Experimental RMHMC: implicit equations, numerical geometry, and sampling."""

import os

import numpy as np
import pytest

from pystan import CancellationToken, InferenceCancelled
from pystan._density import BoundModel
from pystan.compatibility import (
    IntegrationError,
    SoftAbsMetric,
    StanModel,
    generalized_leapfrog,
    inference_tree,
    sample_rmhmc,
)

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


class CheckpointBound(AnalyticBound):
    """Independent analytical target, including an explicit test-only identity."""

    def _rmhmc_identity(self):
        return {
            "precision": self.precision.tolist(),
            "quartic": self.quartic,
            "limit": self.limit,
            "parameters": list(self.unconstrained_param_names),
        }

    def _fork(self):
        return CheckpointBound(self.precision.copy(), self.quartic, self.limit)

    def close(self):
        pass


def assert_same_rmhmc(a, b):
    np.testing.assert_array_equal(a.unconstrained, b.unconstrained)
    np.testing.assert_array_equal(a.warmup_unconstrained, b.warmup_unconstrained)
    np.testing.assert_array_equal(a.initial_unconstrained, b.initial_unconstrained)
    np.testing.assert_array_equal(a.final_step_size, b.final_step_size)
    np.testing.assert_array_equal(a.initial_step_sizes, b.initial_step_sizes)
    np.testing.assert_array_equal(a.step_search_evaluations, b.step_search_evaluations)
    for first, second in [
        (a.sample_stats, b.sample_stats),
        (a.warmup_sample_stats, b.warmup_sample_stats),
        (a.posterior, b.posterior),
        (a.warmup_posterior, b.warmup_posterior),
    ]:
        assert first.keys() == second.keys()
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])


def test_automatic_initial_step_and_independent_probe_rng():
    b = CheckpointBound(np.eye(1), quartic=0.1)
    kw = dict(
        chains=1,
        iter_warmup=0,
        iter_sampling=8,
        seed=13,
        max_step_size=0.4,
        n_steps=(2, 4),
        adapt_step_size=False,
    )
    auto = b.sample_rmhmc(step_size="auto", **kw)
    assert 1e-5 <= auto.initial_step_sizes[0] <= 0.4
    assert auto.step_search_evaluations[0] > 0
    assert auto.completed and auto.transitions_completed == 8
    fixed = b.sample_rmhmc(step_size=auto.initial_step_sizes[0], **kw)
    # The search must not consume any sampling RNG values, or retain probe positions.
    np.testing.assert_array_equal(auto.unconstrained, fixed.unconstrained)
    for key in auto.sample_stats:
        np.testing.assert_array_equal(auto.sample_stats[key], fixed.sample_stats[key])
    assert fixed.step_search_evaluations[0] == 0
    with pytest.raises(IntegrationError, match="No acceptable initial"):
        b.sample_rmhmc(step_size="auto", max_iterations=1, step_search_iterations=3, **kw)


@pytest.mark.parametrize("save_warmup", [True, False])
@pytest.mark.parametrize("dimension", [0, 2])
def test_rmhmc_parallel_checkpoint_roundtrip(tmp_path, save_warmup, dimension):
    b = CheckpointBound(np.eye(dimension), quartic=0.1)
    kw = dict(
        chains=3,
        iter_warmup=5,
        iter_sampling=9,
        step_size="auto",
        seed=42,
        max_step_size=0.3,
        n_steps=(1, 3),
        save_warmup=save_warmup,
    )
    expected = b.sample_rmhmc(**kw)
    parallel = b.sample_rmhmc(parallel_chains=2, **kw)
    assert_same_rmhmc(expected, parallel)
    path = tmp_path / "rmhmc.zip"
    first = b.sample_rmhmc(
        checkpoint_path=path, checkpoint_every=2, max_transitions=3, parallel_chains=2, **kw
    )
    assert first.transitions_completed == 3 and not first.completed
    assert first.unconstrained.shape == (3, 0, dimension)
    assert first.warmup_unconstrained.shape == (3, 3 if save_warmup else 0, dimension)
    middle = b.resume_rmhmc(path, max_transitions=4, checkpoint_every=3)
    assert middle.transitions_completed == 7 and not middle.completed
    assert middle.unconstrained.shape == (3, 2, dimension)
    final = b.resume_rmhmc(path, parallel_chains=3)
    assert final.completed and final.transitions_completed == 14
    assert_same_rmhmc(expected, final)
    # Completed schedules can be extended without new warmup or RNG reset.
    extended = b.resume_rmhmc(path, iter_sampling=13, parallel_chains=2)
    expected_long = b.sample_rmhmc(**{**kw, "iter_sampling": 13})
    assert extended.completed and extended.transitions_completed == 18
    assert_same_rmhmc(expected_long, extended)


def test_rmhmc_checkpoint_failure_barrier_and_identity(tmp_path, monkeypatch):
    from pystan import _rmhmc
    from pystan._rmhmc_checkpoint import read_metadata

    b = CheckpointBound(np.eye(1), quartic=0.1)
    kw = dict(
        chains=1,
        iter_warmup=2,
        iter_sampling=5,
        step_size=0.1,
        max_step_size=0.3,
        n_steps=1,
        seed=32,
        save_warmup=True,
    )
    expected = b.sample_rmhmc(**kw)
    path = tmp_path / "rmhmc.zip"
    initial = b.sample_rmhmc(checkpoint_path=path, max_transitions=0, **kw)
    assert initial.transitions_completed == 0 and not initial.completed
    assert read_metadata(path)["completed"] == 0
    with pytest.raises(FileExistsError):
        b.sample_rmhmc(checkpoint_path=path, **kw)
    with pytest.raises(ValueError, match="target or numerical environment"):
        CheckpointBound(np.eye(1), quartic=0.2).resume_rmhmc(path)
    with pytest.raises(ValueError, match="Cannot shorten"):
        b.resume_rmhmc(path, iter_sampling=4)
    original = _rmhmc._transition
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RuntimeError("Injected transition failure")
        return original(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(_rmhmc, "_transition", fail)
        with pytest.raises(RuntimeError, match="Injected transition failure"):
            b.resume_rmhmc(path, checkpoint_every=2)
    # A successful block of two transitions was committed. One more transition
    # ran in the failed block, but its state/draw must not reach the archive.
    assert read_metadata(path)["completed"] == 2
    actual = b.resume_rmhmc(path)
    assert_same_rmhmc(expected, actual)


def test_rmhmc_checkpoint_checksum_and_array_validation(tmp_path):
    import io
    import zipfile

    from pystan import _checkpoint

    b = CheckpointBound(np.eye(1))
    path = tmp_path / "rmhmc.zip"
    b.sample_rmhmc(
        chains=1,
        iter_warmup=0,
        iter_sampling=2,
        n_steps=1,
        seed=9,
        checkpoint_path=path,
        max_transitions=1,
    )
    metadata, state = _checkpoint.read_checkpoint(path)
    corrupt = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(corrupt, "w") as new:
        new.writestr("manifest.json", old.read("manifest.json"))
        new.writestr("state.bin", state[:-1] + bytes([state[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        b.resume_rmhmc(corrupt)
    # Valid outer checksums, but malformed numeric payload.
    with np.load(io.BytesIO(state), allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["position"] = np.zeros((1, 2))
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    _checkpoint.write_checkpoint(corrupt, metadata, buf.getvalue(), overwrite=True)
    with pytest.raises(ValueError, match="array"):
        b.resume_rmhmc(corrupt)


def test_rmhmc_checkpoint_cancel_preserves_prefix(tmp_path, monkeypatch):
    from pystan import _rmhmc
    from pystan._rmhmc_checkpoint import read_metadata

    b = CheckpointBound(np.eye(1))
    path = tmp_path / "cancel.zip"
    kw = dict(
        chains=1,
        iter_warmup=2,
        iter_sampling=4,
        step_size=0.1,
        max_step_size=0.3,
        n_steps=1,
        seed=32,
        save_warmup=True,
    )
    expected = b.sample_rmhmc(**kw)
    token = CancellationToken()
    original = _rmhmc._transition
    calls = 0

    def cancel(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            token.request()
        return original(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(_rmhmc, "_transition", cancel)
        with pytest.raises(InferenceCancelled):
            b.sample_rmhmc(checkpoint_path=path, checkpoint_every=2, cancel_token=token, **kw)
    assert read_metadata(path)["completed"] == 2
    assert_same_rmhmc(expected, b.resume_rmhmc(path))


@pytest.mark.native
@NATIVE
def test_native_rmhmc_parallel_resume(native_model, tmp_path):
    kw = dict(
        chains=3,
        iter_warmup=4,
        iter_sampling=6,
        save_warmup=True,
        step_size="auto",
        max_step_size=0.3,
        n_steps=(1, 2),
        seed=21,
        batch_workers=2,
    )
    serial = native_model.sample_rmhmc({}, **kw)
    parallel = native_model.sample_rmhmc({}, parallel_chains=2, **kw)
    assert_same_rmhmc(serial, parallel)
    path = tmp_path / "native-rmhmc.zip"
    partial = native_model.sample_rmhmc(
        {}, parallel_chains=2, checkpoint_path=path, checkpoint_every=2, max_transitions=3, **kw
    )
    assert not partial.completed
    resumed = native_model.resume_rmhmc(path, {}, parallel_chains=3)
    assert_same_rmhmc(serial, resumed)
    with pytest.raises(ValueError, match="target or numerical environment"):
        native_model.bind({}, seed=22, batch_workers=2).resume_rmhmc(path)


@pytest.mark.native
@NATIVE
def test_native_rmhmc_worker_reuse(native_model):
    from concurrent.futures import ThreadPoolExecutor

    b = native_model.bind({}, seed=9, batch_workers=2)
    points = np.array([[0.1, -0.3], [0.2, 0.1], [0.3, 0.2]])
    try:
        expected = b.log_density_gradient_batch(points)
        pool = b._workers._pool
        assert pool is not None
        b.log_density_hessian_batch(points)
        b.third_product_batch(points, np.ones(2))
        assert b._workers._pool is pool
        with ThreadPoolExecutor(max_workers=2) as outer:
            for result in outer.map(b.log_density_gradient_batch, [points, points]):
                np.testing.assert_array_equal(result[0], expected[0])
                np.testing.assert_array_equal(result[1], expected[1])
        assert b._workers._pool is pool
        with pytest.raises(RuntimeError):
            b.third_product_batch(points, np.full(2, np.nan))
        assert b._workers._pool is None
        np.testing.assert_array_equal(b.log_prob_batch(points), b.log_prob_batch(points))
        assert b._workers._pool is not None
        b.close()
        assert b._workers._pool is None
        np.testing.assert_array_equal(b.log_density_gradient_batch(points)[1], expected[1])
    finally:
        b.close()


@pytest.mark.parametrize("threshold,expected,probes", [(0.075, 0.05, 2), (0.03, 0.025, 2)])
def test_initial_step_search_brackets_and_reuses_probe(monkeypatch, threshold, expected, probes):
    from pystan import _rmhmc

    random_values = []

    def evaluate(system, q, rng, step, *args):
        random_values.append(rng.random())
        return q, {"diverging": step > threshold, "acceptance_rate": float(step <= threshold)}

    monkeypatch.setattr(_rmhmc, "_transition", evaluate)
    step, count = _rmhmc._find_step(
        None,
        np.zeros(1),
        np.random.default_rng(42),
        1e-5,
        1.0,
        10,
        {"cancel_token": None},
        1e-8,
        1e-8,
        1000,
    )
    assert step == expected and count == probes
    assert len(set(random_values)) == 1


def test_rmhmc_checkpoint_metadata_preview_and_lock(tmp_path, monkeypatch):
    import zipfile

    from filelock import FileLock, Timeout

    from pystan._rmhmc_checkpoint import read_metadata

    b = CheckpointBound(np.eye(1))
    path = tmp_path / "rmhmc.zip"
    # A huge schedule with a zero-transition budget must not allocate the
    # full planned output (especially the fixed-width diagnostic strings).
    partial = b.sample_rmhmc(
        chains=1,
        iter_warmup=0,
        iter_sampling=10**9,
        seed=3,
        checkpoint_path=path,
        max_transitions=0,
    )
    assert partial.unconstrained.shape == (1, 0, 1)
    assert path.stat().st_size < 100_000
    original = zipfile.ZipFile.read

    def manifest_only(self, name, *args, **kwargs):
        assert name != "state.bin"
        return original(self, name, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(zipfile.ZipFile, "read", manifest_only)
        assert read_metadata(path)["completed"] == 0
    with FileLock(str(path.resolve()) + ".lock", timeout=0), pytest.raises(Timeout):
        b.resume_rmhmc(path, max_transitions=0)
