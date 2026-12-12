"""Bound-model third-order AD and spectral metric regression tests."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pystan import _build
from pystan._bundle import _snapshot, read_bundle, write_bundle
from pystan.compatibility import SoftAbsMetric, StanModel

NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan toolchain not enabled"
)
CODE = """data { real a; }
parameters { vector[2] x; real<lower=0> s; }
model { target += -a*exp(x[1]) - square(x[1]*x[2]) - s; }
"""


def reference(theta, jacobian=True):
    x, y, z = theta
    ax, sz = 1.2 * np.exp(x), np.exp(z)
    lp = -ax - x * x * y * y - sz + jacobian * z
    g = np.array([-ax - 2 * x * y * y, -2 * x * x * y, -sz + jacobian])
    h = np.array([[-ax - 2 * y * y, -4 * x * y, 0], [-4 * x * y, -2 * x * x, 0], [0, 0, -sz]])
    third = np.zeros((3, 3, 3))
    third[0, 0, 0] = -ax
    third[2, 2, 2] = -sz
    third[0, 0, 1] = third[0, 1, 0] = third[1, 0, 0] = -4 * y
    third[0, 1, 1] = third[1, 0, 1] = third[1, 1, 0] = -4 * x
    return lp, g, h, third


def assert_parts(actual, expected, **kwargs):
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10, **kwargs)


def test_third_build_flags_and_bundle(tmp_path):
    assert _build._build_settings(derivatives="third")[2] == "third"
    flags, _ = _build._model_flags(None, None, "default", "portable", "third")
    assert any(flag.endswith("STAN_MODEL_FVAR_VAR") for flag in flags)
    assert any(flag.endswith("PS_MODEL_THIRD") for flag in flags)
    files, header = _snapshot(CODE, [])
    bundle = write_bundle(tmp_path / "model.zip", files, header, (), "test", derivatives="third")
    metadata, restored = read_bundle(bundle)
    assert metadata["derivatives"] == "third"
    assert restored == files


@pytest.mark.parametrize("alpha", [0.01, 1.0, 10.0, 1e4])
def test_softabs_spectral_and_directional(alpha):
    rng = np.random.default_rng(42)
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    spectrum = np.array([-2.0, 0.0, 0.0, 2.0, 2.0])
    a = (q * spectrum) @ q.T
    e = rng.normal(size=(5, 5))
    e = (e + e.T) / 2
    metric = SoftAbsMetric.from_hessian(a, alpha=alpha)
    expected = np.array(
        [
            2 / np.tanh(2 * alpha),
            1 / alpha,
            1 / alpha,
            2 / np.tanh(2 * alpha),
            2 / np.tanh(2 * alpha),
        ]
    )
    np.testing.assert_allclose(metric.matrix, (q * expected) @ q.T, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(metric.logdet, np.log(expected).sum(), atol=1e-10)
    np.testing.assert_allclose(metric.matrix @ metric.solve(e), e, atol=1e-9)
    np.testing.assert_allclose(metric.matrix @ metric.solve(e[:, 0]), e[:, 0], atol=1e-9)
    # Central difference is an independent verification, never used in implementation.
    step = min(1e-5, 1e-3 / alpha)
    plus = SoftAbsMetric.from_hessian(a + step * e, alpha=alpha).matrix
    minus = SoftAbsMetric.from_hessian(a - step * e, alpha=alpha).matrix
    np.testing.assert_allclose(
        metric.directional(e), (plus - minus) / (2 * step), atol=1e-7, rtol=2e-6
    )
    assert not metric.eigenvalues.flags.writeable
    assert metric.sample_momentum(rng).shape == (5,)


def test_softabs_degenerate_and_extreme_spectrum():
    metric = SoftAbsMetric.from_hessian(np.diag([-2.0, 0.0, 2.0]), alpha=100.0)
    np.testing.assert_array_equal(
        metric.divided_differences, [[-1.0, -0.995, 0.0], [-0.995, 0.0, 0.995], [0.0, 0.995, 1.0]]
    )
    metric = SoftAbsMetric.from_hessian(np.diag([0.0, 1e-12, 1e-11]), alpha=2.0)
    expected = 2 / 3 * (metric.eigenvalues[:, None] + metric.eigenvalues[None, :])
    np.testing.assert_allclose(metric.divided_differences, expected, atol=1e-25, rtol=1e-12)
    metric = SoftAbsMetric.from_hessian(np.diag([-1e300, 1e300]), alpha=1e300)
    np.testing.assert_array_equal(metric.divided_differences, [[-1.0, 0.0], [0.0, 1.0]])
    zero = SoftAbsMetric.from_hessian(np.empty((0, 0)))
    assert zero.logdet == 0
    assert zero.matrix.shape == (0, 0)
    assert zero.solve([]).shape == (0,)
    assert zero.directional(np.empty((0, 0))).shape == (0, 0)
    for alpha in (0.0, -1.0, np.nan, np.inf, 1e-320):
        with pytest.raises(ValueError, match="alpha"):
            SoftAbsMetric.from_hessian(np.eye(2), alpha=alpha)
    with pytest.raises(ValueError, match="symmetric"):
        SoftAbsMetric.from_hessian([[0, 2], [1, 0]])
    with pytest.raises(ValueError, match="shape"):
        metric.directional(np.eye(3))


@pytest.fixture(scope="module")
def model():
    return StanModel(
        model_code=CODE,
        derivatives="third",
        services="lazy",
        build_jobs=1,
        build_profile="fast-build",
    )


@pytest.mark.native
@NATIVE
@pytest.mark.parametrize("propto", [False, True])
@pytest.mark.parametrize("jacobian", [False, True])
def test_bound_third_analytic(model, propto, jacobian):
    bound = model.bind({"a": 1.2}, batch_workers=2)
    assert bound.derivative_order == 3
    theta = np.array([0.3, -0.4, 0.6])
    u = np.array([1.0, 2.0, 3.0])
    v = np.array([-0.3, 0.5, 1.0])
    lp, g, h, t = reference(theta, jacobian)
    kw = dict(propto=propto, jacobian=jacobian)
    assert_parts(bound.log_density_hessian(theta, **kw), (lp, g, h))
    assert_parts(bound.third_product(theta, u, v, **kw), (lp, g, np.einsum("ijk,j,k->i", t, u, v)))
    assert_parts(bound.third_product(theta, u, **kw), (lp, g, np.einsum("ijk,j,k->i", t, u, u)))
    dh = np.einsum("ijk,k->ij", t, u)
    np.testing.assert_allclose(bound.hessian_directional_derivative(theta, u, **kw), dh, atol=1e-10)
    np.testing.assert_allclose(
        bound.hessian_directional_columns(theta, u, [2, 0, 2], **kw), dh[:, [2, 0, 2]], atol=1e-10
    )
    assert bound.hessian_directional_columns(theta, u, [], **kw).shape == (3, 0)
    assert_parts(bound.third_product(theta, np.zeros(3), v, **kw), (lp, g, np.zeros(3)))


@pytest.mark.native
@NATIVE
def test_bound_batch_parallel(model):
    serial = model.bind({"a": 1.2}, seed=42)
    parallel = model.bind({"a": 1.2}, seed=42, batch_workers=3)
    rng = np.random.default_rng(23)
    points = rng.normal(size=(7, 3))
    u = rng.normal(size=(7, 3))
    v = rng.normal(size=3)
    kw = dict(propto=False, jacobian=True)
    expected = list(map(reference, points))
    assert_parts(
        parallel.log_density_hessian_batch(points, **kw),
        tuple(np.stack(a) for a in list(zip(*expected, strict=True))[:3]),
    )
    assert_parts(
        parallel.log_density_hessian_batch(points, **kw),
        serial.log_density_hessian_batch(points, **kw),
    )
    assert_parts(
        parallel.log_density_gradient_batch(points, **kw),
        serial.log_density_gradient_batch(points, **kw),
    )
    np.testing.assert_allclose(
        parallel.log_prob_batch(points, **kw), serial.log_prob_batch(points, **kw)
    )
    for p, d, e in [
        (points, u, v),
        (points, v, v),
        (points[0], u, v),
        (points[0], v, u),
        (points, u, u),
    ]:

        def row(a, i):
            return a[i] if a.ndim == 2 else a

        refs = [serial.third_product(row(p, i), row(d, i), row(e, i), **kw) for i in range(7)]
        assert_parts(
            parallel.third_product_batch(p, d, e, **kw),
            tuple(np.stack(a) for a in zip(*refs, strict=True)),
        )
    for p, d in [(points, u), (points, v), (points[0], u)]:
        refs = [
            serial.hessian_vector_product(
                p[i] if p.ndim == 2 else p, d[i] if d.ndim == 2 else d, **kw
            )
            for i in range(7)
        ]
        assert_parts(
            parallel.hessian_vector_product_batch(p, d, **kw),
            tuple(np.stack(a) for a in zip(*refs, strict=True)),
        )
    empty = np.empty((0, 3))
    assert [a.shape for a in parallel.log_density_hessian_batch(empty)] == [(0,), (0, 3), (0, 3, 3)]
    assert [a.shape for a in parallel.third_product_batch(empty, v)] == [(0,), (0, 3), (0, 3)]
    assert [a.shape for a in parallel.hessian_vector_product_batch(v, empty)] == [(0,), (0, 3)]
    with pytest.raises(ValueError, match="row counts"):
        parallel.third_product_batch(points, u[:-1])
    with pytest.raises(ValueError, match="matrix"):
        parallel.third_product_batch(v, v)
    with pytest.raises(RuntimeError, match="finite"):
        parallel.third_product_batch(points, np.full(3, np.nan))
    # Recovery and simultaneous callers using the same set of bound contexts.
    with ThreadPoolExecutor(2) as pool:
        results = list(
            pool.map(lambda p: parallel.third_product_batch(p, u, v), (points, points + 0.1))
        )
    for p, result in zip((points, points + 0.1), results, strict=True):
        assert_parts(result, serial.third_product_batch(p, u, v))


@pytest.mark.native
@NATIVE
def test_bound_softabs_hamiltonian(model):
    bound = model.bind({"a": 1.2}, batch_workers=2)
    q = np.array([0.3, -0.4, 0.6])
    p = np.array([-0.3, 0.5, 1.0])
    u = np.array([1.0, 2.0, 3.0])
    alpha = 2.3
    lp, grad, metric, dg = bound.softabs_metric_directional(q, u, alpha=alpha)
    expected_lp, expected_g, h, t = reference(q)
    np.testing.assert_allclose(lp, expected_lp)
    np.testing.assert_allclose(grad, expected_g)
    np.testing.assert_allclose(metric.matrix, SoftAbsMetric.from_hessian(-h, alpha=alpha).matrix)
    np.testing.assert_allclose(dg, metric.directional(-np.einsum("ijk,k->ij", t, u)), atol=1e-10)
    energy, dq, dp = bound.softabs_hamiltonian(q, p, alpha=alpha)
    velocity = metric.solve(p)
    expected = -grad.copy()
    for i in range(3):
        d = metric.directional(-t[:, :, i])
        expected[i] += 0.5 * (np.trace(metric.solve(d)) - velocity @ d @ velocity)
    np.testing.assert_allclose(dq, expected, atol=1e-10)
    np.testing.assert_allclose(dp, velocity, atol=1e-10)
    np.testing.assert_allclose(energy, -lp + 0.5 * (metric.logdet + p @ velocity))

    # Independently differentiate the energy using exact Hessian evaluations.
    def H(q, p):
        lp, _, g = bound.softabs_metric(q, alpha=alpha)
        return -lp + 0.5 * (g.logdet + p @ g.solve(p))

    eye = np.eye(3)
    eps = 1e-5
    np.testing.assert_allclose(
        dq, [(H(q + eps * d, p) - H(q - eps * d, p)) / (2 * eps) for d in eye], atol=1e-8
    )
    np.testing.assert_allclose(
        dp, [(H(q, p + eps * d) - H(q, p - eps * d)) / (2 * eps) for d in eye], atol=1e-8
    )


@pytest.mark.native
@NATIVE
def test_bound_zero_and_probability_models(tmp_path):
    m = StanModel(
        model_code="data { int<lower=0> N; } parameters { vector[N] x; } model { x ~ normal(0,1); target += 2; }",
        derivatives="third",
        services="lazy",
        build_jobs=1,
        build_profile="fast-build",
    )
    b = m.bind({"N": 0}, batch_workers=2)
    assert_parts(b.third_product([], []), (2.0, np.empty(0), np.empty(0)))
    assert [a.shape for a in b.log_density_hessian_batch(np.empty((4, 0)))] == [
        (4,),
        (4, 0),
        (4, 0, 0),
    ]
    assert_parts(
        b.third_product_batch(np.empty((4, 0)), []),
        (np.full(4, 2.0), np.empty((4, 0)), np.empty((4, 0))),
    )
    assert b.hessian_directional_derivative([], []).shape == (0, 0)
    assert_parts(b.softabs_hamiltonian([], []), (-2.0, np.empty(0), np.empty(0)))
    # This exercises a probability function, not just arithmetic, in mixed AD.
    b = m.bind({"N": 4})
    q = np.arange(4, dtype=float)
    u = np.ones(4)
    assert_parts(b.third_product(q, u), (-7.0 + 2, -q, np.zeros(4)))
    path = m.save(tmp_path / "third.zip")
    loaded = StanModel.load(path)
    assert loaded._derivatives == "third"
    assert loaded.library_path == m.library_path
    assert_parts(loaded.bind({"N": 4}).third_product(q, u), b.third_product(q, u))


@pytest.mark.native
@NATIVE
def test_bound_earlier_derivative_modes():
    # Same model and derivative flags, only the build capability changes.
    q = np.array([0.3, -0.4, 0.6])
    u = np.array([1.0, 2.0, 3.0])
    lp, g, h, _ = reference(q)
    for order, mode in enumerate(("first", "second"), start=1):
        m = StanModel(
            model_code=CODE,
            derivatives=mode,
            services="lazy",
            build_jobs=1,
            build_profile="fast-build",
        )
        b = m.bind({"a": 1.2}, batch_workers=2)
        assert b.derivative_order == order
        assert_parts(b.log_density_gradient(q), (lp, g))
        numerical = b.log_density_hessian_batch(q[None, :], method="numerical")
        np.testing.assert_allclose(numerical[2][0], h, atol=1e-8, rtol=1e-8)
        if mode == "second":
            assert_parts(b.log_density_hessian(q), (lp, g, h))
            assert_parts(b.hessian_vector_product(q, u), (lp, h @ u))
            np.testing.assert_allclose(
                b.softabs_metric(q)[2].matrix, SoftAbsMetric.from_hessian(-h).matrix
            )
        else:
            with pytest.raises(ValueError, match="derivatives='second'"):
                b.softabs_metric(q)
        with pytest.raises(ValueError, match="derivatives='third'"):
            b.third_product(q, u)
