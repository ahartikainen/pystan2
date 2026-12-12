"""Independent RNG streams and exact matrix-free third derivatives."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pystan import BuildError
from pystan._function_gradient import GradientCompiler, _hessian_dispatch
from pystan._functions import StanFunction, _batch_payload, _wrappers
from pystan.compatibility import compile_functions, load_functions

CPP = """
// [[stan::function]]
double poly(const Eigen::Matrix<double,-1,1>& x, std::ostream* pstream__ = nullptr) {
  return hidden::poly(x, pstream__);
}
// [[stan::function]]
double draw_rng(const double& x, stan::rng_t& base_rng__,
                std::ostream* pstream__ = nullptr) {
  return hidden::draw_rng(x, base_rng__, pstream__);
}
// [[stan::function]]
double unit_rng(stan::rng_t& base_rng__, std::ostream* pstream__ = nullptr) {
  return hidden::unit_rng(base_rng__, pstream__);
}
"""
NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
)


def test_third_codegen():
    sigs, _ = _wrappers(CPP)
    code = _hessian_dispatch(CPP, sigs[0], (0,), third=True)
    assert code.count("Codec<Eigen::VectorXd>::read(args)") == 2
    assert "fvar<First>" in code
    assert "First(second_direction(i), 0.0)" in code
    assert "stan::math::grad(value.d_.d_.vi_)" in code
    assert code.count("stan::math::grad(") == 2
    assert "stan::math::hessian(f," not in code
    assert "Eigen::MatrixXd hessian" not in code


def test_multiline_tuple_wrapper():
    sigs, _ = _wrappers("""
// [[stan::function]]
double mixed(const std::tuple<std::complex<double>, int,
             Eigen::Matrix<double,-1,-1>>& x,
             const double& scale, std::ostream* pstream__ = nullptr) {
  return hidden::mixed(x, scale, pstream__);
}
""")
    assert sigs[0].types == ("tuple(complex, int, matrix)", "real")


class SeedRecordingLibrary:
    def __init__(self):
        self.calls = []

    def _batch_entry(self, rows, workers, *, seeded=False):
        assert seeded
        return None, False

    def evaluate_batch(
        self, sig, rows, threads, *, secondary_result, workers, message_sink, seed, chain, **kwargs
    ):
        assert sig.rng and secondary_result is None
        self.calls.append((seed, chain, len(rows), workers))
        return [float(chain + i) for i in range(len(rows))]


def test_rng_chunk_offsets_and_validation(tmp_path):
    sigs, _ = _wrappers(CPP)
    lib = SeedRecordingLibrary()
    compiler = GradientCompiler(CPP, "// bridge", tmp_path)
    rng = StanFunction(lib, sigs[1:2], compiler)
    noargs = StanFunction(lib, sigs[2:], compiler)
    np.testing.assert_array_equal(
        rng.batch(np.zeros(7), seed=0, chain=19, chunk_rows=3, batch_workers=2),
        np.arange(19, 26),
    )
    assert lib.calls == [(0, 19, 3, 2), (0, 22, 3, 2), (0, 25, 1, 2)]
    lib.calls.clear()
    chunks = list(noargs.iter_batch(batch_size=5, seed=10, chain=2, chunk_rows=2))
    assert [(c.start, c.stop) for c in chunks] == [(0, 2), (2, 4), (4, 5)]
    np.testing.assert_array_equal(np.concatenate([c.result for c in chunks]), np.arange(2, 7))
    assert lib.calls == [(10, 2, 2, 1), (10, 4, 2, 1), (10, 6, 1, 1)]
    lib.calls.clear()
    assert noargs.batch(batch_size=0, seed=0).shape == (0,)
    assert rng.batch([], seed=0, chain=2**32 - 1).shape == (0,)
    assert list(noargs.iter_batch(batch_size=0, seed=0)) == []
    for kwargs in (
        {},
        {"seed": -1},
        {"seed": 2**32},
        {"seed": True},
        {"seed": 1, "chain": 0},
        {"seed": 1, "chain": 2**32 - 1},
        {"seed": 1, "method": "gradient"},
        {"seed": 1, "batch_size": 3},
    ):
        with pytest.raises((ValueError, TypeError)):
            rng.batch([1.0, 2.0], **kwargs)
    with pytest.raises(ValueError, match="batch_size"):
        noargs.batch(seed=1)
    with pytest.raises(ValueError, match="only supported for Stan RNG"):
        StanFunction(None, sigs[:1], compiler).batch([[1.0]], seed=1)
    assert not lib.calls


def test_third_empty_and_preflight(tmp_path):
    sigs, _ = _wrappers(CPP)
    f = StanFunction(None, sigs[:1], GradientCompiler(CPP, "// bridge", tmp_path))
    v, g, t = f.batch(np.empty((0, 3)), method="third_product", direction=np.ones(3))
    assert v.shape == (0,) and g.shape == t.shape == (0, 3)
    v, g, t = f.batch(np.empty((0, 0)), method="third_product", direction=[], copy=False)
    assert v.shape == (0,) and g.shape == t.shape == (0, 0)
    assert not g.flags.writeable and not t.flags.writeable
    for kwargs in (
        {"direction": [1.0, 2.0]},
        {"direction": [1.0, 2.0, 3.0], "second_direction": [1.0]},
        {"direction": np.empty((1, 3))},
    ):
        with pytest.raises(ValueError, match="direction"):
            f.batch(np.empty((0, 3)), method="third_product", **kwargs)
    with pytest.raises(ValueError, match="second_direction"):
        f.batch(np.empty((0, 3)), second_direction=[1.0])
    with pytest.raises(ValueError, match="direction"):
        f.third_product([1.0, 2.0], direction=[1.0])


SOURCE = """
functions {
  real normal_draw_rng(real mu, real sigma) { return normal_rng(mu,sigma); }
  real noargs_rng() { return normal_rng(0,1); }
  vector vector_draw_rng(int n, real mu) {
    vector[n] y;
    for (i in 1:n) y[i] = normal_rng(mu,1);
    return y;
  }
  real checked_rng(int x) {
    if (x < 0) reject("negative row");
    print(x);
    return normal_rng(x,1);
  }
  real poly(vector x) {
    if (size(x) == 0) return 7;
    return x[1]^3*x[2] + x[2]^4 + 0.5*square(x[1]);
  }
  real exponentials(vector x) { return sum(exp(x)); }
  real mixed(tuple(complex, int, matrix) x, data real scale) {
    real a = get_real(x.1) + 2*get_imag(x.1) + 3*x.3[1,1] + 4*x.3[1,2]
      + 5*x.3[2,1] + 6*x.3[2,2];
    return scale*x.2*a*a*a;
  }
}
"""


@pytest.fixture(scope="module")
def native_functions():
    return compile_functions(SOURCE, build_jobs=1)


@pytest.mark.native
@NATIVE
def test_native_rng_all_transports(native_functions, monkeypatch):
    f = native_functions.normal_draw_rng
    x = np.arange(17.0)
    sigma = 1.5
    seed, chain = 42, 18
    expected = np.array([f(t, sigma, seed=seed, chain=chain + i) for i, t in enumerate(x)])
    for copy in (True, False):
        for workers in (1, 3):
            for rows in (1, 5, 50):
                for shared in (True, False):
                    y = sigma if shared else np.full(len(x), sigma)
                    actual = f.batch(
                        x,
                        y,
                        broadcast=(1,) if shared else (),
                        seed=seed,
                        chain=chain,
                        batch_workers=workers,
                        chunk_rows=rows,
                        copy=copy,
                    )
                    np.testing.assert_array_equal(actual, expected)
            streamed = f.iter_batch(
                x,
                sigma,
                broadcast=1,
                seed=seed,
                chain=chain,
                batch_workers=workers,
                chunk_bytes=128,
                copy=copy,
            )
            np.testing.assert_array_equal(np.concatenate([c.result for c in streamed]), expected)
    assert not np.array_equal(f.batch(x, sigma, broadcast=1, seed=43, chain=chain), expected)
    np.testing.assert_array_equal(
        f.batch(x[6:], sigma, broadcast=1, seed=seed, chain=chain + 6), expected[6:]
    )
    with monkeypatch.context() as patch:
        patch.setattr(f._library, "seeded_segment_call", None)
        np.testing.assert_array_equal(
            f.batch(x, sigma, broadcast=1, seed=seed, chain=chain, copy=False), expected
        )
        patch.setattr(f._library, "seeded_batch_calls", {})
        with pytest.raises(BuildError, match="lacks requested native batching"):
            f.batch(x, sigma, broadcast=1, seed=seed, chain=chain)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: f.batch(
                    x, sigma, broadcast=1, seed=seed, chain=chain, batch_workers=3, copy=False
                ),
                range(2),
            )
        )
    for actual in results:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.native
@NATIVE
def test_native_rng_constant_and_dynamic(native_functions):
    for copy in (True, False):
        f = native_functions.noargs_rng
        expected = [f(seed=0, chain=i + 1) for i in range(9)]
        np.testing.assert_array_equal(
            f.batch(batch_size=9, seed=0, batch_workers=3, copy=copy), expected
        )
        np.testing.assert_array_equal(
            f.batch(batch_size=1, seed=0, chain=2**32 - 1, copy=copy), [f(seed=0, chain=2**32 - 1)]
        )
        f = native_functions.normal_draw_rng
        expected = [f(3.0, 1.0, seed=6, chain=i + 1) for i in range(9)]
        np.testing.assert_array_equal(
            f.batch(3.0, 1.0, broadcast=(0, 1), batch_size=9, seed=6, chunk_rows=4, copy=copy),
            expected,
        )
        f = native_functions.vector_draw_rng
        expected = np.stack([f(4, i, seed=9, chain=8 + i) for i in range(8)])
        actual = f.batch(
            4,
            np.arange(8.0),
            broadcast=0,
            seed=9,
            chain=8,
            chunk_rows=3,
            batch_workers=3,
            copy=copy,
        )
        np.testing.assert_array_equal(actual, expected)
        assert f.batch(4, [], broadcast=0, seed=9, result_shape=(4,)).shape == (0, 4)
        assert f.batch(0, np.zeros(3), broadcast=0, seed=9, copy=copy).shape == (3, 0)


@pytest.mark.native
@NATIVE
def test_native_rng_error_recovery_and_overflow(native_functions, capsys):
    f = native_functions.checked_rng
    for copy in (True, False):
        with pytest.raises(RuntimeError, match="batch row 4:.*negative row"):
            f.batch([0, 1, 2, 3, -1, 5], seed=2, chunk_rows=3, batch_workers=3, copy=copy)
        assert capsys.readouterr().out == ""
        chunks = f.iter_batch([0, 1, 2, 3, -1, 5], seed=2, chunk_rows=3, batch_workers=3, copy=copy)
        assert next(chunks).stop == 3
        assert capsys.readouterr().out.splitlines() == ["0", "1", "2"]
        with pytest.raises(RuntimeError, match="batch row 4"):
            next(chunks)
        assert capsys.readouterr().out == ""
        f.batch([1, 2, 3], seed=2, batch_workers=3, copy=copy)
        assert capsys.readouterr().out.splitlines() == ["1", "2", "3"]
    sig, rows = f._batch_rows(([1, 2],), ())
    lib = f._library
    for call in (lib.seeded_batch_calls[False, False], lib.seeded_batch_calls[True, False]):
        with pytest.raises(RuntimeError, match="chain range"):
            lib._invoke(call, sig, _batch_payload(sig, rows), 1, 2**32 - 1, 1)
    if lib.seeded_segment_call is not None:
        with pytest.raises(RuntimeError, match="chain range"):
            lib._borrow(sig, rows, 1, 2**32 - 1, 1, batch=True, seeded=True)
    assert capsys.readouterr().out == ""


def _reference(x, u, v):
    a, b = x
    u0, u1 = u
    v0, v1 = v
    return (
        a**3 * b + b**4 + 0.5 * a * a,
        np.array([3 * a * a * b + a, a**3 + 4 * b**3]),
        np.array(
            [6 * b * u0 * v0 + 6 * a * (u0 * v1 + u1 * v0), 6 * a * u0 * v0 + 24 * b * u1 * v1]
        ),
    )


@pytest.mark.native
@NATIVE
def test_native_third_polynomial_and_batch(native_functions, tmp_path):
    f = native_functions.poly
    x = np.array([2.0, 3.0])
    u = np.array([1.0, -2.0])
    v = np.array([3.0, 4.0])
    for copy in (True, False):
        for a, b in ((u, v), (v, u), (u, u), (u, np.zeros(2))):
            result = f.third_product(x, direction=a, second_direction=b, copy=copy)
            for actual, expected in zip(result, _reference(x, a, b), strict=True):
                np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
            if not copy:
                assert not result[1].flags.writeable and not result[2].flags.writeable
        np.testing.assert_array_equal(
            f.third_product(x, direction=u, copy=copy)[2], _reference(x, u, u)[2]
        )
        repeated = f.batch(
            x,
            method="third_product",
            direction=u,
            second_direction=v,
            broadcast=0,
            batch_size=4,
            copy=copy,
            batch_workers=2,
        )
        for actual, expected in zip(repeated, _reference(x, u, v), strict=True):
            np.testing.assert_array_equal(actual, np.broadcast_to(expected, actual.shape))
        value, gradient, third = f.third_product([], direction=[], copy=copy)
        assert value == 7 and gradient.shape == third.shape == (0,)
        X = np.array([[2.0, 3.0], [1.0, -4.0], [-1.0, 2.0], [3.0, 5.0]])
        U = np.stack([u, v, -u, -v])
        expected = tuple(
            np.stack(items)
            for items in zip(*[_reference(x, a, v) for x, a in zip(X, U, strict=True)], strict=True)
        )
        actual = f.batch(
            X,
            method="third_product",
            direction=U,
            second_direction=v,
            batch_workers=3,
            chunk_rows=2,
            copy=copy,
        )
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)
        chunks = list(
            f.iter_batch(
                X,
                method="third_product",
                direction=U,
                second_direction=v,
                batch_workers=3,
                chunk_rows=3,
                copy=copy,
            )
        )
        for i, b in enumerate(expected):
            np.testing.assert_allclose(
                np.concatenate([c.result[i] for c in chunks]), b, rtol=1e-13, atol=1e-13
            )
        assert f.batch(np.empty((3, 0)), method="third_product", direction=[], copy=copy)[
            2
        ].shape == (3, 0)
    path = native_functions.save(tmp_path / "functions.zip")
    restored = load_functions(path, warm=True, build_jobs=1)
    assert any(
        v["method"] == "third_product" and v["name"] == "poly"
        for v in restored.prepared_derivatives
    )
    np.testing.assert_array_equal(
        restored.poly.third_product(x, direction=u)[2], _reference(x, u, u)[2]
    )


@pytest.mark.native
@NATIVE
def test_native_third_large_nonlinear(native_functions):
    x = np.linspace(-1.0, 1.0, 12000)
    u = np.sin(x)
    v = np.cos(x)
    value, gradient, third = native_functions.exponentials.third_product(
        x, direction=u, second_direction=v
    )
    np.testing.assert_allclose(value, np.exp(x).sum(), rtol=1e-12)
    np.testing.assert_allclose(gradient, np.exp(x), rtol=1e-12)
    np.testing.assert_allclose(third, np.exp(x) * u * v, rtol=1e-12, atol=1e-14)


@pytest.mark.native
@NATIVE
def test_native_third_structured(native_functions):
    f = native_functions.mixed
    x = (1 + 2j, 3, np.array([[2.0, 3.0], [-4.0, 1.0]]))
    weights = np.arange(1.0, 7.0)
    flat = np.array([1.0, 2.0, 2.0, 3.0, -4.0, 1.0])
    u = np.arange(0.5, 6.5)
    v = np.arange(-3.0, 3.0)
    scale = 2.0
    a = weights @ flat
    val, g, t = f.third_product(x, scale, wrt=0, direction=u, second_direction=v)
    np.testing.assert_allclose(val, 3 * scale * a**3)
    np.testing.assert_allclose(g, 9 * scale * a * a * weights)
    np.testing.assert_allclose(t, 18 * scale * (weights @ u) * (weights @ v) * weights)


@pytest.mark.native
@NATIVE
def test_native_third_probability_and_selected_order():
    """Use a genuine non-quadratic density, and check reordering of arguments."""
    f = compile_functions(
        """
functions {
  real log_density(vector x) { return lognormal_lpdf(x | 0, 1); }
  real polynomial(real x, real y) { return x*x*x*y + y*y*y*y + 0.5*x*x; }
  real constant_branch(real x) { if (x > 0) return 7; return x*x; }
}
""",
        build_jobs=1,
    )
    x = np.array([0.5, 1.3, 2.0])
    u = np.array([1.0, -0.5, 2.0])
    v = np.array([2.0, 3.0, -0.25])
    value, gradient, third = f.log_density.third_product(x, direction=u, second_direction=v)
    logx = np.log(x)
    expected_value = np.sum(-logx - 0.5 * logx**2 - 0.5 * np.log(2 * np.pi))
    np.testing.assert_allclose(value, expected_value, rtol=1e-12)
    np.testing.assert_allclose(gradient, -(1 + logx) / x, rtol=1e-12)
    np.testing.assert_allclose(third, (1 - 2 * logx) / x**3 * u * v, rtol=1e-12, atol=1e-14)
    # With a different active argument order, every derivative coordinate and
    # both input seed vectors must obey that order.
    a, b = 2.0, 3.0
    u2, v2 = np.array([1.0, -2.0]), np.array([3.0, 4.0])
    expected = _reference([a, b], u2, v2)
    value, gradient, third = f.polynomial.third_product(
        a, b, wrt=(1, 0), direction=u2[::-1], second_direction=v2[::-1]
    )
    np.testing.assert_allclose(value, expected[0])
    np.testing.assert_allclose(gradient, expected[1][::-1])
    np.testing.assert_allclose(third, expected[2][::-1])
    for value, expected_value, expected_gradient in ((2.0, 7.0, 0.0), (-2.0, 4.0, -4.0)):
        actual_value, grad, third = f.constant_branch.third_product(value, direction=[1.0])
        assert actual_value == expected_value
        np.testing.assert_array_equal(grad, [expected_gradient])
        np.testing.assert_array_equal(third, [0.0])
