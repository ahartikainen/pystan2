"""Standalone Jacobians and mixed-mode Hessians, using real Stan in native CI."""

import os
from pathlib import Path

import numpy as np
import pytest

from pystan import BuildError
from pystan._function_gradient import (
    GradientCompiler,
    _active_arguments,
    _gradient_dispatch,
    _hessian_dispatch,
)
from pystan._functions import StanFunction, _wrappers
from pystan.compatibility import compile_functions

CPP = """
// [[stan::function]]
Eigen::Matrix<double,-1,1> outputs(const double& x, const double& y,
                                   std::ostream* pstream__ = nullptr) {
  return hidden::outputs(x, y, pstream__);
}
// [[stan::function]]
double scalar(const double& x, const double& y, std::ostream* pstream__ = nullptr) {
  return hidden::scalar(x, y, pstream__);
}
// [[stan::function]]
int integer(const double& x, std::ostream* pstream__ = nullptr) {
  return hidden::integer(x, pstream__);
}
// [[stan::function]]
double draw_rng(const double& x, stan::rng_t& base_rng__,
                std::ostream* pstream__ = nullptr) {
  return hidden::draw_rng(x, base_rng__, pstream__);
}
// [[stan::function]]
double vector_scalar(const Eigen::Matrix<double,-1,1>& x, std::ostream* pstream__ = nullptr) {
  return hidden::vector_scalar(x, pstream__);
}
"""
NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
)


def test_derivative_validation_and_codegen():
    sigs, _ = _wrappers(CPP)
    assert _active_arguments(sigs[0], [1, 0], "jacobian") == (1, 0)
    assert _active_arguments(sigs[1], 0, "hessian") == (0,)
    for i in (0, 2, 3):
        with pytest.raises(ValueError, match="deterministic scalar-real"):
            _active_arguments(sigs[i], None, "hessian")
    for i in (2, 3):
        with pytest.raises(ValueError, match="deterministic real-valued"):
            _active_arguments(sigs[i], None, "jacobian")
    for method in ("jacobian", "hessian"):
        for invalid in ([], [0, 0], [2], [-1], [True], [0.5]):
            with pytest.raises((ValueError, TypeError)):
                _active_arguments(sigs[1], invalid, method)
    jac = _gradient_dispatch(CPP, sigs[0], (1, 0), jacobian=True)
    assert jac.index("auto ad1") < jac.index("auto ad0")
    assert "ReverseOutput<Expected>::write(out, value, outputs);" in jac
    assert "write_jacobian(out, inputs, outputs);" in jac
    hess = _hessian_dispatch(CPP, sigs[1], (1, 0))
    assert hess.index("append(arg1") < hess.index("append(arg0")
    assert hess.index("read(arg1") < hess.index("read(arg0")
    assert "::hidden::scalar(ad0, ad1, stream)" in hess
    assert "stan::math::hessian(f, x, value, gradient, hessian);" in hess


def test_lazy_build_shapes_and_limits(monkeypatch, tmp_path):
    import pystan._function_gradient as module

    builds = []
    calls = []

    def build(source, root, **options):
        builds.append((source, root, options))
        return Path(tmp_path) / f"function-{len(builds)}.so"

    class Library:
        def evaluate(self, sig, args, seed, chain, threads, *, secondary_result=None):
            calls.append((sig, seed, chain, threads))
            if secondary_result is not None:
                assert secondary_result.base == "matrix"
                if sig.result.rank == 0:
                    return 5.0, np.ones((1, 2))
                return np.array([3.0, 4.0, 5.0]), np.ones((3, 2))
            return np.array([5.0, 3.0, 4.0, 1.0, 2.0, 2.0, 3.0])

    monkeypatch.setattr(module._build, "build_model", build)
    monkeypatch.setattr(module._functions, "_loaded_library", lambda path: Library())
    sigs, _ = _wrappers(CPP)
    compiler = GradientCompiler(CPP, "// bridge", tmp_path, jobs=1)
    f = StanFunction(None, sigs[:1], compiler)
    g = StanFunction(None, sigs[1:2], compiler)
    assert not builds
    value, jac = f.jacobian(1.0, 2.0, threads=2)
    assert value.shape == (3,) and jac.shape == (3, 2)
    f.overload("real", "real").jacobian(1.0, 2.0)
    assert len(builds) == 1 and builds[0][2]["derivatives"] == "first"
    value, grad, hess = g.hessian(1.0, 2.0)
    assert value == 5.0
    np.testing.assert_array_equal(grad, [3, 4])
    np.testing.assert_array_equal(hess, [[1, 2], [2, 3]])
    g.hessian(2.0, 3.0)
    assert len(builds) == 2 and builds[1][2]["derivatives"] == "second"
    assert calls[0][1:] == (0, 1, 2)
    # Same overload and wrt, distinct method: distinct native variant.
    assert g.jacobian(1.0, 2.0)[1].shape == (1, 2)
    assert len(builds) == 3 and builds[2][2]["derivatives"] == "first"
    with pytest.raises(ValueError, match="1 GiB"):
        StanFunction(None, sigs[4:], compiler).hessian(np.zeros(12000))
    assert len(builds) == 3
    monkeypatch.setattr(Library, "evaluate", lambda *a, **k: (np.ones(3), np.ones((2, 2))))
    with pytest.raises(RuntimeError, match="Jacobian result shape"):
        f.jacobian(1.0, 2.0)
    monkeypatch.setattr(Library, "evaluate", lambda *a, **k: np.ones(3))
    with pytest.raises(RuntimeError, match="Hessian result shape"):
        g.hessian(1.0, 2.0)


def test_unsupported_ad_build_failure_is_not_cached(monkeypatch, tmp_path):
    import pystan._function_gradient as module

    attempts = []

    def fail(source, root, **options):
        attempts.append(options["derivatives"])
        raise BuildError("operation is not implemented for this AD type")

    monkeypatch.setattr(module._build, "build_model", fail)
    sigs, _ = _wrappers(CPP)
    compiler = GradientCompiler(CPP, "// bridge", tmp_path)
    f = StanFunction(None, sigs[1:2], compiler)
    for _ in range(2):
        with pytest.raises(
            BuildError, match="Cannot compile hessian.*operation is not implemented"
        ):
            f.hessian(1.0, 2.0)
    with pytest.raises(BuildError, match="Cannot compile jacobian.*operation is not implemented"):
        f.jacobian(1.0, 2.0)
    assert attempts == ["second", "second", "first"]
    assert not compiler._libraries


SOURCE = """
functions {
  vector vector_result(vector x, real scale, data real shift) {
    vector[4] y;
    y[1] = scale * x[1] + shift;
    y[2] = square(x[2]);
    y[3] = y[1];
    y[4] = shift;
    return y;
  }
  matrix matrix_result(matrix x) { return x .* x; }
  row_vector row_result(row_vector x) { return x; }
  array[,] real array_result(array[,] real x) { return x; }
  array[] vector array_vector_result(array[] vector x) { return x; }
  vector empty_result(vector x, int n) { return rep_vector(sum(x), n); }
  real quadratic(real x, real y) { return x*x + 3*x*y + 2*y*y; }
  real mixed(matrix x, array[,] real y, data real scale, int n) {
    real sx = sum(x);
    real sy = 0;
    for (i in 1:size(y)) sy += sum(y[i]);
    return scale * (square(sx) + sx * sy + exp(sy)) + n;
  }
  real gaussian_lpdf(real x) { return normal_lpdf(x | 0, 1); }
  real weighted(vector x, data real scale) {
    print("weighted");
    if (sum(x) < 0) reject("negative sum");
    return scale * dot_self(x);
  }
  int integer(real x) { return 1; }
  real draw_rng(real x) { return normal_rng(x, 1); }
}
"""


@pytest.fixture(scope="module")
def native_functions():
    return compile_functions(SOURCE, build_jobs=1)


@pytest.mark.native
@NATIVE
def test_native_vector_jacobian(native_functions):
    f = native_functions.vector_result
    value, jac = f.jacobian([2.0, -3.0], 4.0, 5.0, wrt=(1, 0))
    np.testing.assert_array_equal(value, [13, 9, 13, 5])
    np.testing.assert_allclose(jac, [[2, 4, 0], [0, 0, -6], [2, 4, 0], [0, 0, 0]])
    value, jac = f.jacobian([1.0, 2.0], -2.0, 7.0, wrt=(1, 0))
    np.testing.assert_array_equal(value, [5, 4, 5, 7])
    np.testing.assert_allclose(jac, [[1, -2, 0], [0, 0, 4], [1, -2, 0], [0, 0, 0]])


@pytest.mark.native
@NATIVE
def test_native_container_jacobians(native_functions):
    x = np.arange(6.0).reshape(2, 3)[:, ::-1]
    value, jac = native_functions.matrix_result.jacobian(x)
    np.testing.assert_array_equal(value, x * x)
    np.testing.assert_array_equal(jac, np.diag(2 * x.ravel()))
    for name, point in (
        ("row_result", x.ravel()),
        ("array_result", x),
        ("array_vector_result", x),
    ):
        value, jac = native_functions[name].jacobian(point)
        np.testing.assert_array_equal(value, point)
        np.testing.assert_array_equal(jac, np.eye(point.size))
    # The result axes remain separate from the flattened derivative axes.
    value, jac = native_functions.matrix_result.jacobian(np.empty((0, 3)))
    assert value.shape == (0, 3) and jac.shape == (0, 0)


@pytest.mark.native
@NATIVE
def test_native_empty_jacobian(native_functions):
    f = native_functions.empty_result
    for x, n in (([], 3), ([1.0, 2.0], 0), ([], 0)):
        value, jac = f.jacobian(x, n)
        np.testing.assert_array_equal(value, np.full(n, sum(x)))
        assert jac.shape == (n, len(x))
    with pytest.raises(ValueError, match="integer"):
        f.jacobian([1.0], 2, wrt=1)


@pytest.mark.native
@NATIVE
def test_native_zero_rank_completion_and_derivatives(native_functions):
    f = native_functions
    for name in ("matrix_result", "array_result", "array_vector_result"):
        call = f[name]
        for x, shape in (([], (0, 0)), ([[], [], []], (3, 0))):
            value, jac = call.jacobian(x)
            assert value.shape == shape and jac.shape == (0, 0)
            assert value.dtype == jac.dtype == np.float64
            value, jac = call.batch([x, x], method="jacobian")
            assert value.shape == (2, *shape) and jac.shape == (2, 0, 0)
    f = f.weighted
    value, g = f.gradient([], 2.0, wrt=0)
    assert value == 0 and g.shape == (0,)
    v, g, h = f.batch([[], []], 2.0, broadcast=1, method="hessian", wrt=0)
    assert v.shape == (2,) and g.shape == (2, 0) and h.shape == (2, 0, 0)
    np.testing.assert_array_equal(v, [0.0, 0.0])


@pytest.mark.native
@NATIVE
def test_native_scalar_hessian_and_jacobian(native_functions):
    f = native_functions.quadratic
    for x, y in ((2.0, 3.0), (-1.0, 4.0), (0.0, 0.0)):
        value, grad, hess = f.hessian(x, y, wrt=(1, 0))
        np.testing.assert_allclose(value, x * x + 3 * x * y + 2 * y * y)
        np.testing.assert_allclose(grad, [3 * x + 4 * y, 2 * x + 3 * y])
        np.testing.assert_allclose(hess, [[4, 3], [3, 2]])
    value, jac = f.jacobian(2.0, 3.0, wrt=(1, 0))
    assert value == 40
    np.testing.assert_array_equal(jac, [[18, 13]])
    value, grad, hess = f.hessian(2.0, 3.0, wrt=0)
    np.testing.assert_array_equal(grad, [13])
    np.testing.assert_array_equal(hess, [[2]])
    for f in (native_functions.integer, native_functions.draw_rng):
        with pytest.raises(ValueError, match="deterministic"):
            f.hessian(1.0)
        with pytest.raises(ValueError, match="deterministic"):
            f.jacobian(1.0)


@pytest.mark.native
@NATIVE
def test_native_mixed_hessian(native_functions):
    # Nonlinear curvature and mixed partials across containers.
    x = np.array([[0.5, 1.0], [-1.0, 2.0]])[:, ::-1]
    y = np.array([[0.25, -0.5], [0.75, 0.0]])
    sx, sy, scale = x.sum(), y.sum(), 2.0
    value, grad, hess = native_functions.mixed.hessian(x, y, scale, 7, wrt=(1, 0))
    np.testing.assert_allclose(value, scale * (sx * sx + sx * sy + np.exp(sy)) + 7)
    np.testing.assert_allclose(
        grad, scale * np.r_[np.full(y.size, sx + np.exp(sy)), np.full(x.size, 2 * sx + sy)]
    )
    expected = scale * np.block(
        [
            [np.full((y.size, y.size), np.exp(sy)), np.ones((y.size, x.size))],
            [np.ones((x.size, y.size)), np.full((x.size, x.size), 2.0)],
        ]
    )
    np.testing.assert_allclose(hess, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.native
@NATIVE
def test_native_hessian_c_order():
    functions = compile_functions(
        """
functions {
  real ordered_curvature(matrix x, array[,] real y) {
    real sx = 0;
    real sy = 0;
    for (i in 1:rows(x)) for (j in 1:cols(x)) sx += (3*i+j) * x[i,j];
    for (i in 1:size(y)) for (j in 1:size(y[i])) sy += (2*i+3*j) * y[i,j];
    return square(sx) + sx * sy + exp(sy);
  }
}
""",
        build_jobs=1,
    )
    x = np.array([[0.5, 1.0], [-1.0, 2.0]])[:, ::-1]
    y = np.array([[0.25, -0.5], [0.75, 0.0]])
    wx = np.array([4.0, 5.0, 7.0, 8.0])
    wy = np.array([5.0, 8.0, 7.0, 10.0])
    sx, sy = wx @ x.ravel(), wy @ y.ravel()
    value, grad, hess = functions.ordered_curvature.hessian(x, y, wrt=(1, 0))
    np.testing.assert_allclose(value, sx * sx + sx * sy + np.exp(sy), rtol=1e-13)
    np.testing.assert_allclose(grad, np.r_[(sx + np.exp(sy)) * wy, (2 * sx + sy) * wx], rtol=1e-13)
    expected = np.block(
        [
            [np.exp(sy) * np.outer(wy, wy), np.outer(wy, wx)],
            [np.outer(wx, wy), 2 * np.outer(wx, wx)],
        ]
    )
    np.testing.assert_allclose(hess, expected, rtol=1e-13, atol=1e-13)
    first_value, first_grad = functions.ordered_curvature.gradient(x, y, wrt=(1, 0))
    np.testing.assert_allclose(value, first_value, rtol=1e-13)
    np.testing.assert_allclose(grad, first_grad, rtol=1e-13, atol=1e-13)


@pytest.mark.native
@NATIVE
def test_native_probability_empty_and_error_recovery(native_functions, capsys):
    value, grad, hess = native_functions.gaussian_lpdf.hessian(2.5)
    np.testing.assert_allclose(value, -0.5 * (2.5**2 + np.log(2 * np.pi)))
    np.testing.assert_allclose(grad, [-2.5])
    np.testing.assert_allclose(hess, [[-1.0]])
    f = native_functions.weighted
    value, grad, hess = f.hessian([], 2.0, wrt=0)
    assert value == 0 and grad.shape == (0,) and hess.shape == (0, 0)
    assert capsys.readouterr().out == "weighted\n"
    with pytest.raises(RuntimeError, match="negative sum"):
        f.hessian([-3.0, 1.0], 2.0, wrt=0)
    value, grad, hess = f.hessian([1.0, 2.0, 3.0], 2.0, wrt=0)
    assert value == 28.0
    np.testing.assert_allclose(grad, [4, 8, 12])
    np.testing.assert_allclose(hess, 4 * np.eye(3))
    assert capsys.readouterr().out == "weighted\n"
    with pytest.raises(RuntimeError, match="negative sum"):
        f.jacobian([-3.0, 1.0], 2.0, wrt=0)
    value, jac = f.jacobian([1.0, 2.0, 3.0], 2.0, wrt=0)
    assert value == 28.0
    np.testing.assert_allclose(jac, [[4, 8, 12]])
    assert capsys.readouterr().out == "weighted\n"
