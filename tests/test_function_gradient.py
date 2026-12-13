"""Standalone reverse-mode gradients: code generation and native regression cases."""

import os
from pathlib import Path

import numpy as np
import pytest

from pystan import BuildError
from pystan._function_gradient import GradientCompiler, _active_arguments, _gradient_dispatch
from pystan._functions import StanFunction, _wrappers
from pystan.compatibility import compile_functions

CPP = """
// [[stan::function]]
int squareish(const int& x, std::ostream* pstream__ = nullptr) {
  return hidden_namespace::squareish(x, pstream__);
}
// [[stan::function]]
double squareish(const double& x, const Eigen::Matrix<double,-1,-1>& a,
                 const std::vector<double>& b, std::ostream* pstream__ = nullptr) {
  return hidden_namespace::squareish(x, a, b, pstream__);
}
// [[stan::function]]
double gaussian_lpdf(const double& x, std::ostream* pstream__ = nullptr) {
  return hidden_namespace::gaussian_lpdf<false>(x, pstream__);
}
// [[stan::function]]
double draw_rng(const double& x, stan::rng_t& base_rng__,
                std::ostream* pstream__ = nullptr) {
  return hidden_namespace::draw_rng(x, base_rng__, pstream__);
}
"""
NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
)


def test_active_arguments_and_order():
    sigs, _ = _wrappers(CPP)
    sig = sigs[1]
    assert _active_arguments(sig, None) == (0, 1, 2)
    assert _active_arguments(sig, [2, 0]) == (2, 0)
    assert _active_arguments(sig, np.int32(1)) == (1,)
    for invalid in ([], [0, 0], [3], [-1], [True], [0.5]):
        with pytest.raises((ValueError, TypeError)):
            _active_arguments(sig, invalid)
    for invalid in (sigs[0], sigs[3]):
        with pytest.raises(ValueError, match="deterministic scalar-real"):
            _active_arguments(invalid, None)


def test_gradient_dispatch_targets_and_flattening():
    sigs, _ = _wrappers(CPP)
    generated = _gradient_dispatch(CPP, sigs[1], (2, 0))
    assert generated.index("auto ad2") < generated.index("auto ad0")
    assert "::hidden_namespace::squareish(ad0, arg1, ad2, &messages)" in generated
    assert "value.grad();" in generated
    assert "static_assert" in generated
    probability = _gradient_dispatch(CPP, sigs[2], (0,))
    assert "::hidden_namespace::gaussian_lpdf<false>(ad0, &messages)" in probability
    malformed = CPP.replace(
        "return hidden_namespace::gaussian_lpdf", "return (hidden_namespace::gaussian_lpdf"
    )
    with pytest.raises(BuildError, match="Unrecognized"):
        _gradient_dispatch(malformed, sigs[2], (0,))


def test_lazy_compiler_and_python_contract(monkeypatch, tmp_path):
    import pystan._function_gradient as module

    builds = []
    calls = []

    def build(source, root, **options):
        builds.append((source, root, options))
        return Path(tmp_path) / f"function-{len(builds)}.so"

    class Library:
        def evaluate(self, sig, args, seed, chain, threads):
            calls.append((sig, seed, chain, threads))
            if len(builds) == 1:
                return np.array([10.0, 3.0, 4.0, 5.0])
            return np.array([10.0, 5.0])

    monkeypatch.setattr(module._build, "build_model", build)
    monkeypatch.setattr(module._functions, "_loaded_library", lambda path: Library())
    sigs, _ = _wrappers(CPP)
    compiler = GradientCompiler(CPP, "// bridge", tmp_path, jobs=1)
    function = StanFunction(None, sigs[:2], compiler)
    assert not builds
    args = (2.0, np.zeros((2, 3)), [1.0, 2.0])
    value, grad = function.gradient(*args, wrt=(2, 0), threads=2)
    assert value == 10.0
    np.testing.assert_array_equal(grad, [3, 4, 5])
    function.overload("real", "matrix", "array[] real").gradient(*args, wrt=(2, 0))
    assert len(builds) == 1
    assert builds[0][2]["_standalone_functions"] is True
    assert calls[0][1:] == (0, 1, 2)
    function.gradient(*args, wrt=0)
    assert len(builds) == 2
    with pytest.raises(ValueError, match="deterministic scalar-real"):
        function.gradient(1)


SOURCE = """
functions {
  real quadratic(real x, real y) { return x*x + 3*x*y + 2*y*y; }
  real weighted(vector x, data real scale, int n) { return scale * dot_self(x) + n; }
  real matrix_sum(matrix x) { return sum(x .* x); }
  real array_sum(array[,] real x) {
    real total = 0;
    for (i in 1:size(x)) for (j in 1:size(x[i]))
      total += square(x[i,j]);
    return total;
  }
  real gaussian_lpdf(real x) { return normal_lpdf(x | 0, 1); }
  real rejected(real x) { if (x < 0) reject("negative"); return x*x; }
  int mixed(int n) { return n+1; }
  real mixed(real x) { return x*x; }
  real draw_rng(real x) { return normal_rng(x, 1); }
}
"""


@pytest.fixture(scope="module")
def native_functions():
    return compile_functions(SOURCE, build_jobs=1)


@pytest.mark.native
@NATIVE
def test_native_scalar_gradient(native_functions):
    f = native_functions.quadratic
    value, grad = f.gradient(2.0, 3.0)
    assert value == 40
    np.testing.assert_allclose(grad, [13, 18], atol=1e-14)
    np.testing.assert_allclose(f.gradient(2.0, 3.0, wrt=(1, 0))[1], [18, 13])
    for x in (-3.0, 0.0, 8.0):
        np.testing.assert_allclose(f.gradient(x, 3.0)[1], [2 * x + 9, 3 * x + 12])
    assert native_functions.mixed.overload("real").gradient(3)[0] == 9
    with pytest.raises(ValueError, match="deterministic scalar-real"):
        native_functions.mixed.gradient(3)
    with pytest.raises(ValueError, match="deterministic scalar-real"):
        native_functions.draw_rng.gradient(1.0)


@pytest.mark.native
@NATIVE
def test_native_container_gradient(native_functions):
    x = np.arange(6.0).reshape(2, 3)[:, ::-1]
    for f in (native_functions.matrix_sum, native_functions.array_sum):
        value, gradient = f.gradient(x)
        assert value == np.sum(x * x)
        np.testing.assert_allclose(gradient, 2 * x.ravel(order="C"))
    x = np.array([1.0, -2.0, 3.0])
    value, gradient = native_functions.weighted.gradient(x, 2.0, 7, wrt=0)
    assert value == 35.0
    np.testing.assert_allclose(gradient, 4 * x)
    value, gradient = native_functions.weighted.gradient([], 2.0, 7, wrt=0)
    assert value == 7.0 and gradient.shape == (0,)
    with pytest.raises(ValueError, match="integer"):
        native_functions.weighted.gradient(x, 2.0, 7, wrt=2)


@pytest.mark.native
@NATIVE
def test_native_probability_and_error_recovery(native_functions):
    f = native_functions.gaussian_lpdf
    value, gradient = f.gradient(2.5)
    np.testing.assert_allclose(value, -0.5 * (2.5**2 + np.log(2 * np.pi)))
    np.testing.assert_allclose(gradient, [-2.5])
    f = native_functions.rejected
    with pytest.raises(RuntimeError, match="negative"):
        f.gradient(-1.0)
    assert f.gradient(2.0)[0] == 4.0
    np.testing.assert_allclose(f.gradient(2.0)[1], [4.0])
