"""Standalone stanc wrappers, typed transport and native function execution."""

import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pystan import BuildError, compile_functions
from pystan._functions import (
    _argument,
    _dispatch,
    _encode_array,
    _Reader,
    _result,
    _type,
    _wrappers,
)
from pystan.compatibility import StanFunction, StanFunctions, StanModel

SOURCE = """
functions {
  real affine(real x, real a, real b) { return a*x+b; }
  real normal_kernel(real x, real mu, real sigma) { return normal_lpdf(x | mu, sigma); }
  real unit_lpdf(real x) { return normal_lpdf(x | 0, 1); }
  real constant() { return 7; }
  int integer_identity(int x) { return x; }
  real identity(real x) { return x; }
  vector center(vector x) { return x - mean(x); }
  row_vector flip(row_vector x) { return reverse(x); }
  matrix matrix_identity(matrix x) { return x; }
  matrix matrix_product(matrix a, matrix b) { return a*b; }
  array[] int integer_array(array[] int x) { return x; }
  array[,] real array_identity(array[,] real x) { return x; }
  array[] vector vector_array(array[] vector x) { return x; }
  array[] matrix matrix_array(array[] matrix x) { return x; }
  real which(real x) { return x + 0.25; }
  int which(int x) { return x+1; }
  real which(real x, real y) { return x-y; }
  real ambiguous(vector x) { return sum(x); }
  real ambiguous(row_vector x) { return -sum(x); }
  real ambiguous(array[] real x) { return 2*sum(x); }
  real draw_rng(real x) { return normal_rng(x,1); }
  array[] real multiple_rng(int n) { return normal_rng(rep_array(0.0,n),1); }
  void announce(real x) { print("value: ", x); }
  real checked(real x) { if (x < 0) reject("negative input"); return x; }
  real partial_sum(array[] real ys, int start, int end, real mu) {
    return normal_lpdf(ys | mu, 1);
  }
  real threaded_lpdf(array[] real ys, real mu) {
    return reduce_sum_static(partial_sum, ys, 4, mu);
  }
  complex complex_identity(complex x) { return x; }
  tuple(real, int) tuple_result(real x) { return (x,1); }
  void unsupported_lp(real x) { target += x; }
  real unsupported_jacobian(real x) { jacobian += x; return x; }
}
"""
NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
)


def test_parse_stanc_wrapper_signatures():
    cpp = """
namespace ignored { /* templated declarations */ }
// [[stan::function]]
Eigen::Matrix<double, -1, 1>
apply(const std::vector<Eigen::Matrix<double,-1,-1>>& x,
      std::ostream* pstream__ = nullptr) { return {}; }
// [[stan::function]]
double draw_rng(const double& x, stan::rng_t& base_rng__,
                std::ostream* pstream__ = nullptr) { return 1; }
// [[stan::function]]
void target_lp(const int& n, double& lp__, stan::math::accumulator<double>& lp_accum__,
               std::ostream* pstream__ = nullptr) {}
// [[stan::function]]
std::map<int,double> bad(const double& x, std::ostream* pstream__ = nullptr) { return {}; }
"""
    sigs, unsupported = _wrappers(cpp)
    assert tuple(map(str, sigs)) == ("vector apply(array[] matrix)", "real draw_rng(real)")
    assert sigs[0].names == ("x",)
    assert sigs[1].rng
    assert set(unsupported) == {"target_lp", "bad"}
    dispatch = _dispatch(sigs)
    assert "Codec<std::vector<Eigen::Matrix<double,-1,-1>>>::read(args)" in dispatch
    assert "::draw_rng(arg0, rng, &messages)" in dispatch
    assert "target_lp" not in dispatch and "::bad(" not in dispatch
    with pytest.raises(BuildError, match="Unrecognized"):
        _wrappers("// [[stan::function]]\nvoid broken() {}")
    with pytest.raises(ValueError, match="No supported"):
        _wrappers("namespace empty {}")


@pytest.mark.parametrize(
    "cpp, value",
    [
        ("int", -(2**31)),
        ("int", 2**31 - 1),
        ("double", -0.0),
        ("double", np.inf),
        ("double", np.nan),
        ("std::vector<int>", np.array([-(2**31), 0, 2**31 - 1], dtype=">i8")),
        ("std::vector<std::vector<double>>", np.arange(12.0).reshape(3, 4)[:, ::-1]),
        ("Eigen::Matrix<double,-1,1>", np.array([], dtype=float)),
        ("Eigen::Matrix<double,-1,-1>", np.empty((0, 3))),
        ("std::vector<Eigen::Matrix<double,-1,-1>>", np.arange(24.0).reshape(2, 3, 4)),
    ],
)
def test_binary_transport(cpp, value):
    t = _type(cpp)
    arg, _ = _argument(value, t)
    payload = _encode_array(arg, t)
    reader = _Reader(payload)
    actual = _result(reader, t)
    reader.done()
    np.testing.assert_array_equal(actual, value)
    if np.asarray(value).dtype.kind == "f":
        np.testing.assert_array_equal(
            np.asarray(actual).view(np.uint64), np.asarray(value).view(np.uint64)
        )
    for i in (0, len(payload) - 1):
        with pytest.raises((RuntimeError, ValueError)):
            _result(_Reader(payload[:i]), t)


def test_binary_wire_and_argument_validation():
    t = _type("Eigen::Matrix<double,-1,-1>")
    arg, _ = _argument([[1, 2], [3, 4]], t)
    assert _encode_array(arg, t) == struct.pack("<QQdddd", 2, 2, 1, 2, 3, 4)
    for value in (1, [1, 2], [[1], [1, 2]], [["a"]], [[1j]], [[True]]):
        with pytest.raises(TypeError):
            _argument(value, t)
    for value in (True, 1.0, "1", np.array([1])):
        with pytest.raises(TypeError):
            _argument(value, _type("int"))
    for value in (2**31, -(2**31) - 1):
        with pytest.raises(ValueError, match="32-bit"):
            _argument(value, _type("int"))


def test_overloads_without_native():
    signatures, _ = _wrappers("""
// [[stan::function]]
int f(const int& x, std::ostream* pstream__ = nullptr) { return x; }
// [[stan::function]]
double f(const double& x, std::ostream* pstream__ = nullptr) { return x; }
// [[stan::function]]
double f(const Eigen::Matrix<double,-1,1>& x, std::ostream* pstream__ = nullptr) { return 0; }
// [[stan::function]]
double f(const std::vector<double>& x, std::ostream* pstream__ = nullptr) { return 0; }
""")

    class Library:
        def evaluate(self, sig, args, seed, chain, threads):
            return sig.types, seed, chain, threads

    f = StanFunction(Library(), signatures)
    assert f(1) == (("int",), 0, 1, 1)
    assert f(1.0)[0] == ("real",)
    assert f(np.int32(1))[0] == ("int",)
    assert f.overload("vector")([1, 2], threads=2)[0] == ("vector",)
    with pytest.raises(TypeError, match="Ambiguous"):
        f([1, 2])
    with pytest.raises(TypeError, match="No matching"):
        f()
    with pytest.raises(ValueError, match="No unique"):
        f.overload("matrix")
    with pytest.raises(ValueError, match="only supported"):
        f(1, seed=2)
    for value in (-1, 0, True, 2**31, 1.5):
        with pytest.raises((TypeError, ValueError)):
            f(1, threads=value)


@pytest.fixture(scope="module")
def functions():
    return compile_functions(SOURCE, build_jobs=1)


@pytest.mark.native
@NATIVE
def test_native_scalars_and_overloads(functions):
    assert isinstance(functions, StanFunctions)
    assert functions.constant() == 7.0
    assert functions.affine(3, 2, 5) == 11.0
    for value in (-(2**31), -1, 0, 2**31 - 1):
        assert functions.integer_identity(value) == value
    assert functions.which(3) == 4
    assert functions.which(3.0) == 3.25
    assert functions.which(3.0, 2.0) == 1.0
    assert functions.which.overload("real")(3) == 3.25
    with pytest.raises(TypeError, match="Ambiguous"):
        functions.ambiguous([1, 2, 3])
    for t, expected in (("vector", 6), ("row_vector", -6), ("array[] real", 12)):
        assert functions.ambiguous.overload(t)([1, 2, 3]) == expected
    assert set(functions.unsupported) == {
        "unsupported_lp",
        "unsupported_jacobian",
    }
    assert functions.complex_identity(1 + 2j) == 1 + 2j
    assert functions.tuple_result(3.0) == (3.0, 1)
    assert "unsupported_lp" not in functions
    with pytest.raises(AttributeError):
        _ = functions.unknown


@pytest.mark.native
@NATIVE
def test_native_numerical_values(functions):
    for bits in (
        0,
        1,
        0x8000000000000000,
        0x7FF8000000000123,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x7FEFFFFFFFFFFFFF,
    ):
        value = np.uint64(bits).view(np.float64)
        actual = np.float64(functions.identity(value))
        assert actual.view(np.uint64) == bits
    for x, mu, sigma in ((0, 0, 1), (2, 1, 3), (-1, 0.5, 0.1)):
        expected = -0.5 * ((x - mu) / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
        np.testing.assert_allclose(functions.normal_kernel(x, mu, sigma), expected, atol=1e-14)
    np.testing.assert_allclose(functions.unit_lpdf(0), -0.5 * np.log(2 * np.pi), atol=1e-14)
    with pytest.raises(RuntimeError, match="Scale parameter"):
        functions.normal_kernel(0, 0, -1)


@pytest.mark.native
@NATIVE
def test_native_arrays_and_matrices(functions):
    x = np.arange(12.0).reshape(3, 4).T
    y = np.arange(6.0).reshape(3, 2)
    np.testing.assert_array_equal(functions.center([1, 2, 3]), [-1, 0, 1])
    np.testing.assert_array_equal(functions.flip([1, 2, 3]), [3, 2, 1])
    np.testing.assert_array_equal(functions.matrix_identity(x), x)
    np.testing.assert_array_equal(functions.matrix_product(x, y), x @ y)
    for shape in ((0, 3), (3, 0), (0, 0)):
        assert functions.matrix_identity(np.empty(shape)).shape == shape
    assert functions.integer_array([]).dtype == np.int32
    np.testing.assert_array_equal(functions.integer_array([-1, 0, 2]), [-1, 0, 2])
    np.testing.assert_array_equal(functions.array_identity(x), x)
    np.testing.assert_array_equal(functions.vector_array(x), x)
    z = np.arange(24.0).reshape(2, 3, 4)[:, :, ::-1]
    np.testing.assert_array_equal(functions.matrix_array(z), z)
    assert functions.matrix_array(np.empty((0, 2, 3))).shape == (0, 0, 0)
    assert functions.matrix_array(np.empty((2, 0, 3))).shape == (2, 0, 3)
    with pytest.raises(TypeError, match="32-bit"):
        functions.integer_array([2**31])
    with pytest.raises(TypeError, match="integer"):
        functions.integer_array([1.5])


@pytest.mark.native
@NATIVE
def test_native_empty_container_values(functions):
    for value in ([], (), np.array([]), np.empty(0, dtype=np.int64)):
        y = functions.integer_array(value)
        assert y.shape == (0,) and y.dtype == np.int32
    for name in ("matrix_identity", "array_identity", "vector_array"):
        f = functions[name]
        for value, shape in (([], (0, 0)), ([[], []], (2, 0))):
            assert f(value).shape == shape
            out = f.batch([value, value])
            assert out.shape == (2, *shape) and out.dtype == np.float64
    for value, shape in (([], (0, 0, 0)), ([[], []], (2, 0, 0))):
        assert functions.matrix_array(value).shape == shape
    assert functions.matrix_identity(np.empty((0, 4))).shape == (0, 4)
    assert functions.matrix_identity(np.empty((4, 0))).shape == (4, 0)
    y = functions.integer_array.batch([[], [], []])
    assert y.shape == (3, 0) and y.dtype == np.int32
    with pytest.raises(TypeError, match="integer"):
        functions.integer_array([0.0])
    with pytest.raises(TypeError, match="Ambiguous"):
        functions.ambiguous([])
    assert functions.ambiguous.overload("vector")([]) == 0


@pytest.mark.native
@NATIVE
def test_native_rng(functions):
    expected = functions.draw_rng(1.0, seed=42, chain=1)
    assert functions.draw_rng(1.0, seed=42, chain=1) == expected
    assert functions.draw_rng(1.0, seed=43, chain=1) != expected
    assert functions.draw_rng(1.0, seed=42, chain=2) != expected
    np.testing.assert_array_equal(
        functions.multiple_rng(10, seed=4), functions.multiple_rng(10, seed=4)
    )
    with pytest.raises(ValueError, match="explicit seed"):
        functions.draw_rng(1.0)
    for seed in (-1, 2**32, 1.5, True):
        with pytest.raises((TypeError, ValueError)):
            functions.draw_rng(1.0, seed=seed)


@pytest.mark.native
@NATIVE
def test_native_messages_errors_and_concurrency(functions, capsys):
    assert functions.announce(12.5) is None
    assert "value: 12.5" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="negative input"):
        functions.checked(-1)
    assert functions.checked(2) == 2
    y = np.linspace(-1, 1, 128)
    expected = np.sum(-0.5 * (y - 0.5) ** 2 - 0.5 * np.log(2 * np.pi))
    for threads in (1, 2):
        np.testing.assert_allclose(
            functions.threaded_lpdf(y, 0.5, threads=threads), expected, atol=1e-12
        )
    # Concurrent requests share a library, but each seeded call starts a new
    # RNG and each internal TBB arena has its own requested concurrency.
    seeds = list(range(20, 32))
    reference = [functions.draw_rng(1, seed=s) for s in seeds]
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(lambda s: functions.draw_rng(1, seed=s), seeds))
    assert actual == reference


@pytest.mark.native
@NATIVE
def test_native_cache_and_callable_lifetime(functions):
    again = compile_functions(SOURCE, build_jobs=1)
    assert again.library_path == functions.library_path
    assert again.build_info["model_cache_hit"]
    assert again.build_info["translation"]["translation_cache_hit"]
    f = again["affine"]
    del again
    assert f(2, 4, 1) == 9


@pytest.mark.native
@NATIVE
def test_native_expose_frozen_model_source(tmp_path):
    include = tmp_path / "functions.stan"
    include.write_text("real scaled(real x) { return 2*x; }", encoding="utf-8")
    source = tmp_path / "model.stan"
    source.write_text(
        'functions {\n#include "functions.stan"\n}\nparameters { real x; }\nmodel { x ~ normal(0,1); target += -square(scaled(x)); }',
        encoding="utf-8",
    )
    model = StanModel(file=source, services="lazy", build_jobs=1)
    # Exposure uses the frozen source snapshot, not mutable paths on disk.
    include.write_text("real scaled(real x) { return 3*x; }", encoding="utf-8")
    assert model.expose_functions().scaled(5) == 10
    assert compile_functions(file=source, build_jobs=1).scaled(5) == 15
    include.unlink()
    assert model.expose_functions().scaled(5) == 10
    assert model.log_prob({"x": 1.0}, data={}, gradient=False) == pytest.approx(-4.5)
