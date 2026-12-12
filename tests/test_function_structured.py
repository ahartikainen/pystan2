"""Complex/tuple standalone values, real-coordinate AD and compact batches."""

import os
import struct

import numpy as np
import pytest

from pystan._function_gradient import _active_arguments
from pystan._functions import (
    StanFunction,
    _argument,
    _batch_payload,
    _coordinates,
    _encode_array,
    _Reader,
    _result,
    _stack_batch,
    _type,
    _wrappers,
)
from pystan.compatibility import compile_functions

NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
)


def test_recursive_type_and_wire():
    t = _type(
        "std::tuple<double, std::tuple<int, std::complex<double>>, Eigen::Matrix<std::complex<double>,-1,1>>"
    )
    assert t.stan == "tuple(real, tuple(int, complex), complex_vector)"
    value = (2.5, (-9, complex(-0.0, np.inf)), np.array([3 + 4j, 1 - 2j], dtype=">c16"))
    converted, cost = _argument(value, t)
    assert cost == 0
    assert _coordinates(converted, t) == 7
    payload = _encode_array(converted, t)
    assert payload == struct.pack("<dqddQdddd", 2.5, -9, -0.0, np.inf, 2, 3, 4, 1, -2)
    reader = _Reader(payload)
    actual = _result(reader, t)
    reader.done()
    assert isinstance(actual, tuple) and actual[:2] == value[:2]
    assert np.signbit(actual[1][1].real)
    assert actual[2].dtype == np.complex128
    np.testing.assert_array_equal(actual[2], value[2])
    for i in range(len(payload)):
        with pytest.raises((ValueError, RuntimeError)):
            _result(_Reader(payload[:i]), t)
    for bad in ((2.5, (-9, 2j)), (2.5, (2.5, 2j), [1j]), (2.5, (-9, 2j), [[1j]]), "invalid"):
        with pytest.raises(TypeError):
            _argument(bad, t)
    with pytest.raises(ValueError, match="32-bit"):
        _argument((2.5, (2**31, 2j), [1j]), t)
    for bad_cpp in (
        "std::tuple<double>",
        "std::tuple<void,double>",
        "std::complex<int>",
        "std::tuple<double,unsafe>",
    ):
        with pytest.raises(ValueError, match="Unsupported"):
            _type(bad_cpp)


@pytest.mark.parametrize(
    "cpp,shape",
    [
        ("std::complex<double>", ()),
        ("Eigen::Matrix<std::complex<double>,-1,1>", (4,)),
        ("Eigen::Matrix<std::complex<double>,1,-1>", (0,)),
        ("Eigen::Matrix<std::complex<double>,-1,-1>", (2, 3)),
        ("std::vector<std::vector<std::complex<double>>>", (2, 3)),
        ("std::vector<Eigen::Matrix<std::complex<double>,-1,-1>>", (2, 0, 3)),
    ],
)
def test_complex_transport(cpp, shape):
    t = _type(cpp)
    x = np.arange(np.prod(shape, dtype=int), dtype=float).reshape(shape)
    value = np.asarray(x + 1j * (x + 2), dtype=">c16")
    arg, cost = _argument(value, t)
    assert cost == 0
    reader = _Reader(_encode_array(arg, t))
    actual = _result(reader, t)
    reader.done()
    np.testing.assert_array_equal(actual, value)
    assert np.shape(actual) == shape
    assert _coordinates(actual, t) == 2 * value.size


def test_tuple_array_transport_and_batch_structure():
    t = _type("std::vector<std::tuple<double,int>>")
    value = [(1.0, 2), (3.0, -4)]
    arg, _ = _argument(value, t)
    payload = _encode_array(arg, t)
    assert payload == struct.pack("<Qdqdq", 2, 1, 2, 3, -4)
    assert _result(_Reader(payload), t) == value
    assert _result(_Reader(struct.pack("<Q", 0)), t) == []
    assert _coordinates(value, t) == 2
    assert _stack_batch([value, value], t) == [value, value]
    with pytest.raises(ValueError, match="equal result shapes"):
        _stack_batch([value, []], t)
    with pytest.raises(RuntimeError, match="array result size"):
        _result(_Reader(struct.pack("<Q", 2**64 - 1)), t)


def test_lazy_compact_payload_and_validation():
    cpp = """
// [[stan::function]]
double f(const double& x, const Eigen::Matrix<double,-1,1>& y, std::ostream* pstream__ = nullptr) { return 0.; }
// [[stan::function]]
int which(const int& x, std::ostream* pstream__ = nullptr) { return x; }
// [[stan::function]]
double which(const double& x, std::ostream* pstream__ = nullptr) { return x; }
// [[stan::function]]
std::complex<double> which(const std::complex<double>& x, std::ostream* pstream__ = nullptr) { return x; }
"""
    sigs, _ = _wrappers(cpp)
    f = StanFunction(None, sigs[:1])
    x, y = np.arange(64.0), np.arange(256.0)
    sig, rows = f._batch_rows((x, y), 1)
    assert rows.columns[0] is x and rows.columns[1] is y
    assert rows.shared == {1}
    np.testing.assert_array_equal(rows[-1][1], y)
    packed = _batch_payload(sig, rows, compact=True)
    legacy = _batch_payload(sig, rows, compact=False)
    assert len(packed) == 16 + 16 + 8 + 8 + y.nbytes + 16 * len(x)
    assert len(legacy) == 8 + len(x) * (8 + 8 + 8 + y.nbytes)
    assert len(packed) < len(legacy) / 30
    assert struct.unpack_from("<QQQQQ", packed) == (64, 2, 0, 1, 8 + y.nbytes)
    which = StanFunction(None, sigs[1:])
    assert which._batch_rows(([1, 2.5],), ())[0].types == ("real",)
    assert which._batch_rows((range(3),), ())[0].types == ("int",)
    assert which._batch_rows(([1, 2 + 3j],), ())[0].types == ("complex",)
    assert which._resolve([3])[0].types == ("int",)
    assert which._resolve([3.0])[0].types == ("real",)
    assert which._resolve([3j])[0].types == ("complex",)


def test_structured_active_selection_and_row_validation():
    cpp = """
// [[stan::function]]
std::tuple<int,double> f(const std::tuple<int,int>& x, const std::tuple<double,int>& y, std::ostream* pstream__ = nullptr) { return {}; }
"""
    sig = _wrappers(cpp)[0][0]
    assert _active_arguments(sig, None, "jacobian") == (1,)
    with pytest.raises(ValueError, match="integer"):
        _active_arguments(sig, 0, "jacobian")
    with pytest.raises(ValueError, match="scalar-real"):
        _active_arguments(sig, 1, "hessian")
    f = StanFunction(None, [sig])
    with pytest.raises(ValueError, match="integer"):
        f._batch_rows(([(1, 2), (3, 4.5)], (2.0, 3)), 1)
    with pytest.raises(ValueError, match="fields"):
        f._batch_rows(([(1, 2), (3,)], (2.0, 3)), 1)


SOURCE = """
functions {
  complex c_square(complex z) { return z*z; }
  complex c_conjugate(complex z) { return conj(z); }
  real energy(complex z) { return square(get_real(z)) + square(get_imag(z)); }
  complex_vector cv(complex_vector z) { return z; }
  complex_row_vector cr(complex_row_vector z) { return z; }
  complex_matrix cm(complex_matrix z) { return z; }
  complex_matrix cm_permute(complex_matrix x) {
    complex_matrix[2,2] y;
    y[1,1] = 2*x[2,1]; y[1,2] = 3*x[1,1];
    y[2,1] = 4*x[2,2]; y[2,2] = 5*x[1,2];
    return y;
  }
  array[,] complex ca(array[,] complex z) { return z; }
  array[] complex_matrix cma(array[] complex_matrix z) { return z; }
  tuple(real, int, complex) tup(tuple(real,int,complex) x) { return x; }
  tuple(real, tuple(int,complex)) nested_t(tuple(real,tuple(int,complex)) x) { return x; }
  tuple(real,complex) combo(real x) { return (square(x), to_complex(x, x*x*x)); }
  real sum_tuple(tuple(real,int,vector) x) { return square(x.1) + x.2*dot_self(x.3); }
  array[] tuple(real,int) at_identity(array[] tuple(real,int) x) { return x; }
  real at_reduce(array[] tuple(real,int) x) { return x[1].1*x[1].2 + x[2].1*x[2].2; }
  array[] tuple(real,complex) at_output(real x) {
    array[2] tuple(real,complex) out;
    out[1] = (x, to_complex(x,2*x)); out[2] = (x*x,to_complex(2*x,x*x)); return out;
  }
  real shared_dot(real x, data vector y) { return x * sum(y); }
  real checked(real x, data vector y) { if (x < 0) reject("negative row"); print(x); return x*sum(y); }
  tuple(real,vector) varying(int n) { return (1., rep_vector(0., n)); }
  int which(int x) { return x+1; }
  real which(real x) { return x+0.25; }
  complex which(complex x) { return x + 2i; }
}
"""


@pytest.fixture(scope="module")
def native_functions():
    return compile_functions(SOURCE, build_jobs=1)


@pytest.mark.native
@NATIVE
def test_native_complex_values(native_functions):
    f = native_functions
    assert f.c_square(2 + 3j) == -5 + 12j
    assert f.which(3) == 4 and f.which(3.0) == 3.25 and f.which(3j) == 5j
    x = (np.arange(12.0).reshape(3, 4) + 2j).T[:, ::-1]
    np.testing.assert_array_equal(f.cm(x), x)
    np.testing.assert_array_equal(f.cv(x[0]), x[0])
    np.testing.assert_array_equal(f.cr(x[0]), x[0])
    np.testing.assert_array_equal(f.ca(x), x)
    np.testing.assert_array_equal(f.cma(np.stack([x, x.conj()])), [x, x.conj()])
    assert f.cm(np.empty((0, 3), complex)).shape == (0, 3)
    z = np.array([np.uint64(0x8000000000000000), np.uint64(0x7FF8000000000123)]).view(np.complex128)
    np.testing.assert_array_equal(f.cv(z).view(np.uint64), z.view(np.uint64))
    assert f.c_square.batch([1 + 2j, 3 + 4j]).dtype == np.complex128


@pytest.mark.native
@NATIVE
def test_native_complex_real_coordinate_ad(native_functions):
    f = native_functions
    value, jac = f.c_square.jacobian(2 + 3j)
    assert value == -5 + 12j
    np.testing.assert_array_equal(jac, [[4.0, -6.0], [6.0, 4.0]])
    # Conjugation is not holomorphic: the imaginary coordinate must have a
    # negative derivative rather than using a complex analytic shortcut.
    value, jac = f.c_conjugate.jacobian(2 + 3j)
    assert value == 2 - 3j
    np.testing.assert_array_equal(jac, [[1.0, 0.0], [0.0, -1.0]])
    value, grad = f.energy.gradient(2 + 3j)
    assert value == 13
    np.testing.assert_array_equal(grad, [4.0, 6.0])
    val, g, h = f.energy.hessian(2 + 3j)
    assert val == value
    np.testing.assert_array_equal(g, grad)
    np.testing.assert_array_equal(h, 2 * np.eye(2))
    val, g, hv = f.energy.hvp(2 + 3j, direction=[-2.0, 4.0])
    np.testing.assert_array_equal(hv, [-4.0, 8.0])
    with pytest.raises(ValueError, match="direction must have shape"):
        f.energy.hvp(2 + 3j, direction=[1.0])
    v, j = f.c_square.batch([2 + 3j, 1 - 1j], method="jacobian")
    np.testing.assert_array_equal(v, [-5 + 12j, -2j])
    np.testing.assert_array_equal(j, [[[4.0, -6.0], [6.0, 4.0]], [[2.0, 2.0], [-2.0, 2.0]]])


@pytest.mark.native
@NATIVE
def test_native_complex_matrix_coordinate_order(native_functions):
    x = np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]])
    v, j = native_functions.cm_permute.jacobian(x)
    order, scales = [2, 0, 3, 1], [2, 3, 4, 5]
    expected = np.zeros((8, 8))
    for i, (k, scale) in enumerate(zip(order, scales, strict=True)):
        expected[2 * i : 2 * i + 2, 2 * k : 2 * k + 2] = scale * np.eye(2)
    np.testing.assert_array_equal(v, (x.ravel()[order] * scales).reshape(2, 2))
    np.testing.assert_array_equal(j, expected)


@pytest.mark.native
@NATIVE
def test_native_tuple_values_and_jacobians(native_functions):
    f = native_functions
    x = (2.0, (9, 3 + 4j))
    assert f.nested_t(x) == x
    v, j = f.nested_t.jacobian(x)
    assert v == x
    np.testing.assert_array_equal(j, np.eye(3))
    v, j = f.combo.jacobian(2.0)
    assert v == (4.0, 2 + 8j)
    np.testing.assert_array_equal(j, [[4.0], [1.0], [12.0]])
    v, j = f.tup.jacobian((2.0, 9, 3 + 4j))
    assert v == (2.0, 9, 3 + 4j)
    np.testing.assert_array_equal(j, np.eye(3))
    vals, jacs = f.combo.batch([2.0, 3.0], method="jacobian")
    np.testing.assert_array_equal(vals[0], [4.0, 9.0])
    np.testing.assert_array_equal(vals[1], [2 + 8j, 3 + 27j])
    np.testing.assert_array_equal(jacs[:, :, 0], [[4.0, 1.0, 12.0], [6.0, 1.0, 27.0]])
    out = f.tup.batch([(2.0, 1, 2j), (3.0, 2, 3j)])
    assert out[1].dtype == np.int32 and out[2].dtype == np.complex128
    np.testing.assert_array_equal(out[0], [2.0, 3.0])
    with pytest.raises(ValueError, match="equal result shapes"):
        f.varying.batch([1, 2])


@pytest.mark.native
@NATIVE
def test_native_tuple_second_order_and_batches(native_functions):
    f = native_functions.sum_tuple
    x = (2.0, 3, [1.0, 2.0])
    v, g = f.gradient(x)
    assert v == 19
    np.testing.assert_array_equal(g, [4.0, 6.0, 12.0])
    v, g, h = f.hessian(x)
    np.testing.assert_array_equal(h, np.diag([2.0, 6.0, 6.0]))
    v, g, hv = f.hvp(x, direction=[1.0, 2.0, 3.0])
    np.testing.assert_array_equal(hv, [2.0, 12.0, 18.0])
    v, g, hv = f.batch([x, (1.0, 4, [2.0, 3.0])], method="hvp", direction=[1.0, 2.0, 3.0])
    np.testing.assert_array_equal(v, [19.0, 53.0])
    np.testing.assert_array_equal(g, [[4.0, 6.0, 12.0], [2.0, 16.0, 24.0]])
    np.testing.assert_array_equal(hv, [[2.0, 12.0, 18.0], [2.0, 16.0, 24.0]])
    with pytest.raises(ValueError, match="equal argument shapes"):
        f.batch([x, (1.0, 4, [2.0])])


@pytest.mark.native
@NATIVE
def test_native_arrays_of_tuples(native_functions):
    f = native_functions
    x = [(1.0, 2), (3.0, 4)]
    assert f.at_identity(x) == x
    assert f.at_identity([]) == []
    v, j = f.at_identity.jacobian(x)
    assert v == x
    np.testing.assert_array_equal(j, np.eye(2))
    assert f.at_identity.jacobian([])[1].shape == (0, 0)
    v, g = f.at_reduce.gradient(x)
    assert v == 14
    np.testing.assert_array_equal(g, [2.0, 4.0])
    v, j = f.at_output.jacobian(3.0)
    assert v == [(3.0, 3 + 6j), (9.0, 6 + 9j)]
    np.testing.assert_array_equal(j[:, 0], [1.0, 1.0, 2.0, 6.0, 2.0, 6.0])
    v, j = f.at_output.batch([3.0, 4.0], method="jacobian")
    assert v[0] == [(3.0, 3 + 6j), (9.0, 6 + 9j)]
    assert j.shape == (2, 6, 1)


@pytest.mark.native
@NATIVE
def test_native_empty_complex_and_tuple_containers(native_functions):
    f = native_functions
    for name, value, shape in (
        ("cv", [], (0,)),
        ("cr", np.array([]), (0,)),
        ("cm", [], (0, 0)),
        ("cm", [[], []], (2, 0)),
        ("cm", np.empty((0, 3)), (0, 3)),
        ("ca", [], (0, 0)),
        ("cma", [[], []], (2, 0, 0)),
    ):
        result = f[name](value)
        assert result.shape == shape and result.dtype == np.complex128
    for x in ([], np.array([]), np.empty(0, dtype=object)):
        assert f.at_identity(x) == []
        assert f.at_identity.jacobian(x)[1].shape == (0, 0)
    for column in ([[], []], np.empty((2, 0)), np.empty((2, 0), dtype=object)):
        v, j = f.at_identity.batch(column, method="jacobian")
        assert v == [[], []] and j.shape == (2, 0, 0)
    v, g, h = f.sum_tuple.hessian((2.0, 3, []))
    assert v == 4
    np.testing.assert_array_equal(g, [4.0])
    np.testing.assert_array_equal(h, [[2.0]])
    v, g, hv = f.sum_tuple.batch([(2.0, 3, []), (3.0, 1, [])], method="hvp", direction=[2.0])
    np.testing.assert_array_equal(v, [4.0, 9.0])
    np.testing.assert_array_equal(g, [[4.0], [6.0]])
    np.testing.assert_array_equal(hv, [[4.0], [4.0]])


@pytest.mark.native
@NATIVE
def test_native_compact_shared_payload_and_errors(native_functions, capsys):
    f = native_functions.shared_dot
    x, y = np.arange(8.0), np.arange(2048.0)
    sig, rows = f._batch_rows((x, y), 1)
    lib = f._library
    assert lib.shared_batch_call is not None
    packed = _batch_payload(sig, rows, compact=True)
    legacy = _batch_payload(sig, rows, compact=False)
    for call, payload in ((lib.shared_batch_call, packed), (lib.batch_call, legacy)):
        reader = lib._invoke(call, sig, payload, 0, 1, 1)
        assert reader.count() == len(x)
        values = [_result(reader, sig.result) for _ in x]
        lib._finish(reader)
        np.testing.assert_array_equal(values, x * y.sum())
    np.testing.assert_array_equal(f.batch(x, y, broadcast=1), x * y.sum())
    v, g = f.batch(x, y, broadcast=1, method="gradient", wrt=0)
    np.testing.assert_array_equal(v, x * y.sum())
    np.testing.assert_array_equal(g, np.full((len(x), 1), y.sum()))
    for payload in (
        packed[:-1],
        packed + b"\x00",
        struct.pack("<QQQ", 1, 1, 2),
        struct.pack("<QQQQ", 1, 1, 1, 0),
    ):
        with pytest.raises(RuntimeError):
            lib._invoke(lib.shared_batch_call, sig, payload, 0, 1, 1)
    f = native_functions.checked
    with pytest.raises(RuntimeError, match="batch row 1.*negative row"):
        f.batch([1.0, -1.0, 2.0], y, broadcast=1)
    assert capsys.readouterr().out == ""
    np.testing.assert_array_equal(f.batch([1.0, 2.0], y, broadcast=1), [y.sum(), 2 * y.sum()])
    assert capsys.readouterr().out.splitlines() == ["1", "2"]
