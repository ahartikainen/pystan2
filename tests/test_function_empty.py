"""Type-driven empty container conversion and zero-row batch contracts."""

import os

import numpy as np
import pytest

from pystan._function_gradient import GradientCompiler
from pystan._functions import (
    StanFunction,
    _argument,
    _coordinates,
    _encode_array,
    _Reader,
    _result,
    _type,
    _wrappers,
)
from pystan.compatibility import StanModel


@pytest.mark.parametrize(
    "cpp,value,input_shape,wire_shape,dtype",
    [
        ("std::vector<int>", [], (0,), (0,), np.int32),
        ("std::vector<int>", np.array([]), (0,), (0,), np.int32),
        ("std::vector<std::vector<int>>", [], (0, 0), (0, 0), np.int32),
        ("std::vector<std::vector<int>>", [[], []], (2, 0), (2, 0), np.int32),
        ("std::vector<std::vector<int>>", np.empty((0, 3)), (0, 3), (0, 0), np.int32),
        ("Eigen::Matrix<double,-1,1>", (), (0,), (0,), np.float64),
        ("Eigen::Matrix<double,1,-1>", [], (0,), (0,), np.float64),
        ("Eigen::Matrix<double,-1,-1>", [], (0, 0), (0, 0), np.float64),
        ("Eigen::Matrix<double,-1,-1>", np.array([]), (0, 0), (0, 0), np.float64),
        ("Eigen::Matrix<double,-1,-1>", np.empty((0, 3)), (0, 3), (0, 3), np.float64),
        ("Eigen::Matrix<double,-1,-1>", np.empty((3, 0)), (3, 0), (3, 0), np.float64),
        ("std::vector<Eigen::Matrix<double,-1,-1>>", [], (0, 0, 0), (0, 0, 0), np.float64),
        ("std::vector<Eigen::Matrix<double,-1,-1>>", [[], []], (2, 0, 0), (2, 0, 0), np.float64),
        (
            "std::vector<Eigen::Matrix<double,-1,-1>>",
            np.empty((2, 0, 3)),
            (2, 0, 3),
            (2, 0, 3),
            np.float64,
        ),
        (
            "std::vector<std::vector<std::vector<double>>>",
            np.empty((2, 0, 3)),
            (2, 0, 3),
            (2, 0, 0),
            np.float64,
        ),
        ("std::vector<std::complex<double>>", [], (0,), (0,), np.complex128),
        ("Eigen::Matrix<std::complex<double>,-1,1>", np.array([]), (0,), (0,), np.complex128),
        ("Eigen::Matrix<std::complex<double>,1,-1>", [], (0,), (0,), np.complex128),
        (
            "Eigen::Matrix<std::complex<double>,-1,-1>",
            np.empty((3, 0)),
            (3, 0),
            (3, 0),
            np.complex128,
        ),
    ],
)
def test_empty_numeric_wire(cpp, value, input_shape, wire_shape, dtype):
    t = _type(cpp)
    arg, _ = _argument(value, t)
    assert arg.shape == input_shape and arg.dtype == dtype
    assert _coordinates(arg, t) == 0
    reader = _Reader(_encode_array(arg, t))
    out = _result(reader, t)
    reader.done()
    assert out.shape == wire_shape and out.dtype == dtype


def test_empty_validation_does_not_weaken_nonempty_values():
    integer = _type("std::vector<int>")
    for value in (
        [0.0],
        [1.5],
        np.empty(0, dtype=complex),
        np.empty(0, dtype=bool),
        np.empty(0, dtype=str),
        np.empty(0, dtype=object),
    ):
        with pytest.raises(TypeError, match="integer"):
            _argument(value, integer)
    with pytest.raises(TypeError, match="rank"):
        _argument([], _type("int"))
    matrix = _type("Eigen::Matrix<double,-1,-1>")
    for value in ([1.0, 2.0], np.empty((2, 1, 0))):
        with pytest.raises(TypeError, match="rank"):
            _argument(value, matrix)
    with pytest.raises(TypeError, match="rank"):
        _argument(np.empty((0, 3)), _type("std::vector<Eigen::Matrix<double,-1,-1>>"))
    with pytest.raises(TypeError):
        _argument([[1], []], matrix)
    with pytest.raises(ValueError, match="32-bit"):
        _argument(np.empty((2**31, 0)), matrix)


CPP = """
// [[stan::function]]
int which(const std::vector<int>& x, std::ostream* pstream__ = nullptr) { return 1; }
// [[stan::function]]
int which(const std::vector<double>& x, std::ostream* pstream__ = nullptr) { return 2; }
// [[stan::function]]
int which(const std::vector<std::complex<double>>& x, std::ostream* pstream__ = nullptr) { return 3; }
// [[stan::function]]
int which(const std::vector<std::tuple<double,int>>& x, std::ostream* pstream__ = nullptr) { return 4; }
// [[stan::function]]
int which(const Eigen::Matrix<double,-1,-1>& x, std::ostream* pstream__ = nullptr) { return 5; }
// [[stan::function]]
double wide(const Eigen::Matrix<double,-1,1>& x, const double& scale, std::ostream* pstream__ = nullptr) { return 0.; }
// [[stan::function]]
Eigen::Matrix<std::complex<double>,-1,-1> output(const Eigen::Matrix<double,-1,1>& x, std::ostream* pstream__ = nullptr) { return {}; }
// [[stan::function]]
std::tuple<double,int,std::complex<double>> fields(const std::tuple<double,int,std::complex<double>>& x, std::ostream* pstream__ = nullptr) { return x; }
// [[stan::function]]
std::tuple<double,Eigen::Matrix<std::complex<double>,-1,1>> dynamic(const std::tuple<double,Eigen::Matrix<std::complex<double>,-1,1>>& x, const double& y, std::ostream* pstream__ = nullptr) { return x; }
// [[stan::function]]
std::vector<std::tuple<double,int>> tuple_array(const std::vector<std::tuple<double,int>>& x, std::ostream* pstream__ = nullptr) { return x; }
// [[stan::function]]
int integer(const int& x, std::ostream* pstream__ = nullptr) { return x; }
"""


def test_empty_overload_resolution():
    sigs, _ = _wrappers(CPP)
    f = StanFunction(None, sigs[:5])
    for value in ([], ()):
        with pytest.raises(TypeError, match="Ambiguous"):
            f._resolve([value])
        with pytest.raises(TypeError, match="Ambiguous"):
            f._batch_rows(([value, value],), ())
        with pytest.raises(TypeError, match="Ambiguous"):
            f._batch_rows((value,), ())
    for dtype, expected in (
        (np.int32, "array[] int"),
        (np.float64, "array[] real"),
        (np.complex128, "array[] complex"),
        (object, "array[] tuple(real, int)"),
    ):
        sig, values = f._resolve([np.empty(0, dtype=dtype)])
        assert sig.types == (expected,)
        if dtype is object:
            assert values == [[]]
        else:
            assert values[0].dtype == dtype
        assert f._batch_rows((np.empty((2, 0), dtype=dtype),), ())[0].types == (expected,)
    assert f._resolve([range(0)])[0].types == ("array[] int",)
    assert f._resolve([np.empty((0, 2))])[0].types == ("matrix",)
    t = f.overload("array[] int")
    assert t._resolve([np.array([])])[1][0].dtype == np.int32
    assert t._batch_rows((np.empty((0, 4)),), ())[1].columns[0].dtype == np.int32


def test_empty_tuple_fields_and_array_wire():
    t = _type("std::tuple<std::vector<int>,Eigen::Matrix<std::complex<double>,-1,-1>>")
    arg, _ = _argument(([], np.empty((0, 5))), t)
    assert arg[0].dtype == np.int32 and arg[1].dtype == np.complex128
    out = _result(_Reader(_encode_array(arg, t)), t)
    assert out[0].shape == (0,) and out[1].shape == (0, 5)
    assert _coordinates(arg, t) == 0
    t = _type("std::vector<std::vector<std::tuple<double,int>>>")
    for value, expected in (
        ([], []),
        ([[], []], [[], []]),
        (np.empty((2, 0)), [[], []]),
        (np.empty((0, 3), dtype=object), []),
    ):
        arg, _ = _argument(value, t)
        assert arg == expected
        assert _result(_Reader(_encode_array(arg, t)), t) == expected
        assert _coordinates(arg, t) == 0


@pytest.fixture
def no_native(tmp_path):
    sigs, _ = _wrappers(CPP)
    compiler = GradientCompiler(CPP, "// bridge", tmp_path)
    # No library is attached; these cases must never compile or execute Stan.
    return {s.name: StanFunction(None, [s], compiler) for s in sigs[5:]}, compiler


def test_zero_row_numeric_batches(no_native):
    f, compiler = no_native
    x = np.empty((0, 3))
    assert f["integer"].batch([]).dtype == np.int32
    assert f["integer"].batch([]).shape == (0,)
    wide = f["wide"]
    assert wide.batch(x, 2.0, broadcast=1).shape == (0,)
    for method, expected in (
        ("gradient", ((0,), (0, 4))),
        ("jacobian", ((0,), (0, 1, 4))),
        ("hessian", ((0,), (0, 4), (0, 4, 4))),
        ("hvp", ((0,), (0, 4), (0, 4))),
    ):
        kwargs = {"direction": np.empty((0, 4))} if method == "hvp" else {}
        values = wide.batch(x, 2.0, broadcast=1, method=method, **kwargs)
        assert tuple(a.shape for a in values) == expected
        assert all(a.dtype == np.float64 for a in values)
    values = wide.batch([], 2.0, broadcast=1, method="hessian", wrt=0)
    assert tuple(a.shape for a in values) == ((0,), (0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="direction must have shape"):
        wide.batch(x, 2.0, broadcast=1, method="hvp", direction=[])
    with pytest.raises(ValueError, match="same length"):
        wide.batch(x, [2.0])
    with pytest.raises(ValueError, match="result_shape"):
        wide.batch([[1.0]], [2.0], result_shape=())
    with pytest.raises(ValueError, match="rank"):
        wide.batch(x, 2.0, broadcast=1, result_shape=(1,))
    with pytest.raises(ValueError, match="scalar-real"):
        f["integer"].batch([], method="gradient", wrt=0)
    assert not compiler._libraries


def test_zero_row_container_and_tuple_batches(no_native):
    f, compiler = no_native
    x = np.empty((0, 4))
    output = f["output"]
    for method in ("value", "jacobian"):
        with pytest.raises(ValueError, match="requires result_shape"):
            output.batch(x, method=method)
    for shape in ((2, 3), (0, 3), (3, 0)):
        out, jac = output.batch(x, method="jacobian", result_shape=shape)
        assert out.shape == (0, *shape) and out.dtype == np.complex128
        assert jac.shape == (0, 2 * shape[0] * shape[1], 4)
    with pytest.raises(ValueError, match="rank"):
        output.batch(x, result_shape=(3,))
    with pytest.raises(ValueError, match="dimension"):
        output.batch(x, result_shape=(3, -1))
    values, jac = f["fields"].batch([], method="jacobian")
    assert tuple(a.dtype for a in values) == (np.float64, np.int32, np.complex128)
    assert tuple(a.shape for a in values) == ((0,), (0,), (0,))
    assert jac.shape == (0, 3, 3)
    with pytest.raises(ValueError, match="cannot infer active tuple field dimensions"):
        f["dynamic"].batch([], [], method="jacobian", result_shape=((), (2,)))
    values, jac = f["dynamic"].batch(
        (2.0, []), [], broadcast=0, method="jacobian", result_shape=((), (0,))
    )
    assert values[0].shape == (0,) and values[1].shape == (0, 0) and jac.shape == (0, 1, 2)
    for column, shape, n in (
        ([], [], 0),
        (np.empty((0, 2), dtype=object), [((), ()), ((), ())], 2),
    ):
        values, jac = f["tuple_array"].batch(column, method="jacobian", result_shape=shape)
        assert values == [] and jac.shape == (0, n, n)
    assert not compiler._libraries


@pytest.mark.native
@pytest.mark.skipif(os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled")
def test_model_zero_size_data_and_parameters():
    model = StanModel(
        model_code="""
        data {
          int<lower=0> N;
          array[N] int i;
          array[2,N] int j;
          vector[N] v;
          row_vector[N] r;
          matrix[N,3] a;
          matrix[3,N] b;
          array[N] matrix[2,3] c;
        }
        parameters { real theta; vector[N] beta; matrix[N,3] z; array[2,N] real w; }
        model { theta ~ normal(0,1); }
        """,
        build_jobs=1,
        services="lazy",
    )
    for data in (
        {"N": 0, "i": [], "j": [[], []], "v": [], "r": [], "a": [], "b": [[], [], []], "c": []},
        {
            "N": 0,
            "i": np.array([]),
            "j": np.empty((2, 0)),
            "v": np.empty(0),
            "r": np.empty(0),
            "a": np.empty((0, 3)),
            "b": np.empty((3, 0)),
            "c": np.empty((0, 2, 3)),
        },
    ):
        bound = model.bind(data, seed=2)
        theta = bound.unconstrain_params({"theta": 1.0, "beta": [], "z": [], "w": [[], []]})
        np.testing.assert_array_equal(theta, [1.0])
        value, gradient = bound.log_density_gradient(theta)
        assert value == pytest.approx(-0.5)
        np.testing.assert_array_equal(gradient, [-1.0])
        params = bound.constrain_params(theta, seed=2)
        assert params["theta"] == 1.0
        assert params["beta"].shape == (0,)
        assert params["z"].shape == (0, 3)
        assert params["w"].shape == (2, 0)
