"""Matrix-free Jacobian products, bounded native chunks and parallel rows."""

import gc
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pystan._function_gradient import GradientCompiler, _gradient_dispatch, _jvp_dispatch
from pystan._functions import (
    StanFunction,
    _argument,
    _batch_input_sizes,
    _batch_payload,
    _encode_array,
    _fixed_wire_size,
    _type,
    _wire_size,
    _wrappers,
)
from pystan.compatibility import compile_functions

CPP = """
// [[stan::function]]
Eigen::Matrix<double,-1,1> transform(const Eigen::Matrix<double,-1,1>& x,
    const double& scale, std::ostream* pstream__ = nullptr) {
  return hidden::transform(x, scale, pstream__);
}
// [[stan::function]]
double scalar(const double& x, std::ostream* pstream__ = nullptr) {
  return hidden::scalar(x, pstream__);
}
"""
NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
)


def test_product_codegen():
    sigs, _ = _wrappers(CPP)
    code = _jvp_dispatch(CPP, sigs[0], (1, 0))
    assert code.index("append(arg1") < code.index("append(arg0")
    assert "Scalar(flat[i], direction(i))" in code
    assert "ForwardOutput<Expected>::write" in code
    assert "write_jacobian" not in code and "stan::math::grad" not in code
    code = _gradient_dispatch(CPP, sigs[0], (1, 0), vjp=True)
    assert "write_vjp(out, inputs, outputs, cotangent)" in code
    assert "write_jacobian" not in code


@pytest.mark.parametrize(
    "cpp,value",
    [
        ("int", 3),
        ("std::vector<int>", []),
        ("std::vector<std::vector<double>>", np.empty((0, 5))),
        ("std::vector<std::vector<int>>", np.empty((3, 0))),
        ("Eigen::Matrix<double,-1,-1>", np.empty((0, 5))),
        ("std::vector<Eigen::Matrix<double,-1,-1>>", np.empty((2, 0, 5))),
        ("std::vector<std::complex<double>>", [2j, 1 + 2j]),
        ("std::vector<std::tuple<double,int>>", [(1.0, 3), (2.0, 4)]),
        ("std::tuple<double,Eigen::Matrix<double,-1,1>>", (1.0, [3.0, 4.0])),
    ],
)
def test_wire_size_matches_encoding(cpp, value):
    t = _type(cpp)
    arg, _ = _argument(value, t)
    assert _wire_size(arg, t) == len(_encode_array(arg, t))


def test_chunk_input_sizes_and_slices():
    sigs, _ = _wrappers(CPP)
    f = StanFunction(None, sigs[:1])
    x = np.arange(60.0).reshape(10, 6)[:, ::-1]
    sig, rows = f._batch_rows((x, 2.0), 1)
    chunk = rows.slice(2, 7)
    assert len(chunk) == 5
    assert chunk.columns[1] is rows.columns[1]
    assert np.shares_memory(chunk.columns[0], rows.columns[0])
    for compact in (True, False):
        base, per_row = _batch_input_sizes(sig, rows, compact)
        assert len(_batch_payload(sig, chunk, compact=compact)) == base + 5 * per_row
    assert _fixed_wire_size(sigs[1].result) == 8
    assert _fixed_wire_size(sigs[0].result) is None


class RecordingLibrary:
    def __init__(self):
        self.calls = []
        self.fail_at = None
        self.dynamic = False

    def _batch_entry(self, rows, workers):
        return None, bool(rows.shared)

    def evaluate_batch(
        self, sig, rows, threads, *, secondary_result=None, workers=1, message_sink=None
    ):
        assert secondary_result is None
        self.calls.append((len(rows), workers))
        result = []
        for i, row in enumerate(rows):
            x = int(row[0][0]) if self.dynamic else int(row[0])
            if x == self.fail_at:
                raise RuntimeError(f"Standalone batch row {i}: failure")
            if self.dynamic:
                result.append(np.arange(2 if x < 5 else 3, dtype=float))
            else:
                result.append(float(x))
            message_sink.append(f"{x}\n")
        return result


def test_chunk_planner_and_atomic_messages(capsys):
    sigs, _ = _wrappers(CPP)
    lib = RecordingLibrary()
    f = StanFunction(lib, sigs[1:])
    # Input header 8 + output header 16, 16 input bytes and 8 output bytes per row.
    assert np.array_equal(f.batch(np.arange(10), batch_workers=3, chunk_bytes=96), np.arange(10))
    assert lib.calls == [(3, 3), (3, 3), (3, 3), (1, 3)]
    assert capsys.readouterr().out.splitlines() == list(map(str, range(10)))
    lib.calls.clear()
    lib.fail_at = 7
    with pytest.raises(RuntimeError, match="batch row 7: failure"):
        f.batch(np.arange(10), chunk_rows=3)
    assert lib.calls == [(3, 1), (3, 1), (3, 1)]
    assert capsys.readouterr().out == ""
    lib.fail_at = None
    lib.calls.clear()
    lib.dynamic = True
    f = StanFunction(lib, sigs[:1])
    with pytest.raises(ValueError, match="equal result shapes"):
        f.batch(np.arange(8).reshape(-1, 1), 2.0, broadcast=1, chunk_rows=2)
    assert lib.calls[0] == (1, 1)  # dynamic shape, first real row only
    assert capsys.readouterr().out == ""


def test_empty_products_and_batch_validation(tmp_path):
    sigs, _ = _wrappers(CPP)
    compiler = GradientCompiler(CPP, "// bridge", tmp_path)
    f = StanFunction(None, sigs[:1], compiler)
    x = np.empty((0, 3))
    for method, key, width, expected in (
        ("jvp", "direction", 3, (0, 2)),
        ("vjp", "cotangent", 2, (0, 3)),
    ):
        for d in (np.zeros(width), np.empty((0, width))):
            value, product = f.batch(
                x,
                2.0,
                broadcast=1,
                wrt=0,
                method=method,
                result_shape=(2,),
                batch_workers=4,
                **{key: d},
            )
            assert value.shape == (0, 2) and product.shape == expected
        with pytest.raises(ValueError, match="must have shape"):
            f.batch(x, 2.0, broadcast=1, wrt=0, method=method, result_shape=(2,), **{key: []})
    for kwargs in (
        {"batch_workers": 0},
        {"batch_workers": True},
        {"chunk_bytes": 0},
        {"chunk_rows": 0},
        {"batch_workers": 2, "threads": 2},
        {"method": "jvp"},
        {"method": "vjp"},
        {"cotangent": [1.0]},
    ):
        with pytest.raises((ValueError, TypeError)):
            f.batch(x, 2.0, broadcast=1, result_shape=(2,), **kwargs)
    assert not compiler._libraries


SOURCE = """
functions {
  vector transform(vector x, data real scale) {
    return scale * [square(x[1]), x[1]*x[2], x[1]]';
  }
  real quadratic(real x, real y) { return x*x + 3*x*y + 2*y*y; }
  vector aliasing(vector x) { return [x[1], square(x[1]), x[1], x[2]]'; }
  tuple(real, int, complex) combined(tuple(real, int, complex) x) {
    return (square(x.1) + get_real(x.3), x.2, conj(x.3)*x.1);
  }
  matrix matrix_identity(matrix x) { return x; }
  vector empty_result(vector x) { return rep_vector(sum(x), 0); }
  vector constant_result(vector x) { return rep_vector(sum(x), 3); }
  vector identity(vector x) { return x; }
  real checked(real x) {
    if (x < 0) reject("negative row");
    print(x);
    return x*x;
  }
  vector varying(int n) { return rep_vector(1., n); }
  real partial_sum(array[] real x_slice, int start, int end, real scale) {
    return scale * dot_self(to_vector(x_slice));
  }
  real reduce_energy(array[] real x, data real scale) {
    return reduce_sum(partial_sum, x, 8, scale);
  }
  array[] tuple(real, complex) tuple_array(real x) {
    array[2] tuple(real, complex) y;
    y[1] = (x, to_complex(x, x*x));
    y[2] = (x*x, to_complex(x*x, -x));
    return y;
  }
}
"""


@pytest.fixture(scope="module")
def native_functions():
    return compile_functions(SOURCE, build_jobs=1)


@pytest.mark.native
@NATIVE
def test_native_jacobian_products(native_functions):
    f = native_functions.transform
    x, d, w = [2.0, 3.0], [3.0, 4.0], [1.0, 2.0, 3.0]
    value, jac = f.jacobian(x, 2.0, wrt=0)
    jv, p = f.jvp(x, 2.0, wrt=0, direction=d)
    vv, q = f.vjp(x, 2.0, wrt=0, cotangent=w)
    np.testing.assert_array_equal(jv, value)
    np.testing.assert_array_equal(vv, value)
    np.testing.assert_allclose(p, jac @ d)
    np.testing.assert_allclose(q, jac.T @ w)
    np.testing.assert_allclose(np.dot(w, p), np.dot(d, q))
    with pytest.raises(ValueError, match="direction must have shape"):
        f.jvp(x, 2.0, wrt=0, direction=[1.0])
    with pytest.raises(RuntimeError, match="cotangent length"):
        f.vjp(x, 2.0, wrt=0, cotangent=[1.0])
    # Shared and dependent outputs must add (not overwrite) their seeds.
    f = native_functions.aliasing
    value, q = f.vjp([2.0, 3.0], cotangent=[1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(value, [2, 4, 2, 3])
    np.testing.assert_array_equal(q, [12, 4])
    f = native_functions.quadratic
    value, p = f.jvp(2.0, 3.0, direction=[2.0, 1.0], wrt=(1, 0))
    assert value == 40
    np.testing.assert_array_equal(p, [49.0])
    value, q = f.vjp(2.0, 3.0, cotangent=[2.0], wrt=(1, 0))
    assert value == 40
    np.testing.assert_array_equal(q, [36.0, 26.0])


@pytest.mark.native
@NATIVE
def test_native_structured_jacobian_products(native_functions):
    f = native_functions.combined
    x = (2.0, 4, 3 + 5j)
    d, w = [2.0, -3.0, 4.0], [-1.0, 2.0, 3.0]
    value, jac = f.jacobian(x)
    jv, p = f.jvp(x, direction=d)
    vv, q = f.vjp(x, cotangent=w)
    assert jv == vv == value and vv[1] == 4
    np.testing.assert_allclose(p, jac @ d)
    np.testing.assert_allclose(q, jac.T @ w)
    values, ps = f.batch([x, x, x, x], method="jvp", direction=d, batch_workers=2, chunk_rows=2)
    assert values[1].dtype == np.int32 and values[2].dtype == np.complex128
    np.testing.assert_allclose(ps, np.tile(p, (4, 1)))
    # Arrays of heterogeneous tuples stay structured across chunk boundaries.
    f = native_functions.tuple_array
    vals, j = f.batch([1.0, 2.0, 3.0, 4.0], method="jacobian", chunk_rows=2)
    v, p = f.batch(
        [1.0, 2.0, 3.0, 4.0], method="jvp", direction=[2.0], batch_workers=2, chunk_rows=2
    )
    assert v == vals
    np.testing.assert_allclose(p, j[:, :, 0] * 2)


@pytest.mark.native
@NATIVE
def test_native_empty_jacobian_products(native_functions):
    f = native_functions.matrix_identity
    for shape in ((0, 3), (3, 0), (0, 0)):
        for method, key in (("jvp", "direction"), ("vjp", "cotangent")):
            v, p = getattr(f, method)(np.empty(shape), **{key: []})
            assert v.shape == shape and p.shape == (0,)
            v, p = f.batch(
                np.empty((4, *shape)), method=method, batch_workers=3, chunk_rows=2, **{key: []}
            )
            assert v.shape == (4, *shape) and p.shape == (4, 0)
    x = np.arange(12.0).reshape(3, 4).T[:, ::-1]
    seed = np.arange(12.0)[::-1]
    for method, key in (("jvp", "direction"), ("vjp", "cotangent")):
        v, p = getattr(f, method)(x, **{key: seed})
        np.testing.assert_array_equal(v, x)
        np.testing.assert_array_equal(p, seed)
    f = native_functions.empty_result
    assert f.jvp([1.0, 2.0], direction=[1.0, 1.0])[1].shape == (0,)
    np.testing.assert_array_equal(f.vjp([1.0, 2.0], cotangent=[])[1], [0.0, 0.0])
    f = native_functions.constant_result
    np.testing.assert_array_equal(f.jvp([], direction=[])[1], np.zeros(3))
    assert f.vjp([], cotangent=[1.0, 2.0, 3.0])[1].shape == (0,)


@pytest.mark.native
@NATIVE
def test_native_parallel_all_methods(native_functions):
    f = native_functions.quadratic
    x = np.linspace(-2, 3, 25)[::-1]
    d = np.column_stack((x, 1 - x))
    for method in ("value", "gradient", "jacobian", "hessian", "hvp", "jvp", "vjp"):
        extra = (
            {"direction": d}
            if method in {"hvp", "jvp"}
            else {"cotangent": [2.0]}
            if method == "vjp"
            else {}
        )
        serial = f.batch(x, 2.0, broadcast=1, method=method, **extra)
        parallel = f.batch(
            x,
            2.0,
            broadcast=1,
            method=method,
            batch_workers=4,
            chunk_rows=7,
            chunk_bytes=600,
            **extra,
        )
        if method == "value":
            np.testing.assert_array_equal(serial, parallel)
        else:
            for a, b in zip(serial, parallel, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-14)
    # Exercise automatic row chunking with no user-supplied chunk settings.
    large = np.linspace(-1.0, 1.0, 8201)
    v, g = f.batch(large, 2.0, broadcast=1, method="gradient", batch_workers=4)
    np.testing.assert_allclose(v, large * large + 6 * large + 8)
    np.testing.assert_allclose(g[:, 0], 2 * large + 6)
    f = native_functions.transform
    X = np.column_stack((x, 1 - x))
    cotangents = np.column_stack((x, 1 - x, 2 * x))
    values, j = f.batch(X, 2.0, broadcast=1, wrt=0, method="jacobian")
    for method, key, seeds, expected in (
        ("jvp", "direction", d, np.einsum("bmn,bn->bm", j, d)),
        ("vjp", "cotangent", cotangents, np.einsum("bmn,bm->bn", j, cotangents)),
    ):
        v, product = f.batch(
            X, 2.0, broadcast=1, wrt=0, method=method, batch_workers=4, chunk_rows=5, **{key: seeds}
        )
        np.testing.assert_array_equal(v, values)
        np.testing.assert_allclose(product, expected)


@pytest.mark.native
@NATIVE
def test_native_parallel_messages_errors_and_concurrent_callers(native_functions, capsys):
    f = native_functions.checked
    x = np.arange(20, dtype=float)
    x[[13, 15]] *= -1
    with pytest.raises(RuntimeError, match="batch row 13.*negative row"):
        f.batch(x, method="gradient", batch_workers=4, chunk_rows=8)
    assert capsys.readouterr().out == ""
    x = np.abs(x)
    v, g = f.batch(x, method="gradient", batch_workers=4, chunk_rows=8)
    np.testing.assert_array_equal(v, x * x)
    np.testing.assert_array_equal(g[:, 0], 2 * x)
    assert capsys.readouterr().out.splitlines() == list(map(str, x.astype(int)))
    f = native_functions.quadratic
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(
            executor.map(
                lambda i: f.batch(
                    np.arange(17.0) + i,
                    2.0,
                    broadcast=1,
                    method="gradient",
                    batch_workers=3,
                    chunk_rows=7,
                ),
                range(6),
            )
        )
    for i, (v, g) in enumerate(results):
        x = np.arange(17.0) + i
        np.testing.assert_allclose(v, x * x + 6 * x + 8)
        np.testing.assert_allclose(g[:, 0], 2 * x + 6)
    with pytest.raises(ValueError, match="equal result shapes"):
        native_functions.varying.batch([2, 2, 2, 3], batch_workers=3, chunk_rows=2)


@pytest.mark.native
@NATIVE
def test_native_parallel_nested_reduce_sum(native_functions):
    f = native_functions.reduce_energy
    X = np.arange(17 * 64, dtype=float).reshape(17, 64) / 1000
    v, g = f.batch(X, 2.0, broadcast=1, wrt=0, method="gradient", threads=2)
    pv, pg = f.batch(X, 2.0, broadcast=1, wrt=0, method="gradient", batch_workers=4, chunk_rows=9)
    np.testing.assert_allclose(v, 2 * np.sum(X**2, axis=1), rtol=1e-13)
    np.testing.assert_allclose(g, 4 * X, rtol=1e-13)
    np.testing.assert_allclose(pv, v, rtol=1e-13)
    np.testing.assert_allclose(pg, g, rtol=1e-13)


@pytest.mark.native
@NATIVE
def test_native_matrix_free_large_jacobian(native_functions):
    # 12,000 x 12,000 binary64 entries cannot fit the 1 GiB ABI limit.
    f = native_functions.identity
    x = np.linspace(0, 1, 12000)
    d = x[::-1]
    v, p = f.jvp(x, direction=d)
    np.testing.assert_array_equal(v, x)
    np.testing.assert_array_equal(p, d)
    v, q = f.vjp(x, cotangent=d)
    np.testing.assert_array_equal(v, x)
    np.testing.assert_array_equal(q, d)


@pytest.mark.native
@NATIVE
def test_native_parallel_wire_validation(native_functions):
    f = native_functions.quadratic
    library = f._library
    sig, rows = f._batch_rows((np.arange(5.0), 2.0), 1)
    for call, compact in (
        (library.parallel_batch_call, False),
        (library.parallel_shared_batch_call, True),
    ):
        assert call is not None
        payload = _batch_payload(sig, rows, compact=compact)
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            reader = library._invoke(call, sig, payload, 0, 1, 3)
            # A completed synchronous call must release its writable buffer
            # export even when cyclic GC is disabled.
            payload.append(0)
            payload.pop()
        finally:
            if was_enabled:
                gc.enable()
        assert reader.count() == 5
        np.testing.assert_allclose(
            [library._read_row(reader, sig, None) for _ in rows],
            np.arange(5.0) ** 2 + 6 * np.arange(5.0) + 8,
        )
        library._finish(reader)
        for malformed in (payload[:-1], payload + b"\x00", struct.pack("<Q", 0)):
            with pytest.raises(RuntimeError):
                library._invoke(call, sig, malformed, 0, 1, 3)
