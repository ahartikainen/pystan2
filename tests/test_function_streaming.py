"""Portable standalone bundles, borrowed native buffers and lazy output chunks."""

import ctypes as ct
import gc
import json
import os
import struct
import weakref
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from pystan import FunctionBatchChunk, compile_functions, load_functions
from pystan import _function_bundle as bundle
from pystan import _functions as functions
from pystan._function_gradient import GradientCompiler
from pystan._functions import (
    _argument,
    _encode_arguments,
    _Library,
    _native_owner,
    _result,
    _Segments,
    _type,
    _view_batch,
    _wrappers,
)
from pystan.compatibility import StanFunction, StanFunctions

CPP = """
// [[stan::function]]
double score(const Eigen::Matrix<double,-1,1>& x,
    const double& scale, std::ostream* pstream__ = nullptr) {
  return hidden::score(x, scale, pstream__);
}
// [[stan::function]]
double scalar(const double& x, std::ostream* pstream__ = nullptr) {
  return hidden::scalar(x, pstream__);
}
// [[stan::function]]
Eigen::Matrix<double,-1,1> dynamic(const double& x, std::ostream* pstream__ = nullptr) {
  return hidden::dynamic(x, pstream__);
}
"""
NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
)


def wire(segments, row):
    start, stop = segments.offsets[row], segments.offsets[row + 1]
    return b"".join(ct.string_at(f.data, f.size) for f in segments.frames[start:stop])


@pytest.mark.parametrize(
    "cpp,value",
    [
        ("int", -(2**31)),
        ("double", -0.0),
        ("double", np.nan),
        ("std::vector<int>", np.array([-(2**31), 0, 2**31 - 1], dtype=">i8")),
        ("Eigen::Matrix<double,-1,1>", np.arange(10.0)),
        ("Eigen::Matrix<double,-1,1>", np.arange(10.0)[::-2]),
        ("Eigen::Matrix<double,-1,-1>", np.empty((0, 5))),
        ("Eigen::Matrix<double,-1,-1>", np.arange(12.0).reshape(3, 4).T),
        ("std::vector<std::vector<double>>", np.arange(12.0).reshape(3, 4)),
        ("std::vector<std::vector<int>>", [[], []]),
        ("std::vector<Eigen::Matrix<double,-1,-1>>", np.empty((2, 0, 4))),
        ("std::complex<double>", -1.0 + 2.0j),
        ("std::vector<std::complex<double>>", [2j, 1 + 2j]),
        ("std::vector<std::tuple<double,int>>", [(1.0, 3), (2.0, 4)]),
        ("std::tuple<double,Eigen::Matrix<double,-1,1>>", (1.0, [3.0, 4.0])),
    ],
)
def test_segmented_encoding_is_identical_to_canonical_wire(cpp, value):
    sigs, _ = _wrappers(CPP)
    t = _type(cpp)
    sig = replace(sigs[0], arguments=(t,))
    arg, _ = _argument(value, t)
    segments = _Segments(sig, [[arg]])
    assert wire(segments, 0) == _encode_arguments(sig, [arg])
    assert all(f.size % 8 == 0 for f in segments.frames)


def test_borrowed_addresses_and_shared_storage(monkeypatch):
    sigs, _ = _wrappers(CPP)
    f = StanFunction(None, sigs[:1])
    x = np.arange(12.0).reshape(3, 4)
    scale = np.array(2.0)
    sig, rows = f._batch_rows((x, scale), broadcast=1)
    segments = _Segments(sig, rows)
    assert segments.rows == 3
    for row in range(3):
        header, data, shared = segments.frames[segments.offsets[row] : segments.offsets[row + 1]]
        assert header.size == 8 and data.size == 32
        assert data.data == x[row].ctypes.data
        assert shared.data == scale.ctypes.data
        assert wire(segments, row) == _encode_arguments(sig, rows[row])
    monkeypatch.setattr(functions, "_MAX_SEGMENTS", 2)
    with pytest.raises(functions._TooManySegments):
        _Segments(sig, rows)


@pytest.mark.parametrize("owned", [False, True])
def test_native_buffer_released_once_and_only_after_last_view(owned):
    library = object.__new__(_Library)
    freed = []
    payload = struct.pack("<QdddQ", 3, 1.0, 2.0, 3.0, 0)
    native = ct.create_string_buffer(payload, len(payload))
    token = 7 if owned else ct.addressof(native)

    def free(pointer):
        freed.append(pointer.value if isinstance(pointer, ct.c_void_p) else pointer)

    library.free = free

    def call(out, size, error, error_size, *extra):
        ct.cast(out, ct.POINTER(ct.c_void_p))[0] = ct.addressof(native)
        ct.cast(size, ct.POINTER(ct.c_size_t))[0] = len(payload)
        if extra:
            ct.cast(extra[0], ct.POINTER(ct.c_void_p))[0] = token
        return 0

    reader = library._request(call, (), copy=False, owner_free=free if owned else None)
    t = _type("std::vector<double>")
    result = _result(reader, t)
    library._finish(reader)
    owner = weakref.ref(_native_owner(result))
    child = result[1:]
    del reader, result
    gc.collect()
    assert owner() is not None and freed == []
    np.testing.assert_array_equal(child, [2.0, 3.0])
    assert not child.flags.writeable
    with pytest.raises(ValueError):
        child[0] = 4.0
    del child
    gc.collect()
    assert owner() is None and freed == [token]
    reader = library._request(call, (), copy=True, owner_free=free if owned else None)
    result = _result(reader, t)
    library._finish(reader)
    del reader
    gc.collect()
    assert freed == [token, token] and result.flags.writeable


@pytest.mark.parametrize("owned", [False, True])
def test_native_buffer_error_cleanup(owned):
    library = object.__new__(_Library)
    freed = []
    library.free = lambda p: freed.append(p.value if isinstance(p, ct.c_void_p) else p)
    native = ct.create_string_buffer(8)
    token = 13 if owned else ct.addressof(native)

    def invalid_result(out, size, error, error_size, *extra):
        ct.cast(out, ct.POINTER(ct.c_void_p))[0] = ct.addressof(native)
        ct.cast(size, ct.POINTER(ct.c_size_t))[0] = 1
        if extra:
            ct.cast(extra[0], ct.POINTER(ct.c_void_p))[0] = token
        return 0

    with pytest.raises(RuntimeError, match="Invalid standalone"):
        library._request(invalid_result, (), copy=False, owner_free=library.free if owned else None)
    assert freed == [token]


def test_no_strided_view_for_independent_arrays():
    assert _view_batch([np.arange(3.0), np.arange(3.0)]) is None
    assert _view_batch([1.0, 2.0]) is None


class RecordingLibrary:
    def __init__(self):
        self.calls = []
        self.fail_at = None
        self.dynamic = False

    def _batch_entry(self, rows, workers):
        return None, bool(rows.shared)

    def evaluate_batch(
        self, sig, rows, threads, *, secondary_result=None, workers=1, message_sink=None, copy=True
    ):
        self.calls.append(len(rows))
        out = []
        for i, row in enumerate(rows):
            value = int(row[0])
            if value == self.fail_at:
                raise RuntimeError(f"Standalone batch row {i}: failure")
            message_sink.append(f"{value}\n")
            out.append(
                np.arange(2 if value < 5 else 3, dtype=float) if self.dynamic else float(value)
            )
        return out


def test_stream_lazy_chunk_order_aggregate_limit_and_messages(monkeypatch, capsys):
    sigs, _ = _wrappers(CPP)
    lib = RecordingLibrary()
    f = StanFunction(lib, sigs[1:2])
    # Model a large batch without actually allocating a gigabyte.
    monkeypatch.setattr(functions, "_ABI_LIMIT", 128)
    x = np.arange(25.0)
    with pytest.raises(ValueError, match="materialized"):
        f.batch(x, chunk_bytes=128)
    assert lib.calls == []
    stream = f.iter_batch(x, chunk_bytes=128, chunk_rows=3)
    assert lib.calls == []
    first = next(stream)
    assert isinstance(first, FunctionBatchChunk)
    assert (first.start, first.stop) == (0, 3)
    assert lib.calls == [3]
    np.testing.assert_array_equal(first.result, [0, 1, 2])
    assert capsys.readouterr().out == "0\n1\n2\n"
    lib.fail_at = 4
    with pytest.raises(RuntimeError, match="batch row 4: failure"):
        next(stream)
    assert capsys.readouterr().out == ""  # failed chunk not published
    assert lib.calls == [3, 3]
    lib.fail_at = None
    chunks = list(f.iter_batch(x, chunk_bytes=128, chunk_rows=3))
    np.testing.assert_array_equal(np.concatenate([c.result for c in chunks]), x)
    assert chunks[-1].stop == 25
    assert list(f.iter_batch(np.empty(0), chunk_bytes=128)) == []


def test_stream_dynamic_shapes_and_early_close(capsys):
    sigs, _ = _wrappers(CPP)
    lib = RecordingLibrary()
    lib.dynamic = True
    f = StanFunction(lib, sigs[2:])
    stream = f.iter_batch(np.arange(8), chunk_rows=2)
    first = next(stream)
    assert (first.start, first.stop) == (0, 1) and first.result.shape == (1, 2)
    assert lib.calls == [1]
    stream.close()
    assert lib.calls == [1]  # no eager execution of remaining rows
    stream = f.iter_batch(np.arange(8), chunk_rows=2)
    for _ in range(3):
        next(stream)
    with pytest.raises(ValueError, match="equal result shapes"):
        next(stream)
    assert capsys.readouterr().out.splitlines() == ["0", "0", "1", "2", "3", "4"]


def test_stream_empty_derivative_shapes_no_build(tmp_path):
    sigs, _ = _wrappers(CPP)
    compiler = GradientCompiler(CPP, "// bridge", tmp_path)
    f = StanFunction(None, sigs[:1], compiler)
    x = np.empty((0, 3))
    assert list(f.iter_batch(x, 2.0, broadcast=1, method="hessian")) == []
    value, g, h = f.batch(x, 2.0, broadcast=1, method="hessian", copy=False)
    assert (value.shape, g.shape, h.shape) == ((0,), (0, 4), (0, 4, 4))
    assert not any(a.flags.writeable for a in (value, g, h))
    assert not compiler.prepared()


def test_bundle_archive_validation(tmp_path):
    source = b"functions { real f(real x) { return x*x; } }"
    files = {"model.stan": source, "original.stan": source}
    options = {"build_profile": "default", "cpu_target": "portable", "lto": False}
    variants = [{"name": "f", "types": ["real"], "method": "gradient", "wrt": [0]}]
    path = tmp_path / "functions.zip"
    assert bundle.write(path, files, ("--O1",), options, variants) == path
    metadata, restored = bundle.read(path)
    assert restored == files and metadata["derivatives"] == variants
    with zipfile.ZipFile(path) as archive:
        assert set(archive.namelist()) == {
            "manifest.json",
            "sources/model.stan",
            "sources/original.stan",
        }
    for changes, match in (
        ({"format_version": True}, "format"),
        ({"stan_version": "0.0.0"}, "different Stan"),
        ({"stanc_options": ["--o=unsafe"]}, "Unsupported stanc option"),
        ({"build_options": {**options, "cpu_target": []}}, "build options"),
        ({"derivatives": variants * 2}, "Duplicate"),
        ({"derivatives": [{**variants[0], "wrt": [True]}]}, "derivative entry"),
        ({"derivatives": [{**variants[0], "method": "invalid"}]}, "derivative entry"),
    ):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("manifest.json", json.dumps({**metadata, **changes}))
            for name, data in files.items():
                archive.writestr("sources/" + name, data)
        with pytest.raises(ValueError, match=match):
            bundle.read(path)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(metadata))
        archive.writestr("sources/model.stan", b"changed")
        archive.writestr("sources/original.stan", source)
    with pytest.raises(ValueError, match="checksum"):
        bundle.read(path)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({**metadata, "files": {"../evil": "x"}}))
        archive.writestr("sources/../evil", "x")
    with pytest.raises(ValueError, match="Unsafe"):
        bundle.read(path)


SOURCE = """
functions {
  real score(vector x, data real scale) { return scale * dot_self(x); }
  vector transform(vector x) { return x .* x; }
  vector identity_vector(vector x) { return x; }
  matrix identity_matrix(matrix x) { return x; }
  array[] int identity_int(array[] int x) { return x; }
  array[,] real identity_array(array[,] real x) { return x; }
  complex_matrix identity_complex(complex_matrix x) { return x; }
  tuple(real, vector, complex, int) structured(real x, vector y, complex z, int n) {
    return (x, y, z, n);
  }
  array[] tuple(real, int) tuple_array(array[] tuple(real, int) x) { return x; }
  real constant() { return 7; }
  real random_rng(real x) { return normal_rng(x, 1); }
  real checked(real x) { print(x); if (x < 0) reject("negative"); return x*x; }
}
"""


@pytest.fixture(scope="module")
def native_functions():
    return compile_functions(SOURCE, build_jobs=1)


@pytest.mark.native
@NATIVE
def test_borrowed_native_values_and_fallback(native_functions, monkeypatch):
    f = native_functions
    matrix = np.arange(20.0).reshape(4, 5)
    cases = (
        (f.identity_vector, np.arange(7.0)),
        (f.identity_vector, np.arange(7.0)[::-1]),
        (f.identity_vector, np.arange(7, dtype=np.int16)),
        (f.identity_vector, np.empty(0)),
        (f.identity_matrix, matrix.T),
        (f.identity_matrix, np.empty((0, 5))),
        (f.identity_matrix, np.empty((5, 0))),
        (f.identity_int, np.array([1, 2, -3], dtype=">i8")),
        (f.identity_int, np.empty(0)),
        (f.identity_array, matrix),
        (f.identity_complex, (matrix + 1j * matrix).T),
    )
    expected = [fn(value) for fn, value in cases]

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected copied wire path")

    with monkeypatch.context() as m:
        m.setattr(functions, "_encode_arguments", forbidden)
        for (fn, value), target in zip(cases, expected, strict=True):
            result = fn(value, copy=False)
            np.testing.assert_array_equal(result, target)
            assert result.dtype == target.dtype and not result.flags.writeable
        result = f.identity_vector(np.arange(8.0), copy=False)
        assert _native_owner(result) is not None
        assert f.constant(copy=False) == 7.0
        assert f.random_rng(3.0, seed=10, copy=False) == f.random_rng(3.0, seed=10, copy=False)
    assert f.random_rng(3.0, seed=10) == f.random_rng(3.0, seed=10, copy=False)
    np.testing.assert_array_equal(result[2:5], [2, 3, 4])
    result2 = f.structured(1.0, [2.0, 3.0], 4j, 5, copy=False)
    assert result2[0] == 1.0 and result2[2:] == (4j, 5)
    assert _native_owner(result2[1]) is not None
    assert f.tuple_array([(1.0, 2)], copy=False) == [(1.0, 2)]
    # Bounded descriptor fallback to the original packed ABI.
    monkeypatch.setattr(functions, "_MAX_SEGMENTS", 1)
    np.testing.assert_array_equal(f.identity_vector([1.0, 2.0], copy=False), [1, 2])


@pytest.mark.native
@NATIVE
def test_borrowed_batch_views_and_streaming(native_functions, monkeypatch):
    f = native_functions
    x = np.arange(30.0).reshape(6, 5)
    target = f.identity_vector.batch(x)
    score = f.score.batch(x, 2.0, broadcast=1)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected copied batch wire path")

    monkeypatch.setattr(functions, "_batch_payload", forbidden)
    for workers in (1, 3):
        # Fixed-size scalar output can view the native chunk directly.
        values = f.score.batch(x, 2.0, broadcast=1, copy=False, batch_workers=workers)
        np.testing.assert_array_equal(values, score)
        assert not values.flags.writeable
        chunks = list(
            f.identity_vector.iter_batch(x, copy=False, batch_workers=workers, chunk_rows=3)
        )
        assert chunks[0].stop == 1  # discover the result shape once
        np.testing.assert_array_equal(np.concatenate([c.result for c in chunks]), target)
        for chunk in chunks:
            assert not chunk.result.flags.writeable
        assert chunks[1].result.strides[0] == 8 * (x.shape[1] + 1)
    stream = f.identity_vector.iter_batch(x, copy=False, chunk_rows=2)
    first = next(stream).result
    owner = weakref.ref(_native_owner(first[0])) if _native_owner(first[0]) is not None else None
    stream.close()
    del stream
    gc.collect()
    if owner is not None:
        assert owner() is not None
    np.testing.assert_array_equal(first[0], x[0])
    assert f.identity_matrix.batch(np.empty((4, 0, 3)), copy=False).shape == (4, 0, 3)
    assert f.identity_int.batch(np.empty((4, 0)), copy=False).dtype == np.int32


@pytest.mark.native
@NATIVE
def test_borrowed_derivatives_and_all_stream_methods(native_functions):
    f = native_functions
    x = np.arange(15.0).reshape(5, 3) / 4
    direction = np.array([1.0, -2.0, 3.0])
    cases = (
        (f.score, (x, 2.0), {"broadcast": 1, "wrt": 0}, "gradient", {}),
        (f.score, (x, 2.0), {"broadcast": 1, "wrt": 0}, "hessian", {}),
        (f.score, (x, 2.0), {"broadcast": 1, "wrt": 0}, "hvp", {"direction": direction}),
        (f.transform, (x,), {}, "jacobian", {}),
        (f.transform, (x,), {}, "jvp", {"direction": direction}),
        (f.transform, (x,), {}, "vjp", {"cotangent": direction}),
    )
    for fn, args, common, method, kwargs in cases:
        ref = fn.batch(*args, method=method, **common, **kwargs)
        single_args = (x[2], 2.0) if fn is f.score else (x[2],)
        single = getattr(fn, method)(
            *single_args,
            copy=False,
            **{k: v for k, v in common.items() if k != "broadcast"},
            **kwargs,
        )
        for a, b in zip(single, ref, strict=True):
            np.testing.assert_allclose(a, b[2])
            if isinstance(a, np.ndarray):
                assert not a.flags.writeable
        chunks = list(
            fn.iter_batch(
                *args, method=method, **common, **kwargs, batch_workers=3, chunk_rows=2, copy=False
            )
        )
        assert chunks[0].start == 0 and chunks[-1].stop == len(x)
        for i, expected in enumerate(ref):
            actual = np.concatenate([c.result[i] for c in chunks])
            np.testing.assert_allclose(actual, expected)
            assert all(not c.result[i].flags.writeable for c in chunks)
    empty = f.score.hessian(np.empty(0), 2.0, wrt=0, copy=False)
    assert empty[1].shape == (0,) and empty[2].shape == (0, 0)
    y, jv = f.transform.jvp(np.empty(0), direction=[], copy=False)
    assert y.shape == jv.shape == (0,)


@pytest.mark.native
@NATIVE
def test_segmented_native_errors_and_concurrent_callers(native_functions, capsys):
    f = native_functions.checked
    stream = f.iter_batch([1.0, 2.0, 3.0, -1.0, 5.0], copy=False, chunk_rows=2, batch_workers=2)
    first = next(stream)
    np.testing.assert_array_equal(first.result, [1.0, 4.0])
    assert capsys.readouterr().out.splitlines() == ["1", "2"]
    with pytest.raises(RuntimeError, match="batch row 3:.*negative"):
        next(stream)
    assert capsys.readouterr().out == ""
    lib = f._library
    sig = f._signatures[0]
    segments = _Segments(sig, [[np.array(2.0)]])

    def invoke():
        return lib._request(
            lib.segment_call,
            (sig.index, segments.frames, len(segments.frames), segments.offsets, 1, 0, 0, 0, 1, 1),
            copy=False,
            owner_free=lib.segment_free,
        )

    segments.offsets[0] = 1
    with pytest.raises(RuntimeError, match="offsets"):
        invoke()
    segments.offsets[0] = 0
    segments.frames[0].size = 7
    with pytest.raises(RuntimeError, match="input segment"):
        invoke()
    segments.frames[0].size = 8
    reader = invoke()
    assert _result(reader, sig.result) == 4.0
    lib._finish(reader)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda i: native_functions.identity_vector(np.full(4, i, dtype=float), copy=False),
                range(30),
            )
        )
    np.testing.assert_array_equal(np.stack(results), np.repeat(np.arange(30)[:, None], 4, axis=1))


@pytest.mark.native
@NATIVE
def test_persistent_bundle_freezes_includes_and_warms_cache(tmp_path):
    header = tmp_path / "impl.stan"
    header.write_text("real score(vector x) { return dot_self(x); }", encoding="utf-8")
    code = "functions {\n#include impl.stan\n}"
    f = compile_functions(code, include_paths=[tmp_path], build_jobs=1)
    assert f.prepared_derivatives == ()
    f.score.prepare("gradient", wrt=0)
    assert f.prepared_derivatives == (
        {"name": "score", "types": ["vector"], "method": "gradient", "wrt": [0]},
    )
    library = f.library_path
    derivative = f.score._gradient_compiler._library(f.score._signatures[0], (0,), "gradient")
    derivative_path = derivative.dll._name
    path = f.save(tmp_path / "functions.zip")
    header.unlink()
    moved = tmp_path / "moved.zip"
    path.rename(moved)
    restored = StanFunctions.load(moved, warm=True, build_jobs=1)
    assert restored.library_path == library and restored.build_info["model_cache_hit"]
    assert restored.prepared_derivatives == f.prepared_derivatives
    assert (
        restored.score._gradient_compiler._library(
            restored.score._signatures[0], (0,), "gradient"
        ).dll._name
        == derivative_path
    )
    np.testing.assert_array_equal(restored.score.gradient([1.0, 2.0], copy=False)[1], [2.0, 4.0])
    lazy = load_functions(moved, build_jobs=1)
    assert lazy.prepared_derivatives == () and lazy.score([1.0, 2.0]) == 5.0
    metadata, _ = bundle.read(lazy.save(tmp_path / "resaved.zip"))
    assert metadata["derivatives"] == list(restored.prepared_derivatives)
    assert metadata["build_options"]["cpu_target"] == "portable"
