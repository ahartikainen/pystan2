"""Freeze public naming, data adapters and mathematical result conventions."""

import asyncio
import inspect
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from test_bridge import fake_model  # noqa: F401
from test_modern_api import _mock_model

import pystan
from pystan._modern import _binding_data
from pystan._modern_functions import _METHODS
from pystan.compatibility import compile_functions as legacy_compile_functions


@pytest.mark.parametrize("cls", [pystan.LogDensity, pystan.CompiledFunction])
def test_public_numerical_signatures(cls):
    expected = {
        "value",
        "gradient",
        "value_and_gradient",
        "jacobian",
        "value_and_jacobian",
        "hessian",
        "value_gradient_hessian",
        "hvp",
        "value_gradient_hvp",
        "jvp",
        "value_and_jvp",
        "vjp",
        "value_and_vjp",
        "third_derivative_product",
        "value_gradient_third_derivative_product",
    }
    assert set(_METHODS) == expected
    for name in expected - {"value"}:
        assert callable(getattr(cls, name))
        assert inspect.signature(getattr(pystan.LogDensity, name)) == inspect.signature(
            getattr(pystan.CompiledFunction, name)
        )
    batch = set(inspect.signature(cls.batch).parameters)
    stream = set(inspect.signature(cls.iter_batch).parameters)
    assert batch - {"stream"} == stream
    assert not hasattr(cls, "third_product")
    for name in ("batch", "iter_batch"):
        args = inspect.signature(getattr(cls, name)).parameters
        for key in (
            "method",
            "batch_workers",
            "derivative_method",
            "chunk_rows",
            "chunk_bytes",
            "copy",
        ):
            assert key in args
        assert "curvature" not in args
    for name in ("hessian", "hvp", "value_gradient_hessian", "value_gradient_hvp"):
        assert "derivative_method" in inspect.signature(getattr(cls, name)).parameters
    assert inspect.signature(pystan.BoundModel.sample).parameters["init"].default == "random"
    assert (
        inspect.signature(pystan.BoundModel.checkpoint_run).parameters["init"].default == "random"
    )
    assert "jacobian_adjustment" in inspect.signature(pystan.BoundModel.optimize).parameters
    assert "jacobian_adjustment" in inspect.signature(pystan.BoundModel.laplace).parameters
    assert not hasattr(pystan.BoundModel, "density")
    assert not hasattr(pystan.BoundModel, "num_params")
    assert pystan.compile_functions is not legacy_compile_functions


def test_table_data_and_coordinate_conflicts(monkeypatch):
    pd = pytest.importorskip("pandas")
    model, calls = _mock_model(monkeypatch)
    df = pd.DataFrame({"y": [2.0, 3.0], "z": [4, 5]}, index=pd.Index(["b", "a"], name="row"))
    posterior = model.bind(df)
    assert posterior.data == {"y": [2.0, 3.0], "z": [4, 5]}
    assert posterior.dims == {"y": ("row",), "z": ("row",)}
    np.testing.assert_array_equal(posterior.coords["row"], ["b", "a"])
    posterior = model.bind({"N": 2, "y": df.y, "X": df[["y", "z"]]}, dims={"X": ["row", "feature"]})
    assert posterior.data == {"N": 2, "y": [2.0, 3.0], "X": [[2.0, 4.0], [3.0, 5.0]]}
    np.testing.assert_array_equal(posterior.coords["feature"], ["y", "z"])
    df.iloc[0, 0] = 99
    assert posterior.data["y"] == [2.0, 3.0]
    posterior.sample(warmup=0, draws=1)
    assert calls[-1][1]["y"] == [2.0, 3.0]
    with pytest.raises(ValueError, match="Conflicting coordinate"):
        model.bind({"a": df.y, "b": df.z.iloc[::-1]})
    with pytest.raises(ValueError, match="unique strings"):
        model.bind(pd.DataFrame([[1, 2]], columns=["x", "x"]))
    with pytest.raises(ValueError, match="Missing pandas"):
        model.bind({"y": pd.Series([1, pd.NA], dtype="Int64")})
    with pytest.raises(ValueError, match="finite real"):
        model.bind({"y": pd.Series(["a", "b"])})
    series = pd.Series([1, 2], dtype="Int64", name="y")
    assert model.bind(series).data == {"y": [1, 2]}
    with pytest.raises(ValueError, match="string name"):
        model.bind(series.rename(None))
    with pytest.raises(ValueError, match="MultiIndex"):
        model.bind(pd.Series([1], index=pd.MultiIndex.from_tuples([("a", "b")]), name="y"))
    empty = pd.DataFrame({"one": pd.Series(dtype="Int64"), "two": pd.Series(dtype="Int64")})
    _, dims, coords, shapes = _binding_data({"X": empty}, None, None)
    assert shapes["X"] == (0, 2) and len(dims["X"]) == 2
    np.testing.assert_array_equal(coords["X_column"], ["one", "two"])


@pytest.mark.parametrize("public_modules", [False, True])
def test_public_table_types_across_module_layouts(monkeypatch, public_modules):
    pd = pytest.importorskip("pandas")
    xr = pytest.importorskip("xarray")
    model, _ = _mock_model(monkeypatch)
    # Exercise both older private implementation module names and newer public
    # module names, regardless of the locally installed package versions.
    for cls, package, private_module in (
        (pd.DataFrame, "pandas", "pandas.core.frame"),
        (pd.Series, "pandas", "pandas.core.series"),
        (xr.Dataset, "xarray", "xarray.core.dataset"),
        (xr.DataArray, "xarray", "xarray.core.dataarray"),
    ):
        monkeypatch.setattr(cls, "__module__", package if public_modules else private_module)

    class Frame(pd.DataFrame):
        pass

    frame = Frame({"y": [2, 1]}, index=pd.Index(["b", "a"], name="obs"))
    array = xr.DataArray([2, 1], dims="obs", coords={"obs": ["b", "a"]}, name="y")
    for data in (frame, frame.y, array, array.to_dataset(), {"y": array}):
        posterior = model.bind(data)
        assert posterior.data == {"y": [2, 1]}
        assert posterior.dims == {"y": ("obs",)}
        np.testing.assert_array_equal(posterior.coords["obs"], ["b", "a"])
    posterior = model.bind({"X": frame}, dims={"X": ["obs", "feature"]})
    assert posterior.data == {"X": [[2], [1]]}
    np.testing.assert_array_equal(posterior.coords["feature"], ["y"])


def test_materialized_public_pandas_types(monkeypatch):
    pd = pytest.importorskip("pandas")
    model, _ = _mock_model(monkeypatch)
    monkeypatch.setattr(pd.DataFrame, "__module__", "pandas")
    monkeypatch.setattr(pd.Series, "__module__", "pandas")
    frame = pd.DataFrame({"y": [2, 1]}, index=pd.Index(["b", "a"], name="obs"))

    class LazyFrame:
        def __dask_graph__(self):
            return {"data": 1}

        def __array__(self, *args, **kwargs):
            raise AssertionError("Implicit lazy conversion")

    calls = []
    lazy = LazyFrame()

    def compute(*values):
        calls.append(values)
        return (frame,)

    monkeypatch.setitem(sys.modules, "dask", SimpleNamespace(compute=compute))
    with pytest.raises(ValueError, match="compute=True"):
        model.bind(lazy)
    assert calls == []
    posterior = model.bind(lazy, compute=True)
    assert calls == [(lazy,)]
    assert posterior.data == {"y": [2, 1]}
    np.testing.assert_array_equal(posterior.coords["obs"], ["b", "a"])


def test_named_dataarray_and_explicit_json(tmp_path, monkeypatch):
    xr = pytest.importorskip("xarray")
    model, _ = _mock_model(monkeypatch)
    data = xr.DataArray([1, 2], dims="obs", coords={"obs": ["b", "a"]}, name="y")
    assert model.bind(data).data == {"y": [1, 2]}
    path = tmp_path / "data.json"
    path.write_text('{"N":2,"y":[1,2]}', encoding="utf-8")
    assert model.bind(path).data == {"N": 2, "y": [1, 2]}
    with pytest.raises(ValueError, match="string name"):
        model.bind(data.rename(None))


def test_lazy_protocol_never_computes_implicitly(monkeypatch):
    class Lazy:
        def __dask_graph__(self):
            return {"data": 1}

        def __array__(self, *args, **kwargs):
            raise AssertionError("Implicit lazy conversion")

    calls = []

    def compute(*values):
        calls.append(values)
        return (np.array([1, 2]), np.array([3, 4]))

    monkeypatch.setitem(sys.modules, "dask", SimpleNamespace(compute=compute))
    a, b = Lazy(), Lazy()
    for data in ({"a": a}, {"a": [a]}, {"a": a, "b": b}):
        with pytest.raises(ValueError, match="compute=True"):
            _binding_data(data, None, None)
    with pytest.raises(ValueError, match="compute=True"):
        _binding_data({}, None, {"coord": a})
    assert not calls
    values, _, _, _ = _binding_data({"a": a, "b": b}, None, None, compute=True)
    assert values == {"a": [1, 2], "b": [3, 4]} and calls == [(a, b)]
    with pytest.raises(TypeError, match="compute must be a bool"):
        _binding_data({}, None, None, compute=1)


def test_real_dask_inputs(monkeypatch):
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")
    model, _ = _mock_model(monkeypatch)
    array = da.from_array(np.array([2.0, 3.0]), chunks=1)
    ds = xr.Dataset({"y": ("obs", array), "N": 2}, coords={"obs": ["b", "a"]})
    for data in ({"y": array}, ds, {"y": ds.y}):
        with pytest.raises(ValueError, match="compute=True"):
            model.bind(data)
        posterior = model.bind(data, compute=True)
        assert posterior.data["y"] == [2.0, 3.0]
        if data is ds or isinstance(data, dict) and data["y"] is not array:
            np.testing.assert_array_equal(posterior.coords["obs"], ["b", "a"])


def test_real_dask_dataframe(monkeypatch):
    dd = pytest.importorskip("dask.dataframe")
    pd = pytest.importorskip("pandas")
    model, _ = _mock_model(monkeypatch)
    df = pd.DataFrame({"y": [2.0, 3.0], "z": [4, 5]}, index=pd.Index(["b", "a"], name="obs"))
    lazy = dd.from_pandas(df, npartitions=2, sort=False)
    with pytest.raises(ValueError, match="compute=True"):
        model.bind(lazy)
    posterior = model.bind(lazy, compute=True)
    assert posterior.data == model.bind(df).data
    np.testing.assert_array_equal(posterior.coords["obs"], ["b", "a"])
    assert model.bind({"N": 2, "y": lazy.y, "X": lazy[["z"]]}, compute=True).data == {
        "N": 2,
        "y": [2.0, 3.0],
        "X": [[4], [5]],
    }


class _StandaloneFixture:
    __name__ = "quadratic"
    signatures = ("real quadratic(real)",)

    def __init__(self):
        self.calls = []

    def __call__(self, x, **kwargs):
        return x * x

    def __getattr__(self, method):
        if method not in {"gradient", "jacobian", "hessian", "hvp", "jvp", "vjp", "third_product"}:
            raise AttributeError(method)

        def evaluate(x, **kwargs):
            self.calls.append((method, kwargs))
            val = x * x
            g = np.array([2 * x])
            direction = kwargs.get("direction")
            cotangent = kwargs.get("cotangent")
            direction = 1 if direction is None else direction
            cotangent = 1 if cotangent is None else cotangent
            result = {
                "gradient": (val, g),
                "jacobian": (val, g[None, :]),
                "hessian": (val, g, np.array([[2.0]])),
                "hvp": (val, g, np.array([2.0]) * direction),
                "jvp": (val, g * direction),
                "vjp": (val, g * cotangent),
                "third_product": (val, g, np.array([0.0])),
            }
            return result[method]

        return evaluate

    def batch(self, x, *, method, stream, **kwargs):
        def rows():
            for i, row in enumerate(x):
                result = self(row) if method == "value" else getattr(self, method)(row, **kwargs)
                parts = result if isinstance(result, tuple) else (result,)
                result = tuple(np.asarray([p]) for p in parts)
                yield pystan.FunctionBatchChunk(
                    i, i + 1, result[0] if method == "value" else result
                )

        if stream:
            return rows()
        chunks = list(rows())
        if method == "value":
            return np.concatenate([c.result for c in chunks])
        return tuple(np.concatenate(p) for p in zip(*(c.result for c in chunks), strict=True))


@pytest.mark.parametrize(
    "method,combined,options",
    [
        ("gradient", "value_and_gradient", {}),
        ("jacobian", "value_and_jacobian", {}),
        ("hessian", "value_gradient_hessian", {}),
        ("hvp", "value_gradient_hvp", {"direction": np.array([2.0])}),
        ("jvp", "value_and_jvp", {"direction": np.array([2.0])}),
        ("vjp", "value_and_vjp", {"cotangent": np.array([2.0])}),
        (
            "third_derivative_product",
            "value_gradient_third_derivative_product",
            {"direction": np.array([2.0])},
        ),
    ],
)
def test_standalone_single_batch_and_stream_contract(method, combined, options):
    f = pystan.CompiledFunction(_StandaloneFixture())
    result = getattr(f, method)(3.0, **options)
    full = getattr(f, combined)(3.0, **options)
    np.testing.assert_array_equal(result, full[-1])
    rows = np.array([2.0, 3.0, 4.0])
    batch = f.batch(rows, method=method, **options)
    np.testing.assert_array_equal(batch, f.batch(rows, method=combined, **options)[-1])
    np.testing.assert_array_equal(
        batch, np.concatenate([c.result for c in f.iter_batch(rows, method=method, **options)])
    )
    assert batch.shape[0] == 3


@pytest.mark.bridge
def test_bound_naming_and_workers(fake_model):  # noqa: F811
    with pystan.CompiledModel(fake_model).bind({}, seed=1, batch_workers=2) as posterior:
        f = posterior.log_density
        assert posterior.num_unconstrained_parameters == 1
        configured = f.with_options(drop_constants=False, jacobian_adjustment=False)
        assert not configured.drop_constants and not configured.jacobian_adjustment
        assert f.drop_constants and f.jacobian_adjustment
        for method, combined, options in (
            ("gradient", "value_and_gradient", {}),
            ("jacobian", "value_and_jacobian", {}),
            ("hessian", "value_gradient_hessian", {"derivative_method": "numerical"}),
            ("hvp", "value_gradient_hvp", {"derivative_method": "numerical", "direction": [2.0]}),
            ("jvp", "value_and_jvp", {"direction": [2.0]}),
            ("vjp", "value_and_vjp", {"cotangent": [2.0]}),
        ):
            q = np.array([0.5])
            np.testing.assert_array_equal(
                getattr(f, method)(q, **options), getattr(f, combined)(q, **options)[-1]
            )
            batch = f.batch([q, q], method=method, batch_workers=1, **options)
            np.testing.assert_array_equal(batch, f.batch([q, q], method=combined, **options)[-1])
            np.testing.assert_array_equal(
                batch,
                np.concatenate(
                    [
                        c.result
                        for c in f.iter_batch(
                            [q, q], method=method, batch_workers=3, chunk_rows=1, **options
                        )
                    ]
                ),
            )
        with pytest.raises(ValueError, match="Unknown numerical method"):
            f.batch([[0.5]], method="third_product")
        with pytest.raises(TypeError):
            f.hessian([0.5], method="numerical")
        with pytest.raises(TypeError):
            f.batch([[0.5]], curvature="numerical")
        with pytest.raises(ValueError, match="Numerical derivatives"):
            f.batch([[0.5]], method="gradient", derivative_method="numerical")


@pytest.mark.bridge
def test_checkpoint_initialization_and_state_export(fake_model, tmp_path):  # noqa: F811
    with pystan.CompiledModel(fake_model).bind({}, seed=9) as posterior:
        opts = dict(chains=2, warmup=0, seed=19)
        with posterior.checkpoint_run(tmp_path / "first", **opts) as run:
            run.advance(3, background=True)

            async def collect():
                assert await run is run
                return await run.result_async()

            first = asyncio.run(collect())
            assert run.checkpoint().is_dir()
            state = run.export_state(tmp_path / "state.zip")
            assert state.is_file()
        with pytest.raises(ValueError, match="journal directory"):
            posterior.resume(state)
        with posterior.checkpoint_run(tmp_path / "second", **opts) as run:
            run.advance(3)
            second = run.result()
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
        with posterior.checkpoint_run(tmp_path / "zero", init=0, **opts) as run:
            run.advance(3)
            zero = run.result()
        assert any(not np.array_equal(first[name], zero[name]) for name in first)


@pytest.mark.native
@pytest.mark.skipif(os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled")
def test_native_standalone_contract(tmp_path):
    functions = pystan.compile_functions(
        "functions { real square_value(real x) { return x*x; } }", build_jobs=1
    )
    f = functions.square_value
    assert isinstance(f, pystan.CompiledFunction)
    assert f(3.0) == 9.0
    np.testing.assert_allclose(f.gradient(3.0), [6.0])
    val, grad = f.value_and_gradient(3.0)
    assert val == 9.0
    np.testing.assert_allclose(grad, [6.0])
    rows = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(f.batch(rows, method="gradient"), [[2.0], [4.0], [6.0]])
    path = tmp_path / "functions.zip"
    functions.save(path)
    restored = pystan.load_functions(path, build_jobs=1)
    np.testing.assert_allclose(restored.square_value.gradient(3.0), [6.0])
    legacy = pystan.compatibility.load_functions(path, build_jobs=1)
    np.testing.assert_allclose(legacy.square_value.gradient(3.0)[1], grad)
