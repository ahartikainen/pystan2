"""Method-specific labeled outputs and versioned, lossless result persistence."""

import builtins

import numpy as np
import pytest

from pystan._result_io import archive_tree, from_archive_tree
from pystan.compatibility import (
    SamplingTuning,
    StanFit,
    StanFixedParam,
    StanGeneratedQuantities,
    StanLaplace,
    StanMCMC,
    StanOptimization,
    StanPathfinder,
    StanVariational,
    load_fit,
)
from pystan.fit import (
    FIXED_COLUMNS,
    LAPLACE_COLUMNS,
    NUTS_COLUMNS,
    OPT_COLUMNS,
    PATHFINDER_COLUMNS,
    VI_COLUMNS,
    _Layout,
)


@pytest.fixture(
    params=[
        (StanFit, "sample", NUTS_COLUMNS),
        (StanMCMC, "sample", NUTS_COLUMNS),
        (StanFixedParam, "fixed_param", FIXED_COLUMNS),
        (StanOptimization, "optimize", OPT_COLUMNS),
        (StanVariational, "advi_fullrank", VI_COLUMNS),
        (StanLaplace, "laplace", LAPLACE_COLUMNS),
        (StanPathfinder, "pathfinder", PATHFINDER_COLUMNS),
        (StanGeneratedQuantities, "generate_quantities", ()),
    ]
)
def result(request):
    cls, method, diagnostics = request.param
    # Non-affine array ordering; one empty variable and one hidden raw column.
    names = ["x", "matrix", "empty", "hidden"]
    dims = [(), (2, 2), (0,), ()]
    flat = ["x", "matrix.2.2", "matrix.1.1", "matrix.2.1", "matrix.1.2", "hidden"]
    layout = _Layout(names, dims, flat, diagnostics)
    point = cls is StanOptimization
    mcmc = cls in {StanFit, StanMCMC}
    rows, chains = (1, 1) if point else (5, 2) if mcmc else (5, 1)
    raw = np.asfortranarray(
        np.arange(rows * chains * len(layout.columns), dtype=np.float64).reshape(rows, chains, -1)
    )
    if "divergent__" in layout.lookup:
        raw[:, :, layout.lookup["divergent__"]] = 0
    if "converged__" in layout.lookup:
        raw[:, :, layout.lookup["converged__"]] = 20
    raw[0, 0, -1] = -0.0
    raw[-1, -1, -1] = np.nan
    data = {"y": [1, 2], "N": 2}
    if point:
        fit = cls(
            raw,
            layout,
            _Layout(["x"], [()], ["x"], ()),
            algorithm="LBFGS",
            jacobian=True,
            seed=3,
            data=data,
            messages="done",
            model_code="source",
            model_name="m",
        )
    else:
        fit = cls(
            raw,
            layout,
            method=method,
            warmup=2 if mcmc else 0,
            chain_ids=[2, 4] if mcmc else [9],
            data=data,
            model_code="source",
            model_name="m",
            pars=["x", "matrix", "empty"],
            messages=["done"] * chains,
            seed=3,
        )
    if mcmc:
        fit._parameter_names = ("x",)
        fit._tuning = SamplingTuning(
            "dense_e", [[[1.0]], [[2.0]]], [0.1, 0.2], (2, 4), ("x",), "model", "data"
        )
        fit._sampling_profile = {
            "wall_seconds": 1.0,
            "chains": {2: {"forward_seconds": 0.2}, 4: {"forward_seconds": 0.3}},
        }
        fit._initialization_info = {"condition": np.inf}
    if cls is StanOptimization:
        history = np.vstack([fit.to_numpy(), fit.to_numpy()])
        history[0, 0] = -12.3456789012345
        history[0, 1] = 0
        fit._set_history(history)
    if cls is StanVariational:
        fit._set_history(np.array([[10, 0.012, -1.234567890123], [20, 0.024, -1.01]]))
        fit.variational_mean = {
            "x": np.float64(1.0),
            "matrix": np.eye(2),
            "empty": np.array([]),
            "hidden": 2.0,
        }
    if cls is StanLaplace:
        fit._history_param_names = ("x", "matrix.1.1")
        fit._set_history(np.array([[-1.25, 2.0, 3.0, -0.1, 0.2, -2.0, 0.3, 0.3, -4.0]]))
    if cls is StanPathfinder:
        fit._history_param_names = ("x", "matrix.1.1")
        fit._set_history(np.array([[0.0] + [np.nan] * 13, [1.0] + list(np.arange(13.0))]))
    if cls is StanGeneratedQuantities:
        fit._source_method = "laplace"
    fit._inference_settings = {"thin": 3, "setting": [1, 2]}
    fit.set_labels(
        coords={"row": ["Fe", "Cu"], "col": np.array([3, 4], dtype=np.int16)},
        dims={"matrix": ["row", "col"]},
    )
    fit.set_groups(observed_data="y", constant_data="N")
    return fit


def test_common_and_xarray_without_arviz(result, monkeypatch):
    pytest.importorskip("xarray")
    original = builtins.__import__

    def no_arviz(name, *args, **kwargs):
        if name.split(".")[0] in {"arviz", "arviz_base"}:
            raise AssertionError("Result conversion must not import ArviZ")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_arviz)
    ds = result.to_xarray()
    assert ds.matrix.dims[-2:] == ("row", "col")
    assert ds.row.values.tolist() == ["Fe", "Cu"]
    assert ds["empty"].shape[-1] == 0
    assert result.to_datatree().observed_data.y.values.tolist() == [1, 2]
    assert result.to_dict()["x"].shape == np.shape(result.variable("x"))
    if isinstance(result, StanOptimization):
        assert ds.x.ndim == 0
        assert result.converged
    elif result.method in {"sample", "fixed_param"}:
        assert ds.x.dims == ("chain", "draw")
    else:
        assert ds.x.dims == ("sample",)
    if result.method.startswith("advi_"):
        assert "lp" not in result.to_datatree().sample_stats
        assert "variational_center" in result.to_datatree().children
    if result.method == "sample":
        np.testing.assert_array_equal(ds.draw, [0, 3, 6])
        assert result.to_datatree().warmup_posterior.x.shape == (2, 2)


def _compare(result, restored):
    import xarray as xr

    assert type(result) is type(restored)
    assert result.column_names == restored.column_names
    if isinstance(result, StanOptimization):
        before, after = result.to_numpy(), restored.to_numpy()
    else:
        before, after = result.draws(inc_warmup=True), restored.draws(inc_warmup=True)
    # Raw bit equality, including negative zero and NaNs.
    np.testing.assert_array_equal(before.view(np.uint64), after.view(np.uint64))
    assert not after.flags.writeable
    if result.history_array is not None:
        np.testing.assert_array_equal(
            result.history_array.view(np.uint64), restored.history_array.view(np.uint64)
        )
        assert not restored.history_array.flags.writeable
    else:
        assert restored.history_array is None
    assert result.metadata == restored.metadata
    assert result.messages == restored.messages
    assert restored.model_code == "source"
    assert restored.data == result.data
    xr.testing.assert_identical(result.to_datatree(), restored.to_datatree())
    assert not hasattr(restored, "_native_library")
    if result.method == "sample":
        assert restored.tuning.to_dict() == result.tuning.to_dict()
        assert restored.profile == result.profile
        assert np.isinf(restored.initialization_info["condition"])


def test_archive_reconstruction(result):
    pytest.importorskip("xarray")
    _compare(result, from_archive_tree(archive_tree(result)))


@pytest.mark.parametrize("storage", ["netcdf", "zarr2", "zarr3"])
def test_disk_roundtrip(result, storage, tmp_path):
    pytest.importorskip("xarray")
    if storage == "netcdf":
        pytest.importorskip("h5netcdf")
        path = tmp_path / "fit.nc"
        result.to_netcdf(path)
    else:
        pytest.importorskip("zarr", minversion="3.0")
        path = tmp_path / "fit.zarr"
        result.to_zarr(path, zarr_format=int(storage[-1]))
    _compare(result, load_fit(path))
    with pytest.raises(FileExistsError):
        result.save(path)


def test_invalid_archive(result):
    pytest.importorskip("xarray")
    with pytest.raises(ValueError, match="archive"):
        from_archive_tree(result.to_datatree())
    with pytest.raises(ValueError, match="Coordinate"):
        result.to_xarray(coords={"row": [1]})


def test_read_schema_one(result):
    # Emulate an older archive, which has no native history variable.
    import json

    from pystan._result_io import _decode, _encode

    tree = archive_tree(result)
    archive = tree["pystan_archive"].to_dataset()
    manifest = _decode(json.loads(np.asarray(archive["manifest"], dtype=np.uint8).tobytes()))
    manifest["version"] = 1
    payload = json.dumps(_encode(manifest), ensure_ascii=False, allow_nan=False).encode("utf-8")
    archive = archive.drop_vars(["manifest", "history_values"], errors="ignore")
    archive["manifest"] = ("manifest_byte", np.frombuffer(payload, dtype=np.uint8))
    archive.attrs["pystan_schema_version"] = 1
    tree["pystan_archive"] = archive
    tree.attrs["pystan_result_schema"] = 1
    restored = from_archive_tree(tree)
    assert restored.history_array is None
    assert type(restored) is type(result)
