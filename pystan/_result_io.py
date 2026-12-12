"""Versioned, non-pickle persistence for inference results.

The labeled groups are analysis-ready. The private archive group preserves
all native scalar columns, even hidden legacy selections and raw diagnostics.
"""

import base64
import json
import math
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

import numpy as np

_SCHEMA = 5
_READABLE_SCHEMAS = {1, 2, 3, 4, 5}
_ARCHIVE = "pystan_archive"
_FIELDS = (
    "_coords",
    "_dims",
    "_group_options",
    "_inference_settings",
    "_parameter_names",
    "_legacy_defaults",
    "_initial_positions",
    "_initial_unconstrained",
    "_parameter_layout_known",
    "_variational_center_row",
    "_sampling_profile",
    "_initialization_info",
    "variational_mean",
    "_source_method",
    "_history_param_names",
    "_history_multi",
    "_trace_names",
    "_trace_algorithm",
    "_trace_seen",
    "_trace_rank",
    "_eta_history",
)


def _encode(value):
    """Encode supported metadata without executing arbitrary Python objects."""
    if isinstance(value, np.ndarray | np.generic):
        arr = np.asarray(value)
        if arr.dtype.kind not in "biufcMmSU":
            raise TypeError(f"Unsupported metadata array dtype: {arr.dtype}")
        return {
            "array": base64.b64encode(arr.tobytes(order="C")).decode("ascii"),
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
        }
    if isinstance(value, dict):
        return {"mapping": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"tuple": [_encode(v) for v in value]}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": value.hex()}
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError(f"Unsupported result metadata type: {type(value).__name__}")


def _decode(value):
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"mapping"}:
        return {_decode(k): _decode(v) for k, v in value["mapping"]}
    if set(value) == {"tuple"}:
        return tuple(_decode(v) for v in value["tuple"])
    if set(value) == {"float"}:
        return float.fromhex(value["float"])
    if set(value) == {"array", "dtype", "shape"}:
        dtype = np.dtype(value["dtype"])
        if dtype.kind not in "biufcMmSU" or dtype.hasobject:
            raise ValueError("Unsupported serialized metadata dtype")
        raw = base64.b64decode(value["array"], validate=True)
        shape = value["shape"]
        if any(not isinstance(n, int) or n < 0 for n in shape):
            raise ValueError("Invalid metadata shape")
        if len(raw) != math.prod(shape) * dtype.itemsize:
            raise ValueError("Invalid serialized metadata array size")
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    raise ValueError("Unknown metadata encoding")


def _layout_record(layout):
    return {
        "names": list(layout.variables),
        "dims": [v.dims for v in layout.variables.values()],
        "flat": layout.flat,
        "diagnostics": layout.diagnostics,
    }


def _classes():
    from .fit import (
        StanFit,
        StanFixedParam,
        StanGeneratedQuantities,
        StanLaplace,
        StanMCMC,
        StanOptimization,
        StanPathfinder,
        StanVariational,
    )

    return {
        cls.__name__: cls
        for cls in (
            StanFit,
            StanMCMC,
            StanFixedParam,
            StanOptimization,
            StanVariational,
            StanLaplace,
            StanPathfinder,
            StanGeneratedQuantities,
        )
    }


def _result_manifest(fit):
    """Shared lossless result metadata and native values, independent of xarray."""
    from .fit import StanOptimization

    class_name = type(fit).__name__
    if _classes().get(class_name) is not type(fit):
        raise TypeError(f"Unsupported result type: {class_name}")
    manifest = {
        "version": _SCHEMA,
        "type": class_name,
        "layout": _layout_record(fit._layout),
        "method": fit.method,
        "seed": fit.seed,
        "data": fit.data,
        "model_code": fit.model_code,
        "model_name": fit.model_name,
        "messages": fit.messages,
        "provenance": fit.metadata,
        "fields": {name: getattr(fit, name) for name in _FIELDS if hasattr(fit, name)},
    }
    if isinstance(fit, StanOptimization):
        raw = fit._output
        manifest.update(
            parameter_layout=_layout_record(fit._parameter_layout),
            jacobian=fit.jacobian,
            algorithm=fit.algorithm,
        )
    else:
        raw = fit.draws(inc_warmup=True)
        manifest.update(
            warmup=fit.num_draws_warmup,
            chain_ids=fit.chain_ids,
            pars=fit._selected,
            adaptation=fit._adaptation,
            tuning=None if fit.tuning is None else fit.tuning.to_dict(),
        )
    return manifest, raw


def archive_tree(fit):
    """Return a complete result tree with lossless native storage metadata."""
    import xarray as xr

    from ._modern_results import InferenceResult
    from ._restarts import InferenceRuns

    if isinstance(fit, InferenceRuns):
        tree = xr.DataTree(
            xr.Dataset(
                attrs={
                    "pystan_runs_schema": 1,
                    "base_seed": fit.seed,
                    "method": fit.method,
                }
            )
        )
        for i, run in fit.items():
            tree[f"run_{i}"] = archive_tree(run)
        return tree

    native = fit.native_fit if isinstance(fit, InferenceResult) else fit
    manifest, raw = _result_manifest(native)
    payload = json.dumps(_encode(manifest), ensure_ascii=False, allow_nan=False).encode("utf-8")
    tree = fit.to_datatree()
    fit = native
    tree[_ARCHIVE] = xr.DataTree(
        xr.Dataset(
            {
                "native_values": (("native_row", "native_chain", "native_column"), raw),
                "manifest": ("manifest_byte", np.frombuffer(payload, dtype=np.uint8)),
            },
            attrs={"pystan_schema_version": _SCHEMA},
        )
    )
    if fit.history_array is not None:
        tree[_ARCHIVE]["history_values"] = xr.DataArray(
            fit.history_array, dims=("history_row", "history_column")
        )
        tree[_ARCHIVE]["history_values"].encoding["_FillValue"] = None
    if fit.trace_array is not None:
        tree[_ARCHIVE]["trace_values"] = xr.DataArray(
            fit.trace_array, dims=("trace_row", "trace_column")
        )
        tree[_ARCHIVE]["trace_values"].encoding["_FillValue"] = None
    tree[_ARCHIVE]["native_values"].encoding["_FillValue"] = None
    tree[_ARCHIVE]["manifest"].encoding["_FillValue"] = None
    tree.attrs["pystan_result_schema"] = _SCHEMA
    return tree


def _from_result_manifest(manifest, raw):
    """Reconstruct core fit metadata from a validated native buffer."""
    from ._tuning import SamplingTuning
    from .fit import StanOptimization, _Layout

    cls = _classes().get(manifest["type"])
    if cls is None:
        raise ValueError("Unknown PyStan result type")
    if raw.dtype.kind != "f" or raw.dtype.itemsize != 8:
        raise ValueError("Invalid archived native float64 buffer")
    layout = _Layout(**manifest["layout"])
    common = {
        key: manifest[key] for key in ("seed", "data", "model_code", "model_name", "messages")
    }
    if cls is StanOptimization:
        fit = cls(
            raw,
            layout,
            _Layout(**manifest["parameter_layout"]),
            jacobian=manifest["jacobian"],
            algorithm=manifest["algorithm"],
            **common,
        )
    else:
        fit = cls(
            raw,
            layout,
            **common,
            warmup=manifest["warmup"],
            chain_ids=manifest["chain_ids"],
            pars=manifest["pars"],
            adaptation=manifest["adaptation"],
            method=manifest["method"],
        )
        if manifest["tuning"] is not None:
            fit._tuning = SamplingTuning.from_dict(manifest["tuning"])
    for key, value in manifest["fields"].items():
        if key not in _FIELDS:
            raise ValueError(f"Unknown result metadata field: {key}")
        setattr(fit, key, value)
    fit._provenance = manifest["provenance"]
    return fit


def from_archive_tree(tree):
    """Reconstruct a detached result; no source compilation or pickle loading."""
    if "pystan_runs_schema" in tree.attrs:
        from ._restarts import InferenceRuns

        count = len(tree.children)
        if (
            tree.attrs["pystan_runs_schema"] != 1
            or not count
            or set(tree.children) != {f"run_{i}" for i in range(1, count + 1)}
        ):
            raise ValueError("Invalid PyStan run collection archive")
        result = InferenceRuns(
            [from_archive_tree(tree[f"run_{i}"]) for i in range(1, count + 1)],
            seed=tree.attrs["base_seed"],
        )
        if result.method != tree.attrs["method"]:
            raise ValueError("Run collection method mismatch")
        return result

    schema = tree.attrs.get("pystan_result_schema")
    if schema not in _READABLE_SCHEMAS or _ARCHIVE not in tree.children:
        raise ValueError("Not a supported PyStan result archive")
    archive = tree[_ARCHIVE].to_dataset()
    if archive.attrs.get("pystan_schema_version") != schema:
        raise ValueError("Unsupported PyStan archive schema")
    manifest = _decode(json.loads(np.asarray(archive["manifest"], dtype=np.uint8).tobytes()))
    if manifest.get("version") != schema:
        raise ValueError("Unsupported PyStan result manifest")
    raw = np.asarray(archive["native_values"])
    if raw.dtype.kind != "f" or raw.dtype.itemsize != 8:
        raise ValueError("Invalid archived native float64 buffer")
    fit = _from_result_manifest(manifest, np.array(raw, dtype=np.float64, order="F", copy=True))
    if "history_values" in archive:
        if schema < 2 or not hasattr(fit, "_history_group"):
            raise ValueError("Unexpected archived inference history")
        values = np.asarray(archive["history_values"])
        if values.dtype.kind != "f" or values.dtype.itemsize != 8:
            raise ValueError("Invalid archived history float64 buffer")
        fit._set_history(np.array(values, dtype=np.float64, copy=True))
    if "trace_values" in archive:
        if schema < 4:
            raise ValueError("Unexpected detailed native trace in older archive")
        values = np.asarray(archive["trace_values"])
        if values.dtype.kind != "f" or values.dtype.itemsize != 8:
            raise ValueError("Invalid archived native trace dtype")
        fit._set_trace(
            np.array(values, dtype=np.float64, copy=True),
            fit._trace_names,
            fit._trace_seen,
            fit._trace_algorithm,
            getattr(fit, "_trace_rank", 0),
        )
    elif any(
        hasattr(fit, name)
        for name in ("_trace_names", "_trace_seen", "_trace_algorithm", "_trace_rank")
    ):
        raise ValueError("Missing archived native trace")
    if hasattr(fit, "_eta_history"):
        if schema < 5 or not hasattr(fit, "_set_eta_history"):
            raise ValueError("Unexpected ADVI eta history")
        fit._set_eta_history(fit._eta_history)
    return fit


def _format(path, format):
    if format is None:
        suffix = path.suffix.lower()
        format = {".nc": "netcdf", ".netcdf": "netcdf", ".zarr": "zarr"}.get(suffix)
    if format not in {"netcdf", "zarr"}:
        raise ValueError("Use a .nc or .zarr path, or specify format explicitly")
    return format


def save_result(fit, path, *, format=None, engine="h5netcdf", zarr_format=3, overwrite=False):
    """Write a complete local result, replacing only after successful serialization."""
    path = Path(path).expanduser()
    format = _format(path, format)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    if format == "zarr" and zarr_format not in {2, 3}:
        raise ValueError("zarr_format must be 2 or 3")
    if format == "netcdf" and engine not in {"h5netcdf", "netcdf4"}:
        raise ValueError("Grouped NetCDF requires h5netcdf or netcdf4")
    tree = archive_tree(fit)
    # The temporary store is on the same filesystem as its destination.
    with tempfile.TemporaryDirectory(prefix=".pystan-result-", dir=path.parent) as temp:
        staging = Path(temp) / path.name
        if format == "netcdf":
            tree.to_netcdf(staging, engine=engine)
        else:
            tree.to_zarr(staging, zarr_format=zarr_format, consolidated=False)
        if path.exists():
            if not overwrite:
                raise FileExistsError(path)
            if path.is_dir() != staging.is_dir():
                raise ValueError("Existing destination has a different storage type")
            if path.is_dir():
                backup = path.with_name(f".{path.name}.backup-{uuid4().hex}")
                # Do not replace an arbitrary unrelated directory.
                if not ((path / ".zgroup").is_file() or (path / "zarr.json").is_file()):
                    raise ValueError("Refusing to overwrite a non-Zarr directory")
                path.rename(backup)
                try:
                    staging.rename(path)
                except BaseException:
                    backup.rename(path)
                    raise
                else:
                    shutil.rmtree(backup)
            else:
                staging.replace(path)
        else:
            staging.rename(path)
    return path


def load_fit(path, *, format=None, engine="h5netcdf"):
    """Load a saved result or restart collection independently of Stan."""
    import xarray as xr

    path = Path(path).expanduser()
    format = _format(path, format)
    options = {"engine": "zarr", "consolidated": False} if format == "zarr" else {"engine": engine}
    with xr.open_datatree(path, **options, mask_and_scale=False) as tree:
        return from_archive_tree(tree)


class FitArchive:
    """Context-managed access to labeled and raw archive arrays without loading a fit.

    A DataTree contains lazily indexed backend arrays (or Dask arrays when
    chunks is supplied). Index before calling .load() or .values. No native
    model is needed. Use inside a with-block, and load retained selections
    before closing. Full reconstruction via load() remains eager.
    """

    def __init__(self, tree):
        self._tree = tree
        self._closed = False
        self._validate(tree)

    @staticmethod
    def _validate(tree):
        if "pystan_runs_schema" in tree.attrs:
            count = len(tree.children)
            if (
                tree.attrs["pystan_runs_schema"] != 1
                or not count
                or set(tree.children) != {f"run_{i}" for i in range(1, count + 1)}
            ):
                raise ValueError("Invalid PyStan run collection archive")
            for child in tree.children.values():
                FitArchive._validate(child)
        else:
            schema = tree.attrs.get("pystan_result_schema")
            if schema not in _READABLE_SCHEMAS or _ARCHIVE not in tree.children:
                raise ValueError("Not a supported PyStan result archive")
            ds = tree[_ARCHIVE].to_dataset()
            if (
                ds.attrs.get("pystan_schema_version") != schema
                or "manifest" not in ds
                or "native_values" not in ds
                or ds.native_values.dims != ("native_row", "native_chain", "native_column")
                or ds.native_values.dtype.kind != "f"
                or ds.native_values.dtype.itemsize != 8
            ):
                raise ValueError("Invalid PyStan archive metadata")

    @property
    def tree(self):
        """Lazy DataTree, including the private lossless storage group."""
        if self._closed:
            raise RuntimeError("Fit archive is closed")
        return self._tree

    @property
    def run_count(self):
        return len(self.tree.children) if "pystan_runs_schema" in self.tree.attrs else None

    def _root(self, run):
        tree = self.tree
        if self.run_count is None:
            if run is not None:
                raise ValueError("This archive contains a single fit, not a run collection")
            return tree
        if type(run) is not int or not 1 <= run <= self.run_count:
            raise ValueError("Specify a one-based run ID for a run collection")
        return tree[f"run_{run}"]

    def group(self, name, *, run=None):
        """Read an analysis group as a lazily indexed xarray Dataset."""
        return self._root(run)[name].to_dataset()

    def native_values(self, *, run=None):
        """Lossless native float64 (row, chain, scalar column) DataArray."""
        return self.group(_ARCHIVE, run=run).native_values

    def history_values(self, *, run=None):
        """Lossless native history DataArray, or None when not captured."""
        return self.group(_ARCHIVE, run=run).get("history_values")

    def trace_values(self, *, run=None):
        """Lossless native evaluation/state rows without eagerly loading the fit."""
        return self.group(_ARCHIVE, run=run).get("trace_values")

    def load(self, *, run=None):
        """Materialize the full detached result, or just a selected restart."""
        root = self.tree if run is None else self._root(run)
        return from_archive_tree(root)

    def close(self):
        if not self._closed:
            self._closed = True
            self._tree.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_fit(path, *, format=None, engine="h5netcdf", chunks=None):
    """Open a local PyStan NetCDF/Zarr archive for lazy, selective inspection.

    By default xarray's backend indexing is used (no Dask dependency). Pass
    chunks='auto' or a dimension mapping to opt in to Dask. Coordinate/index
    metadata may be read at opening; large numerical data stay on disk until
    selected. The returned FitArchive must be closed.
    """
    import xarray as xr

    path = Path(path).expanduser()
    format = _format(path, format)
    options = {"engine": "zarr", "consolidated": False} if format == "zarr" else {"engine": engine}
    tree = xr.open_datatree(path, **options, chunks=chunks, cache=False, mask_and_scale=False)
    try:
        return FitArchive(tree)
    except BaseException:
        tree.close()
        raise
