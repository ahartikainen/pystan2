"""Optional table/array adapters; all bound data ultimately belongs to Stan."""

import sys
from collections.abc import Mapping

import numpy as np


def _kind(value, package, name):
    # Optional packages are already imported by callers constructing these
    # objects. Use their public types, not implementation module names (which
    # changed for pandas 3). Do not import optional dependencies for NumPy data.
    module = sys.modules.get(package)
    cls = getattr(module, name, None)
    return isinstance(cls, type) and isinstance(value, cls)


def _lazy(value):
    graph = getattr(value, "__dask_graph__", None)
    return callable(graph) and graph() is not None


def _contains_lazy(value):
    if _lazy(value):
        return True
    if isinstance(value, Mapping):
        return any(_contains_lazy(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(_contains_lazy(v) for v in value)
    return False


def _materialize(values, compute):
    """Reject lazy values before any computation; execute one shared Dask graph."""
    keys = [name for name, value in values.items() if _contains_lazy(value)]
    if not keys:
        return values
    if not compute:
        raise ValueError("Lazy Dask data requires bind(..., compute=True) or explicit .compute()")
    import dask

    result = dict(values)
    computed = dask.compute(*(values[name] for name in keys))
    result.update(zip(keys, computed, strict=True))
    return result


def named_data(data, *, compute):
    """Normalize outer containers without inferring Stan sizes or using indexes as data."""
    if type(compute) is not bool:
        raise TypeError("compute must be a bool")
    if _lazy(data):
        data = _materialize({"data": data}, compute)["data"]
    if _kind(data, "xarray", "Dataset"):
        data = {name: data[name] for name in data.data_vars}
    elif _kind(data, "pandas", "DataFrame"):
        if not data.columns.is_unique or any(not isinstance(n, str) for n in data.columns):
            raise ValueError("DataFrame column names must be unique strings")
        data = {name: data[name] for name in data.columns}
    elif _kind(data, "pandas", "Series") or _kind(data, "xarray", "DataArray"):
        if not isinstance(data.name, str) or not data.name:
            raise ValueError("A standalone Series/DataArray must have a string name")
        data = {data.name: data}
    if isinstance(data, Mapping):
        if any(not isinstance(name, str) for name in data):
            raise TypeError("Stan data names must be strings")
        data = _materialize(data, compute)
    return data


def pandas_array(name, value, axes):
    """Return positional numeric values and dimension labels, never align indexes."""
    series = _kind(value, "pandas", "Series")
    frame = _kind(value, "pandas", "DataFrame")
    if not (series or frame):
        return None
    if value.index.nlevels != 1 or (frame and value.columns.nlevels != 1):
        raise ValueError("MultiIndex is not supported as a Stan dimension; convert explicitly")
    row = value.index.name
    row = row if isinstance(row, str) and row else "observation"
    names = (row,) if series else (row, f"{name}_column")
    names = axes.get(name, names)
    if len(names) != (1 if series else 2):
        raise ValueError(f"Dimensions for {name!r} must describe its pandas shape")
    labels = {names[0]: value.index.to_numpy()}
    if frame:
        if not value.columns.is_unique:
            raise ValueError(f"Duplicate matrix column labels for {name!r}")
        labels[names[1]] = value.columns.to_numpy()
    # pandas extension dtypes may produce object arrays. Resolve homogeneous
    # numeric extension values but never silently impute missing observations.
    if np.asarray(value.isna()).any():
        raise ValueError(f"Missing pandas data for {name!r}; handle missing values before binding")
    arr = value.to_numpy()
    if arr.dtype.kind == "O":
        arr = np.asarray(arr.tolist()).reshape(arr.shape)
    if arr.dtype.kind not in "biuf" or not np.isfinite(arr).all():
        raise ValueError(f"Stan input {name!r} must contain finite real numeric data")
    return arr, names, labels
