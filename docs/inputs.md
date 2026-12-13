# Compilation, data and coordinates

## Compile once and reuse

```python
import pystan

model = pystan.compile_model(
    file="examples/models/normal.stan", services="lazy", derivatives="second", build_jobs=2
)
p1 = model.bind({"N": 3, "y": [1.0, 2.0, 3.0]})
p2 = model.bind({"N": 2, "y": [4.0, 5.0]})
model.save("normal-model.zip")
restored = pystan.load_model("normal-model.zip")
print(model.fingerprint, model.build_info, model.timing)
```

Pass source text or `file`, not both. `name` labels a compiled model. The cache uses source, toolchain and build configuration. Lazy services compile on first use; a quick cached compile is not comparable to a clean compiler run. Model bundles retain frozen source and build metadata, not necessarily a portable binary. Only open trusted model bundles. `derivatives="first"`, `"second"` or `"third"` determines exact AD capability; increasing it requires the corresponding native build. Threads control supported Stan Math parallel work, not the number of MCMC chains. OpenCL requires a compatible runtime/device, an OpenCL-enabled build, and supported model operations; discover devices with `pystan.opencl_devices()`. See [technical build options](reference.md) for all backend settings.

## Named data, not positional records

Input names must match the Stan data declarations. Supply size variables explicitly. Data is eagerly validated and copied into the bound context; later edits to the source object do not change the posterior.

```python
import numpy as np
import pandas as pd
import xarray as xr

# Use the model from above.
y = np.array([1.0, 2.0, 3.0])
p = model.bind({"N": y.size, "y": y})
series = pd.Series(y, index=pd.Index(["a", "b", "c"], name="observation"), name="y")
p = model.bind({"N": len(series), "y": series})
ds = xr.Dataset({"N": 3, "y": ("observation", y)}, coords={"observation": ["a", "b", "c"]})
p = model.bind(ds)
```

| Input | Meaning |
| --- | --- |
| Mapping | Each key is a Stan data variable; values may be scalars, arrays, nested structures or labeled arrays |
| JSON path | Named Stan JSON variables |
| Dataset | `data_vars` only; dimension coordinates become labels |
| Named DataArray or Series | One named variable; include other required inputs through a mapping |
| Top-level DataFrame | Uniquely named string columns become separate variables |
| DataFrame inside a mapping | One matrix; row index and columns label its axes |
| Dask collections | Must explicitly compute before binding, or pass `compute=True` |

```python
import dask.array as da

lazy_y = da.from_array(y, chunks=2)
p = model.bind({"N": 3, "y": lazy_y}, compute=True)
```

Dask is a preprocessing tool here, not a distributed Stan engine. Reduce or select the needed input first. Each native worker context may replicate model data. Missing values are not imputed. No automatic pandas alignment, sorting, categorical encoding or size inference occurs. If xarray aligned objects when constructing a Dataset, that already happened before binding. Duplicate columns, unsupported indexes and conflicting coordinates are rejected. Preserve numeric types and correct Stan array/matrix nesting; see [modern API contract](modern-api.md) for empty dimensions and structured data restrictions.

## Label parameters and predictions

For a model with vector `beta` of length `K` and matrix `X` with `K` columns:

```python
# regression_model is a compiled regression model with N, K, X and y.
frame = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [0.0, 1.0, 2.0], "x2": [1.0, 0.0, 1.0]})
# Supply exactly the declared variables of your model.
regression_data = {"N": len(frame), "K": 2, "X": frame[["x1", "x2"]], "y": frame.y}
# posterior = regression_model.bind(regression_data,
#     dims={"X": ["observation", "feature"], "beta": ["feature"]})
```

`dims` names each variable's own axes, excluding sample axes; `coords` supplies labels by dimension. Existing pandas/xarray labels are preserved unless explicitly overridden compatibly. Do not use reserved `chain`, `draw`, `sample`, `proposal` or `pred_id` for parameter axes. `posterior.data` returns a detached JSON-compatible mapping; `posterior.dims` and `posterior.coords` expose the labels. `posterior.close()` releases persistent worker contexts; a `with model.bind(...) as posterior:` block does the same.
