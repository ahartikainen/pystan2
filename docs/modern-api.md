# Modern Python API

The new public API is an incremental facade over the existing Stan runtime.
It does not replace the compiled kernels, alter the native ABI or change
sampling algorithms. The prior public surface, including `StanModel`, old
result classes, async sessions, explicit checkpoints, histories, CSV imports
and the historical PyStan 2/3 adapters, remains in `pystan.compatibility`.
Experimental RMHMC functions also live in `pystan.experimental`. Original
implementation module names remain for existing archives and imports.

## Compile and bind

```python
import pystan

model = pystan.compile_model(
    "data { int N; vector[N] y; } parameters { real mu; } "
    "model { mu ~ normal(0, 1); y ~ normal(mu, 1); }",
    services="lazy",
)
posterior = model.bind({"N": 3, "y": [1.0, 2.0, 3.0]})
fit = posterior.sample(chains=4, warmup=1000, draws=1000, seed=42)
```

Compile a file with `compile_model(file="model.stan")`. The `name` keyword
sets the model name. Existing build options such as `derivatives="second"`,
`services="lazy"`, `build_jobs`, `include_paths` and OpenCL settings are
forwarded to the same validated builder. The builder's defaults are unchanged.
Model ZIP bundles contain trusted frozen source; a compatible native cache
is reused or the model is rebuilt. Use `model.save("model.zip")` and
`pystan.load_model("model.zip")`.

`bind` copies and JSON-normalizes the input data, creates a reusable native
density context, and validates labels against input and model output shapes.
It accepts mappings, JSON paths, xarray Datasets, pandas DataFrames and
named Series/DataArrays. DataFrame, Series and DataArray values inside
mappings are accepted. Lazy Dask inputs require `compute=True`. Binding does not make an inference call; those calls
reuse the compiled model and pass the same input snapshot to native services.
The optional binding `seed` belongs to the numerical context; each inference
method has its own seed. Native contexts can therefore have different
transformed-data RNG streams if the Stan program uses transformed-data RNG.

## pandas and Dask input

A mapping explicitly associates Stan variable names with values, and can mix
scalars, NumPy arrays, xarray and pandas objects:

```python
import pandas as pd

frame = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [0.0, 1.0, 2.0], "x2": [1.0, 0.0, 1.0]})
posterior = model.bind({"N": len(frame), "y": frame["y"]})
# For a model declaring N, y and a two-column matrix X:
# posterior = regression_model.bind({"N": len(frame), "y": frame.y,
#                                    "X": frame[["x1", "x2"]]},
#                                   dims={"X": ["observation", "feature"]})
```

A top-level DataFrame maps each uniquely named string column to a Stan
variable. A DataFrame inside a mapping instead becomes a single matrix.
A Series becomes a vector; a standalone Series or DataArray must be named.
Named indexes become dimension names; unnamed pandas indexes default to
`observation`. Matrix column labels use `<variable>_column` by default.
Override pandas dimensions with `dims` when variables have different axes.
Indexes and column labels remain labels, never implicit Stan data. No sizes
(`N`, `K`, etc.) are inferred. Duplicate column names, MultiIndexes, missing
values, and nonnumeric table values are rejected rather than silently encoded.
DataFrame indexes are not aligned or reordered. Convert unsupported table
layouts explicitly; use mappings for advanced Stan structured input types.

Dask is an optional dependency (`pystan[dask]`). Preprocess lazy arrays and
tables, then explicitly materialize them:

```python
import dask.array as da

lazy_y = da.from_array([1.0, 2.0, 3.0], chunks=2)
posterior = model.bind({"N": 3, "y": lazy_y}, compute=True)
```

Dask arrays inside mappings, Dask DataFrames/Series and Dask-backed xarray
objects follow the same input rules after computation. By default lazy inputs
raise an error before computation; use `compute=True` or call `.compute()`
yourself. Lazy mapping values are submitted together to Dask. Binding always
creates an eager JSON-normalized snapshot in memory and copies data into the
native model. This is **not** out-of-core, lazy or distributed Stan inference;
Dask chunking and indexes do not become sampling settings. Preselect and reduce
large inputs before binding. Missing values are not automatically imputed.

## xarray input

```python
import xarray as xr

observed = xr.Dataset(
    {"N": 3, "y": ("observation", [1.0, 2.0, 3.0])},
    coords={"observation": ["c", "a", "b"]},
)
posterior = model.bind(observed)
fit = posterior.sample(chains=2, warmup=100, draws=100, seed=42)
fit.set_groups(observed_data=["y"])
tree = fit.to_datatree()
```

Only Dataset `data_vars` are Stan inputs. Coordinates are labels, not implicit
Stan inputs. Existing dimension order is preserved. Neither separate
DataArrays nor explicit coordinates are aligned or reordered: conflicting
coordinates or dimension lengths raise. A Dataset constructed by xarray may
already have been aligned before being passed to PyStan. For output labels,
pass `dims={"beta": ["coefficient"]}` and `coords={"coefficient": [...]}`
to `bind` (omitted coordinates get positional labels). Reserved sample axes
include `chain`, `draw`, `sample`, `proposal` and `pred_id`. Only dimension
coordinates are propagated; auxiliary multidimensional coordinates and attrs
are not part of this contract. Stan data is still JSON-backed.
An empty outer JSON array alone cannot encode subsequent axis sizes; supply
an explicitly shaped NumPy/DataArray value or complete dimension labels.

## Inference methods and result shapes

| Method | Common options | Result | Leading dimensions |
| --- | --- | --- | --- |
| `posterior.sample()` | `chains`, `warmup`, `draws`, `thin`, `algorithm`, `parallel_chains`, `threads` | `SampleResult` | `chain, draw` |
| `posterior.optimize()` | `algorithm`, `max_iterations`, `init`, `threads` | `OptimizeResult` | None |
| `posterior.variational()` | `algorithm`, `max_iterations`, `draws`, `init`, `threads` | `VariationalResult` | `sample` |
| `posterior.pathfinder()` | `paths`, `draws`, `proposals_per_path`, `max_iterations` | `PathfinderResult` | `sample` |
| `posterior.laplace()` | `mode`, `draws`, `init`, `threads` | `LaplaceResult` | `sample` |
| `posterior.sample(algorithm="fixed_param")` | `chains`, `draws`, `init` | `FixedParamResult` | `chain, draw` |
| `posterior.generate_quantities(result)` | `seed` | `GeneratedQuantitiesResult` | Source inference axes |

`seed` and `progress` are shared where the backend supports them. `draws`
means retained draws per chain for MCMC and total returned draws for
approximation methods. With thinning, MCMC performs `draws * thin` sampling
transitions; `warmup` is a transition count. Fixed parameter defaults to zero
warmup. Multi-path Pathfinder separates the number of proposals per path
from the requested PSIS-resampled draws. Raw multipath proposals require
`paths >= 2`, `draws=None`, `psis_resample=False` and `proposals_per_path`;
they have a `proposal` axis and are not posterior samples. Some native
algorithm-specific options remain accepted through keyword arguments;
legacy alternative spellings of modern parameters are not aliases.

```python
mode = posterior.optimize(max_iterations=2000, jacobian_adjustment=True, seed=42)
vi = posterior.variational(algorithm="fullrank", draws=1000, seed=42)
pf = posterior.pathfinder(paths=4, proposals_per_path=500, draws=1000, seed=42)
la = posterior.laplace(mode=mode, draws=1000, seed=42)
```

Optimization defaults to `jacobian_adjustment=False` (mode on the constrained
parameter scale); Laplace defaults to `True` (mode of the adjusted density in
unconstrained coordinates). Specify the same convention when passing an
optimization result as `mode`, or let Laplace find its own mode. The result
exposes `mode.jacobian_adjustment`. `laplace(optimize_options={"max_iterations":
2000, "algorithm": "lbfgs"})` configures automatic mode finding; shared seed,
initialization, Jacobian convention and threads are specified on `laplace`.

## Results and persistence

`fit["mu"]` returns a NumPy array without permutations or hidden flattening.
Scalar parameter draws are `(chains, draws)` for MCMC. A vector parameter
adds its parameter axis after the sample axes; zero-sized dimensions remain.
`fit.to_numpy()` returns a mapping of named arrays; `fit.to_numpy("mu", copy=True)`
returns a writable copy. The normal access path returns read-only views where
the native layout permits; non-affine layouts may allocate. Approximation
draws use the `sample` axis, not an artificial MCMC chain; optimization has no
sample axes. Unresampled Pathfinder proposals have the `proposal` axis and
are not posterior draws. `SampleResult.warmup` and `warmup_sample_stats` contain retained
warmup only. `sample_stats` uses analysis diagnostic names (e.g. `lp`,
`diverging`, `step_size`). `summary()` on draw results gives descriptive
means, SDs and quantiles; use ArviZ for MCMC ESS and R-hat. Point optimization
instead exposes `parameters`, `objective`, `converged` and `diagnostics`.

```python
posterior_ds = fit.to_xarray()
all_groups = fit.to_datatree()
fit.save("result.zip")  # NumPy-only, lossless result archive
restored = pystan.load_result("result.zip")
fit.to_netcdf("result.nc")  # optional xarray storage
```

The grouped DataTree includes available diagnostics, histories, tuning and
explicitly designated observed/predictive/likelihood groups. Use `fit.set_groups`
for persistent group mappings; do not infer log likelihood from variable
names in the modern interface. `to_arviz()` uses the existing version-specific
adapter, whose independent sample dimension is `sample` (ArviZ 1.x) or a
storage-only chain (ArviZ 0.x). These are interop conventions, not extra chains.
Modern NetCDF/Zarr archives retain the public dimension names and the existing
lossless native archive group, readable through both modern and compatibility
loaders. The modern `fit.save("result.zip")` stores JSON metadata and checksummed NPY
arrays, including native histories and evaluation traces, without importing
xarray or pickle. It writes atomically and refuses to replace an existing file
unless `overwrite=True`. The reader verifies checksums and array headers;
archives are not authenticated, and large results still require memory when
loaded eagerly. Modern ZIP bundles use `pystan.load_result`, while the legacy
loader continues to read the existing NetCDF/Zarr formats. Results do not
include compiled model binaries or resumable integrator state. Use the `xarray`, `arviz`,
`storage` or `all` installation extras as needed; core numerical calls do not
import xarray, pandas or ArviZ.

## Numerical functions

A complete model's log density is a callable of its unconstrained coordinate
vector. The model exposes `num_unconstrained_parameters` and
`unconstrained_parameter_names`. The same numerical methods are available on
`CompiledFunction`, returned by `compile_functions` or `model.expose_functions`.

```python
f = posterior.log_density
q = posterior.unconstrain({"mu": 0.0})
value = f(q)
gradient = f.gradient(q)
hessian = f.hessian(q)
value, gradient = f.value_and_gradient(q)
value, gradient, hessian = f.value_gradient_hessian(q)
values, gradients = f.batch([[0.0], [1.0]], method="value_and_gradient")
```

| Derivative alone | Combined evaluation | Returned derivative shape |
| --- | --- | --- |
| `gradient` | `value_and_gradient` | `(N,)` |
| `jacobian` | `value_and_jacobian` | `(M, N)` |
| `hessian` | `value_gradient_hessian` | `(N, N)` |
| `hvp` | `value_gradient_hvp` | `(N,)` |
| `jvp` | `value_and_jvp` | `(M,)` |
| `vjp` | `value_and_vjp` | `(N,)` |
| `third_derivative_product` | `value_gradient_third_derivative_product` | `(N,)` |

`N` counts real input coordinates and `M` counts real output coordinates
(including real/imaginary parts of complex elements where applicable).
`direction` specifies the HVP/JVP direction or first third-derivative direction;
`second_direction` defaults to the first. `cotangent` specifies VJP weights.
The third product is the gradient of `u.T @ H(x) @ v` with fixed directions,
not the full third-order tensor. Derivative-only calls select the derivative
from the existing combined native evaluations. `batch` and `iter_batch` use
exactly the same method names and return structure, adding a leading batch
axis. Both default to `method="value"`. For example:

```python
functions = pystan.compile_functions("functions { real sq(real x) { return x*x; } }")
f_square = functions.sq
assert f_square(3.0) == 9.0
gradient = f_square.gradient(3.0)
value, gradient = f_square.value_and_gradient(3.0)
```

The default model density drops parameter-independent terms where Stan permits
and includes the transformation Jacobian. `drop_constants=False` disables the
proportional evaluation convention; it does not normalize the posterior or
restore constants omitted by the Stan program itself. Configure the callable:

```python
f = posterior.log_density.with_options(drop_constants=False, jacobian_adjustment=True)
```

Compile a model with `derivatives="second"` or `"third"` for the corresponding
exact higher-order AD. Numerical curvature is available only for bound-model
Hessians/HVPs with explicit `derivative_method="numerical"`, in both single and
batch calls. Standalone derivatives use AD. Standalone functions additionally
accept `wrt` (active input arguments) and `threads`; a model always uses its
full unconstrained coordinate vector. Scalar model JVP and Jacobian retain
the size-one output axis. Both APIs support `batch_workers`, `chunk_rows`,
`chunk_bytes` and `copy`. Bound models reuse the default native contexts from
`bind(batch_workers=...)`; overriding workers for one call creates temporary
contexts with the same bound data and seed. Each context replicates model data.

```python
import numpy as np

positions = np.linspace(-2, 2, 1000).reshape(-1, 1)
for chunk in f.iter_batch(positions, method="value_and_gradient", chunk_rows=128, copy=False):
    values, gradients = chunk.result
    print(chunk.start, chunk.stop, gradients.shape)
```

`batch(..., stream=True)` is equivalent to `iter_batch`. Zero rows yield no
chunks; materialized empty batches have the correct known output shape.
`chunk_bytes` defaults to 64 MiB and estimates temporary numerical buffers.
It is not a bound on total memory: one row, shared arguments, Stan AD
workspaces and final materialized results can exceed it. Compatible aligned
C-contiguous float64 input arrays can be borrowed with `copy=False`; callers
must not mutate them while native code reads them. Other layouts or dtypes
require conversion. Outputs are read-only views when borrowing is requested.
The model path uses existing native arrays, not the standalone function wire
protocol. Both still allocate Stan's internal numerical workspaces.

To export coordinates for external numerical methods:

```python
q = fit.to_unconstrained(posterior, chunk_rows=256)
q_labeled = fit.to_unconstrained(posterior, labeled=True)
```

A live result with its native model can omit `posterior`. A detached result
requires a matching compiled model and bound data. This reconstructs
unconstrained coordinates from the retained constrained values, and does not
recover the exact original floating-point integrator states. Boundary values
may not have a finite inverse. `include_warmup=True` concatenates retained
warmup and posterior rows with a positional draw index. In ordinary labeled
exports, draw coordinates follow the primary result. `posterior.close()`
releases persistent worker threads, not the compiled model; the context
manager does the same. Standalone RNG, complex and tuple support is unchanged.

## Background execution and live observations

All ordinary inference methods, including generated quantities, accept
`background=True` and return an `InferenceRun`. Without it, they return the
usual method-specific result. The seed and numerical algorithm are unchanged.

```python
with posterior.sample(
    chains=2, warmup=100, draws=200, seed=42, background=True, save_history=True
) as run:
    print(run.status, run.progress)
    fit = run.result()
```

In an async environment `await run` waits and returns the handle, as does
`await run.wait_async()`. Use `fit = await run.result_async()` to collect the
result. Synchronously, `run.wait()` returns the handle and
`run.result(timeout=...)` returns the result or re-raises the
original error. Status is `pending`, `running`, `cancelling`, `completed`,
`failed` or `cancelled`. `run.cancel()` requests cooperative cancellation;
compilation and generated-quantity batches are not forcibly interrupted.
Cancelling an async waiter does not cancel the underlying work. Closing the
handle requests cancellation and joins its worker. Do not wait, close or
submit another operation from a progress callback.

`progress=True` uses existing progress reporting; a callable receives
`ProgressEvent` objects. `run.progress` returns the latest event for each
observed task. `run.history` returns recent `RunHistoryBatch` objects, with
read-only numerical values, column names, task IDs and record offsets or
checkpoint generation/phase. Use `batch.to_xarray()` for a labeled view.
Live history is a bounded observation cache, not the full saved history.
`save_history=True` enables optional algorithm history capture where the
backend supports it, including live sampling diagnostics for background
sampling. Final sampling diagnostics are always in `fit.sample_stats`;
other completed histories are available through `fit.history`,
`fit.history_array` and the corresponding DataTree groups. Some services
publish history only at completion. Existing backend-specific evaluation
traces remain optional. Live sampling diagnostic history is not a sequence of
all intermediate leapfrog states.

## Durable execution and continuation

Exact continuation must use the explicit native stateful engine **from the
start**. Ordinary service calls (including background ones) cannot be
converted into checkpointable runs afterward. The separate entry point is
intentional: it does not silently substitute an algorithm.

```python
with posterior.checkpoint_run(
    "run-directory", method="sample", chains=2, warmup=100, seed=42
) as run:
    run.warmup()
    run.advance(50, block_size=10)
    directory = run.checkpoint()

with posterior.resume(directory) as run:
    run.advance(150, block_size=10, background=True)
    fit = run.result()
    print(run.verify())
    for batch in run.iter_history():
        print(batch.generation, batch.phase, batch.values.shape)
```

`ResumableRun` supports sample (explicit HMC/NUTS state), optimize (explicit
optimizer), variational (explicit ADVI state) and single/multi-path Pathfinder,
subject to the existing stateful-engine capabilities. Laplace, fixed-parameter
simulation and generated quantities use ordinary service calls. Experimental
RMHMC keeps its own continuation API. Both ordinary and durable inference
now default to `init="random"` (`None` is also random) and accept `init=0` for
zero unconstrained coordinates or a constrained mapping. Stateful engines
also accept a complete unconstrained vector; initial mappings must specify
all parameters. Their random initializer uses an independent seeded NumPy
stream, uniform in the specified unconstrained radius (default 2), with
bounded finite-density/gradient checks. Ordinary services use Stan's own
initializer; the same seed does not imply identical positions across these
engine types. Chain/path positions are separately initialized. The durable
initializer is not invoked again when resuming an existing journal.
Use `warmup` for sampling adaptation and `adapt` where the engine supports a
separate adaptation phase. `advance(count)` advances retained sampling draws
or algorithm updates according to the native session; converged engines may
finish before the requested count. ADVI/Pathfinder `result(draws=..., seed=...)`
constructs an approximation from committed state. Multi-path Pathfinder also
accepts `proposals_per_path` and `psis_resample`, with the same raw-proposal
conventions as ordinary Pathfinder.

Every advance commits complete blocks to the existing transactional journal.
`run.cancel()` (or `pause()`) requests a pause at a committed boundary;
`run.wait()` and `await run` wait for the current job and return the handle;
`run.result()` and `await run.result_async()` collect committed output.
`run.state` and `run.committed` expose the existing state/status information;
`run.iter_history()` and `run.iter_evaluations()` stream the recorded blocks.
A single writer holds the journal until `close()`. After an error,
`run.recover()` uses the existing recovery checks. `run.checkpoint()` returns
the journal directory; `run.export_state(path)` exports only the latest native
state, not its complete draw history. Modern `resume()` accepts the journal
directory and checks its model and data binding. Exported native checkpoints
remain usable through the legacy state-loading API. They require a compatible
native build; cross-platform bitwise reproducibility is not promised.

## Compatibility and advanced operations

```python
# Existing pre-redesign programs keep their original result shapes and names.
import pystan.compatibility as pystan
```

Use `model.native_model`, `posterior.native_bound` and `fit.native_fit` as
explicit escape hatches for backend-specific operations. The older tutorials
retain their explicit compatibility imports and documented semantics; the
examples on this page demonstrate the modern interface. No native algorithm,
checkpoint format or archive format is deprecated by the facade. Further
internal package reorganization is separate from the public API contract.

## Timing

Compilation, binding, ordinary inference and durable runs support `timing="off"`, `"basic"` (default), and `"detailed"`. Inspect `.timing`; use `pystan.measure()` for numerical evaluation, storage and whole-call timing. Detailed ordinary sampling enables native profiling and draw timing unless explicitly disabled. See the [timing guide](timing.md) for exact scopes, limitations and examples.

## Live observability

See [live progress and diagnostics](observability.md) for `TelemetryConfig`,
`run.telemetry`, `run.dashboard()`, committed draw streaming and the distinction
between observed progress rates and native timing.
