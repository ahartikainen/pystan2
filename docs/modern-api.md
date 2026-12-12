# Modern Python API — first redesign stage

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
It accepts mappings, JSON paths and xarray Datasets. DataArray values inside
mappings are accepted. Binding does not make an inference call; those calls
reuse the compiled model and pass the same input snapshot to native services.
The optional binding `seed` belongs to the numerical context; each inference
method has its own seed. Native contexts can therefore have different
transformed-data RNG streams if the Stan program uses transformed-data RNG.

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
are not part of this first-stage contract. Stan data is still JSON-backed.
An empty outer JSON array alone cannot encode subsequent axis sizes; supply
an explicitly shaped NumPy/DataArray value or complete dimension labels.

## Inference methods and result shapes

| Method | Common options | Result | Leading dimensions |
| --- | --- | --- | --- |
| `posterior.sample()` | `chains`, `warmup`, `draws`, `thin`, `algorithm`, `parallel_chains`, `threads` | `SampleResult` | `chain, draw` |
| `posterior.optimize()` | `algorithm`, `max_iterations`, `init`, `threads` | `OptimizeResult` | None |
| `posterior.variational()` | `algorithm`, `max_iterations`, `draws`, `init`, `threads` | `VariationalResult` | `draw` |
| `posterior.pathfinder()` | `paths`, `draws`, `proposals_per_path`, `max_iterations` | `PathfinderResult` | `draw` |
| `posterior.laplace()` | `mode`, `draws`, `init`, `threads` | `LaplaceResult` | `draw` |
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
mode = posterior.optimize(max_iterations=2000, jacobian=True, seed=42)
vi = posterior.variational(algorithm="fullrank", draws=1000, seed=42)
pf = posterior.pathfinder(paths=4, proposals_per_path=500, draws=1000, seed=42)
la = posterior.laplace(mode=mode, draws=1000, seed=42)
```

## Results and persistence

`fit["mu"]` returns a NumPy array without permutations or hidden flattening.
Scalar parameter draws are `(chains, draws)` for MCMC. A vector parameter
adds its parameter axis after the sample axes; zero-sized dimensions remain.
`fit.to_numpy()` returns a mapping of named arrays; `fit.to_numpy("mu", copy=True)`
returns a writable copy. The normal access path returns read-only views where
the native layout permits; non-affine layouts may allocate. Approximation
draws are not assigned an artificial MCMC chain, and optimization has no
sample axes. `SampleResult.warmup` and `warmup_sample_stats` contain retained
warmup only. `sample_stats` uses analysis diagnostic names (e.g. `lp`,
`diverging`, `step_size`). `summary()` on draw results gives descriptive
means, SDs and quantiles; use ArviZ for MCMC ESS and R-hat. Point optimization
instead exposes `parameters`, `objective`, `converged` and `diagnostics`.

```python
posterior_ds = fit.to_xarray()
all_groups = fit.to_datatree()
fit.to_netcdf("result.nc")
restored = pystan.load_result("result.nc")
```

The grouped DataTree includes available diagnostics, histories, tuning and
explicitly designated observed/predictive/likelihood groups. Use `fit.set_groups`
for persistent group mappings; do not infer log likelihood from variable
names in the modern interface. `to_arviz()` uses the existing version-specific
adapter, whose independent sample dimension may be `sample` (ArviZ 1.x) or a
storage-only chain (ArviZ 0.x). These are interop conventions, not extra chains.
Modern NetCDF/Zarr archives retain the public dimension names and the existing
lossless native archive group, readable through both modern and compatibility
loaders. `fit.save("result.nc")` and `fit.save("result.zarr")` are the current
supported result formats. Result ZIP storage is not introduced in this stage.
Result archives are not inference checkpoints. Use the `xarray`, `arviz`,
`storage` or `all` installation extras as needed; core numerical calls do not
import xarray, pandas or ArviZ.

## Numerical functions

A complete model's log density is a callable of its unconstrained coordinate
vector. The existing standalone function compiler remains available, with
modern type aliases `CompiledFunction` and `CompiledFunctions`.

```python
f = posterior.log_density
q = posterior.unconstrain({"mu": 0.0})
value, gradient = f.gradient(q)
value, jacobian = f.jacobian(q)
values, gradients = f.batch([[0.0], [1.0]], method="gradient")
```

The default density is proportional and includes the Jacobian adjustment.
Use `posterior.density(propto=False, jacobian=False)` to choose another
convention. Both model and standalone functions provide value, gradient,
Jacobian, Hessian, HVP, JVP, VJP and `third_product` result tuples. Compile a
model with `derivatives="second"` or `"third"` for the corresponding exact
higher-order AD; numerical curvature is available only through explicit
`method="numerical"` (single calls) or `curvature="numerical"` (batch calls).
The facade's model HVP currently also evaluates the gradient separately to
match the standalone three-value result. Scalar model JVP and VJP use the
native gradient; the returned Jacobian/JVP retains its size-one output axis.
Batch workers are configured at binding with `batch_workers`, and at call
time for standalone functions. Model batches presently use the existing
native materializing batch calls; standalone streaming, borrowing and
RNG operations are unchanged. `posterior.close()` releases persistent worker
threads, not the compiled model. The context manager does the same.

## Migration and remaining work

```python
# Existing pre-redesign programs keep their original result shapes and names.
import pystan.compatibility as pystan
```

Use `model.native_model`, `posterior.native_bound` and `fit.native_fit` as
explicit escape hatches for functionality not yet migrated. The first stage
is synchronous. A common asynchronous run object, unified session and
checkpoint dispatch, native model streaming/borrowed transport, modern
unconstrained draw exports, result ZIP persistence and further package
reorganization are later stages. Keep the existing advanced examples and
regressions under the compatibility namespace until their modern counterparts
have equivalent coverage. No algorithm or storage format is deprecated merely
because its modern facade is not yet implemented.
