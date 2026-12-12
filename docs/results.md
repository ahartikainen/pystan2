# Working with inference results

[User guide](index.md) · [Compatibility contract](../API_COMPATIBILITY.md)

There is one compiled Stan runtime. The modern API uses NumPy as its native
output and optionally xarray for labeled results; ArviZ analyzes the labeled
output. Use the same result object for extraction, persistence and plotting.
For new code prefer `import pystan` over the historical adapters.

## Result objects and axes

For `D` retained posterior draws per chain, `C` chains, and a model variable
with dimensions `P...`, the following shapes apply. Warmup is excluded unless
explicitly requested; thinning reduces `D`.

| Method | Result class | Primary `to_xarray()` group | Labeled variable axes |
| --- | --- | --- | --- |
| NUTS | `StanMCMC` | `posterior` | `(chain, draw, P...)` |
| Optimize | `StanOptimization` | `optimum` | `(P...)` |
| ADVI | `StanVariational` | `posterior` | `(sample, P...)` |
| Pathfinder (single or PSIS) | `StanPathfinder` | `posterior` | `(sample, P...)` |
| Pathfinder (raw multipath) | `StanPathfinder` | `pathfinder_proposals` | `(proposal, P...)` |
| Laplace | `StanLaplace` | `posterior` | `(sample, P...)` |
| Fixed parameter | `StanFixedParam` | `fixed_param` | `(chain, draw, P...)` |
| Standalone GQ | `StanGeneratedQuantities` | `generated_quantities` | Inherits the source sampling axes, or point shape |

For an MCMC fit, the numerical interface is:

```python
# fit is the StanMCMC from the Normal tutorial.
fit.to_numpy().shape  # (D, C, number_of_native_scalar_columns)
fit.variable("mu").shape  # (D, C) for scalar mu
fit.stan_variable("mu").shape  # (D*C,), chain-major concatenation
fit.to_dict()["mu"].shape  # (D, C), structured, ordered
fit.extract(permuted=False).shape  # legacy flat model columns then lp__
fit.to_pandas().head()  # scalar columns concatenated by chain
fit.to_dataframe().head()  # legacy table with chain/draw identifiers
fit.variable_names  # visible variable names
fit.variable_shapes  # shapes excluding sampling axes
fit.column_names  # native scalar columns including diagnostics
fit.parameter_names  # actual parameters if known, not all outputs
```

The native `float64` output uses a Fortran-order buffer. `variable` preserves
structured model dimensions; its view is read-only where possible. Do not rely
on a particular stride for a structured variable whose scalar columns are
non-affine. Use `copy=True` for an explicitly independent array. Zero-sized
variables, matrices and arrays have their own shapes; don't reconstruct them
by blindly flattening/transposing a raw buffer. Approximate draw results retain
the raw singleton storage-chain axis in `variable`/`to_numpy`, but their modern
xarray outputs have one independent `sample` axis.

`StanOptimization` has a point estimate rather than draws. For a scalar `mu`,
`opt.variable("mu")` is a scalar, `opt.to_numpy()` is a vector of scalar
columns, `opt.to_pandas()` is a one-row table, and `opt.to_xarray().mu` is
zero-dimensional. `opt.converged` can be unknown for imported data.

## DataTree groups

```python
tree = fit.to_datatree()
print(list(tree.children))
posterior = fit.to_xarray()  # primary Dataset
stats = fit.to_xarray(group="sample_stats")
print(stats)
print(fit.warmup_posterior)  # None if not retained (MCMC only)
```

The groups depend on the method and output options. Additional groups include
`warmup_posterior`, `warmup_sample_stats`, `tuning`, `profiling`,
`posterior_predictive`, `predictions`, `observed_data`, `constant_data`,
`predictions_constant_data`, `log_likelihood`, `variational_center`,
`variational_history`, `variational_state`, `optimization_stats`,
`optimization_history`, `optimizer_evaluations`,
`pathfinder_history` and `laplace_diagnostics`. A missing group means its data
were not captured or are not applicable; do not assume all groups exist.

`to_datatree()` does not require ArviZ. `set_labels(coords=..., dims=...)`
assigns model dimension names; `set_groups(...)` stores group mapping for future
conversion and persistence. Coordinates for `chain`, `draw` and `sample` belong
to the result and cannot be reassigned through model variable labels.

```python
# Normal tutorial fit, which includes y_rep and pointwise log_lik.
fit.set_labels(coords={"obs": ["a", "b", "c"]}, dims={"y": "obs", "y_rep": "obs", "log_lik": "obs"})
fit.set_groups(observed_data="y", posterior_predictive="y_rep", log_likelihood={"y": "log_lik"})
print(fit.to_datatree().posterior_predictive.y_rep)
```

The complete set of grouping options is passed to `set_groups` together; a
subsequent call replaces the stored mapping. For per-export labels or groups,
pass options to `to_datatree` or `to_arviz` instead. Predictive grouping does not
remove native values from the original result. Stan outputs are float64; for
integer generated quantities explicitly request `dtypes={"count": "int64"}`
when converting (only when they actually are integer values).

## ArviZ and summaries

```python
import arviz as az

idata = fit.to_arviz()  # ArviZ 1.x: xarray.DataTree; 0.x: InferenceData
print(az.summary(idata, var_names=["mu"]))
print(az.loo(idata, pointwise=True))  # only when a valid pointwise log_likelihood exists
```

The explicit adapter handles ArviZ version differences. `to_inference_data()`
is a compatibility spelling, excluding saved warmup by default. `to_arviz()`
can recognize `log_lik` automatically; when assembling the tree without ArviZ,
use the explicit mapping above. `az.from_pystan` is not the recommended dispatch
for current ArviZ. Use `fit.to_arviz()` or `pystan.to_arviz(posterior=fit, prior=prior)`.

For MCMC, summary estimates and rank-normalized R-hat, ESS and MCSE come from
ArviZ. For approximate inference, use only descriptive statistics:

```python
# vi is from the Normal tutorial.
options = {"kind": "stats", "var_names": ["mu"]}
if int(az.__version__.split(".")[0]) >= 1:
    options["sample_dims"] = ["sample"]
print(az.summary(vi.to_arviz(), **options))
```

ArviZ 0.x requires a singleton storage-chain axis for independent samples; this
is not an MCMC chain. An optimizer point has no posterior group and should be
examined directly, not passed to an MCMC summary. NumPy-only summaries for
sampling are available as `fit.summary(diagnostics=False)` or
`fit.stansummary(diagnostics=False)`. Approximation quality must be assessed
against another method, an analytic solution or predictive validation.

## Save and reload a model or fit

The model source bundle and fit archive are different objects. Both can be
saved without pickling arbitrary Python objects. Trust the sources you compile.

```python
import pystan.compatibility as pystan

model.save("model.zip")  # portable source and build metadata
fit.to_netcdf("fit.nc")  # NetCDF4 groups, requires netcdf extra
fit.to_zarr("fit-v2.zarr", zarr_format=2)
fit.to_zarr("fit-v3.zarr", zarr_format=3)
restored = pystan.load_fit("fit-v3.zarr")
print(restored.variable("mu").shape)
print(restored.metadata)
```

Load a fit without compiling a model; native data is eagerly loaded. To
recover density access, load the matching source bundle into a compatible
prepared toolchain, then attach it to the result:

```python
restored_model = pystan.load_model("model.zip")
restored.attach_model(restored_model)
print(restored.bound_model.param_names)
```

The bundle is source-only; native binary caches are local and compatible
libraries are reused or rebuilt. Fit archives include the original native
buffer, metadata and numerical histories **and** labeled analysis groups,
so storage may be roughly twice the uncompressed draw size. `fit.save(...)`
chooses storage by file suffix; outputs are not overwritten unless requested.
For smaller analysis-only interchange, use
`fit.to_datatree().to_netcdf("analysis-only.nc", engine="h5netcdf")` or
`fit.to_datatree().to_zarr("analysis-only.zarr")`. These do not support
`pystan.load_fit`: they lack the private native archive group. Neither source
bundles nor result archives are exact algorithm checkpoints.

## CSV interchange

```python
paths = fit.to_csv("chains", inc_warmup=True)
restored = pystan.load_csv(paths, data=fit.data)
print(restored.draws().shape)
```

CSV contains numerical values and a subset of metadata; the raw Stan
parameter block may not be identifiable in external CSV files. The archive is
preferred for history/tuning fidelity and verified model reattachment. Actual
CmdStanPy interoperability needs independent validation; do not equate our
export/import round trip with compatibility with every upstream CSV variant.

See the [technical reference](reference.md#method-specific-results-and-persistence)
for optional attributes, low-level storage guarantees and native diagnostics.
