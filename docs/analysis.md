# Results, ArviZ and storage

## Access the actual arrays

```python
import numpy as np

mu = fit["mu"]
print(mu.shape)  # chain, draw
print(fit.to_numpy().keys())
print(fit.to_numpy("mu", copy=True))  # explicit writable copy
print(fit.sample_stats.keys())
print(fit.diagnostics)
print(fit.warmup)
print(fit.history, fit.history_array)
print(fit.metadata)
```

| Quantity | Leading dimensions |
| --- | --- |
| MCMC/fixed parameter | `chain, draw` |
| Approximate posterior | `sample` |
| Raw Pathfinder | `proposal` |
| Point estimate | No sample axes |

Variable dimensions follow these axes. Zero-sized parameter dimensions are preserved where the format permits. `summary()` on a draw result provides descriptive moments and quantiles, not a replacement for convergence diagnostics. Optimization exposes `parameters`, `objective`, `jacobian_adjustment`, `converged` and diagnostics rather than sample statistics. Inspect `PathfinderResult.is_raw_proposals` and `path_ids` before analyzing proposals.

## Labeled and grouped data

```python
ds = fit.to_xarray()
print(ds.mu.mean(dim=["chain", "draw"]))
fit.set_groups(observed_data=["y"], posterior_predictive=["y_rep"], log_likelihood={"y": "log_lik"})
tree = fit.to_datatree()
```

This grouping example uses the generated quantities and labels in [Start here](quickstart.md). Pointwise log likelihood must actually contain the likelihood contributions for the observed variable. Do not label the full joint target as pointwise log likelihood. Group mappings are explicit, not guessed from names. Use `fit.to_xarray(group="sample_stats")` to select diagnostics. Warmup is included only when retained; histories and tuning are separate from posterior variables. Unconstrained coordinates can be reconstructed with `fit.to_unconstrained(posterior, labeled=True)`; these are not the integrator's original bit patterns.

## ArviZ integration

```python
import arviz as az

idata = fit.to_arviz()
print(az.summary(idata, var_names=["mu"]))
print(az.loo(idata, var_name="y"))
```

The adapter uses the installed ArviZ generation: 1.x uses DataTree and 0.x uses InferenceData. Independent approximations use `sample` in modern grouped data; an older adapter can need a storage-only chain axis. Never interpret that axis as independent MCMC chains. R-hat and MCMC ESS require meaningful chains; do not use them to certify raw proposals or independent approximate draws. Consult the [ArviZ schema](https://python.arviz.org/en/stable/schema/schema.html) and version-specific plotting/diagnostic documentation. Modern ArviZ plotting packages are optional and their entry points vary by generation.

Use the compatibility group assembler when combining separately simulated prior and posterior results:

```python
from pystan.compatibility import to_arviz

# prior must be a genuine prior simulation, not warmup or an optimization result.
# combined = to_arviz(posterior=fit.native_fit, prior=prior.native_fit)
```

Posterior predictive checks, PSIS-LOO, rank-normalized R-hat and ESS address different questions. Compare distributions and predictive behavior, and inspect divergence locations. See the [ArviZ documentation](https://python.arviz.org/) and [Stan diagnostics guidance](https://mc-stan.org/learn-stan/diagnostics-warnings.html).

## Save and reload

```python
import pystan

fit.save("fit.zip")
loaded = pystan.load_result("fit.zip")
fit.to_netcdf("fit.nc")
fit.to_zarr("fit.zarr")
```

ZIP is a NumPy-only checksummed result archive, not pickle. NetCDF and Zarr use labeled grouped data and preserve the native archive for lossless reload. `overwrite=True` is explicit where supported. `xarray.open_datatree` can read grouped archives for analysis. Use [storage reference](results.md) for native formats, chunking, CSV and selective `pystan.compatibility.open_fit` reads. Exporting a CSV or DataFrame is not lossless, and a fit archive does not contain a running sampler. A journal is required for [exact continuation](execution.md).
