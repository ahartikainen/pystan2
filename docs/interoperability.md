# Interoperability with Stan tools and R

Use Stan source and named JSON for inputs, complete numerical CSV for supported result schemas, and labeled data for analysis. Native caches, live samplers, RNG state and checkpoints are not interchangeable between interfaces.

## Transfer model data to CmdStan or CmdStanPy

```python
import json
from pathlib import Path

Path("exchange.stan").write_text(model.code, encoding="utf-8")
Path("exchange.json").write_text(json.dumps(posterior.data, allow_nan=False), encoding="utf-8")
```

This works for self-contained Stan source. Copy any required includes and matching custom function implementations separately. JSON does not contain xarray labels; persist `posterior.dims` and `posterior.coords` separately if needed. Do not flatten matrices or transpose Stan arrays to match an unrelated interface. Reconstruct the declared shapes.

In an environment with CmdStanPy and a compatible CmdStan installed:

```python
from cmdstanpy import CmdStanModel

cmd = CmdStanModel(stan_file="exchange.stan")
cmd_fit = cmd.sample(
    data="exchange.json",
    chains=4,
    parallel_chains=2,
    iter_warmup=500,
    iter_sampling=1000,
    seed=42,
    sig_figs=17,
    output_dir="cmdstan-output",
)
```

`sig_figs` controls numerical CSV precision; keep sufficient significant digits for comparisons. Seed and nominal settings alone do not guarantee identical draws across Stan builds, initializers or services. For data-only exchange in the reverse direction, load the same JSON with `model.bind("exchange.json")`.

## Import CmdStan results into PyStan

```python
from pystan.compatibility import load_csv

imported = load_csv(
    cmd_fit.runset.csv_files,
    data=posterior.data,
    model_code=model.code,
    parameter_names=posterior.parameter_names,
)
print(imported.to_dataframe().head())
```

The CSV importer validates complete supported schemas, headers, chain lengths and adaptation boundaries. It does not invent a native model or continuation state. A CSV cannot represent all zero-sized arrays, labels or metadata. Imported results use compatibility extraction conventions; inspect the [CSV reference](reference.md) for supported method schemas and limitations.

## Export PyStan results for other tools

```python
paths = fit.native_fit.to_csv("pystan-csv", inc_warmup=True)
```

These are CmdStan-style numerical CSV files, not a guarantee of acceptance by every version of every reader. They lack some original CmdStan configuration and timing fields. Keep native archives for lossless storage; verify the target reader and use its supported schema. Do not fabricate elapsed-time comments or adaptation metadata to satisfy a third-party reader. For cross-tool analysis, use `fit.to_arviz()` or `fit.to_netcdf(...)` with explicitly labeled groups instead.

## CmdStanR and the R posterior ecosystem

```r
library(cmdstanr)
library(posterior)
mod <- cmdstan_model("exchange.stan")
fit <- mod$sample(data = "exchange.json", chains = 4, parallel_chains = 2,
                  iter_warmup = 500, iter_sampling = 1000, seed = 42,
                  sig_figs = 17)
print(fit$summary())
print(fit$time())
print(fit$output_files())
write_stan_json(list(N = 3, y = c(1, 2, 3)), "r-data.json")
```

The same `model.bind("r-data.json")` reads the named input. Use the actual CmdStan CSV files produced by CmdStanR as input to the Python CSV importer. R's `posterior::as_draws_array()` uses iteration, chain, variable; PyStan modern arrays use chain, draw, variable axes. Reorder explicitly and retain chain IDs. `posterior::summarise_draws()` is the R counterpart for posterior summaries and diagnostics. See [CmdStanR CSV reading](https://mc-stan.org/cmdstanr/reference/read_cmdstan_csv.html), [CmdStanR time](https://mc-stan.org/cmdstanr/reference/fit-method-time.html), [posterior](https://mc-stan.org/posterior/) and [CmdStan command-line options](https://mc-stan.org/docs/cmdstan-guide/command_line_options.html).

## PyStan 3 and legacy PyStan 2

The [compatibility guide](compatibility-guide.md) shows the local compatibility adapters and upstream PyStan 3's separate `stan` import. Use a separate environment for upstream PyStan, which has the same distribution name but a different runtime. Exchange source, data and analysis results, not compiled objects. See [PosteriorDB](posteriordb.md) for an example of a common reference workload.
