# PyStan 2 — experimental modernization

**[Read the documentation →](https://ahartikainen.github.io/pystan2/)** · [Quick start](docs/index.md) · [Runnable tutorials](docs/index.md#learn-by-example)

**Version 2.2026.12.5 · Unofficial, experimental · Not an official PyStan release.**

Modern Stan 2.40.0 / Stan Math 5.4.0 inference in a local Python process, with
native compilation caching, direct NumPy draw buffers and optional xarray and
ArviZ integration. The project keeps PyStan 2 conventions available while
providing a modern API and a selected PyStan 3-style data-bound interface.
See [the license](LICENSE) and [validation status](VALIDATION.md).

## Start here

From the repository root in a fresh Python 3.12+ environment, on Linux:

```sh
python -m pip install -e ".[docs,notebook]"
python -m pystan install --jobs 2
```

On Windows, see [native toolchain setup](docs/reference.md#os-specific-toolchains-ci-targets-unverified-locally).
The installer downloads Stan, Stan Math, RapidJSON and stanc3 directly from
their upstream GitHub repositories, using pinned versions. Neither CmdStan nor
CmdStanPy nor an HTTP server is needed to build or run models. Linux and
Windows CI are active. macOS CI and hosted benchmarks are temporarily disabled;
macOS support is not presently validated. Linux and Windows build backends
handle [paths containing spaces](docs/reference.md#paths-containing-spaces)
without manual drive mappings (full native CI validation pending). Compile only
trusted model code.

```python
import pystan

model = pystan.StanModel(
    model_code="""
    data { int<lower=1> N; vector[N] y; }
    parameters { real mu; }
    model { mu ~ normal(0, 1); y ~ normal(mu, 1); }
"""
)
fit = model.sample(
    {"N": 4, "y": [0.2, 0.4, -0.3, 0.1]},
    chains=4,
    iter_warmup=500,
    iter_sampling=1000,
    seed=42,
)
print(fit.variable("mu").shape)  # (1000, 4): draw, chain
print(fit.to_xarray())  # labeled Dataset: chain, draw

import arviz as az  # optional

print(az.summary(fit.to_arviz()))
```

## Documentation

- [User guide and installation](docs/index.md)
- [Normal mean: sampling, optimization, ADVI, Pathfinder, Laplace, histories and prior simulation](docs/normal.md)
- [Eight Schools: hierarchical modeling, labeled results and diagnostics](docs/eight-schools.md)
- [Linear regression: prediction, posterior predictive checks and PSIS-LOO](docs/regression.md)
- [Result types, dimensions, persistence and CSV interchange](docs/results.md)
- [Sessions, restarts, progress and notebook controls](docs/workflows.md)
- [Detailed technical reference: build, derivatives, performance and advanced APIs](docs/reference.md)
- [Compatibility contract](API_COMPATIBILITY.md) and [validation record](VALIDATION.md)
- [Build and publish the documentation from a branch](docs/building.md)
- [Runnable Jupyter notebooks](docs/notebooks.md)
- [Release validation and migration](docs/releasing.md)
- [PosteriorDB: paired NUTS versus SoftAbs RMHMC benchmarks](docs/posteriordb-benchmark.md)

Runnable examples (from the checkout root; compile the models locally):

```sh
python -m examples.normal --output-dir example-output/normal
python -m examples.eight_schools --output-dir example-output/eight-schools
python -m examples.regression --output-dir example-output/regression
```

Each example writes numerical summaries and plots from the actual run. Use
`--quick` for smoke-test budgets and `--no-storage` to skip optional native
fit/model archives and CSV output. Short runs are not convergence evidence.
The examples do not download data or require a hosted inference service.

## Interface and analysis

- `pystan` is the modern API, `pystan.pystan2api` opts into legacy extraction,
  and `pystan.pystan3api` uses a data-bound interface.
- `sample`, `optimize`, `vi`, `pathfinder` (single or multi-path PSIS), `laplace_sample`,
  fixed-parameter simulation and standalone generated quantities have distinct
  native result classes.
- `to_datatree()` requires xarray but not ArviZ; `to_arviz()` targets
  ArviZ 1.x DataTree or ArviZ 0.x InferenceData. Point estimates have no
  artificial draws, and approximations use `sample` rather than MCMC chains.
- Native fit archives preserve numerical output, labels, diagnostics and
  histories. CSV is a numerical exchange format, not a native checkpoint.
- [Standalone Stan functions](docs/reference.md#standalone-stan-functions) can be
  compiled and called directly from Python, independently of sampling, including
  complex numbers and tuples, with [native gradients, Jacobians, Hessians, HVPs, JVPs, VJPs, third products, seeded RNG and parallel/streamed batching, portable bundles and borrowed buffers](docs/function-gradients.md).
- Experimental [OpenCL acceleration](docs/workflows.md#experimental-opencl-acceleration)
  for eligible Stan operations, with explicit device selection and a separate
  opt-in validation workflow. CPU remains the default.
- Optional disk-backed draws and histories, structured partial-run recovery,
  and lazy NetCDF/Zarr archive inspection are documented in the
  [workflows guide](docs/workflows.md).

See the [remaining work and release checks](docs/index.md#release-checklist)
before treating this development branch as a stable release.
