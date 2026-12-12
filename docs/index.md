# PyStan user guide

[Home](../README.md) · [Compatibility contract](../API_COMPATIBILITY.md) · [Validation record](../VALIDATION.md)

PyStan is a local native interface to Stan. A `CompiledModel` is reusable
across datasets and inference methods. Nothing in the normal inference path
requires an HTTP service. ArviZ is optional, and the core output is NumPy;
xarray adds labeled, method-specific results and portable fit storage.

## Installation and first run

Use a fresh CPython 3.12+ environment, not one containing the official PyStan
package. Clone or unpack this repository and run commands from its root.

```sh
python -m pip install -e ".[docs,notebook]"
python -m pystan install --jobs 2
```

This installs the Python bridge, then downloads Stan 2.40.0, Stan Math 5.4.0,
RapidJSON 1.1.0 and the stanc3 2.40.0 binary directly from upstream GitHub
releases/tags. Neither CmdStan nor CmdStanPy is needed. Linux needs Make and a
supported C++ compiler. Windows uses installed or portable clang-cl/MSVC with
its matching SDK; follow the [toolchain instructions](reference.md#os-specific-toolchains-ci-targets-unverified-locally).
The first build is expensive; subsequent model compilation reuses cached
common objects. Increase `--jobs` only when enough memory is available.
The native library executes trusted model C++ in process, not in a sandbox.

| Install extra | Adds |
| --- | --- |
| None | NumPy, native inference and unlabelled results |
| `xarray` | Dataset and DataTree |
| `pandas` | DataFrame output |
| `analysis` | xarray, pandas, h5netcdf |
| `zarr` | Zarr v2/v3 fit archives using Zarr 3 |
| `arviz` / `interop` | Current ArviZ and its base library |
| `storage` | NetCDF and Zarr |
| `all` | Core analysis, storage and interactive dependencies |
| `legacy-analysis` | ArviZ 0.x, for a separate compatibility environment |
| `notebook` | Rich/progress/ipywidgets |
| `docs` | All example requirements: analysis, Zarr, ArviZ, Matplotlib |

For running the tutorials, `python -m pip install -e ".[docs]"` suffices
in addition to the prepared native toolchain. The plotting examples work
headlessly and save figures rather than opening a GUI. Install the optional
notebook extra when you want the interactive dashboard.

## New public API

```python
import pystan

model = pystan.compile_model("parameters { real x; } model { x ~ normal(0, 1); }")
posterior = model.bind()
fit = posterior.sample(chains=4, warmup=500, draws=1000, seed=42)
print(fit["x"].shape)  # (4, 1000)
```

See the [modern API contract](modern-api.md) for all inference methods,
xarray inputs, result dimensions and storage. The existing tutorials below
use the pre-redesign API explicitly via `pystan.compatibility`. The modern
contract also covers background runs, durable checkpoints, streamed numerical
operations and NumPy-only result bundles.

## Learn by example

| Tutorial | Main concepts | Script |
| --- | --- | --- |
| [Normal mean](normal.md) | Analytic answer, all inference methods, prior simulation, standalone generated quantities, histories | [normal.py](../examples/normal.py) |
| [Eight Schools](eight-schools.md) | Real hierarchical example data, partial pooling, xarray labels, HMC diagnostics | [eight_schools.py](../examples/eight_schools.py) |
| [Linear regression](regression.md) | Deterministic simulated data, observed vs predictive groups, new predictions, PSIS-LOO | [regression.py](../examples/regression.py) |
| [Working with results](results.md) | Array ordering, method-specific objects, ArviZ, persistence and CSV | — |
| [Interactive workflows](workflows.md) | Live histories, restarts, sessions, streaming and adapters | — |
| [Technical reference](reference.md) | Installation details, build flags, derivatives, performance, native APIs | — |

Each example uses a deterministic seed and local model/data. Run, for example:

```sh
python -m examples.normal --output-dir example-output/normal
```

Use a new output directory for each run. `--quick` reduces the budgets for CI
and demonstrations; do not infer convergence from these short runs. Use
`--no-storage` to omit the optional native fit/model archives and chain CSVs;
summary tables and plots are still produced. Normal runs use four MCMC chains;
quick runs use two. The examples generate figures from real inference, not
precomputed or fabricated draws. CI runs the quick examples on Linux and
uploads their tables and plots on successful execution.

## Choosing an inference method

| Goal | API | Output |
| --- | --- | --- |
| Full posterior uncertainty | `posterior.sample()` | `SampleResult` |
| A single optimized point | `posterior.optimize()` | `OptimizeResult` |
| Fast variational approximation | `posterior.variational()` | `VariationalResult` |
| Single or multi-path quasi-Newton approximation | `posterior.pathfinder()` | `PathfinderResult` |
| Local Gaussian approximation | `posterior.laplace()` | `LaplaceResult` |
| Forward/prior simulations | `posterior.sample(algorithm="fixed_param")` | `FixedParamResult` |
| Recompute predictions at retained draws | `posterior.generate_quantities()` | `GeneratedQuantitiesResult` |

The approximations are not MCMC convergence chains. Optimize does not produce
posterior uncertainty; use Laplace or posterior draws for that. Check the
approximation against a reliable posterior or a known analytic solution.
For difficult models, inspect divergences, R-hat, ESS and posterior predictive
checks before interpreting sampling results. No diagnostic alone proves accuracy.

## Documentation website

See [building and publishing documentation](building.md) for branch selection,
GitHub Pages setup and local HTML preview. The static site build is independent
of the native inference examples.

## Release checklist

This branch is experimental. The new interface is being developed incrementally.
Validation of the underlying backend remains a release requirement.

- Review the complete latest Linux/Windows CI logs, including wheel builds,
  native inference and tests skipped due to optional packages. Re-enable macOS
  CI only after reproducing and fixing its toolchain failures. macOS code is
  retained; hosted macOS build and benchmark jobs are temporarily disabled.
- Validate real ArviZ 0.x and the currently pinned/minimum supported 1.x
  dependencies, plus full NetCDF and both Zarr archive round trips. Test with
  a clean wheel installation, not only editable installs.
- Independently validate CSV exchange with actual CmdStanPy (both directions)
  for every method claimed. CSV is intentionally not a lossless checkpoint.
- Expand analytical and simulation-based calibration tests on diverse models,
  and benchmark time, peak memory and output overhead on the same host as a
  pinned CmdStanPy baseline. Numerical regression tolerances must account for
  Monte Carlo error rather than demand bitwise agreement across platforms.
- Validate static HMC and multipath/PSIS Pathfinder in native CI
  or documented future work. Deeper native histories, dynamically extensible
  sessions, exact cross-process checkpoints and fully out-of-core histories
  remain separate development projects. No WASM backend is planned here.

The [compatibility contract](../API_COMPATIBILITY.md) describes the known
limitations of the modern and historical adapters. See the [validation record](../VALIDATION.md)
for test results rather than assuming every documented capability is verified.
