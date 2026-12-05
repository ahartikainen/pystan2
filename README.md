# PyStan 2 — experimental modernization

**Version 2026.12.5 · Unofficial proof of concept · Not an official PyStan release.**

This is an experimental, source-level replacement of the older PyStan 2 development
repository. It retains a small PyStan 2-style Python interface while replacing the
Cython model extensions, bundled historical Stan tree, distutils builds and in-package
statistical analysis with a native in-process bridge, pinned modern Stan sources and
ArviZ. The original PyStan project and Stan contributors deserve credit for the
interface and underlying inference algorithms. See [LICENSE](LICENSE).

**Status:** the Python layer and independent C ABI fixture have been tested locally;
the real Stan 2.40.0 integration has not been compiled or run in the development
sandbox. Treat this branch as an experimental implementation, not a validated
inference engine. The GitHub Actions workflow is intended to establish that status.

## Dependencies and architecture

| Component | Choice |
| --- | --- |
| Python | CPython 3.12+ (normal GIL-enabled builds) |
| Stan / stanc3 / CmdStan | 2.40.0 |
| Stan Math | 5.4.0 (matching upstream bundled dependencies, including Eigen 5.0.1) |
| Python native binding | pybind11 3.1.0, CMake 3.24+, scikit-build-core |
| Model toolchain | Upstream Stan C++17 rules, GNU Make; GCC or Clang |
| Draw storage | NumPy 2, native float64, Fortran-order |
| Analysis | ArviZ 1.3+ / arviz-base 1.3.1+; optional legacy ArviZ 0.x |

Inspired by httpstan's reuse of model-independent compilation units and CmdStanPy's
in-memory draw access interface, but without an HTTP server or per-chain CmdStan
processes. CmdStan supplies the pinned source tree, stanc3 and dependency build
rules. It is not the sampler executable used at runtime.

```text
Stan source -> stanc3 -> generated C++ -> model.o ------+
Stan + Math headers -> cached PCH -----------^          |
Stan services -> cached independent service objects ---+--> model.so/dylib/dll
TBB + Sundials -> cached dependency libraries ---------+
Python -> pybind11 bridge -> versioned C ABI -----------> model library
                    -> native threads, independent Stan chains
                    <- directly written NumPy draws -> ArviZ
```

The native bridge releases the GIL during model creation and sampling. Each chain
constructs its own model from the same data and writes into its disjoint array
slice. There is one output buffer, no CSV serialization, no per-draw Python calls,
and no extra copy of a complete set of draws between the Stan callback and NumPy.
Stan's service itself still constructs its row vector, which the callback copies
into the output. This is not a claim that every step of Stan is zero-copy.

A small versioned C ABI avoids exposing C++ types across the boundary between the
Python extension and the Stan model library. On Windows this permits MSVC for the
Python extension and MinGW-w64 GCC for the Stan compiler. Model libraries remain
loaded for the life of the Python process to avoid unsafe destruction of native
thread-local state. Compile only trusted Stan source and use trusted cache locations.
Native code executes in the Python process and is not sandboxed.

## Installation from source

Use a new virtual environment. This project has the same distribution/import name
as official PyStan, so do not install them together.

```sh
python -m pip install -e ".[analysis,test]"
python -m pystan install --jobs 2
```

The second command downloads the complete **version-pinned** CmdStan release archive
and prepares the common objects and precompiled header. It validates source header and stanc versions.
It does not verify a separately pinned cryptographic digest of the archive. The
first install requires network access to GitHub and PyPI and sufficient disk space
and RAM for a native Stan build. Once the source tree and wheels exist, compiling
new models and sampling need not access the network.

To reuse an existing release tree, use a dedicated copy of the complete CmdStan
2.40.0 source distribution (not a GitHub source snapshot with empty submodules):

```sh
python -m pystan prepare --stan-home /path/to/cmdstan-2.40.0 --jobs 2
```

Set `PYSTAN_STAN_HOME` to that same location for subsequent Python sessions, or pass
`stan_home=` to model-building functions. The default is a platform-specific
user cache. The path must not contain spaces or shell/make metacharacters. The
installer does not overwrite existing trees. Preparation rebuilds TBB and Sundials
if this is the first preparation of that tree, so do not share the directory with
another active CmdStan build. Keep `make/local` empty. The cache uses locks and
content-addressed model names; it is local to the prepared toolchain.
Treat the pinned upstream Stan tree as immutable: do not edit or replace headers
in place. Use a fresh tree when updating upstream dependencies.

### OS-specific toolchains (CI targets; unverified locally)

- **Linux:** GNU Make, GCC/G++ or Clang/Clang++, and standard development tools.
- **macOS:** Xcode Command Line Tools, including Apple Clang and Make. Native ARM64
  and x86_64 toolchains are intended; the workflow tests its macOS runner architecture.
- **Windows x64:** Visual Studio C++ Build Tools for the Python wheel and an
  independent UCRT64 MinGW-w64 GCC + GNU Make toolchain (e.g. MSYS2 or compatible
  RTools). Add the compiler and MSYS2 `usr\bin` to PATH before starting Python.
  MSVC is not used to compile Stan itself. Example in cmd.exe after installing
  MSYS2's `make` and `mingw-w64-ucrt-x86_64-gcc`:

```bat
set "PATH=C:\msys64\ucrt64\bin;C:\msys64\usr\bin;%PATH%"
set "PYSTAN_CXX=g++"
set "PYSTAN_MAKE=make"
set "PYSTAN_STAN_HOME=C:\stan\cmdstan-2.40.0"
python -m pip install -e ".[analysis,test]"
python -m pystan install --jobs 2
```

`PYSTAN_CXX` selects the Stan C++ compiler, `PYSTAN_MAKE` selects Make, and
`PYSTAN_OPT_LEVEL` selects compiler optimization (`0`, `1`, `2`, `3`, `s`; default `3`).
The selected compiler, version, architecture, flags and private bridge source are
part of the cache key. Use a fresh Stan tree when changing the toolchain or its
flags. `STAN_THREADS` is enabled for thread-local autodiff; separately configurable
within-chain parallelism, GPU/OpenCL and MPI are outside the current PoC.
The default stanc optimization is `--O1`. Use `stanc_options=["--O0"]` to disable it.
Do not enable fast-math or unsafe floating-point flags for probabilistic inference.

## Minimal model interface

```python
import pystan

code = """
data { int<lower=1> N; vector[N] y; }
parameters { real mu; }
model { mu ~ normal(0, 1); y ~ normal(mu, 1); }
generated quantities {
    vector[N] log_lik;
    for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu, 1);
}
"""
data = {"N": 4, "y": [0.2, 0.4, -0.3, 0.1]}
model = pystan.StanModel(model_code=code, model_name="normal")
fit = model.sample(data, chains=4, iter_warmup=500, iter_sampling=1000, seed=123, parallel_chains=4)
```

`StanModel(file="model.stan")` and `pystan.stanc(...)` also work with the same
source compiler. Stan 2.40 syntax is required; very old Stan programs may need
migration (e.g. `array[N] real x;` rather than the old postfix array syntax).
The data may be a mapping of Python/NumPy values or a Stan JSON data file. This
initial implementation serializes the data to JSON once in Python and parses it
per chain inside Stan. It is optimized for draw access rather than a zero-copy
input-data interface. Data cannot contain NaN or infinity in this JSON adapter.

### Fast compilation of a single model

```python
model = pystan.StanModel(model_code=code, build_jobs=4)
```

`build_jobs` is the maximum GNU Make job budget for **one** model. It is not a
batch-model API and does not change `parallel_chains`. The default is two jobs
(or one on a single-core machine) to limit peak memory consumption. Use
`python -m pystan install --jobs 4` or `python -m pystan prepare --jobs 4`
to precompile the reusable parts before compiling any model. The same operation
is available as `pystan.prepare_stan(jobs=4)`.

The cached parts are:

- The model-independent Stan/Stan Math umbrella header as a native GCC `.gch`
  or Clang `.pch` (enabled by default). This uses the same PIC, threading,
  visibility, optimization and compiler settings as the model library.
- Four independent service objects: lifecycle/dispatch, NUTS, fixed-parameter
  sampling and LBFGS. Their templates use Stan's `model_base` interface rather
  than the generated model type, so the objects are reusable.
- The upstream TBB and Sundials dependencies and the stanc3 compiler.

On an unprepared tree, stanc3 is obtained first if necessary. A single Make
dependency graph then builds the header and dependencies, compiles independent
service objects and the generated model as jobs become available, and links the
library. A prepared tree only needs the model-specific translation unit and
linking for a new model. Identical translated models reuse their library. The
shared tree is locked to prevent overlapping Make processes from corrupting
shared artifacts. The generated C++ itself remains one translation unit:
there is no safe general-purpose parallel split of arbitrary stanc output.

A PCH avoids repeated parsing and may reuse template work, but model-specific
template instantiation and optimization are still required. Setting `build_jobs`
to a larger value does not make that single compilation run on multiple cores.
Cold preparation can consume substantial RAM; increase the job limit carefully.
Set `PYSTAN_PCH=0` before compilation to diagnose a compiler/PCH incompatibility.
That uses a separate common cache entry and does not change the sampling API.
The speedup is model- and compiler-dependent and has not yet been benchmarked
with the real Stan toolchain.

### Modern draw access

| Call | Shape / meaning |
| --- | --- |
| `fit.draws()` | `(saved_draw, chain, scalar_column)`, includes sampler columns |
| `fit.draws(inc_warmup=True)` | Same layout including any saved warmup |
| `fit.draws(concat_chains=True)` | `(saved_draw * chain, scalar_column)`, chain-major concatenation |
| `fit.stan_variable("mu")` | `(saved_draw * chain, ...)`, original variable dimensions |
| `fit.stan_variables()` | Dictionary of selected structured model variables |
| `fit.method_variables()` | Dictionary of `(saved_draw, chain)` sampler columns |
| `fit.draws_xr()` | xarray Dataset with named chain and draw dimensions |
| `fit.draws_pd()` | pandas DataFrame, bracketed scalar column names |
| `fit.column_names` | Raw Stan dot-indexed scalar column names |

The underlying buffer is immutable after sampling. Raw and structured views share
memory where their index layout permits it. Removing saved warmup and then
combining chains, non-affine index layouts, permutation, explicit dtype conversion,
or selecting noncontiguous columns can allocate. All rectangular scalar/vector/matrix/
array outputs are represented as float64; the conversion layer can cast selected
variables via `dtypes`. Complex and tuple outputs are explicitly unsupported.

### ArviZ (recommended)

```python
import arviz as az

idata = fit.to_datatree(
    log_likelihood={"y": "log_lik"},
    observed_data="y",
    coords={"observation": range(data["N"])},
    dims={"y": ["observation"]},
)
print(az.summary(idata))
```

The DataTree uses `arviz_base.from_dict` with named groups including `posterior`,
`sample_stats`, `log_likelihood`, `posterior_predictive`, `predictions`, observed
and constant data. Use `save_warmup=True` both when sampling and converting if
warmup groups are needed. `log_likelihood` maps the target group variable name to
a Stan output variable name. `log_lik` is detected by default; pass `False` to
keep it in the posterior. All MCMC analysis and visualization belongs in ArviZ.
For ArviZ 0.x use `fit.to_inference_data(...)`; a small lazy `sim` shim also targets
its old `az.from_pystan` converter (covered by a separate CI job, unverified locally).

### Selected PyStan 2 compatibility

```python
fit = model.sampling(
    data=data, chains=4, iter=2000, warmup=1000, seed=123, n_jobs=4, control={"adapt_delta": 0.9}
)
a = fit.extract(permuted=True)["mu"]
b = fit.extract(permuted=False)  # legacy columns: model columns, then lp__
c = fit["mu"]  # permuted extraction
params = model.optimizing(data=data, seed=123)  # LBFGS point estimate
```

Supported compatibility calls include `StanModel`, `stan`, `stanc`, `sampling`,
`optimizing`, `extract`, indexing, `flatnames`, `sim`, `get_sampler_params`,
`get_logposterior`, `get_seed`, `get_stancode` and `get_adaptation_info`.
Legacy `iter` includes warmup; modern `iter_sampling` does not. Legacy `sampling`
saves warmup by default. `pars` selects complete variables for legacy extraction
and default conversion; it does not reduce native output storage. Permuted
extraction preserves alignment across variables, but its permutation is not
bit-for-bit identical to PyStan 2. Old pickled Cython model/fit objects cannot be
loaded by this implementation. New fit pickles contain NumPy data; new model
pickles contain generated source and rebuild/load the library on restoration.
As with all Python pickles, never unpickle untrusted data.

NUTS with diagonal metric and adaptation, diagonal NUTS without adaptation,
fixed-parameter sampling, and LBFGS (unadjusted log-density target) are the
implemented native service targets. Legacy arguments not supported raise explicit
errors where applicable. Legacy `refresh`, `check_hmc_diagnostics`, `verbose` and
model-name obfuscation are compatibility placeholders (no progress/UI or automatic
diagnostic calculation). `sample_file` / `diagnostic_file`, dense/unit metric,
variational inference, Pathfinder, Laplace, static HMC, raw gradients/log-probability
functions, constrained/unconstrained transforms, external C++ headers, custom
inverse metrics, separate generated-quantities execution and complex/tuple output
are not implemented. Sampling uses current Stan algorithms, so results need not
match older versions at the same seed. The minimal surface deliberately leaves
summary, R-hat, ESS, LOO, plotting and related diagnostics to ArviZ.

## Validation and development

```sh
python -m pytest -q -m "not native"
python -m ruff format --check .
python -m ruff check .
python -m pystan install --jobs 2
```

Then enable real integration tests (`set PYSTAN_RUN_NATIVE=1` in cmd.exe, or
`export PYSTAN_RUN_NATIVE=1` in bash) and run:

```sh
python -m pytest -v -m native
python -m pip wheel --no-deps . -w dist
```

CI targets Python 3.12–3.14, GCC/Clang, macOS and Windows. One Linux job
builds directly from the unprepared source tree, and the other jobs prepare it
first. It also builds the wheel
and runs a separate legacy ArviZ test. The tests include model compilation cache
reuse, shared precompiled objects and headers, simultaneous chain output, thinning, data validation,
scalar and matrix/array ordering, deterministic fixed-parameter output, LBFGS and
ArviZ conversion. See [VALIDATION.md](VALIDATION.md) for what was actually executed.

Run `python benchmarks/access.py` for a synthetic NumPy access microbenchmark.
It does not measure real Stan inference or compiler speed. For comparisons, use the
same model, Stan version, seed, settings and hardware with CmdStanPy and this PoC;
measure compilation, sampler runtime, extraction and peak resident memory separately.

## Upstream references

- Stan and CmdStan: https://github.com/stan-dev/cmdstan/tree/v2.40.0
- Stan Math: https://github.com/stan-dev/math/tree/v5.4.0
- httpstan: https://github.com/stan-dev/httpstan
- CmdStanPy: https://github.com/stan-dev/cmdstanpy
- ArviZ / arviz-base: https://github.com/arviz-devs/arviz-base
- pybind11: https://github.com/pybind/pybind11

This branch is not affiliated with or supported by the upstream projects. The
original GPL-3.0 license is retained; the external Stan distribution and its
bundled third-party libraries retain their own licenses.
