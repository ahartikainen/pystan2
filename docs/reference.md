# PyStan 2 — experimental modernization

**Version 2.2026.12.5 · Unofficial proof of concept · Not an official PyStan release.**

This is an experimental, source-level replacement of the older PyStan 2 development
repository. It retains a small PyStan 2-style Python interface while replacing the
Cython model extensions, bundled historical Stan tree, distutils builds and in-package
statistical analysis with a native in-process bridge, pinned modern Stan sources and
direct xarray-compatible results. The original PyStan project and Stan contributors deserve credit for the
interface and underlying inference algorithms. See [LICENSE](../LICENSE).

This reference retains the detailed build, runtime, performance and API notes.
For a guided introduction and runnable tutorials, start with the [user guide](index.md).
Linux and Windows are the active CI targets. macOS CI and hosted benchmarks are
paused pending investigation of native build failures. The implementation is
experimental; see [VALIDATION.md](../VALIDATION.md) for verified test scope.

## Dependencies and architecture

| Component | Choice |
| --- | --- |
| Python | CPython 3.12+ (normal GIL-enabled builds) |
| Stan / stanc3 | 2.40.0 |
| RapidJSON | 1.1.0 |
| Stan Math | 5.4.0 (matching upstream bundled dependencies, including Eigen 5.0.1) |
| Python native binding | pybind11 3.1.0, CMake 3.24+, scikit-build-core |
| Model toolchain | C++17; GNU Make + GCC/Clang on Unix, native clang-cl/MSVC on Windows |
| Draw storage | NumPy 2, native float64, Fortran-order |
| Labeled results | Optional xarray; optional ArviZ interoperability, not required |

Inspired by httpstan's reuse of model-independent compilation units and CmdStanPy's
in-memory draw access interface, but without an HTTP server or per-chain CmdStan
processes. As in httpstan, the source dependencies are fetched independently
from their upstream repositories. The native library build uses Stan Math’s
own compiler flags and dependency rules via our small `stan.mk` adapter.
CmdStan and CmdStanPy are not installation or inference dependencies.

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
Python extension and the Stan model library. On Windows both the extension and the Stan model can use the MSVC ABI with
clang-cl (preferred) or cl. The native backend never requires MSYS2 or MinGW. Model libraries remain
loaded for the life of the Python process to avoid unsafe destruction of native
thread-local state. Compile only trusted Stan source and use trusted cache locations.
Native code executes in the Python process and is not sandboxed.

## Installation from source

Use a new virtual environment. This project has the same distribution/import name
as official PyStan, so do not install them together.

```sh
python -m pip install -e ".[analysis,test,interop]"
python -m pystan install --jobs 2
```

The second command downloads the pinned Stan and Stan Math source archives,
RapidJSON, and the standalone stanc3 compiler for the platform. It prepares the
common objects, native dependency libraries and precompiled header. The installer
validates version headers, required bundled dependency files and the translator
version; downloaded stanc3 release binaries must match their published SHA-256.
Source archives use version tags; their actual SHA-256 values and URLs are recorded
in `source-manifest.json`, not compared against independently pinned archive hashes.
The first install requires network access to GitHub and PyPI, sufficient disk
space and RAM for the native build. No CmdStan archive is downloaded.

The standalone source layout is:

```text
stan-2.40.0-math-5.4.0/
    stan/                 Stan source from its GitHub tag
    math/                 Stan Math, with bundled numerical dependencies
    rapidjson/            RapidJSON source from its GitHub tag
    bin/stanc             stanc.exe on Windows
    source-manifest.json  Download provenance
    pystan-poc/           Native model and common-object caches
```

To prepare an existing standalone source tree, run:

```sh
python -m pystan prepare --stan-home /path/to/stan-2.40.0-math-5.4.0 --jobs 2
```

Set `PYSTAN_STAN_HOME` to that same location for subsequent Python sessions, or pass
`stan_home=` to model-building functions. The default is a platform-specific
user cache. Paths containing spaces are supported by the native Windows backend
and the Linux direct backend. On macOS, the existing Make backend still requires
a space-free path. The installer does not overwrite existing trees. The previous CmdStan-based cache
is not reused: remove its `PYSTAN_STAN_HOME` override or choose a new directory.
There is no need to delete the old cache. On Unix, first preparation rebuilds
TBB and Sundials; keep `math/make/local` empty. Windows keeps its patched headers
and objects in a private cache without modifying upstream headers. The cache uses
locks and content-addressed model names; it is local to the prepared toolchain.
Treat the pinned upstream tree as immutable: use a fresh tree when updating
upstream dependencies. Once prepared, normal model compilation and inference
can run offline.

### OS-specific toolchains (CI targets; unverified locally)

- **Linux:** GNU Make, GCC/G++ or Clang/Clang++, and standard development tools.
- **macOS:** Xcode Command Line Tools, including Apple Clang and Make. Native ARM64
  and x86_64 toolchains are intended, but macOS CI is temporarily disabled.
- **Windows x64:** Native MSVC ABI using `clang-cl` by default, with the installed
  Visual Studio 2022 SDK or the same portable LLVM/MSVC setup as the prior
  httpstan experiment. No GNU Make, MinGW or MSYS2 is used on Windows.

| Profile (`PYSTAN_WINDOWS_PROFILE`) | C++ compiler | SDK / linker |
| --- | --- | --- |
| `official-clang-cl` | Installed LLVM clang-cl | Installed VS 2022 / Windows SDK |
| `portable-clang-cl` | Portable LLVM 20.1.8 | Portable MSVC / Windows SDK |
| `official-msvc` | Installed cl | Installed VS 2022 / Windows SDK |
| `portable-msvc` | Portable cl | Portable MSVC / Windows SDK |

The default automatically selects `portable-clang-cl` if its files already exist,
otherwise `official-clang-cl`. MSVC profiles are secondary experimental targets.
The portable installer is adapted from the earlier httpstan build: it verifies
pinned SHA-256 digests of the installer and LLVM archive and defaults to MSVC
14.44 / SDK 26100. The existing httpstan cache is reused via
`HTTPSTAN_TOOLCHAIN_DIR`, or explicitly override it with `PYSTAN_TOOLCHAIN_DIR`.
Without either variable the cache is `%LOCALAPPDATA%\httpstan\toolchain`.
A preinstalled compiler/SDK is not required in the portable profiles. The
Microsoft tools are downloaded locally, not bundled in the package or wheel.
Review the Microsoft Build Tools and SDK license terms before using `--accept-license`.

For an existing portable compiler, from the repository root in cmd.exe:

```bat
set "PYSTAN_WINDOWS_PROFILE=portable-clang-cl"
set "PYSTAN_STAN_HOME=C:\stan\stan-2.40.0-math-5.4.0"
python -m pip install ninja
python pystan\_toolchain.py --profile portable-clang-cl -- python -m pip install -e ".[analysis,test,interop]"
python -m pystan install --jobs 4
```

If the portable toolchain is missing, first run (only after accepting the terms):

```bat
python pystan\_toolchain.py --profile portable-clang-cl --install --accept-license
```

For installed LLVM / Visual Studio, substitute `official-clang-cl` for
`portable-clang-cl`. The toolchain script activates only the child process,
leaves global PATH unchanged and selects Ninja for the Python extension build.
The model builder activates the selected profile internally, including when
called from an ordinary Python process. Select the profile and toolchain
location before launching Python. The profile, compiler, SDK, flags, and
private bridge source contribute to the Windows cache key.

On Windows, the build prepares the matching x64 TBB DLL/import library,
SUNDIALS C objects/static libraries, a native `.pch`, and the four independent
Stan service `.obj` files. One bounded executor schedules independent compiler
processes; the model-specific translation unit remains single. The linked model
DLL loads TBB from its own directory. PCH is enabled by default and
`PYSTAN_PCH=0` creates a separate cache entry. These Windows paths are CI targets,
not yet tested against real Stan locally. Both installed Windows compiler profiles
successfully built Stan and ran inference in the preceding CI run; portable
profiles remain unverified.

On Unix `PYSTAN_CXX` selects the Stan C++ compiler and `PYSTAN_MAKE` selects Make.

### Paths containing spaces

Linux automatically selects the argument-list native compiler backend if the
Stan cache, C++ compiler, linker or Make executable path is unsuitable for GNU Make.
The direct backend retains the requested source and model cache paths and uses
parallel subprocess calls for SUNDIALS, PCH, services and model compilation.
Only the pinned TBB build is staged in a private, space-free directory under
`/tmp`. The completed TBB library is copied to the common cache; the temporary
files are removed. A relative ELF runtime search path resolves that library
without depending on the temporary directory. No drive mappings, system-wide
PATH changes, administrator privileges or symlinks to the user's cache are
required. Windows continues to use its existing native MSVC-ABI backend.

On Linux, `PYSTAN_BUILD_BACKEND=auto` (default) retains GNU Make for ordinary
paths and selects direct compilation for problematic paths. `direct` explicitly
selects the new backend; `make` requires Make-compatible paths. The two build
backends use separate object-cache keys. GNU Make is still needed for the cold
TBB build on Linux, even with `direct`. CMake/Ninja are used for building the
Python extension, not for the TBB 2020.3 source build.

For example, on Linux:

```sh
export PYSTAN_STAN_HOME="$HOME/Stan models/stan-2.40.0-math-5.4.0"
python -m pystan install --jobs 4
```

On Windows (cmd.exe):

```bat
set "PYSTAN_STAN_HOME=C:\Stan models\stan-2.40.0-math-5.4.0"
python -m pystan install --jobs 4
```

The spaced-path native fixtures pass on Linux with GCC and Clang, PCH on and off.
Full native Stan compilation through these paths remains a CI validation target.

`PYSTAN_OPT_LEVEL` selects compiler optimization (`0`, `1`, `2`, `3`, `s`;
default `3`; on Windows `3` maps to `/O2`). Use a fresh Unix Stan tree when changing
compiler/flags. `STAN_THREADS` is enabled for thread-local autodiff and configurable within-chain
parallelism. Experimental [OpenCL acceleration](workflows.md#experimental-opencl-acceleration)
is available with explicit device selection. MPI remains outside the PoC.
The default stanc optimization is `--O1`. Use `stanc_options=["--O0"]` to disable it.
Do not enable fast-math or unsafe floating-point flags for probabilistic inference.

## Minimal model interface

```python
import pystan.compatibility as pystan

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
batch-model API and does not change `parallel_chains`. The default is `auto`,
with a memory-aware limit of up to eight jobs; the CLI follows the same
`PYSTAN_BUILD_JOBS` environment setting. Use
`python -m pystan install --jobs 4` or `python -m pystan prepare --jobs 4`
to precompile the reusable parts before compiling any model. The same operation
is available as `pystan.prepare_stan(jobs=4)`.

The cached parts are:

- The model-independent Stan/Stan Math umbrella header as a native GCC `.gch`
  or Clang `.pch` (enabled by default). This uses the same PIC, threading,
  visibility, optimization and compiler settings as the model library.
- Independent service objects: lifecycle/dispatch, NUTS, fixed-parameter
  sampling, optimization, ADVI, Laplace and single-path Pathfinder. Their templates use Stan's `model_base` interface rather
  than the generated model type, so the objects are reusable.
- The upstream TBB and Sundials dependencies and the stanc3 compiler.

On an unprepared tree, stanc3 is obtained first if necessary. On Unix a single
Make dependency graph builds the header and dependencies, compiles independent
service objects and the generated model as jobs become available, and links the
library. On Windows the bounded native compile pool performs the analogous
preparation and linking with clang-cl or cl. A prepared tree only needs the model-specific translation unit and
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

### Labeled results and optional ArviZ analysis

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

The DataTree is constructed directly with xarray (no ArviZ import) and named
inference groups. Stored warmup is exported by default; pass `save_warmup=False`
to omit it from an analysis tree. `log_likelihood` maps the target group variable
name to a Stan output variable name. Explicit mappings are recommended: the
modern converter does not automatically classify `log_lik` or predictions by
name. Pass `log_likelihood=True` to opt into the old `log_lik` convention.
ArviZ is an optional analysis consumer.
ArviZ 1.x does not currently implement direct `az.from_pystan(fit)` dispatch.
Keep the PyStan 2.x API for sampling and extraction, but use the explicit
DataTree conversion for current ArviZ. No monkey-patching of ArviZ is needed.
The portable result file can be read independently of PyStan and the compiler:

```python
idata.to_netcdf("fit.nc", engine="h5netcdf")
with az.from_netcdf("fit.nc", engine="h5netcdf") as restored:
    print(az.summary(restored, var_names=["mu"]))
```

The `analysis` extra includes a NetCDF backend; install `interop` for optional ArviZ tests. CI verifies the round trip of
posterior, statistics, log likelihood, predictive/observed data and warmup groups.
`fit.to_arviz()` automatically chooses a DataTree for ArviZ 1.x or
InferenceData for ArviZ 0.x. `to_inference_data()` is a compatibility alias
with warmup excluded by default. Unlike `to_datatree()`, `to_arviz()` recognizes
`log_lik` by convention (use `log_likelihood=False` to disable). Supply prior
runs explicitly with `pystan.inference_tree(posterior=fit, prior=prior_fit)`;
see `API_COMPATIBILITY.md` for predictive groups, independent approximate draws,
legacy diagnostics, numerical R dump utilities and async adapter methods.

### Selected PyStan 2 compatibility

```python
fit = model.sampling(
    data=data, chains=4, iter=2000, warmup=1000, seed=123, n_jobs=4, control={"adapt_delta": 0.9}
)
a = fit.extract(permuted=True)["mu"]
b = fit.extract(permuted=False)  # legacy columns: model columns, then lp__
c = fit["mu"]  # ordered (draw, chain, ...), usually a read-only view
d = fit.variable("mu", copy=True)  # independent writable copy
params = model.optimizing(data=data, seed=123)  # LBFGS point estimate
```

Supported compatibility calls include `StanModel`, `stan`, `stanc`, `sampling`,
`optimizing`, core `vb`, `extract`, indexing, `flatnames`, `sim`, `get_sampler_params`,
`get_logposterior`, `get_seed`, `get_stancode` and `get_adaptation_info`.
Legacy `iter` includes warmup; modern `iter_sampling` does not. Legacy `sampling`
saves warmup by default. `pars` selects complete variables for legacy extraction
and default conversion; it does not reduce native output storage. Permuted
extraction is now opt-in (`permuted=True`). The default `extract()` is the legacy
non-permuted flat array, while `extract("mu")` and `fit["mu"]` preserve the
separate draw and chain dimensions. `stan_variable()` still concatenates chains
without permutation. Permuted extraction preserves alignment across variables, but its permutation is not
bit-for-bit identical to PyStan 2. Old pickled Cython model/fit objects cannot be
loaded by this implementation. New fit pickles contain NumPy data; new model
pickles contain generated source and rebuild/load the library on restoration.
As with all Python pickles, never unpickle untrusted data.

NUTS with diagonal, unit or dense metric (adapted or not) and fixed-parameter sampling remain
available. Legacy arguments not supported raise explicit errors.
`check_hmc_diagnostics` enables post-sampling checks and `verbose` logs native
messages. The modern default is opt-in; the PyStan 2 adapter defaults to legacy
automatic checks. ESS and R-hat require an optional analysis backend. Model-name
obfuscation remains a compatibility placeholder.

For historical default extraction, use `from pystan import pystan2api as pystan`
when constructing the model. That namespace returns permuted dictionaries from
`fit.extract()` and concatenated, permuted variables from `fit[name]`. The
modern top-level API remains ordered. Both support explicit `permuted=`.

`fit.summary(diagnostics=False)` returns legacy-shaped numerical and chain
summary tables using NumPy. With the optional ArviZ Stats or compatible older
ArviZ installed, `diagnostics=True` adds mean MCSE, mean ESS and rank R-hat
(not the exact old PyStan diagnostic estimators); `diagnostics="auto"` warns
and leaves unavailable diagnostics as NaN. `fit.stansummary()`,
`fit.to_dataframe()` and `fit.get_posterior_mean()` are available. Plotting
requires a compatible optional ArviZ plotting API.

## Portable model bundles and caches

The compiler caches stanc3 output by the complete frozen source snapshot and
translator binary/options, and native libraries by generated C++, external
headers and the shared native compiler configuration. Changing input data or
sampling settings does not invalidate these caches. `library_path` exposes the
local compiled library path. The default cache remains under `PYSTAN_STAN_HOME`.

```python
model = pystan.StanModel(file="model.stan", include_paths=["includes"], build_jobs=8)
model.save("model.zip")
restored = pystan.load_model("model.zip", build_jobs=8)
```

The ZIP is a versioned **source-only** bundle, not a pickle or a relocatable
native DLL. It includes a manifest with SHA-256 checksums, pinned Stan/Math
versions, model name, package version, stanc options, the original Stan source
and frozen, rewritten copies of all static local Stan includes and user C++
headers. The original source may contain its original paths or comments; the
canonical compilation inputs do not depend on them. Local binary/PCH caches
are reused when compatible; loading on a different platform compiles from
source using the destination's toolchain. Install the matching Stan release
on the destination first. The bundle does not redistribute the compiler,
Stan/Math, data, posterior draws, or native binaries. It is not a self-contained
offline Stan installation. Only load trusted model source, especially C++.

## Inference services

The modern methods use the same compiled native model (no CSV parsing).
CmdStanPy-inspired interfaces are deliberately not drop-in copies of every
option. See the native tests for examples.

```python
mode = model.optimize(data, algorithm="LBFGS", jacobian=True, seed=42)
mode.stan_variable("mu")
mode.create_inits()  # constrained parameter mapping, excludes GQ and TP
mode.termination_code  # Stan's converged__ code, not a boolean
mode.converged

vi = model.variational(data, algorithm="fullrank", output_samples=2000, seed=42)
vi.variational_mean
vi.to_datatree()

laplace = model.laplace_sample(mode=mode, draws=2000, seed=42)
pf = model.pathfinder(data, num_paths=1, num_draws=1000, seed=42)
gq = model.generate_quantities(data, previous_fit=vi, seed=42)
```

Optimization supports LBFGS, BFGS and Newton, including Jacobian adjustment and
termination codes. By default only the final point is stored; opt in with
`save_history=True` to retain the native iteration rows. Optimizer convergence
must be checked by the caller. Stan's convergence tolerances apply to objective,
gradient and step changes, not a guaranteed absolute error in every parameter.
LBFGS and BFGS expose their tolerance settings; Newton uses Stan's own stopping rule. Native ADVI supports meanfield and fullrank and
separates the initial variational-mean row from approximate posterior draws.
`vb` exposes the core old mapping, without CSV/diagnostic paths. The ADVI
`lp__` column is a historical placeholder; `log_p__` and `log_g__` are retained,
and the placeholder is omitted from ArviZ sample statistics. Laplace uses
Stan's native approximation around an unconstrained mode (matching Jacobian
settings); the mode must be a suitable maximum with negative-definite Hessian.
Pathfinder supports single-path draws, native multi-path PSIS resampling, or
raw multipath proposals. Resampled approximate fits use a DataTree posterior
group with an `inference_method` attribute. Raw proposals instead use
`pathfinder_proposals` and `pathfinder_proposal_stats`. They are not posterior
samples. Neither representation consists of independent MCMC chains.

Generated quantities can be recalculated from existing in-memory fit or mode
objects, including with another model having matching parameter names/shapes.
This path currently calls the native constrained/unconstrained transforms per
draw. It does not import CmdStan CSVs or implement bulk native parallel GQ.

## Log density, gradients and Hessians

```python
bound = model.bind(data)
theta = bound.unconstrain_params({"mu": 0.3})
lp, grad = bound.log_density_gradient(theta, jacobian=True)
lp, grad, hess = bound.log_density_hessian(theta, jacobian=True)
params = bound.constrain_params(theta)
```

The bound model parses input data once and uses the existing native model
library; no subprocess or recompilation per evaluation. Gradients use Stan
reverse-mode AD. The dense Hessian uses central finite differences of AD
gradients (roughly two additional gradient evaluations per unconstrained
parameter), symmetrized after evaluation. It is not exact second-order AD.
`propto=False` retains normalizing terms present in the Stan program, while
`jacobian` controls the unconstraining Jacobian. These are derivatives of the
Stan model's target with respect to unconstrained parameters, not derivatives
with respect to observed data. For an interior mode, `-hess` is local precision
if positive definite. The persistent object serializes evaluations of one
instance; create independent bound models for concurrent evaluations.

`model.log_prob(params, data)` is a constrained-input convenience returning
`(log_density, gradient)` (not a pandas DataFrame). Live `StanFit` objects also
support legacy `log_prob`, `grad_log_prob`, `constrain_pars` and
`unconstrain_pars`. Fit pickles intentionally do not retain native handles;
use `model.bind(fit.data)` after reloading to evaluate derivatives.

## User-defined functions

Ordinary functions in a Stan `functions` block are compiled by stanc3. Include
files are snapshotted. An external C++ function may be declared in Stan and
implemented in a supplied header (automatically enables `--allow-undefined`):

```stan
functions { real scaled_square(real x); }
parameters { real x; }
model { target += -scaled_square(x); }
```

```cpp
#pragma once
namespace pystan_model_namespace {
template <typename T>
auto scaled_square(const T& x, std::ostream*) { return 2.0 * x * x; }
}
```

```python
model = pystan.StanModel(
    file="model.stan", user_header="functions.hpp", cpp_include_paths=["headers"]
)
model.save("custom-model.zip")
```

The header must implement Stan's generated C++ calling convention and work
with Stan Math autodiff types; do not cast autodiff arguments to doubles.
Nested static local includes are bundled; standard and pinned upstream
headers resolve from the destination installation. Macro-generated include
paths, separately linked external libraries, and arbitrary Python callbacks
in this header interface are not implemented. User C++ is trusted
native code and can execute arbitrary operations in the Python process.

### Standalone Stan functions (compatibility API)

The examples in this section use `pystan.compatibility`. The modern facade
uses the same kernels but distinguishes derivative-only and combined calls;
see [Modern Python API](modern-api.md#numerical-functions).

Use `pystan.compile_functions(code)` to compile a complete Stan `functions`
block, or `pystan.compile_functions(file="model.stan")` to compile functions
from a file. A full valid Stan program is accepted, but only its user-defined
functions are compiled. No model data, parameter instance, or sampling
services are required. Compilation uses the existing pinned stanc3 compiler,
source snapshots and content-addressed native cache.

```python
import numpy as np
import pystan.compatibility as pystan

functions = pystan.compile_functions("""
functions {
    real affine(real x, real a, real b) { return a*x+b; }
    vector center(vector x) { return x-mean(x); }
    real gaussian_lpdf(real x) { return normal_lpdf(x | 0,1); }
    real draw_rng(real mu) { return normal_rng(mu,1); }
}
""")
assert functions.affine(3, 2, 5) == 11.0
np.testing.assert_array_equal(functions.center([1, 2, 3]), [-1, 0, 1])
print(functions.gaussian_lpdf(0))
print(functions.draw_rng(0, seed=42, chain=1))
```

`model.expose_functions()` compiles an existing `StanModel`'s frozen source
snapshot, including its original Stan include files. It does not read mutable
include files again and does not bind model data. The function library is CPU-only,
including when exposing functions from an OpenCL model. Models using custom C++
headers or external callbacks are currently rejected by this method.

`StanFunctions` is a read-only mapping from names to `StanFunction` callables.
Use attribute access or indexing (`functions["center"]`), which also works for
names that collide with mapping methods. Function arguments are positional.
`functions.center.signatures` lists the exposed overloads. Python integer values
prefer integer overloads, and real values prefer real over complex overloads.
A real value may be promoted to complex with zero imaginary part; complex values
never implicitly narrow to real and nonempty real values never implicitly narrow
to integers. Empty numeric inputs are converted to the selected Stan dtype,
including a default-float `np.array([])` supplied to an integer array. Plain
empty Python lists/tuples contain no element-type evidence; if equally suitable
overloads remain, select one explicitly, e.g. `functions.f.overload("array[] int")([])`.
An explicitly typed NumPy array retains its dtype preference, and exact rank
is preferred over completing missing dimensions. When vectors, row vectors
and arrays have identical Python shapes, use `functions.f.overload("vector")(values)`.

| Stan type | Python input | Python result |
| --- | --- | --- |
| `real` | real scalar | `float` |
| `int` | signed 32-bit-range integer | `int` |
| `complex` | complex or real scalar | `complex` |
| `vector`, `row_vector` | one-dimensional array-like | float64 ndarray, shape `(N,)` |
| `matrix` | two-dimensional array-like | float64 ndarray, shape `(rows, cols)` |
| `complex_vector`, `complex_row_vector`, `complex_matrix` | corresponding complex or real array-like | complex128 ndarray |
| `array[...]` of numeric types | rectangular array-like | ndarray, array axes first, then element axes |
| `tuple(...)` | positional tuple or list, recursively typed fields | Python tuple with individually typed fields |
| `array[...] tuple(...)` | nested lists/tuples of tuple elements, or an empty numeric/object ndarray | nested lists with tuple elements |
| `void` | normal arguments | `None` |

Matrix values preserve row/column order irrespective of input memory layout.
Integers are range-checked and integer array results use int32. If an empty
argument ends in a zero-length axis and lacks trailing dimensions, fill only
those missing dimensions with zeros to match the declared rank. For example,
`[]` supplied to a matrix is `(0, 0)`, `[[], []]` is `(2, 0)`, and an explicit
`np.empty((0, 5))` keeps `(0, 5)`. Explicit shapes and all nonempty arguments
are still validated; other rank mismatches and invalid dtypes are rejected.
Empty outer arrays cannot carry child dimensions in Stan's native `std::vector`
representation; unknown child dimensions are returned as zero. Numeric arrays
must be rectangular.
Tuple fields retain their individual shapes and dtypes and do not become object
arrays. Tuple-array inputs and outputs are represented structurally, rather than
coerced to a rectangular numeric array. Complex coordinates are stored as two
binary64 words (real, imaginary) per element.
The binary transport preserves IEEE binary64 values without decimal encoding.
`copy=False` enables borrowed numerical inputs and read-only output views
where layout permits; the default returns writable copies. See the
[buffer ownership rules](function-gradients.md#borrowed-numerical-buffers).
Each call's wire payloads are limited to 1 GiB, not a hard memory cap.

Each `_rng` invocation requires an explicit unsigned 32-bit `seed`, with optional
`chain` (default 1), and initializes a fresh Stan RNG; repeated calls with the
same seed and chain on the same build repeat the random sequence. Probability
function wrappers (`_lpdf`, `_lpmf`) include normalizing constants. Stan `print`
output is returned to Python stdout after a successful call; `reject` and native
exceptions raise `RuntimeError`. Calls release the Python GIL, but calls into the
same function library are serialized. Use `threads=2` (or another positive thread
budget) for functions using Stan's internal parallel operations, such as
`reduce_sum_static`.

Current scope: functions with implicit model target/Jacobian accumulators
(`_lp`, `_jacobian`) or unrecognized concrete types are not exposed. Their
names and reasons are available in `functions.unsupported`; if no supported
wrapper remains, compilation raises an error. The [standalone derivative API](function-gradients.md)
provides `gradient`, mixed-mode `hessian`, matrix-free `hvp` and
`third_product` for scalar-real results, and `jacobian`, matrix-free `jvp` and `vjp` for differentiable real,
complex or tuple results. All use
ordered active argument selection, C-order array flattening, tuple field order,
and real/imaginary coordinate pairs for complex elements. Integer tuple fields
are passive and omitted from derivative axes. This is real-coordinate AD,
not a holomorphic derivative or a Wirtinger convention.
`StanFunction.batch` adds a leading batch dimension for numeric values and
all seven derivative methods, using memory-aware native chunks. RNG functions
support value-only batches with explicit `seed` and optional starting `chain`;
row `i` matches a single call with `chain+i`. All-shared or no-argument batches
require `batch_size`. Third products return `(value, gradient, T)` where
`T = grad_x(u.T @ H(x) @ v)` for fixed real `direction=u` and
`second_direction=v` (defaults to `u`). Neither a Hessian nor a third-order
tensor is constructed. Not all Stan operations support nested third-order AD.
`batch_workers` opts into parallel rows in one TBB arena (`threads=1`);
`chunk_bytes` and `chunk_rows` tune temporary encoded data sizes and rows per
call. Tuple arguments
are sequences of rows and scalar tuple outputs stack fieldwise. Arrays of tuples
remain nested lists per row. With mixed shared and varying inputs, shared
argument wire values are transmitted once per chunk.
Zero-row batches return correctly typed empty outputs without native evaluation;
container-valued outputs need an explicit `result_shape` when no rows exist to
establish their dimensions (see the [batch API](function-gradients.md#native-batches)).
`StanFunction.iter_batch` streams `FunctionBatchChunk` results without a
full materialized array, including all derivative methods. `StanFunctions.save`
and `pystan.load_functions` preserve frozen sources and prepared-derivative
metadata in a portable ZIP with native-cache reuse. See the
[standalone workflows](function-gradients.md#persistent-function-collections).
Non-scalar Hessian tensors are not yet exposed.
This is a separate, versioned C ABI; inference model and checkpoint formats are
unchanged. Only compile trusted code, as with `StanModel`.

## External samplers (experimental)

`nuts-rs` is an alternative sampler, not a Stan compiler. `sample_external`
accepts an adapter that can call the bound model's log density, gradient and
transforms. The adapter owns the algorithm and result type.

```python
result = model.sample_external(my_sampler_adapter, data)
# Optional alternative: pip install ".[nuts]"
result = model.sample_nutpie(data, draws=1000, tune=1000, chains=4)
```

The optional nutpie helper calls its public BridgeStan compilation API and
returns nutpie's own result. It currently accepts only a self-contained model
with default stanc flags. This does **not** make this package's private C ABI
BridgeStan-compatible or reuse its native binary. It may require a separate
compiler and Stan version, and is not included in default Windows CI. No
MinGW integration is enabled in the main build. The nutpie helper has not
been tested with real nutpie in this environment.

Other current limitations: direct native
CmdStan diagnostic file output, full reverse-AD/NUTS internal profiling, complex
and tuple output, and unsupported legacy options. Sampling uses current Stan algorithms, so results need not
match old versions at identical seeds. ArviZ remains the analysis layer.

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

CI targets Python 3.12–3.14, GCC/Clang on Linux, and installed native
clang-cl on Windows. The portable clang-cl and MSVC jobs are opt-in using the
workflow-dispatch flag or repository variable `PYSTAN_ACCEPT_MSVC_LICENSE=yes`.
An additional installed MSVC job is experimental. One Linux job builds directly
from an unprepared source tree; other jobs prepare it first. CI builds wheels
and validates the latest ArviZ conversion and NetCDF round trip. The tests include model compilation cache
reuse, shared precompiled objects and headers, simultaneous chain output, thinning, data validation,
scalar and matrix/array ordering, deterministic fixed-parameter output, native optimization/VI/Laplace/Pathfinder,
analytic density derivatives, user headers, source bundle reload and ArviZ conversion. See [VALIDATION.md](../VALIDATION.md) for what was actually executed.

Run `python benchmarks/access.py` for a synthetic NumPy access microbenchmark.
It does not measure real Stan inference or compiler speed. For comparisons, use the
same model, Stan version, seed, settings and hardware with CmdStanPy and this PoC;
measure compilation, sampler runtime, extraction and peak resident memory separately.

## Upstream references

- Stan: https://github.com/stan-dev/stan/tree/v2.40.0
- httpstan dependency-build example: https://github.com/stan-dev/httpstan/blob/main/Makefile.libraries
- Stan Math: https://github.com/stan-dev/math/tree/v5.4.0
- httpstan: https://github.com/stan-dev/httpstan
- CmdStanPy: https://github.com/stan-dev/cmdstanpy
- ArviZ / arviz-base: https://github.com/arviz-devs/arviz-base
- pybind11: https://github.com/pybind/pybind11

This branch is not affiliated with or supported by the upstream projects. The
original GPL-3.0 license is retained; the external Stan distribution and its
bundled third-party libraries retain their own licenses.

### Live sampling and progress

Stan publishes each completed saved row directly to the shared Fortran-order
array. Native release/acquire counters publish completed rows; Python copies
only published rows for callbacks, so concurrent writes cannot corrupt a batch.
`sample(progress="auto" | "console" | "notebook" | "html" | "plain")`
selects a display; `False` (default) disables it. Install `pystan[progress]` for
optional tqdm; notebook/HTML displays require a suitable IPython environment.
`progress=callback` receives a `ProgressEvent`; `on_draws=callback` receives
read-only `DrawBatch.values` with shape `(new_saved_draws, scalar_columns)`.
Callbacks run on the calling thread. `start`, `stop`, `warmup_rows`, `columns`
and `chain_id` identify the batch. Polling batches are not guaranteed to arrive
one at a time; final successful draws are always delivered. Iteration progress
counts warmup and sampling even when thinned or unsaved; Stan's interrupt is
called before a transition so an in-flight iteration is not marked complete.
`refresh=0` disables progress display, not the optional draw callback.

### Stan threading

`sample(chains=4, parallel_chains=2, threads_per_chain=4)` runs at most two
chains at once, each in a TBB task arena of concurrency four (including the
calling thread). `sampling(n_jobs=2, threads_per_chain=4)` is the legacy alias.
With automatic chain scheduling, the chain count is capped by available CPUs
divided by `threads_per_chain`. The explicit product is a nominal resource
budget, not a process-wide guarantee across other concurrent calls or BLAS.
`STAN_THREADS` is already enabled in both build systems. The Stan model must use
`reduce_sum`, `reduce_sum_static` or another supported threaded operation; the
setting does not automatically parallelize arbitrary Stan code. It does not
change process-global `STAN_NUM_THREADS`; transformed-data construction and
other inference methods are not yet covered by the per-chain setting.
Use `reduce_sum_static` where reproducible partitioning is important.

### Fast native density calls

`bound.log_prob(theta, propto=False)` evaluates the complete log density using
ordinary double arithmetic; `propto=True` uses Stan's proportional-density
helper without the reverse gradient sweep. The default retains proportional
semantics. `bound.log_density_gradient(theta, out=gradient)` writes into a
caller-owned contiguous float64 array and returns only the density. Batch
methods `log_prob_batch(points)` and `log_density_gradient_batch(points)` accept
`(points, num_params)` and avoid repeated Python calls and allocations. Batch
evaluation is serial by default. `model.bind(data, batch_workers=4)` creates
four independent native contexts with the same data and seed; the batch methods
distribute consecutive row chunks between them and return the original order.
The GIL is released inside each native chunk. Each context needs its own model
data and AD workspace; use this for sufficiently large batches, not as a
replacement for Stan `reduce_sum` threading. The current thread pool and
result concatenation have overhead. Native user functions must be thread-safe;
avoid oversubscribing models that also use within-model parallelism. `model.log_prob(params, data, gradient=False)` is
the scalar-only constrained-input shortcut (the old tuple default is retained).

### Compilation profiles and diagnostics

`StanModel(..., build_jobs="auto", build_profile="fast-build", cpu_target="portable")`
selects a memory-aware build job limit (up to eight, heuristic 4 GiB/job), and
lower model/service optimization. `balanced` selects O2; `fast-runtime` O3
(MSVC uses /O2). The default retains the existing PYSTAN_OPT_LEVEL behavior.
Explicit `build_jobs` or `PYSTAN_BUILD_JOBS` overrides the heuristic. On Unix
`cpu_target="native"` uses the compiler's native architecture; Windows selects
AVX2/FMA when supported, otherwise portable. `cpu_target="avx2"` rejects unsupported
hosts. These flags apply consistently to all model, service and PCH objects and
are part of their cache identity (native feature macros are hashed on Unix).
Portable bundles recompile for the destination CPU. `model.build_info` reports
translation, native build and total times, compiler flags, jobs and cache hits.
`native_tasks` contains elapsed compile/link command durations for newly built
artifacts (cached builds report an empty list). `native_task_seconds_by_kind`
sums those durations by artifact type; these sums are not wall time because
compile tasks overlap. Unix records PyStan Make recipes, not the individual
upstream TBB/Sundials recipes; Windows also reports dependency commands and
wall-clock preparation phases in `native_phases`.
Environment defaults: `PYSTAN_BUILD_PROFILE`, `PYSTAN_CPU_TARGET`,
`PYSTAN_DERIVATIVES`. Build flags do not enable fast-math or disable checks.

### Native curvature for supported Stan models

`StanModel(..., derivatives="second")` compiles the model, shared services and
PCH with `STAN_MODEL_FVAR_VAR`; this enables mixed forward-over-reverse AD via
Stan's model_base virtual methods. `derivatives="third"` additionally
instantiates the concrete model's log density with `fvar<fvar<var>>`. This is
opt-in, can substantially increase native compilation costs, and requires
Stan Math operations supporting the requested nested scalar type. Certain
implicit solvers, ODEs and other operations may require a lower-order build.
The OpenCL backend currently requires `derivatives="first"`. External scalar
callbacks currently support only first- and second-order builds.

`bound.derivative_order` and `bound.hessian_method` report capabilities. Exact
AD refers to differentiation of the implemented expression, not exact real
arithmetic. `method="auto"` selects the compiled capability; `"autodiff"` refuses
a first-order model, `"numerical"` explicitly uses finite differences. Third
products and metric derivatives never silently use numerical derivatives.

```python
model = StanModel(model_code=code, derivatives="third", services="lazy")
bound = model.bind(data, batch_workers=4)
lp, grad, hess = bound.log_density_hessian(theta)
lp, hv = bound.hessian_vector_product(theta, vector)
columns = bound.hessian_columns(theta, [0, 2])  # (D, 2)
block = bound.hessian_block(theta, [0, 2])  # (2, 2)
diag = bound.hessian_diagonal(theta)  # (D,)
lp, grad, t = bound.third_product(theta, u, v)  # D^3 log_density[u,v,.]
dh = bound.hessian_directional_derivative(theta, u)  # (D, D)
dh_columns = bound.hessian_directional_columns(theta, u, [0, 2])
```

Selected columns require one directional derivative each. A full diagonal
still needs D directions; no sparse/coloring speedup is implied. Third products
contract two fixed directions without constructing a Hessian or third-order
tensor. Omitting the second direction contracts the first direction twice.
All operations differentiate the unconstrained log density with the same
`propto` and `jacobian` flags (both default to True); the directions are held
constant. Portable bundles record the derivative mode and recompile if needed.

### Batched bound-model derivatives

The existing density and gradient batches accept a `(B, D)` array of positions.
Additional native batch entry points support dense Hessians, HVPs and third
products:

```python
lps, gradients, hessians = bound.log_density_hessian_batch(positions)
lps, hvps = bound.hessian_vector_product_batch(positions, u)
lps, gradients, products = bound.third_product_batch(positions, u, v)
```

`B` is the batch size and `D` the number of unconstrained coordinates. The
results have shapes `(B,)`, `(B,D)` and, for Hessians, `(B,D,D)`. For HVPs and
third products, the positions and directions can each be a shared `(D,)`
vector or a `(B,D)` matrix; at least one must be a matrix, and all matrix row
counts must agree. Empty batches and zero-coordinate models are supported.
Shared vectors are not tiled. Calls use contiguous float64 arrays; conversion
from other dtypes or strides can copy. These are materialized outputs, so
large Hessian batches can require substantial memory. The standalone
`iter_batch` API is not a bound-model streaming API.

With `batch_workers > 1` each worker has its own bound model and replicated
model data. Native batches release the GIL and retain input row order. Workers
parallelize independent positions or selected derivative columns; small jobs
can be slower with multiple workers. Do not mutate input arrays during a call.

### SoftAbs and RMHMC Hamiltonian evaluation

`SoftAbsMetric` is a dense spectral metric of the **potential** Hessian
`A = -hessian(log_density)`, not the log-density Hessian itself. If
`A = Q diag(lambda) Q.T`, then `G = Q diag(s(lambda)) Q.T` with
`s(lambda) = lambda / tanh(alpha * lambda)` and `s(0) = 1 / alpha`.
The implementation uses stable small-argument series and divided differences,
including repeated eigenvalues. The finite positive smoothing parameter
`alpha` defaults to 1.0; this is a user choice, not a tuned sampler default.
The eigenvectors and spectral values are read-only snapshots.

```python
lp, grad, metric = bound.softabs_metric(theta, alpha=2.0)  # second or third
G = metric.matrix
p = metric.sample_momentum(np.random.default_rng(42))
velocity = metric.solve(p)
logdet = metric.logdet
lp, grad, metric, dG = bound.softabs_metric_directional(theta, u, alpha=2.0)
energy, dH_dtheta, dH_dp = bound.softabs_hamiltonian(theta, p, alpha=2.0)
```

The last two methods require a third-order build. The Hamiltonian is
`-log_density + (logdet(G) + p.T @ inv(G) @ p) / 2`, omitting the constant
`D/2 * log(2*pi)`. Momentum is fixed in the position gradient. A spectral
factorization evaluates the metric-related force with at most D contracted
third derivatives, without constructing a rank-three tensor. This still uses
O(D^2) dense storage, dense eigendecompositions and D directional evaluations;
it is not a scalable sparse metric. The Hamiltonian evaluator is also used by
the experimental sampler described below.
The returned gradients include the log-determinant contribution. Numerical
checks cannot guarantee positive-definiteness in arbitrary finite-precision
reconstructions of an extremely ill-conditioned matrix. The spectral form is
used for solves and log determinants.

### Experimental SoftAbs RMHMC sampling

The opt-in sampler uses the third-order native density backend with a Python
implementation of the generalized implicit leapfrog. It is not a Stan service
and does not replace NUTS or static HMC. Compile with `derivatives="third"`.
The target is always the unconstrained Stan log density with its transform
Jacobian, up to additive constants. Use deterministic models and external
functions only.

```python
import numpy as np
import pystan.compatibility as pystan

model = pystan.StanModel(
    model_code="parameters { real x; } model { target += -0.5*square(x) - 0.1*square(square(x)); }",
    derivatives="third",
    services="lazy",
)
fit = model.sample_rmhmc(
    chains=4,
    iter_warmup=200,
    iter_sampling=400,
    initial_position=np.array([0.0]),
    step_size=0.1,
    n_steps=(3, 7),
    alpha=1.0,
    seed=42,
    batch_workers=1,
    save_warmup=True,
)
print(fit["x"].shape)  # (4, 400), chain then draw
print(fit.sample_stats["diverging"].sum())
print(fit.final_step_size)
tree = fit.to_datatree()
```

`bound.sample_rmhmc(...)` reuses a bound model. `pystan.sample_rmhmc(bound, ...)`
is the corresponding standalone function. Initial positions are unconstrained
vectors of shape `(D,)` (shared across chains) or `(chains,D)`; the default is
zero, not random initialization. Use `bound.unconstrain_params(mapping)` for
constrained starts. Invalid starting positions fail explicitly. Each chain has
an independent seeded NumPy RNG stream. `parallel_chains=1` is the default;
set `parallel_chains` to at most `chains` to run multiple independent lanes.
Each lane has its own identically seeded native data binding, metric cache,
and reusable executor for native batch operations. `batch_workers` controls
parallel third-product and curvature calculations **within** a lane. The two
worker counts multiply; for example, `parallel_chains=4, batch_workers=2`
creates eight native data contexts. NumPy/BLAS threads are not controlled by
these options; use a suitable external BLAS thread limit to avoid oversubscription.
Parallel chains and checkpoints do not support OpenCL or registered external
callbacks. C++ user-header functions must be deterministic and thread-safe.
Repeating a seed with the same model, configuration and compatible numerical
environment is deterministic; cross-platform bitwise equality is not promised.

Bound models reuse their worker threads between parallel native calls rather
than constructing a fresh executor for each derivative operation. Use
`bound.close()` to release the worker threads; the native binding remains
usable and can recreate its workers on demand. Convenience model-level RMHMC
calls release their owned pools automatically.

Each transition samples momentum from `N(0,G(q))`, chooses a state-independent
step count (a positive integer or a uniformly sampled inclusive range),
solves the generalized leapfrog equations, flips momentum, and applies the
Metropolis energy correction. The two implicit fixed-point solves check
componentwise residuals against `solver_atol + solver_rtol * max(1, abs(a),
abs(b))` (defaults 1e-10 each); `max_iterations` defaults to 50. The reverse
trajectory must recover both the original position and flipped momentum within
`reverse_atol` and `reverse_rtol` (defaults 1e-8 each, same scaling). Failed
solves, nonfinite evaluations, absolute energy errors larger than
`max_energy_error` (1000), and failed reversal checks reject the entire
transition; there are no smaller-step retries. Reversal checking roughly doubles
integration work. The exact implicit map is symmetric and symplectic, but
finite-tolerance solves and a reverse check do not prove exact reversibility,
volume preservation, or stationarity in floating point. This sampler is
experimental; validate its results against other methods before relying on them.

Warmup uses bounded dual averaging of the log step size independently for each
chain (`target_accept=0.8`, `min_step_size=1e-5`, `max_step_size=1.0`). The averaged
step is frozen after warmup. Set `adapt_step_size=False` to keep the specified
step throughout after initialization. `step_size="auto"` opts into a bounded
one-step search independently for each chain. It begins at 0.05 clipped to the
configured bounds, doubles or halves the candidate, and retains the largest
tested acceptable candidate at the bracket (acceptance probability at least
0.5 and successful forward/reverse solves). A separate reproducible probe RNG
reuses the same momentum across candidates and does not consume chain RNG
values. At most `step_search_iterations` (32 by default) probes are performed;
if no acceptable candidate is found, initialization fails explicitly. This
is not an adaptation or retry of a real sampling transition. Search works
without warmup too. `alpha` and the step-count range are not adapted. NUTS tree
building, metric adaptation and native Stan service integration remain out
of scope. A `CancellationToken` is checked between solves and updates, not
inside a long native evaluation. Dense SoftAbs costs O(D^2) storage and
eigendecompositions per active lane; this is primarily suitable for small
parameter dimensions.

#### Checkpoint and continue

```python
fit = model.sample_rmhmc(
    data,
    chains=4,
    parallel_chains=4,
    batch_workers=1,
    step_size="auto",
    seed=42,
    iter_warmup=200,
    iter_sampling=400,
    checkpoint_path="rmhmc.zip",
    checkpoint_every=25,
    max_transitions=100,  # stop at a synchronized warmup boundary
    save_warmup=True,
)
assert not fit.completed
assert fit.transitions_completed == 100

# Restore the original numerical settings, seed, tuning, positions, RNG
# states and every retained draw. Supply the same data and compiled model.
fit = model.resume_rmhmc("rmhmc.zip", data, parallel_chains=4)
assert fit.completed

# Optionally extend the total posterior draw count, without new warmup.
fit = model.resume_rmhmc("rmhmc.zip", data, iter_sampling=800, parallel_chains=2)
```

`checkpoint_every` counts transitions **per chain**, not total draws over all
chains. `max_transitions` is a limit on additional transitions per chain in
this invocation, including warmup; zero writes the initialized state without
sampling. `fit.planned_transitions` is warmup plus the total sampling schedule.
Partial results contain only completed saved warmup and posterior draws, and
may have an empty posterior. The archive is written initially and atomically
replaced only after every chain completes the next block. Failed/cancelled
blocks are not committed; resume from the last successful block. Concurrent
writers are rejected with a file lock, and new runs refuse existing paths.

The archive uses the checksummed checkpoint envelope with a typed NumPy payload
(no pickle). It includes retained history as well as positions, PCG64 RNG
states and dual-averaging accumulators. The model fingerprint, compiled binary
hash, canonical data hash, transformed-data binding seed, within-chain worker
count, parameter names and numerical environment must match on resume. This
is for trusted checkpoints, not portable inference across different builds;
checksums are integrity checks, not authentication. `model.resume_rmhmc`
restores the original binding seed and worker count automatically. With a
live binding, use `bound.resume_rmhmc(path, ...)` or
`pystan.resume_rmhmc(bound, path, ...)`. You can change `parallel_chains`,
checkpoint frequency and constrained-result materialization, or increase the
total sampling length. You cannot restart or change warmup or solver settings.
The current snapshot rewrites the full retained draw history at each checkpoint
and is subject to the 1 GiB checkpoint payload limit; it is not an append-only
streaming journal. Choose the checkpoint interval accordingly.

The `RMHMCResult` exposes unconstrained draws `(chain,draw,D)`, constrained
parameter arrays `(chain,draw,...)`, optional warmup arrays, final step sizes,
initial positions, per-chain `initial_step_sizes` and `step_search_evaluations`,
completion counters and numerical settings. `constrain=False` avoids
materializing the constrained posterior. Only parameters are transformed;
transformed parameters and generated quantities are not produced. The result
is not a `StanFit`. `to_datatree()`, `to_xarray(group=...)`, and `to_arviz()`
provide labeled analysis output, including an `rmhmc_tuning` group. Use
`to_datatree().to_netcdf(...)` for xarray storage if a suitable backend is
installed, not the existing versioned `StanFit` archive API.

Diagnostics, one element per chain and iteration:

| Field | Meaning |
| --- | --- |
| `lp`, `energy` | Retained state's log density and phase-space Hamiltonian (energy may be NaN on a failed momentum/energy calculation) |
| `acceptance_rate`, `accepted` | Metropolis acceptance probability and realized acceptance; failed numerical proposals get probability zero |
| `energy_error` | Proposed minus initial Hamiltonian, NaN if unavailable |
| `diverging`, `failure`, `failure_message` | Numerical failure flag, category and bounded message; ordinary Metropolis rejection is not a divergence |
| `step_size`, `n_steps` | Step size and intended forward step count |
| `implicit_iterations` | Total attempted fixed-point updates, including reverse checks and failed solves |
| `reverse_error` | Maximum scaled phase-space recovery error (must be <= 1 on a successful reversal; NaN if unavailable) |

For integrator development independent of Stan, call
`pystan.generalized_leapfrog(hamiltonian, q, p, step_size)`, where the callable
returns `(H, dH_dq, dH_dp)`. It accepts a signed nonzero step, optional velocity
callable, and solver tolerances; it returns `(q_next, p_next, LeapfrogInfo)` or
raises `IntegrationError`. It does not perform sampling or the reverse check
by itself.

### Bound-density benchmark and platform validation

```bash
python -m benchmarks.bound_density --profile standard --repeats 5
python -m benchmarks.bound_density --cmdstan-home /path/to/cmdstan \
    --pystan3-python /path/to/separate/venv/bin/python --output comparison.json
```

The optional external comparison uses matching synthetic nonlinear regression
models and checks every result against analytical references. CmdStan timings
include process startup and JSON/CSV transport; upstream PyStan3 timings use
its separate log-density and gradient API calls, including HTTP overhead.
These are end-to-end API timings, not pure AD-kernel or sampler comparisons.
PyStan3 requires a separate environment because both versions use the
`pystan` distribution name. The manual **Bound density and SoftAbs
validation** CI workflow selects Linux, Windows or macOS platform groups and
can optionally run the isolated external-engine comparison.

### Experimental native scalar external functions

A Stan declaration `functions { real custom(real x); }` can be implemented by
`ExternalFunction(value, gradient, hessian=None)`. The three callable objects
must be native C ABI functions with the signature `double(double)`. For example:

```python
from numba import cfunc
from pystan.compatibility import ExternalFunction, StanModel


@cfunc("float64(float64)")
def value(x):
    return -0.5 * x * x


@cfunc("float64(float64)")
def gradient(x):
    return -x


@cfunc("float64(float64)")
def hessian(x):
    return -1.0


functions = {"custom": ExternalFunction(value, gradient, hessian)}
model = StanModel(
    model_code="functions { real custom(real x); } parameters { real x; } model { target += custom(x); }",
    external_functions=functions,
    derivatives="second",
)
```

Rust can expose the same functions with `#[unsafe(no_mangle)] pub extern "C" fn`
and `rustc --crate-type cdylib`, loaded through `ctypes.CDLL`. Set each export's
`argtypes = [ctypes.c_double]` and `restype = ctypes.c_double`. Numba is not a
required dependency; neither is Rust. The generated C++ wrapper supplies the
reverse-mode gradient and mixed-mode second derivative. User-supplied derivatives
must be correct, thread-safe and pure; callbacks must not unwind or invoke Python.
This experimental interface is scalar-only and cannot be combined with a custom
C++ header. It does not automatically differentiate Numba or Rust code.
Callbacks are kept alive for the process lifetime; use a different `external_key`
for incompatible callback tables. Save/load bundles contain sources, not memory
addresses; `StanModel.load(path, external_functions=functions)` re-registers the
same named functions. Pickling models with callbacks is intentionally rejected.

`generate_quantities(previous_fit=fit)` now processes all draws in one native
bridge call, with one lock/GIL release and reused unconstrained and output
vectors. It retains the original chain-major seed generation and writes the
result in Fortran order for direct use by `StanFit`. It still evaluates all
transformed parameters and generated quantities; this is a bridge-overhead
optimization, not a change to the model's computations.

`sample(output_vars=["mu", "beta"])` stores only the requested complete model
variables plus all native sampler diagnostic columns. Selection is performed
in the native writer; unwanted columns do not occupy the draws buffer and
are never copied to live batches. An empty list retains diagnostics only.
This does **not** prevent Stan from computing omitted generated quantities;
`pars` retains its existing extraction-only meaning. Retain all constrained
parameters if you intend to run `generate_quantities` from the saved draws.

### Reproducible inference benchmark

Run `python benchmarks/inference.py --profile balanced --cpu-target native
--derivatives first --jobs auto --output balanced-native.json` (one command).
The JSON report records first, repeat and different-model compilation times and
cache flags, density and gradient throughput at identical parameter vectors,
HVP time, actual sampling time, retained leapfrog counts, draw storage and
result-access time. Run each profile on the same host and Stan distribution.
For a genuinely cold common build use a fresh Stan root; the harness never
deletes caches. The example model does not use `reduce_sum`, so increasing
threads-per-chain is not expected to accelerate its likelihood.

### Compile only the inference services you use

The default `services="nuts"` builds the common density bridge and NUTS;
other inference services compile on demand. Set `services="all"` (or
`PYSTAN_SERVICES=all`) to retain the previous eager build. To minimize the
first model build, use `StanModel(..., services="lazy")` (or set
`PYSTAN_SERVICES=lazy`). This builds the model, density/metadata functions and
parameter transforms, but no Stan inference service instantiations. The first
`sample()`, `optimize()`, `variational()`, `laplace_sample()` or `pathfinder()`
call compiles and links its own service library. `services="nuts"` preselects
NUTS at construction (use `"fixed"`, `"optimize"`, `"variational"`, `"laplace"`
or `"pathfinder"` for other services). Density calls work in every variant.

Each variant has a distinct library name and completion marker. They reuse the
same generated model object, PCH, common density object and upstream libraries.
Previously bound models and fit objects keep their original native handles;
no loaded DLL is replaced when another service is requested. Unsupported
inference entry points in a restricted library report an error rather than
silently falling back. Native external callbacks are registered in every
loaded variant. `model.build_info["service_builds"]` records additional service
loads. A complete library cache hit reports `model_cache_hit=True`,
`model_object_reused=None` (not applicable) and no native build tasks. A new
link that reuses the existing model object reports `model_cache_hit=False`
and `model_object_reused=True`.

To prepare only the density path on installation:

```console
python -m pystan install --services density --jobs 2
```

This defers service compilation, not the initial Stan dependency preparation.
If you use every inference service, eager mode can be preferable because lazy
mode may perform several links and load multiple copies of the model library.

### Optional link-time optimization (LTO)

`StanModel(..., lto=True, build_profile="fast-runtime", services="nuts")`
requests cross-translation-unit optimization of the Stan model and selected
service objects. Set `PYSTAN_LTO=1` to opt in globally. LTO is **off by default**
and does not enable fast math. The flags and linker identity participate in
model/PCH/service cache keys; ordinary and LTO model objects are never mixed.

- GCC: `-flto=1` at compile and link time.
- Clang on Linux: ThinLTO with `ld.lld` (required only when LTO is enabled).
- Apple Clang: ThinLTO with the system linker.
- MSVC: `/GL` and `/LTCG`.
- clang-cl: ThinLTO with LLVM's `lld-link.exe` rather than Microsoft `link.exe`.

The compile-job pool remains bounded, and ThinLTO/GCC LTO backend work is
limited to one job. This is intentionally conservative about linker memory.
LTO can increase total compilation time and does not guarantee faster inference.
Stan integration tests compare densities and gradients, and exercise NUTS for
an LTO build. The Python bridge itself and upstream Stan dependencies are not
rebuilt with LTO flags.

### Measure cold compilation and density throughput

From the repository root (after installing the Python package), the benchmark
can install a fresh pinned source tree without preparing any inference services:

```console
python -m benchmarks.inference --stan-home C:\stan-bench\eager --install-source --require-cold --services all --output reports/eager.json
python -m benchmarks.inference --stan-home C:\stan-bench\nuts --install-source --require-cold --services nuts --output reports/nuts.json
python -m benchmarks.inference --stan-home C:\stan-bench\lazy --install-source --require-cold --services lazy --output reports/lazy.json
python -m benchmarks.inference --stan-home C:\stan-bench\nuts-lto --install-source --require-cold --services nuts --lto --output reports/nuts-lto.json
```

Use new dedicated source directories (or POSIX paths) for genuinely cold
comparisons. `--require-cold` rejects cached translation, model and selected
common/PCH artifacts; it does not by itself prove that upstream TBB/SUNDIALS
were never prepared. The benchmark never deletes caches. Add `--skip-sampling`
for pure density use cases, or `--profile fast-runtime --cpu-target native`
to compare native hardware tuning separately. Use the same settings, data,
compiler and hardware when comparing LTO on/off.

The report distinguishes the first build, a repeated identical model, a
second distinct model reusing common objects, first sampling (including any
lazy service build), and subsequent sampling. `build_info` records the stanc
cache and command timing, native command timing, lock wait, cache setup,
and common/model-object reuse based on before/after artifact metadata. The
first lazy inference also reports its own full build/load duration. A changed
compiler configuration between construction and a lazy build is rejected
rather than silently switching the model implementation.

Density operations are warmed once and measured repeatedly (default three
repetitions); the report includes all timings and median throughput, along
with independent analytical checks of the Gaussian regression density,
gradient and HVP. The optional GitHub Actions **Stan performance benchmarks** workflow now uses
`benchmarks.paired` to compare variants on the *same* runner. Each comparison
uses separate fresh source trees, installs source once, and records the first
uncached build, repeated cache load, later models sharing common artifacts,
and newly executed compile/link tasks. Runtime repetitions use identical data
and parameter vectors, randomized interleaved profile order, and a minimum
one-second timing interval (seven repeats by default). Full sampling runs
have fixed iteration budgets and matched seeds; three timed runs per profile
report elapsed time, divergences and retained leapfrog counts. These are not
ESS benchmarks. A short sample can still be noisy. Analytical checks run before
performance measurements, including exact vs finite-difference HVP and Hessian
comparisons when supported.

| Comparison | Variants | Default workload |
| --- | --- | --- |
| `services` | NUTS, eager, lazy | Small matrix regression |
| `simd` | Portable, native | Scalar, vector, matrix regression |
| `lto` | Native without/with LTO | Scalar, vector, matrix regression |
| `profile` | Default, fast-runtime (native) | Scalar, vector, matrix regression |
| `derivatives` | First/second order; numerical/exact on second-order model | Matrix regression |
| `jobs` | Two, auto | Small matrix regression |
| `threading` | 1, 2, 4 threads per chain within CPU budget | Threaded `reduce_sum` regression |
| `batch` | 1, 2, 4 independent density contexts within CPU budget | Matrix regression |

Small = 1,000 observations / 10 parameters, medium = 10,000 / 50, large =
100,000 / 200. Small and medium are default except for the build-focused
services/jobs comparisons (small). Large is opt-in because multiple native
model data copies, JSON serialization and autodiff can consume considerable
RAM. Full Hessian timings are limited to dimensions <= 50. The `threading`
comparison measures sampling only, not density calls whose thread budgets are
not controlled by `threads_per_chain`. `batch` measures native batch calls and
binding overhead, not sampling. All configured cases must pass independent
analytic checks; output includes per-repetition timings and paired ratios,
not speedup claims across different hosts.

Manual dispatch requires the workflow on the repository's default branch.
Before merging, push the current commit to a new benchmark branch. For example,
run only SIMD on Windows:

```console
git push origin HEAD:refs/heads/benchmark/windows/simd/run-01
```

Other comparison names work the same way, e.g. `benchmark/linux/derivatives/run-01`.
Hosted macOS benchmark dispatch is temporarily disabled. To launch all eight comparisons, omit
the comparison name: `git push origin HEAD:refs/heads/benchmark/windows/run-01`.
Every comparison runs on its own runner, but variants inside it share that runner.
These commands do not change your local branch. Normal CI also runs on these
pushes. Windows push-triggered runs use official clang-cl; manual dispatch
retains runner and compiler selection. The reports are checkpointed and uploaded
even if a later case fails. Hosted runners can still have variable CPU load,
so repeat important comparisons locally.

Local Windows CMD examples (use a **new** workspace each time):

```console
python -m benchmarks.paired --comparison simd --workspace C:\stan-bench\simd-01 --output reports/simd.json
python -m benchmarks.paired --comparison derivatives --workspace C:\stan-bench\hvp-01 --output reports/hvp.json
python -m benchmarks.paired --comparison batch --workspace C:\stan-bench\batch-01 --output reports/batch.json --points 256
python -m benchmarks.paired --comparison threading --workspace C:\stan-bench\threads-01 --output reports/threads.json --sizes small medium large
```

The harness never deletes existing caches or workspaces. Supply `--stan-source`
to copy an existing pristine source-only Stan tree instead of downloading it;
upstream artifact state is then not independently verified. Source installation
and copy time are reported separately from model build time. Windows may also
download its TBB binaries during the first common build, reported as a separate
phase. The old `benchmarks.inference` single-configuration harness is still
available for the generated-quantity, storage and result-access benchmarks.

### Native curvature batches

The data-bound model also accepts a matrix of directions at one unconstrained
position. With `batch_workers=1` a single native call handles the whole batch;
with more workers, independent bound-model contexts handle disjoint chunks.

```python
bound = model.bind(data, seed=123, batch_workers=2)
# directions.shape == (number_of_directions, bound.num_params)
lps, products = bound.hessian_vector_products(theta, directions, method="autodiff")
# products[i] == H(theta) @ directions[i]
```

The selected-column, principal-block and diagonal methods now batch their
basis directions in the C++ bridge. Diagonal and block calls do not construct a
full Hessian or dense identity matrix. An exact full Hessian uses parallel
columns when explicitly binding multiple contexts. Numerical full Hessians
retain the original coordinate-specific, symmetrized finite-difference path.
A single HVP still uses a single context. This changes neither the Stan
sampler nor the derivative-method default. The model-library ABI is unchanged,
but reinstall PyStan to rebuild its Python extension.

Use a single context for cheap evaluations; multiple workers replicate model
data, transformed data and autodiff workspaces. Avoid oversubscription with
other simultaneous inference or threaded Stan calculations. Batched directions
reuse the lock and Python/C++ boundary, not the underlying AD tape.

### Experimental curvature comparison (opt-in)

The `curvature` comparison examines why nested AD can be expensive in
matrix-heavy models. It is not part of the default `all` benchmark matrix.
It compares three explicitly defined models with the same target:

- `original`: fixed-unit-scale Gaussian regression, using Stan's built-in
  likelihood operations.
- `compressed`: thin QR in transformed data, retaining the original beta
  coordinates, prior and full normalizing constants. Only the smaller
  likelihood is evaluated repeatedly.
- `analytic`: an experimental templated C++ user header that evaluates the
  likelihood, gradient and directional second derivative using Eigen double
  operations and Stan's `precomputed_gradients` interface. It supports the
  specific fixed-scale likelihood, not arbitrary Stan functions or third
  derivatives.

Each variant also has a nonlinear case with a quartic penalty to test
position-dependent curvature. The report checks density, gradient, HVP,
Hessian, diagonal, block and selected columns against independent formulas
before measuring speed. It compares scalar, batched and parallel directional
calls, and exact versus numerical derivatives. There is no automatic model
rewrite or automatic approximation in this experiment.

```console
git push origin HEAD:refs/heads/benchmark/windows/curvature/run-01
```

Or run locally in a fresh workspace:

```console
python -m benchmarks.paired --comparison curvature --workspace C:\stan-bench\curvature-01 --output reports/curvature.json
```

See [the paired Windows benchmark analysis](../benchmarks/paired-windows-2026-12-08.md)
for the measured baseline, the mathematical derivations and the limits of
these experiments. The specialized Stan models and user header must pass
real-Stan CI before their performance or correctness is considered confirmed.


## Sampling cost, output selection and initialization

This update uses Stan's existing Euclidean NUTS services. The default remains
`diag_e`, with adaptation when warmup is positive, all output blocks enabled,
and profiling and approximate initialization disabled. No model rewrite or
new runtime dependency is needed. Native ABI 10 invalidates older plugins.

### Measure sampling before optimizing

```python
fit = model.sample(data, chains=4, iter_warmup=500, iter_sampling=1000, profile=True)
print(fit.sampling_profile)
```

The report contains Python wall time (including any lazy builds), metadata
construction time, and per-chain native construction, service, initialization,
warmup, sampling, output generation, output storage and forward log-density
call time/count. Phase boundaries are taken at Stan's iteration-start
callbacks. Initialization includes sampler setup and the initial step-size
search; warmup includes adaptation shutdown. These are elapsed times, not
exclusive CPU times: parallel chains overlap, and output and forward times
are included in the service time. Forward time excludes the reverse-mode
sweep; it is not the full gradient time. Profiling adds clocks to native calls,
so use unprofiled sampling as the timing baseline when quantifying overhead.

### Skip computation of optional output blocks

```python
fit = model.sample(data, save_transformed=False, save_generated=False)
gq = model.generate_quantities(previous_fit=fit, seed=201)
```

The flags reach the native model `write_array` interface; unlike `output_vars`,
which filters storage, `save_generated=False` avoids executing the generated
quantities block during saved transitions. `save_transformed=False` omits
transformed parameters from output, but does not remove computations needed by
the target or retained generated quantities. Parameter transforms needed for
returned draws are still performed. A later generated-quantity call requires
all constrained model parameters to have been retained. It uses a new RNG
stream; it does not recreate exactly the omitted random values. Skipping
randomized generated quantities may change the sampling trajectory at the
same seed because Stan can share RNG consumption across output and sampling.

### Choose and reuse a metric

```python
from pystan.compatibility import SamplingTuning

fit = model.sample(data, metric="dense_e", chains=4)
print(fit.inverse_metric.shape, fit.step_size.shape)
fit.tuning.save("tuning.json")
restored = SamplingTuning.load("tuning.json")
fit2 = model.sample(
    data, chains=4, tuning=restored, inits=fit.last_position, seed=202, iter_warmup=200
)
```

`unit_e`, `diag_e`, and `dense_e` compile the corresponding existing Stan
service. Unit and dense services are built lazily; default NUTS compilation
still only builds diagonal NUTS. Use `services="all"` to prebuild them all.
`inverse_metric=` accepts a shared or per-chain positive diagonal vector or
symmetric positive definite matrix in **unconstrained** Stan coordinate order.
For dense and diagonal NUTS, the inverse mass matrix is typically an estimate
of the posterior covariance, not its inverse. `step_size=` accepts a scalar
or a vector in chain order. These settings initialize adaptation when it is
engaged. Stan's step-size search and adaptation may replace them. With no
adaptation they are fixed (except for explicit step-size jitter).

Tuning is captured from the full-precision structured writer, not rounded
console output. Records include exact coordinate and chain IDs and a source
fingerprint; different data produces a warning. A tuning record is not a
sampler checkpoint or RNG state. `last_position` contains the last **saved**
constrained values, not necessarily the last internal state when thinning.
Use independent seeds for new runs and retain warmup unless the previous
metric, initial values and diagnostics justify skipping it. With stochastic
transformed data or changed external callbacks, matching source/data hashes
do not guarantee an identical target. Diagnostics remain necessary.

### Optional approximation-based initialization

```python
fit = model.sample(
    data,
    metric="dense_e",
    initialization="hessian",
    initialization_options={"hessian_method": "auto", "max_dimension": 256},
    iter_warmup=500,
)
# Or use single-path Pathfinder to initialize positions and metric:
fit = model.sample(
    data,
    metric="dense_e",
    initialization="pathfinder",
    initialization_options={"service_kwargs": {"num_draws": 200}},
)
print(fit.initialization_info)
```

Hessian initialization optimizes the Jacobian-adjusted log density, then
uses a regularized inverse of the negative Hessian for dense covariance,
or reciprocal regularized diagonal curvature for a diagonal approximation.
If eigenvalues are nonpositive or too small, they are floored relative to
the largest absolute curvature (with scale at least one). The mode is
jittered independently for each chain; invalid positions lead to reduced
jitter or a reported failure, not silently invalid initial values.
Pathfinder selects finite draws without replacement and regularizes their
sample covariance. Unit metric initialization only supplies positions.
Both require positive warmup and engaged adaptation, and cannot be combined
with explicit `inits`, `tuning` or `inverse_metric`. Default dimension limit
256 is intentionally conservative for non-unit initialization. The mode or
single-path approximation may be poor, especially for multimodal or highly
non-Gaussian targets. The approximation seed differs from the sampling seed;
with randomized transformed data, the approximation can target a different
conditional model. Positions are checked against the actual sampling model.
Neither option automatically reduces warmup or claims a speedup.

### Sampling benchmark

```sh
python -m pip install -e ".[analysis,interop]"
python -m benchmarks.sampling --output sampling.json
```

Alternatively pass `--stan-home` to use an existing prepared Stan tree. The
benchmark runs the same correlated Gaussian model for every variant, including
an expensive deterministic generated-quantity block. It records an initial
round including deferred compilation, then interleaves repeated prepared
runs on the same host with matched seeds. Shorter warmup is compared against
a dense-metric control with the same warmup length. It includes the cost of the tuning
pilot separately, approximation cost, native profiling, divergence counts,
leapfrog counts, result bytes, and optional bulk/tail ESS per wall second and
R-hat. Initial preparation and the next profiling round include instrumentation;
subsequent timed runs disable it. Inference quality
and tuning reuse must be evaluated alongside runtime. Launch this separately
on GitHub without merging into the default branch:

```sh
git push origin HEAD:refs/heads/benchmark/windows/sampling/run-01
```

The corresponding artifact is `paired-Windows-sampling.zip`. Actual real-Stan
performance remains to be measured with this revision.


## Method-specific results and persistence

The common result API is deliberately independent of ArviZ. `StanMCMC`,
`StanFixedParam`, `StanVariational`, `StanLaplace`, `StanPathfinder`, and
`StanGeneratedQuantities` are distinct draw-result classes that retain the
legacy `StanFit` interface. `StanOptimization` represents a single optimized
point. All are available from `pystan` and `pystan.results`.

```python
fit = model.mcmc(
    data=data,
    chains=4,
    warmup=1000,
    draws=2000,
    coords={"element": ["Fe", "Cu"]},
    dims={"beta": ["element"]},
    save_warmup=True,
    progress="rich",
)
fit.variable("beta")  # (draw, chain, ...) read-only where possible
fit.to_dict()  # structured variables, no permutation
fit.to_numpy()  # scalar column buffer, including native diagnostics
fit.to_pandas()  # chain-major scalar table
fit.to_xarray()  # primary Dataset (chain, draw, ...)
fit.to_datatree()  # complete labeled analysis tree
fit.metadata  # inference/build provenance and settings
fit.diagnostics  # retained native diagnostics
fit.profile  # timings if available
```

`mcmc` aliases `sample`; `vi` aliases `variational`. The short `warmup`,
`draws` names on the aliases cannot be combined with their long spellings.
`set_labels(coords=..., dims=...)` and `set_groups(...)` retain explicit
labels and analysis grouping selections for future exports and saved fits.
Groups such as `posterior_predictive`, `log_likelihood`, `observed_data` and
`constant_data` are opt-in. Coordinates for chain/draw/sample are owned by the
inference result. Labeled export rejects conflicting variable/dimension names;
use explicit `dims` to resolve these. DataTree exports include all saved warmup
by default. Use legacy `draws_xr()` if a chain/draw layout is needed for an
approximation; the modern ADVI, Laplace and Pathfinder outputs have a `sample`
dimension. Optimization has no artificial sampling axes. Fixed-parameter
output uses `fixed_param`, not `posterior`, because it need not represent a
posterior or prior. Generated-quantity results retain the source's sampling
axes in their `generated_quantities` group.

```python
opt = model.optimize(data, threads=2, progress="rich", save_history=True)
opt.to_xarray()  # optimum, no chain/draw dimensions
opt.to_datatree()  # optimum, optimization_stats, optimization_history
opt.history.lp__.plot()  # native log objective at saved optimizer states
opt.history_array  # (saved states, native scalar columns), NumPy float64
opt.history_columns  # column names, in native order
vi = model.vi(data, draws=2000, threads=2, progress="rich", eval_elbo=10)
vi.to_xarray()  # approximate samples, not Markov chains
vi.to_datatree()  # includes variational_center and variational_history
vi.history.elbo.plot()  # actual evaluation iteration coordinates
vi.history_array  # (ELBO evaluations, 3): iteration, elapsed_seconds, elbo
```

The reported ADVI center is not necessarily the constrained posterior mean.
ArviZ statistical diagnostics such as R-hat must not be interpreted as MCMC
diagnostics for these approximate samples. Cooperative in-process native
sessions are described below, along with independent restarts and live histories.
Serializable native checkpoints and arbitrary extension of an inference budget
remain separate work.

### Native inference histories

LBFGS, BFGS and Newton use Stan's `save_iterations` service option when
`save_history=True`. `optimization_history` contains the initial state, each
emitted optimizer state, the objective (`lp__`), the raw termination code
(`converged__`), and the native constrained parameters, transformed parameters
and generated quantities. The final row is the returned optimum, not an extra
posterior draw. By default the in-memory history grows as rows arrive;
`history_path` instead reserves a memory-mapped array for the maximum
iteration count. Capture is opt-in: evaluating transformed
parameters and generated quantities on intermediate states costs time and memory,
may fail for some models, and consumes the output RNG. In particular stochastic
generated quantities at the final point can differ from a final-only run even
when the optimum is the same. `history_size` still means the L-BFGS memory
parameter, not the number of retained output rows.

ADVI (`meanfield` and `fullrank`) retains its native diagnostic rows by default;
use `save_history=False` to discard them. `variational_history` has the actual
iteration coordinate, elapsed seconds and ELBO. Only iterations evaluated by
Stan at the requested `eval_elbo` interval are present, including an empty
history if none was evaluated. This records neither adaptation-phase ELBOs nor
all variational parameters or stochastic-gradient states. These histories are
not parsed from the logger and do not require ArviZ. `history` is an optional
xarray Dataset; `history_array` and `history_columns` need only NumPy. Both
`history` and `history_array` return `None` when capture was disabled. MCMC
warmup and sampling retain their existing separate groups.

```python
pf = model.pathfinder(data, save_history=True)
pf.history  # numerical records from the native structured writer
pf.history.center.plot()
laplace = model.laplace_sample(data, mode=opt, jacobian=opt.jacobian, save_history=True)
laplace.laplace_diagnostics  # mode, gradient, Hessian, lp_mode
```

Pathfinder captures the emitted iteration, L-BFGS memory size, success flags,
log determinant, full-approximation flag, unconstrained positions, native gradients,
centers and alpha vectors. Missing fields are NaN; coordinate ordering is native.
ELBO, variable-sized internal matrices and free-form messages are not retained
in this numerical history. Laplace stores the already computed unconstrained mode,
log density, gradient and dense Hessian without recomputing derivatives; capture
is opt-in and costs O(d^2) additional storage. Neither history is a checkpoint.

Pass `on_history=callback` to optimize, vi, pathfinder or laplace_sample
to receive complete, immutable numerical batches on the calling thread. This automatically enables
capture; `start` and `stop` are row offsets, not iteration numbers. The final
batch is delivered before returning the fit. Do not retain every copied batch
unless needed, since the complete history is already stored in the result.

### Saving and loading

Install only the optional dependencies you need:

```sh
python -m pip install -e ".[xarray,netcdf,zarr,pandas]"
```

```python
import pystan.compatibility as pystan

model.save("model.zip")  # trusted portable source bundle
restored_model = pystan.load_model("model.zip")
fit.to_netcdf("fit.nc")  # grouped NetCDF4 via h5netcdf
fit.to_zarr("fit-v2.zarr", zarr_format=2)
fit.to_zarr("fit-v3.zarr", zarr_format=3)
restored = pystan.load_fit("fit.nc")
restored = pystan.load_fit("fit-v3.zarr")
```

`save` selects NetCDF or Zarr by suffix. The model ZIP now retains its build
profile, CPU target, service mode and LTO option alongside the existing
source/includes and derivative settings. Override host-specific settings when
loading on a different machine. Native function pointers still need registration.

A result archive contains both ordinary labeled analysis groups and a private
`pystan_archive` group with the complete original float64 scalar-column buffer
and a versioned UTF-8 metadata manifest. This guarantees reconstruction of
hidden legacy-selected variables, native diagnostic columns, parameter ordering,
coordinates, messages, tuning, numerical histories and metadata without pickles or a compiled model.
The archive schema is now 4; schema-1, schema-2 and schema-3 result archives remain readable.
**Storage trade-off:** the archive duplicates model draw values in the analysis
and native groups, so it can require roughly twice the uncompressed draw storage.
For analysis-only output, use `fit.to_datatree().to_netcdf(...)` or
`.to_zarr(...)` directly; such files do not reconstruct a PyStan result class.
Editing the labeled groups in a result archive does not alter its canonical
native buffer. Archived models/fits are separate objects, not a native RNG or
optimizer checkpoint. `load_fit` eagerly loads the native buffer; it does not
execute model source. Unsupported metadata types are rejected, not pickled.
Results do not contain registered external callback addresses. Overwriting is
opt-in, and output is staged on the destination filesystem before replacement.
NetCDF/Zarr storage backends are optional. Zarr v2 and v3 are written using a
compatible Zarr 3 Python library, with non-consolidated metadata.

### Independent optimization and ADVI restarts

```python
runs = model.optimize_restarts(
    data,
    runs=4,
    parallel_runs=2,
    threads=1,
    seed=42,
    save_history=True,
)
print(runs.seeds, runs.scores)
best = runs.best  # largest finite objective among converged runs only

vi_runs = model.vi_restarts(
    data,
    runs=4,
    parallel_runs=2,
    seed=42,
    algorithm="fullrank",
    draws=1000,
)
print(vi_runs.scores)  # final recorded (noisy) ELBO estimates; not a model ranking
vi_runs[1].history
vi_runs.to_datatree()
vi_runs.save("vi-restarts.zarr")
restored = pystan.load_fit("vi-restarts.zarr")
```

Run IDs are one-based. Distinct seeds are derived from the base seed before
scheduling; changing `parallel_runs` does not change seed assignment. `inits`
accepts a shared initialization, a list per run or a callable resolved on the
calling thread. `threads` is the native budget per run. Optional `progress`
and `on_history` callbacks are delivered on the calling thread, with `run_id`
identifying the restart. A shared `CancellationToken` requests cancellation
of all active runs; errors stop the collection without returning an incomplete
fit. Each run remains a separate result, not a pooled posterior or MCMC chain.
The collection archive retains each native result and its history. Do not run
stateful external functions concurrently unless they are thread-safe. Random
transformed data can change the target between seeds; objective comparisons
require an identical target and settings.

### Progress in JupyterLab and terminals

```sh
python -m pip install -e ".[rich,notebook]"
```

- `progress="rich"`: Rich terminal display; automatically chooses a single
  updating HTML display in an IPython/Jupyter kernel.
- `progress="rich-notebook"`: explicitly use Rich-rendered HTML with one
  IPython display ID; no ipywidgets frontend is needed for this mode.
- `progress="rich-widget"`: use Rich Live's native ipywidgets Output widget
  with explicit refreshes. The notebook and widget manager must be installed.
- `progress="notebook"`: tqdm's widget renderer; `"auto"`, `"tqdm"`,
  `"console"`, `"html"`, `"plain"`, `"logging"`, a callback, and `False`
  are also supported.

Native workers never call the Python display functions. The caller polls
native counters, reads only complete published rows and refreshes the display.
The MCMC metrics `last_saved_acceptance`, `last_saved_leapfrog` and
`saved_divergences` refer **only to saved rows**, including stored warmup; these
are not all-iteration or posterior-only diagnostics when thinning is active.
Non-MCMC services support a `threads` budget and indeterminate progress with
native interrupt counts and saved row counts; they do not expose reliable
optimizer iteration percentages. Optimization and ADVI history metrics and
optional live traces are available through the history API. ADVI's saved row count
includes the reported variational center. The synchronous Rich and tqdm
renderers are monitors, not interactive sampler controls. The HTML renderer
is tested using real Jupyter kernel display
messages; actual notebook frontend rendering and the optional widget frontend
remain separate validation tasks.

### Cooperative native sessions

The private plugin ABI is now **13**; rebuild the extension and model libraries.
`session()` keeps one live native service in the same process, suspending it
at a cooperative callback without discarding its C++ state or RNG. Always use
it as a context manager.

```python
with model.session(
    data, method="sample", chains=1, iter_warmup=500, iter_sampling=1000, save_warmup=True, seed=42
) as run:
    run.advance(100)
    print(run.status)
    run.advance(100)
    fit = run.finish()
```

A boundary is the beginning of a transition (including warmup) or optimizer
iteration; for ADVI it is the end of an ELBO evaluation. ADVI may complete
without pausing if no ELBO callback is reached. The counter counts permitted
boundaries, not saved draws: thinning and unsaved warmup reduce published rows.
Optimizer/ADVI sessions enable history capture; compare against an uninterrupted
run with identical settings, including history capture and RNG seed. ADVI elapsed
time includes pauses. The first implementation supports one sampling chain,
without approximate initialization. Its native budget and adaptation schedule
are fixed on entry. `finish()` releases all remaining boundaries; `cancel()`
requests a cooperative stop, and leaving the context joins the native worker.
A session does not provide a serializable RNG/adaptation checkpoint, a new
iteration budget, or continuation after the worker exits. Partial output can
lag behind the suspension counter until the polling loop publishes it.

### Transactional explicit inference runs

`model.checkpoint_run(directory, data, method="sample", **options)` creates a
`pystan.CheckpointRun`; `model.resume_run(directory)` restores the latest
committed generation. Unlike `session()`, it owns the explicit native algorithm
and can be reopened after process exit. Its `advance`, `warmup`, and `adapt`
methods checkpoint each complete block; `submit` provides asynchronous access,
`pause` stops between commits, and `recover` rolls back a failed block. All
committed sampling output can be retrieved as a single `StanMCMC` using `fit()`.
`snapshot()` returns the status and detached state at one committed boundary.
`posterior_tail(column, max_points=250)` reads only the needed recent committed
posterior blocks and returns one-based scalar points per chain ID;
`export_checkpoint(destination)` copies the latest native state without
historical draws or overwriting an existing file. Opt-in `retention=CheckpointRetention(...)`
keeps the newest states and optional anchors; `compact(policy)` retires native
states once, while `set_retention(policy)` persists the rolling policy. Sampling
draw archives and commit records are retained. `retained_checkpoints`, `state_at()`,
`storage()`, and `verify()` inspect the compacted journal. A retired native state
cannot be recovered; the latest state is always retained. Journals written without
retention remain readable; older PyStan versions cannot reopen a pruned journal.
New sampling journals accept `compact_draws=True` to deduplicate checksummed
immutable draw metadata in shared manifests (schemas 10 and 11);
`storage().shared_manifest_bytes` measures these files. Substep jobs accept
`checkpoint_interval` (positive seconds) to group partial calls until the target
time, pause or a completed algorithm boundary. This is not a hard deadline.
Time-grouped jobs use the optional native driver when both rebuilt binaries
support it; `native_batch=False` selects Python grouping instead. Explicit
sessions expose `cursor` (`ContinuationCursor`) for scalar progress without
array export. Collections return cursors in task order; `CheckpointRun.cursor`
reports only the latest committed scalar state, including on older journals.
See [Reducing journal overhead](workflows.md#reducing-journal-overhead).
`on_progress` accepts a callback on construction, resume, or an individual job;
`CheckpointEvent` publishes each committed generation's per-task `ProgressEvent`
objects and `CheckpointTrace` batches. `iter_diagnostics()`, `diagnostics_at()` and
`diagnostic_tail()` read committed scalar traces. Sampler traces reuse existing
native draw diagnostics; non-sampling traces record one observation per block by
default or each completed step with `trace_steps=True`. Their separate, checksummed
archives survive native-state compaction. `CheckpointTrace.to_xarray()` exposes
labeled observations. New non-sampling journal commits use schema 2; schema-1
journals remain readable, but retired old snapshots cannot be reconstructed.
Optional `native_trace_limit` records internal scalar `EvaluationTrace` batches
with `EvaluationKind` event codes. Read them through `iter_evaluations()`,
`evaluations_at()` or `CheckpointEvent.evaluations`; convert batches using
`to_xarray()`. Explicit sessions expose `advance_traced()` and, where
applicable, `warmup_traced()` or `adapt_traced()`. Native-event blocks use
journal schema 3. The trace entry points require rebuilt native extensions
and model binaries; the ABI number and standalone checkpoint format are
unchanged. Internal observation batches are not themselves resumable state.
For static HMC and NUTS (including adaptive warmup), `SamplerSession.advance_leapfrogs(n)`
and `advance_leapfrogs_traced(n)` suspend between full leapfrogs without
publishing a draw. `SamplerState.leapfrogs_completed`, `trajectory_in_flight`
and `trajectory_ready` distinguish an unfinished trajectory from the last
completed transition. `save()` persists the in-flight state; ordinary
`warmup()` or `advance()` finalizes it, including any pending adaptation.
`CheckpointRun.advance_leapfrogs()` commits a partial state, and
`warmup(..., leapfrog_block_size=k)`, `advance(..., leapfrog_block_size=k)` or
`submit(..., leapfrog_block_size=k)` commit automatically. Each finished draw is committed separately in this mode.
Partial commits use journal schema 4 for one chain or schema 6 for a
`SamplerCollection`, which advances each unfinished chain and waits for
synchronized draw publication. Rebuild model binaries. See [Resumable static
HMC leapfrogs](workflows.md#resumable-static-hmc-leapfrogs) and [Resumable
NUTS trees and synchronized chains](workflows.md#resumable-nuts-trees-and-synchronized-chains).
For explicit meanfield/fullrank ADVI, `VariationalSession.advance_evaluations(n)`
and `advance_evaluations_traced(n)` execute up to `n` Monte Carlo attempts of
one main-phase or deferred eta-search update, including dropped evaluations.
`VariationalState.update_in_flight`, `evaluation_phase`, `evaluations_completed`,
`evaluations_dropped`, and `evaluation_attempts` report the partial cursor;
`mean`, `scale`, ELBO and iteration report the last completed update. Save and
restore the partial state with the same model binary. Ordinary `advance()` or
`adapt()` completes that update and includes it in the requested step budget.
`CheckpointRun.advance_evaluations()` and `evaluation_block_size` on
`advance()`, `adapt()`, `submit()`, and the persistent notebook support
schema-5 partial commits. Rebuild both the bridge and model binaries for the
optional ABI-22 entry point. See [Resumable ADVI Monte Carlo evaluations](workflows.md#resumable-advi-monte-carlo-evaluations).

`OptimizerSession` (BFGS/LBFGS) and `PathfinderSession` (single path) expose
`advance_evaluations(n)` and `advance_evaluations_traced(n)` for partial
line-search trials and Pathfinder proposal evaluations. Use the same
`evaluation_block_size` journal/notebook option to publish schema-7 partial
generations. `update_in_flight` and `evaluation_attempts` expose the cursor,
with `search_number` for optimization and `evaluation_phase` and
`proposals_evaluated` for Pathfinder. See [Resumable Wolfe line searches and
Pathfinder proposals](workflows.md#resumable-wolfe-line-searches-and-pathfinder-proposals).

See [Internal native evaluation events](workflows.md#internal-native-evaluation-events)
and [Persistent explicit inference runs](workflows.md#persistent-explicit-inference-runs)
for the full lifecycle, persistence contract, and limitations.

### Disk-backed draw buffers and partial output

```python
fit = model.sample(data, chains=4, iter_sampling=10000, draws_path="draws.npy")

with model.session(
    data, iter_sampling=10000, save_warmup=True, draws_path="partial.npy", batch_directory="batches"
) as run:
    if run.status.state == "paused":
        run.advance(100)
    run.cancel()

for batch in pystan.read_batches("batches"):
    print(batch.start, batch.stop, batch.values.shape)
```

The `.npy` buffer has the native shape/order and float64 dtype. It is not a
self-contained saved fit; use NetCDF/Zarr for fit metadata and round trips.
An accompanying `.incomplete` marker is removed only after successful output
completion and flush. Never interpret a marked buffer as a complete fit.
Paths and journal directories must be new; nothing is overwritten. Journal
files contain completed published batches, and are committed by rename. This
is not an fsync-based durable transaction log. Journals can be read after a
cancelled run but cannot resume a native algorithm. Native histories default
to memory; `history_path` uses a separate float64 `.npy` memory map and
valid-row sidecar. Memory-mapped pages, metadata, analysis operations and
batch copies can still consume RAM. `BatchJournal` can also be used as an
ordinary `on_draws` or `on_history` callback outside a session. The structured
partial reader and lazy fit archive reader are described in [Workflows](workflows.md).

### Sampling CSV interchange

```python
paths = fit.to_csv("chains", inc_warmup=True)
imported = pystan.load_csv(paths)
imported.to_datatree()
```

The adapter reads complete NUTS, static HMC and fixed-parameter CmdStan-style CSV chains.
It preserves chain IDs, saved warmup, thinning, scalar column order, array
shapes, float64 values, source versions and adaptation comments. Export writes
one file per chain at full precision; it does not invent timing logs. CSV lacks unconstrained coordinate order and complete parameter-block metadata,
so a CSV-imported fit has no compiled model or reusable `SamplingTuning`.
Import may also take a file, directory or glob. If the file does not identify
the parameter block, supply `parameter_names=[...]` explicitly before using
it as an initialization source.

The supported numerical CSV schemas also cover optimization (including saved
iterations), ADVI (center row and draws), Laplace, single-path and multipath
Pathfinder (resampled or raw) and generated quantities. An optimizer CSV with no termination
code has `converged is None`. Independent approximation runs are imported
separately, not combined as MCMC chains. Legacy `sample_file` writes after
inference, with `_CHAIN_ID` inserted before the extension for multiple chains;
existing files are never overwritten. Raw diagnostic files, appending and arbitrary
CmdStan CSV variants are not supported. CSV is not
a lossless fit archive: use NetCDF/Zarr for full histories, labels, tuning and
provenance. Actual CmdStanPy NUTS interchange is covered by the opt-in independent CI tests; other method-specific interchange remains unverified.

### Selected PyStan 3-style interface

```python
from pystan.compatibility import pystan3api as stan

posterior = stan.build(model_code, data=data, random_seed=42)
fit = posterior.sample(num_chains=4, num_samples=1000, num_warmup=500)
mu = fit["mu"]
frame = fit.to_frame()
tree = fit.to_datatree()
```

This namespace uses the existing native cache and in-process bridge, not an
HTTP service or the top-level `stan` package. It supports the core build,
NUTS/fixed-parameter, log-density/gradient and constrain/unconstrain interfaces.
The wrapper uses PyStan 3-style variable dimensions followed by interleaved
saved draws (scalar shape `(1, total_draws)`), including warmup if saved. Use
`fit.native_fit` for the modern PyStan 2 result methods. This is a deliberately
limited compatibility layer, not a drop-in implementation of all httpstan or
PyStan 3 options. Extensions `posterior.optimize()`, `posterior.vi()`,
`posterior.pathfinder()`, `posterior.laplace_sample()`, `posterior.generate_quantities()`,
`posterior.session()` and `posterior.notebook()` reuse the bound data and seed and
return the native modern result/session/dashboard. They are PyStan extensions,
not upstream PyStan 3 APIs. Source bundles can be saved and loaded with data
supplied again; `pystan3api.load_fit()` wraps restored sampling fits.

### Shared result access and initialization

```python
fit.variable_names
fit.variable_shapes
fit.parameter_names  # None when the parameter block is unknown
fit.to_dict()  # structured, ordered values
fit.get_inits()  # accepted initial values, not the first saved draws
fit.initial_unconstrained
fit.create_inits(seed=42, chains=4)  # select saved parameter draws for warm restarts
restored = pystan.load_fit("fit.nc")
restored.attach_model(model)  # check source fingerprint and parameter layout
restored.bound_model.log_prob(theta)
```

Sampling retains accepted initialization by default when the native service
publishes it. `save_initial=False` disables capture. The constrained transform
is performed once per chain after inference, with a separate RNG, excluding
transformed parameters and generated quantities. If the native service does not
publish an accepted initial position, `get_inits()` raises rather than guessing.
`create_inits()` is a warm restart, not an exact continuation. A result restored
from CSV without a model fingerprint requires explicit `verify=False` to attach
an appropriate compiled model; the caller must supply matching data and source.
The check verifies source identity and available parameter dimensions, not
numerical equivalence of different compiler builds.

`API_COMPATIBILITY.md` summarizes the supported public interfaces and remaining
limits.

BFGS/LBFGS/Newton evaluation histories and ADVI distribution-state histories are
covered in the [workflows guide](workflows.md#native-optimizer-evaluations-and-advi-distribution-states).
ADVI eta-adaptation trials and Pathfinder ELBO/Taylor factors are covered in
the same guide. Remaining work includes deeper temporary algorithm state,
serializable checkpoints and extensible native budgets, complete out-of-core
intermediate storage, complete CSV/API compatibility, and cross-platform
numerical and performance validation.


### Interactive ipywidgets dashboard

The synchronous `progress="rich-widget"` display above is still available.
For clickable controls use `model.notebook()`, which submits inference to a
background Python worker in the same process and returns control to JupyterLab.
The existing native Stan service (including its chain/thread budget) does the
actual computation. Widget updates are performed only on the kernel event loop.
No custom JavaScript extension or ArviZ installation is needed.

Install the existing optional extras in the notebook kernel environment:

```sh
python -m pip install -e ".[notebook]"
```

If JupyterLab itself is installed in a separate environment, install
`jupyterlab_widgets` in that environment and `ipywidgets` in the kernel
environment. Restart the kernel/server if the frontend widget manager changed.

```python
import pystan.compatibility as pystan

model = pystan.StanModel(
    model_code="""
parameters { real mu; }
model { mu ~ normal(0, 1); }
"""
)

dashboard = model.notebook(
    method="mcmc",
    chains=4,
    warmup=1000,
    draws=2000,
    parallel_chains=4,
    trace="mu",
    trace_points=250,
)
```

The widget is displayed once. Edit the iteration counts, then click **Start new
run** (or call `dashboard.start()`); `auto_start=True` starts immediately.
Leave the cell idle during interactive work so the frontend can deliver widget
messages. The progress table shows each chain's phase, completed transitions,
saved rows, and available saved-row diagnostics. Optional traces accept an
exact scalar native column name, such as `mu`, `lp__` or `beta.1`. They retain
only the most recent `trace_points` saved posterior rows per chain, exclude
warmup, and never read unpublished native buffers. Tracing uses the existing
copied draw-batch callbacks and therefore has some copy overhead. The monitor
refreshes at most five times per second. **Freeze charts** freezes the table
and trace, not Stan's sampler; the final display is always refreshed.

After a successful run:

```python
fit = dashboard.result  # latest successful result
fit.to_datatree()
fit.save("posterior.zarr", zarr_format=3)

# Or await the active run when you do not need to click controls:
fit = await dashboard.wait()
```

`dashboard.state` is `idle`, `running`, `stopping`, `completed`, `cancelled`
or `failed`; `dashboard.error` retains any exception. `progress_snapshot()`
returns detached latest per-task events and `trace_snapshot()` returns a
bounded scalar history. `wait()` propagates a failed/cancelled run's error.
Cancelling an asyncio waiter does not cancel the underlying inference call.
A failed or stopped run does not overwrite the most recent successful result.

**Stop** (or `dashboard.stop()`) requests cooperative cancellation using the
existing native interrupt callback. It is not instantaneous: compilation,
model construction and a long native operation may have to finish before the
request can be observed. A service that has already completed may still return
a result. No incomplete native buffer is presented as a fit. `dashboard.close()`
requests stop if needed, cancels display polling and closes the widget comms.
A stopped job's bounded trace can still be inspected, but full partial fit
recovery is not implemented. Closing a dashboard does not forcibly kill threads.

**More draws (restart)** is enabled for a completed NUTS fit with stored tuning.
It uses the displayed draw count, retained constrained last positions and the
full-precision inverse metric/step size, with a new seed, zero warmup and
adaptation disabled. It creates a separate fit, replaces only the dashboard's
latest-successful result reference and does not append draws to the old fit.
Keep a reference to the old fit if needed. This is a warm restart, not exact
continuation, a claim of independent samples, or restored native RNG state.
All required parameters must be retained. Use it only when the previous tuning
and target remain suitable; a model whose transformed data uses randomness may
construct a different target with a different seed. Draw counts follow the
existing `iter_sampling` convention (before thinning).

Optimization and approximate inference use the same controller:

```python
opt = model.notebook(method="optimize", algorithm="LBFGS", iter=2000, threads=2)
vi = model.notebook(method="vi", algorithm="fullrank", iter=5000, draws=1000)
# Also: method="laplace_sample" or method="pathfinder".
```

Their iteration/draw limits are editable for a new run. Choose `trace="lp__"`
for optimization, `trace="elbo"` for ADVI or a numeric Pathfinder history
column such as `trace="center.1"`. The dashboard automatically enables history
capture for these traces, retaining only a bounded recent scalar trace in the
widget, while the result retains the complete history. Non-MCMC progress can
remain indeterminate even while history rows are being published. ADVI stop
requests are checked at ELBO evaluations and center/draw output boundaries,
including when history is disabled, not at every stochastic gradient step.
Warm restarts remain an MCMC feature. Parallel MCMC chains use the existing
`parallel_chains` setting. Independent optimizer/VI restarts are available
through the separate explicit APIs. For exact continuation from a persistent
journal, specify `checkpoint_dir` in `model.notebook()`; it returns a
`CheckpointNotebookInference` controller, rather than `NotebookInference`.
See the [persistent notebook dashboard](workflows.md#persistent-notebook-dashboard)
for pause/resume, cumulative output, reopening, checkpoint exports and
method-specific configuration.
The dashboard permits only one active run at a time; don't mutate its data,
model state or external functions during inference, or assume concurrently
running dashboards with stateful external functions are safe. User-supplied
initialization/draw callbacks execute on the inference worker and must not
mutate widgets. The optional libraries are imported only when needed.

Cancellation is also available without a notebook:

```python
from pystan import CancellationToken

stop = CancellationToken()
# Pass cancel_token=stop to sample/optimize/vi/laplace_sample/pathfinder.
# From another thread, stop.request() asks the native service to stop.
# A token whose request is set cannot be reset; use a new token per run.
```

### Live optimization and ADVI histories

```python
opt = model.optimize(data, save_history=True, on_history=lambda batch: print(batch.stop))
vi = model.vi(data, eval_elbo=10, on_history=lambda batch: print(batch.values[-1]))

# In JupyterLab, use Start new run, Stop and Freeze charts as before.
model.notebook(data, method="optimize", trace="lp__")
model.notebook(data, method="vi", trace="elbo", eval_elbo=10)
```

`on_history` receives a `pystan.HistoryBatch` on the calling thread, with
read-only copied `float64` rows, scalar `columns`, zero-based `start`/`stop`
offsets and the service name. It implies retained history even if
`save_history=False`. Every published row is delivered once, including rows
written before the first polling interval and the final rows. Batch sizes and
callback counts depend on polling and scheduling; a short run may deliver all
history in a single batch. ADVI's actual
iteration coordinate is the first column; optimizer coordinates are state-row
indices. No callback executes on the Stan service thread. Callbacks that
raise request cooperative cancellation and propagate the original error.
The notebook retains only the configured tail of a scalar trace, but the
returned result retains the entire history. Use scalar native column names
such as `mu`, `beta.1`, `lp__` or `elbo`.

### Native Pathfinder and Laplace diagnostics

```python
pf = model.pathfinder(data, save_history=True, seed=42)
pf.history  # Dataset, with record and unconstrained_parameter coordinates
pf.history.center.plot()
model.notebook(data, method="pathfinder", trace="log_det_chol_hk")

lap = model.laplace_sample(data, mode=opt, save_history=True, seed=42)
lap.laplace_diagnostics  # same Dataset as lap.history
lap.history.hessian
lap.history.gradient
```

Both options are opt-in. Pathfinder retains the initial and subsequent native
structured records: iteration, history size, LBFGS and approximation success,
log determinant of the Cholesky factor, full/sparse flag, and four vectors
(previous unconstrained position, Stan's raw `grads` vector, approximation
center and diagonal alpha). A `record` axis preserves native record order;
`iteration` may repeat if a failed attempt is recorded. Fields not emitted by
Stan are NaN. Raw positions and gradients are not necessarily the accepted
current iterate. This original history does not contain matrices or ELBO.
The separate `save_approximation=True` trace adds observed ELBO estimates and
native factor diagnostics using the pinned-header overlay; `save_matrices=True`
also retains `L_approx` and `Qk` at their actual ranks. Neither mode parses
rounded console output. See [the approximation guide](workflows.md#advi-eta-tuning-and-pathfinder-approximation-diagnostics).
Pathfinder supports `on_history` and live scalar traces, including e.g.
`center.1` (one-based unconstrained coordinate index).

Laplace retains the unconstrained mode, `lp_mode`, gradient and full Hessian
already computed by Stan's Laplace service. No derivative is recomputed;
the Hessian is of the log density using the service's Jacobian setting, not
its negative inverse. It is a dense O(P^2) result and may be large. The
structured capture does not add model evaluations or change inference RNG
consumption. Histories are separate DataTree groups and are restored by
`load_fit`. Archive schema 5 reads schemas 1 through 4 as well.

### Async calls in the PyStan 3-style adapter

```python
from pystan.compatibility import pystan3api as stan

model = await stan.build_async(model_code, data=data, random_seed=42)
fit = await model.sample_async(num_chains=4, num_samples=1000)
idata = fit.to_arviz()
```

Async optimize, VI, Pathfinder, Laplace, fixed parameter and restart methods
use the same native service as their synchronous counterparts. Cancellation
of an inference task requests cooperative native cancellation and normally
waits for cleanup. Compilation itself is not interruptible. These are local
async extensions, not an httpstan server or its generated HTTP API.

## Static HMC and multi-path Pathfinder

Static HMC uses the same Stan Hamiltonian integrator and Euclidean metrics as
upstream static HMC. Unlike NUTS it uses a specified nominal integration time.

```python
fit = model.sample(
    data,
    algorithm="static",
    metric="diag_e",
    int_time=1.0,
    chains=4,
    iter_warmup=1000,
    iter_sampling=1000,
    seed=42,
)
fit.method_variables()["int_time__"]
fit.to_datatree().sample_stats.integration_time
```

All three metrics support adaptation and reusable tuning. No `divergent__`,
`treedepth__` or `n_leapfrog__` columns are fabricated for static HMC. The
NUTS-only diagnostic checks are unavailable, not passed. Avoid fixed integration
times that cause resonant trajectories; NUTS is still the default.

```python
pf = model.pathfinder(
    data,
    num_paths=4,
    num_draws=500,
    num_multi_draws=1000,
    num_elbo_draws=25,
    threads=4,
    seed=42,
)
pf.to_datatree().posterior
pf.method_variables()["path__"]
```

`num_draws` is the proposal count per path; `num_multi_draws` is the final
resampled row count. The latter defaults to `num_draws`. Stan handles the PSIS
calculation; no optional Python statistical package is needed. The output is a
sample-dimensional approximation, not independent MCMC chains. Resampling
can duplicate proposals; the row count is not an effective sample size.
Multi-path currently uses one shared initialization specification. PSIS requires
`calculate_lp=True`. Set `save_history=True` or `history_path` to capture a
separate diagnostic sequence per path. History rows have the `path__` scalar
column and a `path` coordinate on `record`; independent paths may interleave.
`history_for_path(2)` selects only path 2, and the notebook trace uses a separate
line per path. History storage reserves `(max_lbfgs_iters + 2) * num_paths` rows
when memory mapped. Missing native diagnostic fields remain NaN. A path that
fails before publishing a record has no history rows; a path need not occur in
the resampled output merely because it has history.

```python
raw = model.pathfinder(
    data,
    num_paths=4,
    num_draws=500,
    num_elbo_draws=25,
    psis_resample=False,
    history_path="path-history.npy",
    draws_path="proposals.npy",
    threads=4,
    seed=42,
)
raw.is_raw_proposals  # True
raw.draw_path_ids  # one ID per returned proposal
raw.log_importance_ratio  # log p - log q_path; not normalized PSIS weights
raw.history_for_path(2)
raw.to_datatree().pathfinder_proposals
raw.to_datatree().pathfinder_proposal_stats["path"]
```

Without PSIS, the output has `num_paths * num_draws` rows, grouped by the
`proposal` dimension rather than `sample`. The order may depend on parallel
scheduling. Do not pool these proposals as posterior draws. ArviZ conversion,
posterior summaries, predictive/likelihood group routing and generation of
posterior quantities from raw proposals are rejected. Numerical access, CSV
exchange and lossless fit archives remain available. `calculate_lp=False` is
allowed for raw output; some target log densities will be NaN. `num_multi_draws`
is only applicable to PSIS. Raw mode currently requires **all paths** to return
exactly the configured number of draws; if a path fails, a disk allocation
remains marked incomplete and a `BatchJournal` can recover the published prefix.
These are alternative native modes, not a simultaneous raw and resampled export
of the identical proposals. The Stan implementations can use different draw
streams. Native integration tests are provided; synthetic bridge tests do not
establish numerical correctness.
