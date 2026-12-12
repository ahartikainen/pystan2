# Validation status - 2026-12-05

Package version: `2.2026.12.5` (unofficial PyStan 2 proof of concept).

## Supplied GitHub Actions logs

`logs_128382293253.zip` established four successful native integration tests
on the three Unix targets in the older Windows/ArviZ revision, but failed on
Windows at the Stan Math `std::from_chars` call.

`logs_128407666156.zip` is the run of the inference-and-bundles revision,
including the private Windows header compatibility overlay. All six installed
compiler jobs passed Ruff and their non-native tests. The native outcomes are:

| Configuration | Native result |
| --- | --- |
| Linux GCC, Python 3.12 | 8 passed, 1 failed |
| Linux Clang, Python 3.14 | 8 passed, 1 failed |
| Windows clang-cl, Python 3.12 | 8 passed, 1 failed |
| Windows clang-cl, Python 3.14 | 8 passed, 1 failed |
| Windows MSVC, Python 3.13 | 8 passed, 1 failed |
| macOS Apple Clang, Python 3.13 | Common Pathfinder service failed to compile |

All five completed native test runs passed sampling, fixed parameters,
LBFGS optimization, the real ArviZ 1.3.0 / arviz-base 1.3.1 NetCDF round trip,
meanfield/fullrank ADVI, single-path Pathfinder, and external C++ headers with
portable ZIP reload. The gradient/Hessian and parameter-transform assertions
preceding the optimization loop also succeeded. The loop's failing assertion
reported an estimate of 0.750139214057439 against the exact mode 0.75 with
an absolute tolerance of 0.0001. The log does not identify which loop algorithm
failed. Later statements in that combined test (generated quantities and
Laplace) were not reached. Wheel publication was not reached on the failed jobs.
Portable Windows profiles are not present in the supplied logs.

## Changes in this revision

- The macOS compiler reports four ambiguous calls to `structured_writer::write`
  in Stan 2.40.0's templated Pathfinder single-path service. Its diagnostic
  callback is already a no-op. Use a derived no-op callback preserving the
  inherited overloads and accepting additional integral types with an exact
  template match. The upstream Stan source, output draws, algorithms and ABI
  are unchanged. The common source hash changes, so the existing content-based
  cache automatically rebuilds the affected native artifacts.
- Split the combined native density/optimization test into independent tests,
  with parameterized optimizer cases, generated quantities and Laplace. Keep
  the previous strict LBFGS regression, preserve production optimizer defaults,
  and check parameter error (5e-4), analytical log-density loss (5e-7), and
  gradient magnitude (2e-3) under the default optimizer stopping rules.
- Generated quantities checks use the actual supplied optimized parameter,
  rather than silently assuming the point is exactly at the mode. Verify the
  normal log likelihood analytically. Laplace is independently exercised.
- Add a compile-only regression for the actual Pathfinder service wrapper using
  lightweight headers that recreate the macOS numeric overload ambiguity.

## Executed locally for this revision

- `ruff 0.17.6`: `ruff check . --fix`, `ruff format .`, `ruff check .`,
  and `ruff format --check .` passed (19 Python files).
- Compiled the ABI v2 pybind11 bridge using GCC and local torch-provided
  pybind11 headers, independent of Stan. Built and loaded the fixture plugin.
- `python -m pytest -q -m "not native"`: **25 passed, 2 skipped,
  14 deselected**. Skipped: legacy ArviZ converter and NetCDF backend.
  The only warning concerns a small fixture with more chains than draws.
- GCC and Clang both compiled the actual updated Pathfinder adapter against
  the simulated Darwin-like overload set. Compiling the previous adapter
  against the same headers failed with the reproduced ambiguous overload.
- Existing native bridge, PCH/Make, Windows-target COFF/PCH/DLL, draw layout,
  bundle/checksum, derivative fixture and ArviZ DataTree tests passed. These
  are not actual Stan inference tests.

## Remaining validation

The pinned Stan source tree and native macOS/Windows runtimes are unavailable
in this development sandbox. All 14 revised real native tests must run in CI.
In particular, confirm the macOS adapter against real Stan headers, report
all three optimizers separately, and exercise generated quantities and Laplace
now that their tests no longer depend on the earlier optimizer assertion.
The local pybind11/ArviZ versions and NetCDF availability differ from CI;
use the real CI results for version-specific integration. Portable Windows
profiles, wheel creation and optional nutpie integration remain unverified.
The source ZIP format is unchanged and remains for trusted model code only.

## Stan-side performance series (2026-12-08)

Based on the CI-fix source ZIP. This series deliberately changes the default
legacy extraction to non-permuted, preserves chain/draw axes for `fit[name]`,
and introduces private C ABI v7. Cached native model libraries are rebuilt by
content fingerprint. Portable bundles are still source-only.

Locally executed with Python 3.13, GCC, torch-provided pybind11 3.0.1 headers
(the project pins 3.1.0), and the supplied Ruff 0.17.6 wheel:

- Ruff formatting and linting.
- Compiled the actual updated pybind11 bridge and independent fixture plugins.
- 36 passed, 2 skipped, 19 deselected with `pytest -q -m "not native"`.
- Fixture tests cover non-permuted results, storage views, live partial batches,
  cancellation, column selection, thread option plumbing, density/gradient
  buffers and batches, HVP shapes, native generated-quantity batching and
  scalar native function registration (including rejection of incompatible
  registrations). Build and Windows-target fixture tests continue to pass.
- The skipped tests are the legacy ArviZ converter and NetCDF integration.
- One warning is from ArviZ's small synthetic example.

These are not real Stan performance or inference measurements. The pinned
CmdStan/Stan Math source tree is unavailable locally. The added real native
integration tests for reduce_sum, mixed autodiff, column filtering, and scalar
external function derivatives must pass the Linux/macOS/Windows CI matrix
before release. No claim is made about measured speedups. The benchmark script
is provided for real Stan measurements. Native Rust and Numba external
functions use the C ABI, but their complete Stan integration has not been run
locally. Higher-order AD is opt-in and not compatible with every Stan model.

Still deferred: lazily built inference services, LTO/PGO, exact third-order
contractions, a vector/matrix external callback ABI, avoiding computation of
omitted generated quantities, and thread budgeting for non-sampling services.
The TBB arenas are a nominal per-chain budget, not a global process cap. No
unsafe compiler fast-math or new sampler algorithm is enabled by this series.

## Performance-series CI and MSVC nested-AD compatibility (2026-12-08)

The supplied `logs_129631035947.zip` covers six installed-toolchain jobs.
All 19 native tests passed on Linux GCC (Python 3.12), Linux Clang (3.14),
macOS Clang (3.13), and Windows clang-cl (3.12 and 3.14). Windows MSVC
14.44.35207 (Python 3.13) passed 17 of 19. Both failing tests
(`test_stan_external_scalar` and `test_autodiff_curvature`) stopped in the
second-order common PCH build, with C2057 at Eigen 5.0.1 `NumTraits.h`
lines 191-192 for `fvar<var>`. No numerical curvature assertion was reached
in those two MSVC tests. Threaded reduce_sum, density/batch evaluation,
output filtering and native generated quantities passed on every target.

The private Windows include overlay now moves the original out-of-class
integral/enum initializers of Stan Math's `fvar<T>` numeric_limits
specialization into in-class `static constexpr` members for MSVC nested-AD
builds. Values, arithmetic, existing constexpr declarations and the upstream
Stan installation are unchanged. The transformation checks each matching
initializer and fails clearly if the expected declarations cannot be formed.
The Windows build fingerprint includes `_windows_build.py`, so stale common
objects/PCHs are not reused. The two native tests remain enabled, with no
fallback to numerical derivatives or change to compiler floating-point flags.

Local validation of this follow-up:

- Ruff 0.17.6 check and format check passed (23 Python files).
- 39 passed, 2 skipped, 19 deselected (`pytest -q -m "not native"`).
- Three new tests cover the overlay, preservation of original source and
  existing constexpr members, rejection of missing definitions, and C++17
  constant-expression compilation with GCC and Clang against a small
  synthetic nested-fvar fixture. The same fixture uses the selected real
  compiler in Windows CI.

The actual pinned Stan Math source tree and MSVC compiler are unavailable
locally. The source layout is inferred from Stan Math's published header
and the supplied compiler diagnostics. The real MSVC second-order model
builds must be rerun before claiming that this compatibility fix resolves
both failures. Portable Windows profiles remain unverified.

## Lazy service builds, LTO and cold-build benchmarking

The user confirmed that the previous MSVC nested-AD fix passed Windows CI.
The current series builds on that fix, retaining the eager/non-LTO defaults.

Local checks (Python 3.13, supplied Ruff 0.17.6):

- 49 passed, 2 skipped, 21 deselected with `pytest -q -m "not native"`.
- Ruff format check and lint check passed.
- Actual GNU Make graph fixtures passed with GCC and Clang, PCH on/off,
  LTO on/off (eight combinations). They verify density-only service selection,
  separate library variants, reuse of the model object and common artifacts,
  cache hits, and refusal to switch the frozen build configuration.
- Compiled the actual unavailable-service stubs with GCC and Clang against
  minimal stand-in Stan headers; omitted services throw and the selected
  service is linked normally.
- Existing native bridge fixture tests pass, including lazy service routing,
  preserving the initial bound model, and excluding native handles/locks
  from pickled state. The bridge ABI and bridge implementation are unchanged.
- A freestanding integer Windows COFF ThinLTO DLL linked successfully with
  clang-cl and lld-link on Linux, using the new LTO flags. An initial floating-
  point fixture required the Windows CRT symbol _fltused, unavailable in the
  freestanding no-CRT test. The integer fixture checks the linker path/flags,
  not execution of a Windows Stan binary or the MSVC compiler.
- Benchmark cold-cache rejection, output schema, repeated timing, and
  analytical checks passed against a deterministic analytical test backend.

Real Stan 2.40/Math 5.4 source and Windows/macOS toolchains are not available
locally. The 21 real native tests (including lazy services, callback reuse
across variants, and LTO density/gradient/sampling) still require CI. The
manual performance workflow has not yet been executed. No measured real
Stan speedup is claimed. LTO is experimental, and may substantially increase
link time or memory use. Lazy mode still builds the common model/density
bridge, PCH and required upstream dependencies; Windows keeps its existing
per-configuration upstream dependency cache. Separate service variants can
consume additional disk/RAM if many methods are used. PGO, model-specialized
services, lower-level gradient API optimizations and other deferred features
remain outside this series.

## Paired performance and default-build update (2026-12-08)

Baseline: `pystan2-2.2026.12.5-lazy-lto.zip` with both commits from
`pystan2-ci-lld-benchmark-branches.patch` applied. All ten previously supplied
performance artifacts were reread; their selected cold-build and analytical
checks passed. The new defaults are based on the observed eager versus NUTS
build timings, not on a claim that LTO or native targeting is faster.

This update changes the default initial service to NUTS (other services are
loaded/built on demand), aligns CLI build-job defaults with the existing
memory-aware Python auto setting, records actual compiler task durations,
adds paired benchmarks with isolated build trees, and adds optional parallel
density batches through independent native model contexts. The private
native ABI and Stan sampling algorithm are unchanged. The Make recipe change
changes the common source hash, so previously cached common/model artifacts
will be rebuilt. No new runtime dependencies are introduced.

Executed locally:

- Ruff 0.17.6 from the supplied Linux wheel: formatting and linting passed.
- Compiled the unchanged pybind11 bridge with GCC and locally available
  pybind11 3.0.1 headers (the project continues to pin 3.1.0).
- `python -m pytest -q -m 'not native'`: 56 passed, 2 skipped, 27 deselected
  in 39.46 seconds. The skips are the optional analysis integration tests;
  the one warning concerns synthetic draw/chain dimensions.
- GCC/Clang Make fixtures cover actual command timings, PCH on/off, LTO,
  lazy/eager/default variants, model reuse, and absence of stale timing data.
- Windows-target native command/COFF fixtures and the compiled density bridge
  passed; parallel batches preserve row order and match serial evaluation.
- Paired-harness tests use independent source-directory copies and an
  analytical Gaussian fixture, check repetition floors, matched results,
  HVP and Hessian methods, parallel worker budgets, and detection of a wrong
  gradient. Workflow YAML parsed, and the branch planner was exercised for
  all comparisons, a single push-triggered comparison, and manual dispatch.

Not yet verified: the pinned Stan source and actual Windows/macOS compiler
runtimes are unavailable locally. All 27 real-Stan tests, including the new
benchmark model sources, default NUTS/deferred optimizer test, and parallel
native density batches, must run in CI. The eight paired benchmark comparisons
have not been run on real Stan here, so no new throughput or speedup numbers
are claimed. Same-runner comparisons still have scheduling noise. Native
threading and parallel batch execution require thread-safe user functions;
multiple bound contexts duplicate model data, and nested model-level
parallelism may oversubscribe. Windows task timings include actual dependency
commands; Unix times the PyStan Make recipes and not upstream dependency
recipes individually. Optional portable Windows profiles remain unverified.

Still deferred: suppress computation (rather than storage) of unwanted
Stan generated quantities, contracted third derivatives, further native
buffer optimizations, and persistent batch thread pools. Large benchmark
workloads are opt-in.

## Windows nested-AD Gaussian GLM compatibility

The supplied paired Windows benchmark logs (`logs_129800969126.zip`) show
seven successful comparisons and one failed derivative comparison. The
clang-cl model build reports an ambiguous `isfinite(y_scaled_sq_sum)` in
Stan Math 5.4.0's `normal_id_glm_lpdf.hpp` for a `var_value<double>` partial.
The private Windows second-order include overlay now explicitly tests the
recursive primal value using `std::isfinite`, preserving the AD calculation
and domain check. Both Windows compiler families receive the narrow overlay;
Unix and first-order builds are unchanged. The Windows build fingerprint
includes the overlay implementation, invalidating stale native artifacts.

Executed locally: Ruff 0.17.6 format/check passed; Windows-build and paired
benchmark fixture tests passed (17 tests), including a synthetic overload
collision reproduced with GCC and Clang, then resolved with the overlay.
The fixture also checks finite, NaN and infinity behavior. The full local
non-native suite did not finish within the execution timeout; no new full
suite result is claimed. A real Stan Gaussian GLM gradient/Hessian/HVP
regression test has been added but was not executed locally (pinned Stan
source and Windows compiler unavailable). Rerun Windows CI and the derivative
benchmark to verify the actual fix. The seven successful benchmark JSON
artifacts are not part of the supplied CI log ZIP; timings are not inferred
from job durations.

## External function service-cache regression

The supplied CI logs (`logs_129820697368.zip`) contain five failed jobs, each
with 27 passed native tests and one failed assertion in the scalar external
function integration test. The default NUTS build had already populated the
complete service-library cache, so `model_object_reused=None` was correct.
The test now explicitly starts with the density-only service, distinguishes
new links from complete library cache hits, checks model-object timestamps,
and exercises a second lazy model loading the cached NUTS variant. The
build-graph fixture independently asserts both cache outcomes, including the
absence of native build tasks on a complete hit. Production code is unchanged.

Ruff 0.17.6 formatting and linting passed. Targeted external-function and
build-graph fixture tests passed (17 passed, 1 native test deselected). The
real Stan integration test was not rerun locally; rerun the native CI matrix.
The separately supplied derivative benchmark (`paired-Windows-derivatives (1).zip`)
reports complete execution and passing analytical checks for both workloads,
confirming the Windows Gaussian GLM compilation fix in that configuration.

## Paired performance analysis and curvature experiments

All eight completed paired Windows reports were inspected; see
`benchmarks/paired-windows-2026-12-08.md` for source revisions, measured
ratios, default-setting decisions, and the mathematical and numerical
limitations. The earlier failed derivative artifact is excluded. No change
to the established default compilation or sampling settings is warranted.

This revision adds native HVP batches and selected curvature operations,
parallel exact Hessian columns, and explicit Gaussian QR-compression and
analytic mixed-mode user-header experiments. The model-library ABI remains
unchanged. No automatic rewriting of models or derivative fallback is added.
The new performance comparison is opt-in.

Executed locally:

- Ruff 0.17.6 format/check passed.
- Compiled the modified native bridge with GCC and locally available
  pybind11 3.0.1 headers; the project continues to pin 3.1.0.
- `PYSTAN_TEST_EIGEN=... python -m pytest -q -m 'not native'`: 69 passed,
  2 skipped, 31 deselected in 45.89 seconds. One existing ArviZ warning
  concerns synthetic draw/chain dimensions.
- Compiled ABI fixtures exercise native HVP batches and selected columns,
  repeated/empty indices, zero directions, exact derivative capability checks,
  parallel ordering and agreement with scalar paths.
- Standalone C++ fixture using Eigen and an AD test double passes both
  first-order and mixed-mode builds, including nonlinear tangent operands.
  This is not a compilation or execution against real Stan Math.
- Python benchmark fixtures independently validate QR decomposition,
  rank-deficient/square/tall designs, nonconstant curvature and error checks.

Pending: the 31 real-Stan native tests, including the specialized Stan models
and higher-order external-function chain rule, require the pinned toolchain
in CI. The new curvature performance comparison has not yet been run against
real Stan; no speedup is claimed. The specialized header is experimental,
limited to a fixed-unit-scale Gaussian likelihood with data-only X and y,
and does not support third derivatives. The generic single-HVP path remains
unchanged. Parallel contexts may consume substantially more memory. Numerical
error checks are empirical and are not formal floating-point bounds.


## Sampling performance series (2026-12-08)

Based on the curvature-performance source archive. Five functional commits
plus benchmark/documentation add optional native phase/forward/output timing,
output-block flags, lazy unit/dense NUTS, full-precision tuning reuse and
opt-in Hessian/Pathfinder initialization. Existing NUTS algorithms and default
compilation profile remain unchanged; private ABI v10 requires rebuilding
old plugins.

Executed locally with Python 3.13, Ruff 0.17.6 and GCC using the installed
PyTorch pybind11 3.0.1 headers (project pins 3.1.0):

- Actual pybind11 extension compiled against the new private ABI.
- `pytest -q -m 'not native'`: 81 passed, 4 skipped, 48 deselected.
  The four skips are unavailable optional fixtures/backends in this
  environment; the one warning is from a synthetic ArviZ fixture.
  Reran the two real-Eigen C++ Gaussian-kernel fixtures with an explicit
  local include path: both passed.
- Build graph/PCH/LTO fixtures for GCC and Clang, Windows compiler-command
  fixtures, bridge fixture, output layout, profile/tuning plumbing,
  tuning validation and analytical initialization tests passed.
- Checked the installed ArviZ 1.1.0 ESS/R-hat DataTree interface on a synthetic
  normal sample, not the pinned analysis extra or actual Stan benchmark.

The pinned Stan and Stan Math source trees are not installed locally and could
not be downloaded here. Native adapters were written against the published
Stan 2.40 interfaces, but the 48 real native test cases (including 17 new
cases) require CI. In particular check profile-enabled draw equality,
all four output-block flag combinations, output-block execution skipping,
unit/dense metrics with and without adaptation, structured adaptation output,
reused tuning, and approximation initialization. No native sampling speedup
has been measured for this revision. The benchmark separates profiled and
unprofiled runs; reverse-mode sweep, tree construction, and metric
adaptation are not independently timed. OpenCL, shared model contexts,
model-specific service instantiation, PGO, and PosteriorDB remain future work.

## Result API and notebook progress revision

Baseline: `pystan2-2.2026.12.5-sampling-performance.zip`. No Stan C++ service
algorithm or native ABI changes were made. The core dependency list remains
NumPy, filelock and platformdirs. New result types retain legacy `StanFit`
accessors, while modern labeled exports distinguish posterior samples,
approximate samples, optimized points, fixed simulation and generated output.

Executed locally (Linux x86-64, Python 3.13.5, NumPy 2.3.5, xarray 2026.4.0,
Rich 15.0.0, IPython 9.14.0, ipykernel 7.2.0, Ruff 0.17.6):

- `python -m ruff format --check .` and `python -m ruff check .`: passed.
- Compiled `cpp/bindings.cpp` with GCC against the locally available pybind11
  3.0.1 headers bundled with PyTorch (not the pinned 3.1.0 package).
- `python -m pytest -q -m 'not native' --disable-warnings`:
  **110 passed, 28 skipped, 48 deselected**, 46.08 seconds.
- In-memory archive round trips passed for all eight tested result classes,
  including legacy StanFit, hidden columns, non-affine matrix ordering,
  zero-length variables, float64 bit-pattern comparisons, metadata,
  coordinate labels, dense tuning and profiling.
- Direct labeled conversions succeeded with imports of ArviZ and arviz-base
  deliberately blocked. Existing current-ArviZ analysis interoperability test
  also passed using the installed ArviZ 1.1.0 (not the CI-pinned 1.3+).
- Real IPython/Jupyter kernel test passed: exactly one HTML `display_data`
  message and two `update_display_data` messages with the same display ID.
  The actual kernel exposed a redundant-output bug which was fixed by forcing
  the Rich HTML export console's `force_jupyter=False`. Terminal and simulated
  display-handle tests also passed.
- Compiled native fixture tests passed for MCMC/VI aliases, method-specific
  result types, non-MCMC progress events and the requested thread budget.
- Model source-bundle tests passed, including retention of build profile,
  service mode and LTO settings.

Not yet verified locally:

- All 24 physical storage round-trip cases (eight result types, NetCDF, Zarr
  v2 and Zarr v3) were skipped because h5netcdf and Zarr could not be installed
  in the offline environment. The existing ArviZ NetCDF test was also skipped;
  the remaining skips are optional Eigen fixtures and the legacy ArviZ test.
  CI explicitly installs the storage libraries and runs the disk tests.
- The 48 real-Stan tests were deselected because the pinned Stan source tree
  was unavailable; existing optimize and ADVI tests now exercise the new
  progress, thread and result interfaces, including a real optimization
  NetCDF round trip in CI.
- JupyterLab browser rendering and native `rich-widget` rendering with
  ipywidgets are not locally verified (ipywidgets is absent). The successful
  kernel protocol test verifies the HTML display-ID mode, not frontend widgets.
- Exact continuation, persistent native checkpoints, multiple independent
  optimization/VI runs, optimizer and ELBO histories, streaming disk output,
  CmdStan CSV and PyStan3 compatibility adapters remain future work.
- The lossless result archive deliberately duplicates the raw draw buffer in
  addition to analysis groups. It is not a storage-minimized format or an
  executable inference checkpoint. Model bundles require the frozen source
  snapshot and external callback registration where applicable.

## Interactive notebook dashboard revision

Baseline: `pystan2-2.2026.12.5-result-api.zip` (f124572). The notebook
controller reuses the existing native service and its atomic cancellation
callback; no C++ ABI change, sampler algorithm change, or mandatory dependency
was introduced. The new optional widget code imports ipywidgets only when a
controller is constructed. One worker call per dashboard executes inference,
while the kernel event loop handles controls and refreshes the bounded monitor.

Executed locally (Linux, Python 3.13.5, Ruff 0.17.6):

- `python -m ruff format --check .`, `python -m ruff check .`: passed.
- `python -m pytest -q -m 'not native' --disable-warnings`:
  **118 passed, 31 skipped, 49 deselected** in 47.38 seconds.
- The compiled native fixture verified a stop request from another thread,
  pre-cancelled calls for every exposed inference service, recovery after
  cancellation, completed-row trace extraction with thinning and stored warmup,
  and warm-restart settings/results without modifying the original fit.
- Headless dashboard controller tests verified button state, start/stop,
  re-running with changed iteration limits, freezing and final refresh,
  escaping errors, retaining the most recent successful result, close during
  inference, and restricting widget mutation to the event-loop thread.
- Background job tests verified that cancelling an asyncio waiter does not
  cancel the native job, bounded trace retention, and progress publication.
- A real Jupyter kernel executed a second cell while a background job was
  active; that cell requested cancellation and awaited its successful exit
  with `InferenceCancelled`. The existing Rich display-ID test also passed.

Limitations and remaining CI validation:

- ipywidgets is not installed locally. Installation/download attempts were
  unsuccessful; three additional tests require the real package (controller
  state, widget comms in a real kernel, and the MCMC warm-restart button).
  Existing CI already installs ipywidgets, ipykernel and jupyter-client. The
  actual JupyterLab browser frontend has not been tested; the headless stub
  verifies controller logic, not the widget's rendered appearance.
- The 49 real-Stan cases were deselected, including a new test that compares
  the background job with synchronous sampling at identical seeds and tests
  tuning reuse. The local compiled bridge remains the previous pybind11 3.0.1
  build. Other optional skips remain from the preceding revision.
- Stop is cooperative, not a hard kill. Compilation, model preparation and
  long native operations can delay it. Only a verified native cancellation
  message is translated into `InferenceCancelled`; other errors are preserved.
  No incomplete draw buffer is returned as a valid fit.
- More draws is a distinct warm restart with a fresh seed and no adaptation;
  it is not exact continuation and does not append to the preceding fit.
  Full native pause/resume, checkpoint restoration, optimizer/ELBO histories,
  parallel optimizer/VI runs, and full partial fit recovery remain unimplemented.
  The optional live trace copies published batches and only keeps a bounded
  recent scalar history. It can add overhead compared with a passive monitor.

## Native optimizer and ADVI history capture (2026-12-08)

Base: recovered `pystan2-2.2026.12.5-ipywidgets-dashboard.zip` (archive commit
`1416e2bf9c0e65fc7c8e39fa05cb8f6cdf268636`).

- Private plugin ABI 11 adds an optional numerical history sink; the shared
  service cache hashes the changed ABI header and source files. Rebuild the
  Python extension and model libraries when updating from ABI 10.
- Optimizers opt in to native `save_iterations` rows; ADVI captures the
  diagnostic writer's iteration, elapsed time and ELBO by default. Rows are
  retained separately from the optimum or approximate posterior draws. No
  rounded text parsing or extra ELBO evaluations are used.
- The bridge was compiled locally with GCC, CPython 3.13 and the available
  pybind11 3.0.1 headers (not the pinned 3.1.0); the synthetic native plugin
  was built using the changed ABI. It verifies history transport and output
  schemas, not Stan's numerical algorithms.
- Ruff 0.17.6 `format --check` and `check`: passed.
- `python -m pytest -q -m 'not native' --disable-warnings`: **131 passed,
  31 skipped, 54 deselected**. This includes actual bridge/fixture calls for
  all three optimizer names and both ADVI names, raw float64 history values,
  empty ADVI history, labeled history, disabled capture, archive reconstruction,
  and backward reading of schema-1 result archives. In-memory history storage
  and restoration preserve the native float64 bits in the test fixtures.
- New native Stan tests compare deterministic optimization output with and
  without history and ADVI draws with and without history. They are **not
  executed here**: the pinned Stan/Math build tree is unavailable. The
  actual Stan service source changes therefore still need native CI on Linux,
  macOS and Windows. NetCDF/Zarr disk round trips (including the new histories)
  remain unexecuted here because h5netcdf and zarr are not installed; the
  in-memory xarray DataTree round trips passed. ipywidgets is also unavailable.
- Capture is not live monitoring or an optimizer checkpoint. Opting in to
  optimizer iteration output can evaluate additional generated quantities,
  consume output RNG, and increase runtime and memory; the final generated
  quantities may differ from a final-only run. ADVI diagnostics do not include
  internal variational parameter/gradient trajectories. Pathfinder, Laplace
  Hessian records, live history streaming and exact continuation are still
  separate tasks. No WASM implementation or browser validation is included.

## Live histories, structured diagnostics and independent restarts (2026-12-08)

- Private plugin ABI 12 and result archive schema 3 (reads 1 and 2). Rebuild
  the extension and native model libraries. No new required Python dependencies.
- Optimizer and ADVI histories are published in immutable copied batches;
  Pathfinder uses Stan's structured diagnostic writer, retaining a numerical
  subset with native unconstrained coordinate names and NaN for missing fields.
  The upstream writer does not expose per-iteration ELBO. Laplace retains the
  native mode/gradient/Hessian without extra derivative calculations.
- Independent optimizer/ADVI restarts preassign distinct seeds, deliver user
  callbacks on the calling thread, retain independent result objects and
  support a collection archive. Only converged optimizers with finite objective
  values are eligible for automatic best-run selection. Scores must refer to the
  same target. ADVI scores are noisy and no automatic best fit is chosen.
- ADVI cancellation now checks diagnostic evaluations and saved draw boundaries
  even with history disabled. It cannot interrupt an individual stochastic
  gradient evaluation or the whole adaptation phase before the next callback.
- Local bridge compiled with GCC, CPython 3.13 and pybind11 3.0.1 headers
  (rather than pinned 3.1.0). C++ adapter fixtures compiled and ran on both
  GCC and Clang; the synthetic plugin verifies transport, not Stan algorithms.
- Ruff 0.17.6 formatting and lint passed. Non-native regression suite:
  **146 passed, 31 skipped, 56 deselected**. Three additional disk-archive
  tests were subsequently added and run separately: all skipped because the
  optional h5netcdf/Zarr packages are absent. Tests include live batches,
  callback errors, bounded trace storage, DataTree restoration, serial/parallel
  seed assignment, restart cancellation and diagnostic stop boundaries.
- Actual pinned Stan/Math build tree is unavailable. The 56 native tests,
  including the new structured histories and restarts, have not been executed.
  Actual ipywidgets frontend rendering and disk archive round trips have not
  been validated locally. Linux/macOS/Windows CI remains required.
- Complete optimizer line search/gradient traces, ADVI distribution states,
  Pathfinder ELBO/internal matrices, exact checkpoints and continuation,
  CmdStan CSV interchange and PyStan3 API adapters are not implemented here.


## Cooperative sessions, disk buffers, CSV and PyStan 3 API (2026-12-08)

- Private plugin ABI 13; archive schema remains 3. Rebuild the extension
  and model libraries. No new required Python packages.
- Native callbacks can suspend one service in process, preserving its actual
  C++ stack and RNG. Sampling/optimization gates are before iteration work;
  ADVI gates are after ELBO diagnostics. The budget/schedule cannot be extended
  and there is no portable native checkpoint. ADVI timing includes suspension.
- Optional Fortran-order `.npy` draw allocation, incomplete marker, and
  independently readable numerical batch journal. Incomplete results are
  published rows, not a complete fit. Native histories are still in RAM.
- CmdStan-style sampling CSV exchange and selected PyStan 3 API live in
  separate adapters; CSV imports retain source metadata, not trusted reusable
  tuning or model handles. Real CmdStanPy interoperability is unverified.
- GCC bridge compiled locally with CPython 3.13 and pybind11 3.0.1 (rather
  than pinned 3.1.0), and synthetic plugin rebuilt. Ruff 0.17.6 format and
  lint checks passed. Full non-native pytest run: **159 passed, 35 skipped,
  59 deselected in 42.62 seconds**. Tests exercise cooperative suspension,
  cancellation, partial batch retention, memmapped draws, CSV shapes/values,
  and PyStan 3 array layout. Synthetic fixtures do not establish numerical
  equivalence of real Stan runs.
- Added real-Stan session tests comparing the entire saved output and tuning
  with uninterrupted inference, and comparing optimizer/ADVI output with
  identical history settings (excluding elapsed time for ADVI). Not executed:
  the pinned Stan/Math build tree is unavailable. Actual cross-platform native
  inference, optional storage backends, ipywidgets and performance/memory
  comparisons remain unvalidated locally.
- Complete optimizer/ADVI/Pathfinder internal trajectories, multipath PSIS,
  cross-process exact checkpoints and out-of-core native history storage are
  not part of this update. No WebAssembly changes.

## Public interface completion (2026-12-09)

- Private plugin ABI 14 adds optional accepted initialization vectors. The
  CPython 3.13/GCC bridge was compiled locally with available pybind11 3.0.1
  headers, rather than the pinned 3.1.0, and the synthetic plugin was rebuilt.
  The actual pinned Stan 2.40.0 / Math 5.4.0 sources are unavailable locally.
  The added native initialization test compares explicit starting values and
  saved draws with and without capture; it has not been run. In particular,
  native callback and transform compilation needs CI verification.
- Added mapping-style result access, NumPy summaries, optional diagnostic
  backend, explicit historical PyStan 2 defaults, accepted initialization,
  warm restart helper, model reattachment and bound-data PyStan 3 extensions.
  No mandatory analysis dependencies. Archive schema remains 3 with additive
  optional fields, and the current reader supports older archives.
- CSV supports the listed numerical schemas and legacy sample-file output.
  Unknown termination status is not inferred. CSV does not preserve all native
  diagnostics, tuning or provenance; real CmdStanPy reader/writer exchange is
  not validated.
- Full non-native pytest run: **161 passed, 35 skipped, 60 deselected in
  72.28 seconds**. After final data-fingerprint checking and archive assertions,
  focused bridge and CSV tests: **6 passed, 1 skipped**. Ruff 0.17.6 formatting
  and lint checks passed. In-memory DataTree archive restoration and pickle
  round trips include the accepted initialization and legacy extraction flag.
  Optional disk storage/diagnostic/plotting packages and actual native inference
  remain validation gaps. See `API_COMPATIBILITY.md` for interface boundaries.

## Public interface and ArviZ update - 2026-12-09

- Local Python 3.13, NumPy 2.3.5, xarray 2026.4.0, ArviZ 1.1.0 and
  ArviZ Stats/Base/Plots 1.1.0. Exercised real ArviZ summaries, diagnostic
  statistics, PSIS-LOO and a Matplotlib trace plot on deterministic synthetic
  draw buffers. Checked log-likelihood aliases, independent prior coordinates,
  predictive groups, data types, warmup and the recorded maximum tree depth.
- Checked no-ArviZ DataTree construction, independent approximation sample
  axes, migration-alias dispatch, R dump, async cancellation, and adapter CSV
  loading. The legacy dispatch test uses a stub when legacy ArviZ is absent.
- Full non-native regression before the final two focused adapter/dispatch
  tests: 170 passed, 35 skipped, 60 native deselected (72.07 s). Final focused
  public interface/ArviZ tests: 11 passed. Ruff 0.17.6 formatting and linting
  passed. The native bridge ABI remains 14; this update is Python-only.
- Added independent ArviZ 0.x CI coverage; the existing interop CI targets
  ArviZ >=1.3 and arviz-base >=1.3.1. Neither the old ArviZ installation nor
  the newer CI versions could be installed locally. NetCDF/Zarr dependencies
  and CmdStanPy were unavailable. Real pinned Stan/Math inference and actual
  CmdStanPy exchange still require separate validation. The synthetic fixtures
  do not establish numerical correctness of native Stan algorithms.

## Documentation examples and macOS CI pause (2026-12-09)

- Removed macOS from the active build/test matrix and hosted benchmark dispatch.
  The macOS implementation is retained. The user reported native macOS failures;
  their detailed CI logs were not supplied for this change.
- Reorganized the README into a user guide and technical reference, with runnable
  Normal mean, Eight Schools and regression examples. The Normal example includes
  an independent analytic reference, approximate inference histories, prior
  simulation, standalone generated quantities and native fit archive round trips.
- The Linux/GCC CI job now executes the three examples with short budgets using
  actual Stan, optional storage libraries and current ArviZ. It uploads numerical
  tables and figures. The Unix job timeout was extended from 90 to 120 minutes to
  accommodate up to 30 additional minutes for the examples. The legacy ArviZ job
  also checks documentation example analysis with synthetic results.
- Local Ruff 0.17.6 formatting (including Markdown snippets) and lint checks
  passed. The full non-native suite completed with **176 passed, 36 skipped,
  60 native deselected in 76.13 s**. Focused documentation and ArviZ tests:
  **10 passed, 1 skipped**. Documentation links and Python snippets were checked;
  Eight Schools and regression example plots/tables were generated in tests with
  real result objects built from synthetic draws, using ArviZ 1.1.0 and xarray
  2026.4.0. No synthetic results are published as actual Stan example output.
- Native Stan/Math source and h5netcdf/Zarr remain unavailable in this session,
  so the complete native examples and storage round trips have not run locally.
  Current CI results, ArviZ 0.x/1.3.x, native execution of the example Stan source,
  clean wheel installations and CmdStanPy interoperability remain validation
  items. No inference implementation or private native ABI change (ABI 14).

## Release-completion increment (2026-12-09)

- Private native ABI 15: static HMC (unit, diagonal and dense metrics) and
  multipath Pathfinder with Stan PSIS, plus corresponding result layouts.
  The bridge compiled locally with GCC and pybind11 3.0.1 (rather than the
  pinned 3.1.0); new native service signatures were checked against Stan 2.40.0.
  The actual Stan/Math build tree is unavailable, so real service compilation
  and numerical inference tests remain CI requirements.
- Full non-native regression after the inference and release-check changes:
  **192 passed, 36 skipped, 71 deselected** (78.37 s). After the documentation
  additions, the focused documentation suite had **8 passed, 1 skipped**
  (including three new tests). Ruff 0.17.6 lint and formatting passed.
- Fixture tests cover static HMC diagnostics and tuning, multi-path output,
  CSV exchange, multi-chain session gating/cancellation and disk-backed
  approximation output. Exact-reference SBC and deliberately biased draws
  exercise the calibration report; these do not validate native MCMC.
- Locally installed ArviZ 1.1.0 / xarray 2026.4.0 were used for applicable
  analysis tests. CmdStanPy, optional disk storage, MkDocs and the actual
  wheel build tools were unavailable; the corresponding release CI checks
  and native comparison benchmark have not been executed here. No new
  claims of native speed, memory reduction or statistical equivalence are
  based on fixture results.
- Generated documentation signatures and notebook source were checked
  without executing the notebooks' native inference cells. Published output
  figures require a successful real native example run.
- Exact cross-process checkpointing, dynamically extensible native budgets,
  rejected line-search steps, ADVI distribution-state trajectories and
  complete per-path Pathfinder internals remain unimplemented. Approximation
  draw memmaps do not make all native intermediates or histories out-of-core.
  Canceled runs retain published batches, not always a complete structured
  partial fit. Independent CSV tests cover adapted NUTS; wider external
  compatibility and a hosted documentation version switcher remain open.

## Standalone upstream installation and manual documentation

This update replaces the former CmdStan-source-based bootstrap with separate
pinned Stan, Stan Math, RapidJSON and stanc3 downloads. It preserves ABI 15 and
uses a fresh standalone source directory; the old cache is not modified. The
Unix build includes only Stan Math's compiler flags and library recipes, while
the Windows build retains the native toolchain and private header overlays.
The documentation workflow is manually dispatched from the selected branch;
its generated build-information page and footer identify the checkout SHA.

Local validation (Python 3.13, Ruff 0.17.6):

- Installer and documentation provenance tests: 10 passed. Archives and
  translator downloads were simulated; the streaming SHA-256 calculation was
  tested on actual bytes. Checks cover version mismatches, archive cleanup,
  reuse, rejected old-layout trees, platform asset selection, checksum rejection,
  and actual Git HEAD versus the Actions event SHA.
- Build graph, Windows build fixtures, documentation analysis and staging:
  37 passed, 1 skipped. GCC/Clang compile and link the existing C++ stand-ins
  through the new standalone Makefile adapter; this is not a real Stan build.
- Paired benchmark and benchmark reporting tests: 12 passed.
- Ruff formatting and linting, Python compilation and documentation staging
  passed. The previous optional storage dependency skip remains.

Network access to GitHub from the local build environment is unavailable;
real upstream archive extraction, stanc3 execution, native Stan compilation,
Windows builds, clean wheel installation and full MkDocs HTML rendering remain
CI validation requirements. Source archive SHA-256 values are recorded, not
compared against pinned source digests. Downloaded stanc3 release binaries are
checked against published release digests. CmdStan reference comparisons remain
optional and use a separate installation only when explicitly selected.

## Space-safe native build paths

Linux automatically uses a separate native argv-based build cache for spaced
source/tool paths (or `PYSTAN_BUILD_BACKEND=direct`). TBB 2020.3 is the sole
remaining Make build in that backend and is compiled in a private space-free
scratch directory. The final library and all model artifacts remain in the
requested cache. Windows uses the existing native compiler and linker backend.
The ordinary Linux Make backend is retained; macOS CI remains disabled.

- Final focused run: 27 passed across Linux spaced-path fixtures, Windows
  build fixtures, offline installer and documentation-provenance tests.
- Four Linux fixture combinations use actual GCC/Clang, PCH on/off, spaced
  compiler/Make/header/cache paths, native SUNDIALS/TBB stand-ins, cached
  service/model objects and a fresh-process runtime-library load.
- The GCC Make graph with PCH and LTO enabled passed separately. An initial
  25-test build group also passed; a later larger combined run timed out,
  so these results are not a completed full-suite regression.
- CI now uses an actual spaced Stan cache for Linux/Clang and installed
  Windows profiles, while GCC retains the existing space-free Make route.
- Ruff 0.17.6 formatting and linting passed. No inference ABI change.

Real upstream TBB/SUNDIALS, Stan compilation and actual Windows runtime
execution remain unverified locally. The fixture tests are not proof of a
successful full upstream build. Full CMake migration is intentionally deferred;
CMake/Ninja still build the Python extension.

## Advanced output storage and partial recovery (2026-12-09)

- Private Stan model-library ABI remains 15; the pybind11 extension must be
  rebuilt because its private history buffer and polling interfaces changed.
  Existing compatible compiled model libraries need not be rebuilt. No new
  mandatory dependencies and no change to archive schema 3.
- Compiled the actual bridge on Linux with GCC and locally available pybind11
  3.0.1 headers (rather than the pinned 3.1.0). Compiled synthetic native
  fixture tests verify direct memory-mapped optimizer, ADVI, single-path
  Pathfinder and Laplace history output, bounded publication copies, empty
  ADVI histories, independent restart paths, cancellation, and approximation
  draw publication without the ADVI center row.
- Structured partial snapshots preserve actual row counts, chain/run IDs,
  native scalar columns and warmup boundaries; older journal files still
  load. They do not reconstruct a complete fit, original RNG or adaptation
  state. The snapshot materializes published batches; read_batches is the
  streaming reader. A history file left incomplete requires a journal for
  safe recovery of the published prefix.
- A counting xarray backend verifies selective lazy indexing, no raw draw
  reads at construction, eager reconstruction on demand, and close behavior.
  NetCDF/Zarr v2/v3 backend tests are included, but skipped locally because
  the optional h5netcdf and Zarr packages are unavailable. Dask is optional
  and was not tested locally. Restart collection selective access was tested
  using an in-memory archive tree.
- Final non-native regression: **232 passed, 39 skipped, 73 deselected**
  (59.39 s); final focused storage/session/restart tests: 31 passed, 7 skipped.
  Documentation and provenance tests: 10 passed, 1 skipped. Ruff 0.17.6
  formatting and lint checks passed.
- Native Stan/Math build tree unavailable locally; two new real-Stan tests
  verify numerical history equivalence, publication and multichain recovery
  in CI. Actual Windows native compilation and NetCDF/Zarr round trips are
  still CI requirements. No claims of native speed or fixed peak RAM: memory
  mapping moves numerical storage out of the C++ history vector, but OS page
  caching, intermediate native states, copying, analysis and restart callback
  queues still consume memory. The journal is not an fsync transaction log.
- Exact serializable checkpoints, explicit mutable native algorithm objects,
  dynamically extensible iteration budgets, rejected optimizer line searches,
  ADVI distribution state trajectories, unresampled multipath proposals and
  multipath per-path histories remain separate native development work.

## Multipath Pathfinder proposals and histories (2026-12-09)

- Private native model-library ABI is now **16**. Rebuild the pybind11 bridge
  and model libraries; the common source hashes invalidate old cache entries.
  The archive schema remains 3, with optional multipath history metadata;
  older archives still load in the new reader.
- Stan 2.40's multipath service supports both native PSIS resampling and a
  non-resampling branch, and accepts independent structured diagnostic writers
  for the paths. The implementation uses these callbacks, not a second run of
  Pathfinder. The single-path numerical history schema is unchanged. Multi-path
  histories append a path ID; incomplete records are not published. Interleaved
  history batches share the existing locked history sink.
- Raw proposals are not posterior samples. The raw mode requires exactly the
  configured draw count from every path. Allocation markers remain incomplete
  on failures, and journals permit recovery of committed batches. Raw and PSIS
  are alternative upstream execution modes, not simultaneous exports from a
  single run. Target log densities may be NaN when calculate_lp is disabled.
- The C++ pybind11 bridge compiled with GCC and locally available pybind11
  3.0.1 headers, rather than the pinned 3.1.0. Synthetic plugin tests cover
  interleaved path histories, disk mappings, proposal counts, missing densities,
  separate notebook traces, partial journals, numerical CSV and DataTree
  archive round trips, and rejection of raw proposals by posterior summaries.
- Full non-native regression before final refinements: **236 passed, 39 skipped,
  75 native tests deselected** (59.73 s). Final focused storage, bridge,
  notebook and documentation regression: **106 passed, 10 skipped** (8.44 s).
  Ruff 0.17.6 lint and formatting passed.
- The pinned Stan and Stan Math toolchain is unavailable locally. Three new
  real-Stan cases verify capture/no-capture equivalence, per-path history and
  disk reopening, raw proposal counts, and parallel raw output without full
  target density evaluation. These have not yet been executed. Native service
  compilation, real numerical results, Windows execution and optional disk
  archive backend testing remain CI requirements.
- Optimizer rejected line-search instrumentation, ADVI distribution-state
  trajectories, Pathfinder ELBO and variable-size matrix histories, mutable
  native algorithm state, dynamic budgets and exact serializable checkpoints
  remain separate development work.

## Native optimizer evaluations and ADVI distribution state (2026-12-09)

- Private model-library ABI **17**, result archive schema **4**. Rebuild the
  bridge and model libraries. The archive reader supports schemas 1-4; the
  existing history schemas and callback interfaces are unchanged.
- Private content-addressed overlays of three pinned Stan headers capture
  BFGS/LBFGS objective and gradient evaluations and ADVI distribution states.
  The downloaded headers are unmodified. Unique anchor checks fail closed if
  the expected source differs. No extra density/gradient/RNG calls are added.
  The hooks observe accepted and rejected candidates, including failed domain
  evaluations, but do not capture pre-optimizer initialization attempts, Newton
  evaluations or the ADVI eta adaptation trials. Capture is optional; the
  optimizer has a retained-row cap and ADVI has a snapshot stride. Packed
  fullrank factors still require quadratic storage per snapshot. Detailed
  traces are available on completed results, not in the live history callback
  or partial-result recovery. They are not exact resumable checkpoints.
- GCC compiled the bridge using available pybind11 3.0.1 headers rather than
  pinned 3.1.0. Synthetic plugin tests exercise the actual hooks and bridge,
  native callback counts, rejected candidates, domain failures, parallel scope
  isolation, capped traces, disk maps, state stride and final snapshot, packed
  covariance reconstruction, independent restarts and archive reconstruction.
  These tests compare synthetic capture/no-capture results. Ten focused trace
  tests passed, including explicit older-schema-3 history recovery.
- Non-native regression before final refinements: **244 passed, 39 skipped,
  80 native tests deselected** (60.61 s). Final non-native regression:
  **247 passed, 39 skipped, 80 native tests deselected** (60.71 s).
  Ruff 0.17.6 lint and formatting passed.
- The full pinned Stan and Math trees are unavailable locally. Four new real
  Stan test parametrizations check trace/no-trace numerical equivalence and
  the captured gradients/distributions. Compiling the generated overlay against
  Stan, real numerical equivalence, Windows execution and actual optional
  NetCDF/Zarr archive testing remain CI requirements. The fixture tests alone
  cannot establish native numerical equivalence.
- Pathfinder ELBO and variable-sized matrix histories, Newton evaluation
  histories, explicit mutable native state, dynamic budgets and exact
  serializable checkpoints remain separate development work.

## Newton, eta adaptation and Pathfinder approximation traces (2026-12-09)

- Private native ABI **18**, result archive schema **5** (reader supports
  schemas 1-5). Rebuild both the extension and the model libraries.
- Opt-in observational hooks capture Newton base and backtracking evaluations,
  ADVI initial/candidate ELBOs and selected eta, and per-path Pathfinder ELBO
  and Taylor factors. They add no explicit model, derivative or RNG calls.
  The existing trace and history schemas remain unchanged. Failed evaluation
  payloads do not reuse stale gradients. Missing Taylor fields are NaN.
  Pathfinder matrix capture is independent of scalar capture and is bounded
  by the configured history size and parameter count.
- Detailed optimizer, ADVI-state and Pathfinder rows can be published through
  `on_trace` and displayed in the notebook. Eta adaptation is returned on
  completion; detailed traces are not yet a part of cancellation journals.
  The detailed Newton Hessian, per-step eta adaptation trajectories, temporary
  Pathfinder quasi-Newton updates and exact resumable algorithm state are not
  retained. CSV does not preserve these histories.
- GCC compiled the pybind11 bridge with the locally available 3.0.1 headers
  rather than the pinned 3.1.0. GCC and Clang diagnostic adapter tests and
  synthetic plugin tests exercise the hooks, live callbacks, mapped storage,
  dense/low-rank proposal covariance, archive reconstruction and isolation
  between paths. Full non-native regression before final refinements:
  **263 passed, 39 skipped, 85 native tests deselected** (55.70 s). Final focused
  regression including schema-4 backward compatibility and documentation:
  **48 passed, 3 skipped, 15 deselected** (8.53 s). Ruff 0.17.6 lint and
  formatting passed.
- Actual pinned Stan/Math source trees were unavailable locally. Five added
  real-Stan test parametrizations are pending CI; their native compilation
  and numerical equivalence are not established by the synthetic tests.
  Windows and optional on-disk NetCDF/Zarr archive integrations also require
  CI. No mandatory dependency was added. Dynamic native budgets, explicit
  algorithm objects and serializable checkpoints remain separate work.

## Explicit algorithm state and checkpoints (2026-12-09)

- Private native ABI **19**, fit archive schema **5** unchanged. The new
  algorithm-state archive has its own schema 1. Rebuild the extension and
  compiled model libraries. No new mandatory dependency.
- Persistent L-BFGS and BFGS wrap the pinned Stan minimizer's step method;
  checkpoints retain the curvature update and previous line-search state.
  Meanfield/fullrank ADVI use native gradient, ELBO and eta-adaptation methods
  with explicit caller-controlled stochastic ascent. Fixed-tuning NUTS owns a
  native sampler and advances one chain using the upstream transition and sample
  writer. These are separate from the existing fixed-budget service sessions.
- Built the pybind bridge with GCC and locally available pybind11 3.0.1 (not
  pinned 3.1.0). The 23 focused explicit-state tests passed, including synthetic
  plugin bitwise split/restore equivalence, separate-process continuation for
  each algorithm, snapshot RNG isolation, provenance and integrity checks.
  The actual Boost 1.83 MIXMAX codec test passed under GCC and Clang: 6,144
  checkpoint states per compiler, including the exhausted cursor, each tested
  with 31 subsequent exact draws. This does not substitute for the pinned
  Boost version in the real Stan/Math build.
- A full non-native regression timed out during the build-graph cases after
  reporting a fixture failure. Fixed the test's assumption about the ordering
  of instrumentation anchors. Then 61 focused tests passed, one skipped.
  Reduced regression, excluding `test_single_model_make_graph` and all of
  `tests/test_linux_build.py`: **276 passed, 39 skipped, 107 deselected**
  (23.63 s). The deselected count includes 99 real-Stan cases and eight Make
  graph cases; ignored Linux-build tests are not included in that count.
  Ruff 0.17.6 lint and formatting passed.
- The complete pinned Stan/Math tree is not available locally. Fourteen new
  real-Stan parametrizations cover L-BFGS/BFGS, meanfield/fullrank ADVI,
  diagonal/dense/unit NUTS, generated-quantity RNG and split/restore equality.
  Actual Stan compilation, cross-platform inference, optional storage and
  complete build-graph validation remain CI requirements. The fixture does
  not prove actual Stan numerical equivalence.
- Checkpoints require trusted input, the exact compiled model binary, original
  data/settings and a compatible numerical runtime. Neither cross-platform
  bitwise portability nor checkpoints of ordinary inference services are
  promised. Newton, adaptive warmup, in-flight line search/eta adaptation/NUTS
  transitions and automatic history retention are not supported by this
  explicit-state API. Failed or nonfinite states cannot be checkpointed.

## Adaptive NUTS warmup checkpoints (2026-12-09)

- Private native ABI **20**, fit archive schema **5**, checkpoint envelope
  schema **1**, native sampler payload version **2**. All compiled libraries
  must be rebuilt. Older checkpoints require the exact older binary and
  extension; checkpoint compatibility across a rebuild is not promised.
- The explicit sampler can own Stan's adaptive unit, diagonal or dense
  NUTS object and its actual adaptation machinery. The warmup schedule is
  fixed at creation; posterior budgets remain extendable. All transitions
  emit transformed parameters and generated quantities, including warmup.
  Warmup blocks are separate DataTrees, never ordinary posterior fits.
- Checkpoints retain the current nominal step size, inverse metric, dual
  averaging, effective adaptation windows and Welford accumulator state.
  The codec uses standard C++ pointers to protected members formed inside
  derived-class contexts; no raw C++ object serialization, unsafe cast,
  or alterations to adaptation equations. Fixed-tuning samplers do not
  instantiate unused covariance estimators. Nonfinite states fail closed.
- The local bridge compiled with GCC and available pybind11 **3.0.1**,
  rather than pinned 3.1.0. Final focused checkpoint/codec suite:
  **53 passed**. Synthetic native plugin tests verify all metric layouts,
  split/restore continuity, warmup boundaries, evolving tuning, changed
  schedule rejection, separate-process restoration and output separation.
  The actual adaptation codec compiled under GCC and Clang against
  synthetic protected-state fixtures, with 82 boundary cases per compiler
  (41 each for vector and matrix accumulators) and corrupt payload checks.
  These fixtures are not real Stan adaptation algorithms.
- Final reduced non-native regression: **306 passed, 39 skipped, 119
  deselected** (26.68 s). Ran with `-m 'not native' --ignore=tests/test_linux_build.py
  -k 'not test_single_model_make_graph'`. The deselected count comprises 111
  real-Stan cases and eight slow Make cases; ignored Linux-build tests are
  not in this count. Ruff 0.17.6 lint and formatting passed.
- Added twelve real-Stan CI parametrizations (three metrics and four
  warmup schedules), comparing split/restore at initial, window,
  warmup-end and posterior boundaries, generated quantities, ordinary
  service equivalence with zero initialization radius, and one fresh
  interpreter restore. The pinned Stan/Math tree could not be downloaded
  locally (DNS unavailable); actual native compilation, numerical
  equivalence, Windows and storage validation remain pending.
- Explicit single-chain state only. No mid-transition checkpoints,
  dynamic extension of the adaptation schedule, static-HMC or Newton
  explicit states, multichain checkpoint containers, or ordinary-service
  checkpointing. No new required dependencies.

## Explicit static HMC, Newton and multichain collections

- Native ABI 21: explicit static HMC uses the upstream sampler with all three
  metrics and fixed/adaptive tuning. Its checkpoint retains the actual
  independent leapfrog count, not a reconstruction from nominal epsilon.
  Explicit Newton invokes Stan's `newton_step` and records its accepted
  gradient through the existing overlay. Its convergence tolerance is an
  absolute proportional-objective change; no gradient reevaluation on restore.
- Compiled the pybind11 bridge using locally available headers (3.0.1) and
  exercised the synthetic native plugin. Added 25 Python bridge cases for
  static HMC, Newton, serial/parallel synchronized chains, strided shared
  memory maps, separate-process checkpoint recovery, block iteration and
  failed-output protection. The actual static field access and Newton wrapper
  were also compiled and exercised with small stand-ins under GCC and Clang
  (two additional cases). These are not real Stan numerical equivalence tests.
- Reduced non-native regression reported **333 passed, 39 skipped, 129
  deselected in 31.32 s**. The command wrapper timed out after the pytest
  summary was written; a clean process exit was not confirmed. Command:
  `python -m pytest -q -m 'not native' --ignore=tests/test_linux_build.py
  -k 'not test_single_model_make_graph'`. 121 real-Stan cases and eight slow
  Make cases were deselected; the Linux build test module was excluded.
  Ruff 0.17.6 lint/format and Git diff checks passed.
- Ten new real-Stan test cases cover static HMC fixed/adaptive checkpoint
  equality for all metrics, Newton with/without Jacobian adjustment, and
  synchronized NUTS/static-HMC collections with direct disk-backed blocks.
  Native source compilation and numerical equivalence are pending CI; the
  pinned Stan/Math source tree was unavailable locally. No new required
  dependencies; fit archive schema 5 is unchanged.
- Explicit single-chain and collection blocks can be written to new `.npy`
  files. Iterators expose completed block/step boundaries, not in-flight
  service callbacks. ADVI snapshot output is disk-backed; eta adaptation
  itself is not checkpointable. Explicit Pathfinder, mid-step checkpoints,
  live explicit-session notebook controls and recovery of valid sub-blocks
  after a failure remain outside this update. A failed sampler block requires
  restoring a prior checkpoint.

## Deferred ADVI adaptation and explicit Pathfinder checkpoints

- Native ABI 22. Deferred meanfield/fullrank eta adaptation preserves the
  candidate counter, candidate update count, initial and candidate ELBO,
  variational state, gradient accumulator and RNG. Adaptation is opt-in and
  phase-separated from training. The explicit driver rejects nonfinite states;
  its checkpoint boundary is a completed stochastic update, not an in-flight
  model evaluation. The existing eager adaptation path remains available.
- Explicit single-path and independent multipath Pathfinder retain native
  L-BFGS memory, curvature history, current and best Gaussian factors, ELBO
  information and search RNG. Snapshot draws use an independent seed. Raw
  multipath proposals are the default, with optional native PSIS resampling.
  This explicit search is not a bitwise reproduction of the batch service:
  it uses a consistent initial gradient-curvature convention and fresh
  snapshot proposals. Initialization is zero by default; supply distinct
  initial positions for deliberately dispersed paths. A collection snapshot
  requires all paths to have a valid best approximation. PSIS weights and
  resampling indices remain in memory even with disk-backed proposal arrays.
- Compiled the Python bridge with available pybind11 3.0.1 headers, rather
  than pinned 3.1.0. Focused eta/Pathfinder/variational checkpoint tests:
  **28 passed**. The C++ eta controller was exercised with GCC and Clang
  fixtures. Python tests use a synthetic native plugin, including synthetic
  PSIS transport; they do not establish numerical equivalence with Stan.
- Reduced non-native regression completed in two cleanly exited groups:
  **87 passed, 4 skipped, 134 deselected** (9.52 s) for test_build.py,
  test_bridge.py and test_native.py, using `-m 'not native' -k 'not
  test_single_model_make_graph'`; **268 passed, 35 skipped, 4 deselected**
  (26.69 s) for the other modules, excluding test_linux_build.py.
  Combined: **355 passed, 39 skipped, 138 deselected** (130 native cases
  and eight slow Make cases; Linux build module excluded). Initial combined
  execution timed out; two diagnostic-writer stand-in tests were isolated
  from the additional native Pathfinder driver dependencies and then passed.
- Nine real-Stan CI parametrizations were added for deferred adaptation
  versus eager adaptation, candidate-boundary checkpoints, explicit dense
  and low-rank Pathfinder approximations, multipath proposals and native
  PSIS resampling. The pinned upstream source APIs were inspected, but the
  full Stan/Math build tree was unavailable locally. Real native service
  compilation, numerical equivalence, Windows and storage integration
  remain pending. No new required dependencies; fit archive schema 5 and
  checkpoint envelope schema 1 are unchanged. ADVI native payload version 2,
  explicit Pathfinder payload version 1. Earlier checkpoints require their
  original compatible binary. Mid-step checkpoints, live explicit-session
  notebook controls and recovery of valid sub-blocks remain out of scope.

## Transactional explicit inference runs

- Added `CheckpointRun` and `RunStatus` over the six existing explicit
  session/collection classes. Synchronous and Future-based block execution,
  cooperative pause, single-writer locking, process restart, and explicit
  recovery of an uncommitted block share the same commit path. Native ABI 22,
  standalone checkpoint schema 1 and fit archive schema 5 remain unchanged.
- Every completed sampler block retains its full native float64 output with
  warmup phase, offsets, chain IDs and provenance. The native checkpoint and
  output are published in one numbered directory. Historical state snapshots
  and combined detached fits can be reconstructed after reopening. The runner
  uses local filesystem atomic rename; it is not a guarantee of persistence
  after power failure or a network filesystem transaction service. No new
  required packages. Retention/compaction and the live widget are still pending.
- Focused synthetic bridge tests: **15 passed**. They exercise single and
  multichain NUTS/static HMC, optimizer, ordinary and deferred-adaptation ADVI,
  single and multipath Pathfinder, exact native payload and draw equality,
  asynchronous pause, writer exclusion, output corruption detection, injected
  I/O failure and recovery, and a forced subprocess exit between checkpoint
  creation and output publication. They do not prove numerical correctness of
  Stan itself. Six additional real-Stan parametrizations are included in CI.
- Reduced local non-native regression, using the existing synthetic C++
  fixture and pybind11 3.0.1 headers, in two cleanly exited groups:
  **87 passed, 4 skipped, 140 deselected** (10.49 s) in test_build.py,
  test_bridge.py and test_native.py with `-m 'not native' -k 'not
  test_single_model_make_graph'`; **283 passed, 35 skipped, 4 deselected**
  (30.09 s) in the remaining modules excluding test_linux_build.py.
  Combined **370 passed, 39 skipped, 144 deselected**. Full native Stan,
  Windows/macOS, optional storage backends, pinned Ruff 0.17.6 and pinned
  pybind11 3.1.0 were not available locally. Mid-transition, mid-gradient
  and mid-line-search checkpoints are outside this update.

## Persistent notebook inference dashboard

- `model.notebook(checkpoint_dir=...)` selects `CheckpointNotebookInference`
  over the existing transactional runner. Start/open, pause, resume, additional
  draws/steps, checkpoint export, bounded committed traces, and close/awaited
  writer-lock release share the existing journal. No native ABI, checkpoint
  schema, or mandatory dependency changes. The service dashboard remains
  available with its original warm-restart semantics.
- The persistent dashboard defaults to 1000 sampler warmup transitions and
  deferred ADVI eta adaptation when enabled. The local UI step request is not
  stored in the journal. Approximation traces contain observed committed
  snapshots, not every intermediate native evaluation. MCMC tails decode only
  the required recent posterior blocks. The combined result can be deferred
  and assembled out of core on demand.
- Local focused run: **36 passed, 3 skipped** across test_checkpoint_notebook.py,
  test_checkpoint_run.py and test_notebook.py. Includes ten new synthetic
  dashboard cases and one new tail/export case. Tests check exact native state
  and posterior equality, pause during both sampler phases and deferred ADVI,
  remaining-budget accounting, recovery after I/O failure, cancellation of an
  asyncio waiter, cross-process reopening through the underlying journal,
  nonblocking close during preparation, checkpoint export, and bounded traces.
  The synthetic ADVI comparison uses identical deferred adaptation settings;
  the eager and deferred synthetic fixture paths are not equivalent.
- Comparable reduced local non-native regression in two cleanly exited groups:
  **87 passed, 4 skipped, 141 deselected** (8.96 s) in test_build.py,
  test_bridge.py and test_native.py using `-m 'not native' -k 'not
  test_single_model_make_graph'`; **294 passed, 36 skipped, 4 deselected**
  (30.07 s) in the remaining modules excluding test_linux_build.py.
  Combined **381 passed, 40 skipped, 145 deselected**. A preceding combined
  invocation stalled near the end and timed out; no result is claimed for it.
- Compiled the local bridge with GCC and torch-provided pybind11 3.0.1 headers.
  Real Stan, pinned pybind11 3.1.0, pinned Ruff 0.17.6, actual ipywidgets and
  Windows/macOS were unavailable locally. Real-widget and real-Stan dashboard
  cases are included for CI; the local widget stub enforces event-loop-only
  UI mutations. Retention/compaction, complete non-sampler traces and
  within-transition checkpointing remain pending.

## Fixed-tuning static HMC leapfrog continuation

- Opt-in `SamplerSession.advance_leapfrogs()` and its traced variant retain
  the pending proposal and original rejection state across complete leapfrog
  boundaries. The production helper uses the native Stan 2.40 Hamiltonian,
  integrator and momentum RNG, and preserves the conditional Metropolis uniform
  and generated-quantity sequence. The ordinary `transition()` path remains
  the independent baseline. Complete native payloads retain the existing
  format; in-flight payloads append a bounded, versioned binary64 suffix.
  Intermediate nonfinite proposal values are serialized as IEEE bits rather
  than sanitized. Completed-state finite validation is unchanged.
- `CheckpointRun.advance_leapfrogs()` and opt-in `leapfrog_block_size` on
  `advance`/`submit` publish state-only schema-4 generations, with an explicit
  cursor and zero draw budget, followed by a separate committed draw. Native
  event archives, rolling retention, callback metrics, journal recovery and
  the persistent notebook's pause/resume controls support this mode.
- Local targeted regressions in two groups: **90 passed, 1 skipped** (12.47 s)
  for substep, continuation codec, journal, progress, native-event and
  checkpoint notebook tests; **88 passed, 3 skipped** (14.70 s) for sampler
  state, existing explicit algorithms, documentation, public interface,
  service notebook, boundary codecs and RNG checkpoint tests. Combined:
  **178 passed, 4 skipped**. This includes 19 new synthetic bridge/widget
  tests and two compiler parametrizations of the production continuation
  helper against a small deterministic test Hamiltonian. Tests exercise every
  cursor, exact state and RNG continuation with GCC and Clang, malformed
  payloads, rejection with nonfinite proposals, process exit before partial
  publication, retention, and pausing immediately before acceptance.
- Pinned Ruff 0.17.6 `ruff check .` and `ruff format --check .` pass. The model
  binary needs rebuilding; the existing ABI-22 bridge functions and struct
  sizes are unchanged. No new required dependencies. Older binaries remain
  usable for complete-transition calls; partial stepping requires the new
  model binary, and restoring any checkpoint still requires its exact binary.
- Eight new real-Stan CI parametrizations cover unit/diagonal/dense metrics
  with and without jitter, every supported split, generated quantities,
  complete event arrays, a rejected proposal with a nonfinite potential, and
  journal continuation in a new process. Full native Stan compilation and
  those real-Stan comparisons, real widgets and Windows/macOS execution were
  not available locally. The stand-in Hamiltonian and synthetic bridge do
  not establish real-Stan bitwise equivalence.
- Scope is fixed-tuning, single-chain static HMC with `num_warmup=0`. Adaptive
  static HMC (including post-adaptation sessions), multichain substep
  orchestration, ADVI/optimization/Pathfinder internals, NUTS tree frames and
  interruptions within a single leapfrog/model evaluation remain pending.

## ADVI Monte Carlo-attempt continuation

- Both meanfield and fullrank explicit ADVI sessions can suspend inside the
  gradient or scheduled ELBO Monte Carlo loop, including deferred eta-search
  updates. The independent ordinary Stan 2.40 path remains the default. The
  partial-state suffix retains successful/dropped counters, raw ordered sums,
  RNG state, and tentative gradient/accumulator state. The public approximation
  and completed iteration/ELBO remain unchanged until the update finishes.
  The tentative family for a partial ELBO is reconstructed using the same
  deterministic update expression, without model or RNG calls. Completed
  native checkpoint bytes retain their original format.
- `advance_evaluations()` and its traced variant stop after at most the
  requested attempts of one update; a dropped sample consumes one attempt.
  `advance()`/`adapt()` finish a pending update as part of their requested
  update budget. `CheckpointRun.advance_evaluations()` and opt-in
  `evaluation_block_size` on `advance`, `adapt`, `submit`, and the persistent
  notebook commit partial schema-5 generations with zero completed-update
  budget. Only completed updates enter scalar diagnostic history. Native
  event archives remain available after retirement of the corresponding state.
- Actual pinned Stan 2.40.0/Stan Math 5.4.0 sources were available locally for
  this revision. **26 passed** in `tests/test_advi_mc_substeps.py` (1.58 s
  after cached compilation) with Linux x86-64, Python 3.13.5, Clang 17 `-O2`,
  and the bridge compiled with GCC 14.2 and locally available pybind11 3.0.1
  headers. Tests include both families, all seven interruption boundaries
  in an eight-attempt update, skipped ELBO cadence, excess budgets, deferred
  eta-search ELBO interruption, successful retry continuation, retry
  exhaustion, malformed native and journal cursors, cross-process journal
  recovery with a forced exit before commit publication, retention, and
  notebook pause/resume using the event-loop-checked widget stub. Comparisons
  use byte-identical complete native states, native event arrays (including
  NaNs), and generated-quantity result draws against the original native
  path. An initial run had one test assertion failure because the default
  retention policy keeps generation zero; the corrected test explicitly sets
  `keep_initial=False`. No algorithm change was required for that failure.
- Local targeted non-native regression: **189 passed, 8 skipped** (18.29 s)
  in test_checkpoint_run.py, test_checkpoint_progress.py,
  test_checkpoint_notebook.py, test_evaluation_trace.py,
  test_static_hmc_substeps.py, test_bridge.py, test_notebook.py,
  test_public_interface.py and test_documentation.py. Documentation tests
  were rerun after the new examples were added: **8 passed, 1 skipped**.
  Ruff 0.17.6 lint and formatting checks pass. No OOM kills were observed.
- The ABI number remains 22, but the optional Monte Carlo entry point
  requires rebuilt Python bridge and model binaries. Older binaries remain
  usable for ordinary complete-step calls. Checkpoints require their exact
  original model binary. The initial deferred adaptation ELBO, eager
  adaptation, individual model evaluations, and result generation are not
  interruptible. The full native suite, GCC-optimized Stan build, Windows,
  macOS, pinned pybind11 3.1.0 and actual widget frontend were not validated
  locally. The standard native CI job includes the 26 new cases.

## Wolfe searches, Pathfinder candidates, NUTS trees and chain collections

- Opt-in BFGS/LBFGS Wolfe trial continuation preserves the expansion/zoom
  bracket, interpolation, trial vectors, counters and reset/retry state.
  The ordinary Stan optimizer remains the numerical reference. Single-path
  Pathfinder uses the same continuation and stores its generated proposal
  matrix, candidate factors and evaluated density prefix; the remaining
  proposals do not need to be generated again. The last completed iterate
  and best approximation remain visible during a partial update. The
  evaluation-attempt API and persistent notebook use schema-7 journal
  generations (`evaluation_advance`) with zero completed-update budget.
- Opt-in NUTS continuation replaces the live recursion stack with a depth-first
  stack of pending merges, phase-space endpoints, proposal weights, acceptance
  sums, cursor and direction. It runs all merges and RNG decisions reached
  after each leaf atomically. Fixed tuning and adaptive warmup support unit,
  diagonal and dense metrics; ordinary Stan remains the reference. Single
  chains use existing schema-4 partial commits. Collections commit all
  members together using schema 6 and an ordered cursor vector. Finished
  trajectories wait without additional model/RNG calls, and all chains
  publish one completed transition together. The original complete-step
  payloads remain unchanged. The ABI is still 22; rebuilt model binaries and
  the optional evaluation entry point introduced with ADVI are required.
- Native verification on Linux x86-64, Python 3.13.5, Clang 17 `-O2`, Stan
  2.40.0 / Stan Math 5.4.0, existing ABI-22 bridge: **64 passed** (45.75 s,
  warm compilation cache) in `test_wolfe_substeps.py`,
  `test_pathfinder_substeps.py`, `test_nuts_substeps.py`,
  `test_advi_mc_substeps.py`, and `test_adaptive_static_hmc_substeps.py`.
  The new 26 tests cover six Wolfe configurations, dense/sparse Pathfinder
  with and without rejected densities, six fixed-tuning NUTS configurations,
  adaptive NUTS for all three metrics, different per-chain trajectory lengths,
  synchronized warmup/posterior draws, retention, journal publication and
  reopening, and a forced subprocess exit during a Wolfe commit. They compare
  completed native checkpoint bytes, numerical outputs and (where traced)
  native event arrays against the ordinary Stan path. An initial NUTS test
  fixture used a list instead of the required service-selection string;
  another test called the keyword-only journal result API positionally.
  Both fixture errors were corrected before the successful combined run.
- Local targeted non-native regression: **320 passed, 8 skipped** (40.43 s),
  covering the bridge, journal, progress, notebook, trace, explicit state,
  RNG/trajectory/state codecs, public interface and documentation tests.
  Two additional focused synthetic multichain tests passed (1.84 s):
  forced process termination before publishing the joint partial checkpoint,
  cursor corruption detection, and a second-member failure after another
  chain had advanced. Recovery preserves the last synchronized checkpoint
  and reproduces the reference draws. Pinned Ruff 0.17.6 lint and formatting
  pass. Notebook tests use the widget stub, not a live frontend.
- Scope limitations: Newton and multipath Pathfinder do not support
  evaluation-level continuation. Candidate factor construction and Gaussian
  batch generation, individual model evaluations, initialization, sampler
  step-size searches, NUTS merges between leaves and final result generation
  remain atomic. Synchronization waits for the longest active trajectory in
  a collection. Full native regression, GCC-optimized Stan, Windows/macOS,
  pinned pybind11 3.1.0, and a live notebook frontend are not validated here.

## Stage 9 - interruption stress tests and NUTS cost measurements (2026-12-10)

Base revision: `c36a6f7` (Wolfe/Pathfinder/NUTS/multichain continuation).
This stage adds validation and benchmark infrastructure, not a new numerical
algorithm, native ABI, checkpoint format or mandatory dependency.

Local Linux x86-64, Python 3.13.5, Clang 17 `-O2`, Stan 2.40.0 / Math 5.4.0:

- Full pre-existing native collection: **229 passed, 4 skipped, 2 failed**
  in 319.30 s. The two failures were `test_optimize` and
  `test_arviz_native_file`, both caused by missing `h5netcdf` at NetCDF
  serialization. Three independent CmdStan tests and the live notebook test
  skipped. No numerical continuation comparison failed.
- Full non-native collection: **461 passed, 40 skipped** in 91.18 s. Skips
  include missing h5netcdf/Zarr/ipywidgets, absent explicit Eigen include path,
  and tests for other inference/ArviZ configurations.
- New native randomized/structural/benchmark tests: **22 passed** in 41.75 s.
  Six Hamiltonian configurations cover 384 individual chain transitions
  (288 warmup); both ADVI families, BFGS/LBFGS and single-path Pathfinder
  use two reproducible scheduling seeds each. Native state and draw byte
  identity are verified after actual repeated restoration; event counts and
  array values agree with independent ordinary execution. The five partial
  native codecs reject 35 known malformed payloads with rebuilt outer hashes.
- Two additional randomized journal recovery tests passed in 11.97 s,
  recovering from 12 pre-publication I/O failures (6 per algorithm), including
  warmup and posterior draw commits. All retained histories, chain order,
  evaluation events and final native payloads match ordinary execution.
- Initial test development exposed a fixture registration error and a
  Pathfinder seed where neither path found a successful approximation. The
  final test checks identical unavailable-result behavior as well as successful
  results. No algorithm behavior was changed to satisfy these tests.
- Ruff 0.17.6 lint and formatting passed. No out-of-memory events in the
  native regression and benchmark preparation.

The full CI dependency extras and native Windows/GCC/macOS runs remain needed.
These are same-build deterministic regression tests, not cross-build bitwise
reproducibility guarantees, mathematical proofs or exhaustive hostile-input
fuzzing. Multipath Pathfinder, Newton, initialization and adaptation step-size
search continuation remain outside this patch.

Real-Stan NUTS benchmark (`benchmarks.substeps`): 8 and 128 parameters,
correlated Gaussian target, two diagonal-metric chains, 24 warmup and 40
posterior draws per chain, maximum depth 6, 3 repetitions, 4/16-leapfrog
blocks, rolling retention of two native states. The 42 variant runs (including
6 ordinary baselines) matched their respective baseline output and completed
native-state digests. Posterior median wall times, excluding compilation,
creation, warmup, result assembly and verification:

| Variant | 8 parameters | 128 parameters |
| --- | ---: | ---: |
| Ordinary bulk | 1.86 ms | 66.94 ms |
| Ordinary one draw per call | 39.57 ms | 491.61 ms |
| In-memory, 4 leapfrogs | 168.78 ms | 975.06 ms |
| In-memory, 16 leapfrogs | 71.08 ms | 617.12 ms |
| Durable transition | 313.12 ms | 2594.54 ms |
| Durable, 4 leapfrogs | 1586.47 ms | 26907.42 ms |
| Durable, 16 leapfrogs | 569.46 ms | 8582.66 ms |

Observed maximum partial native payload for one post-warmup two-chain
trajectory: 7664 versus 1600 completed bytes at dimension 8; 125296 versus
11200 at dimension 128. Rolling retention with 4-leapfrog blocks produced
413 and 1045 total generations respectively (including initial state).
Process RSS sampling interval: 0.01 s, so brief peaks may be missed. These
measurements are for this small benchmark only; durable commits and Python
state/result inspection dominate cheap models and repeated metadata is costly.
The benchmark is selectable in the performance workflow; no timing thresholds
are imposed on ordinary CI. No native algorithm changed in this validation
revision, so recompiling existing compatible model binaries is unnecessary.

### Offline full-dependency validation follow-up

Base revision `6a47f18`. The uploaded wheels and CmdStan release archive
passed their transfer SHA-256 checks. Installed optional dependencies in a
separate Python 3.13 environment, built the wheel using pybind11 3.1.0, and
used its ABI-22 bridge for the following checks. CmdStan 2.40.0 was built
separately with Clang 17 `-O2`; it is not a PyStan runtime dependency.

- Non-native: **499 passed, 2 skipped** in 72.25 s. The two skips are
  intentional (fixed-parameter warmup and the ArviZ 0.x-only test).
- Native, including all independent CmdStan checks: **259 passed** in
  38.36 s (warm compilation cache). All three CmdStan comparisons passed,
  covering log-density differences, gradients, analytic Hessians and
  bidirectional CSV round trips. NetCDF, Zarr v2/v3 and real widget/kernel
  tests are now enabled and pass.
- The first full native rerun exposed two test setup defects: CmdStanPy
  1.3.0 rejects `refresh=0`, and the default-service test assumed every
  optimize call triggered a fresh link. The test and comparison benchmark
  now use valid refresh settings, and the cache test distinguishes a full
  library hit from a link reusing the model object, also checking its
  unchanged modification time. Neither fix changes numerical algorithms.
- The paired backend benchmark completed a smoke run with one repetition,
  two chains, 40 warmup and 40 sampling iterations. This is a functional
  check, not a statistically useful speed comparison.
- Ruff 0.17.6 lint/format checks passed. No out-of-memory events occurred.

The full local suite now has 758 passing tests and two intentional skips.
The non-native run preceded the two test/benchmark setup corrections; no
production inference code changed. Cross-platform validation, a graphical
Jupyter frontend check, and the separate minimum/legacy dependency matrix
remain outside this local result.

### Stage 9.5 - large-dimensional memory stress testing

Base revision `edc3e61`. The new `benchmarks.memory_stress` harness compares
ordinary Stan, explicitly resumed NUTS and selected durable journal cases
in separate fresh worker processes. It prepares the native model/services
before timing, records whole-process OS peak RSS and sampled per-phase RSS
(including Linux anonymous and file-backed pages), and hashes numerical
output and final native state. Each substep case restores an actual partial
trajectory; the two adaptive cases restore during both warmup and sampling.
The report includes the benchmark source SHA-256, model source SHA-256,
compiler/build information and sampling settings. No inference code or
checkpoint format changed.

Local Linux x86-64, Python 3.13.5, Clang 17 `-O2`, Stan 2.40.0 / Math 5.4.0,
4 GiB cgroup memory limit, four-CPU quota, single-threaded BLAS, 20 ms RSS
sampling, 2304 MiB sampled worker ceiling:

- Large profile: **41/41 isolated workers, 18 configurations**, 21 exact
  non-baseline draw/state identity comparisons, 18 partial-state restores.
  The 16 trajectory cases include up to 16,384 parameters/four chains,
  depth 10, all three metrics, and diagonal/dense warmup. A selected durable
  4,096-parameter, two-chain case commits partial trees and completed draws
  with rolling retention. All equivalence checks passed; no OOM events.
- Four diagonal chains, depth 6, two draws/chain: ordinary/resumable peak
  process RSS in MiB was 45.3/50.3 at 1,024 parameters, 62.3/87.1 at 4,096,
  and 132.0/219.7 at 16,384. At 4,096 parameters and 64 draws/chain,
  256 transitions (16,128 leapfrogs) reproduced the baseline with peak
  73.7/96.9 MiB RSS, and a 6.254 MiB maximum observed partial payload.
- Two diagonal chains, 4,096 parameters: actual depths 4/8/10 (15/255/1023
  leaves per trajectory) produced observed maximum partial codec sizes of
  2.127/3.127/5.128 MiB. These are sampled at the returned boundaries,
  not mathematical bounds; the shallow case uses a smaller block budget.
- Two dense chains, depth 4: at 256/1,024/2,048 parameters, completed native
  payload sizes were 2.005/32.016/128.032 MiB and observed maximum partial
  payload sizes 2.127/32.502/129.002 MiB. Resumable whole-process peak RSS
  was 55.8/308.8/602.0 MiB. The ordinary 2,048-parameter run reached
  602.8 MiB. Dense metric validation/storage dominates this workload.
- Output stress: 16 parameters, 8,192 generated values, four chains, depth
  1, output blocks of 32 draws/chain. Increasing the number of draws/chain
  from 128 to 1,024 increases the output from 32.090 to 256.719 MiB;
  journal-writing peak process RSS was 78.7 and 80.3 MiB. The largest
  output's in-memory and memory-mapped assemblies in separate workers
  matched ordinary Stan and the actual mapped-file backing was verified.
  Sampled anonymous RSS growth during assembly was 275.55 versus
  18.89 MiB (93.1% lower); total peak RSS remained about 320 MiB in both,
  since mapped pages were resident. This is not a hard RAM cap.
- The first smoke run incorrectly required the result ndarray itself to
  be a `memmap` instance. PyStan's array is a view of the mapping. The
  benchmark now checks the base allocation chain and file path; all smoke
  and large runs subsequently passed without changing production code.

The stress harness's process timeout and sampled RSS guard are not hard
resource limits. Sampling can miss transient peaks, and OS high-water and
sampled RSS counters can differ slightly. These Gaussian workloads are
not representative of all Stan model/autodiff memory costs, do not prove
asymptotic bounds or absence of leaks, and do not establish safe maximum
parameter counts. Large-dimensional ADVI/optimizer/Pathfinder memory
profiles and non-Linux measurements remain outside this benchmark's scope.

Full local regression after the implementation (including the independently
compiled CmdStan 2.40.0 and optional dependencies): **506 non-native passed,
2 intentional skips** (67.12 s); **260 native passed** (40.60 s). The eight
new tests exercise ndarray mapping detection, invalid/missing identity
handling, the actual worker RSS/timeout guards and a real-Stan isolated
smoke profile with warmup, partial restoration, durable commits and both
assembly backings. Ruff 0.17.6 lint/format checks passed. There were no
production numerical or ABI changes.

### Stage 9.6–9.8: remaining internal continuation algorithms

Linux x86-64, Python 3.13.5, Clang 17 `-O2`, Stan 2.40.0 / Math 5.4.0,
pybind11 3.1.0. The independent ordinary Stan paths are the numerical reference.
The focused native runs passed all **18 tests**:

- Six initial/metric-window search configurations (static HMC and NUTS,
  each of unit, diagonal and dense metrics) compare every one of 240 warmup
  and 30 posterior transitions, including restoration at every initial and
  metric-window probe and the pending warmup draw boundary. Completed payloads,
  draw bytes and the original trajectory event sequences match the reference.
  The explicit step-size probe events are additional observations.
- Four multipath Pathfinder cases exercise unequal-length coordinated rounds,
  restoring the executing collection, ordinary completion of a partial round,
  raw and PSIS-resampled draws, publication failure recovery and detection of a
  forged journal cursor. The comparison uses three paths with distinct RNG IDs.
- Five Newton cases compare every trial across four initial point/Jacobian
  configurations, including rejected trials, and restore a persistent journal.
- Three further step-size journal tests exercise single-chain static HMC and
  parallel NUTS, injected pre-publication I/O failures, pausing in a pending
  metric-window search, rolling retention and a deliberately forged cursor.

The initial focused test fixtures were adjusted to exercise unequal path
lengths and a valid Newton starting point. The synthetic C++ Newton fixture
was extended for the Hessian/direction API and now tests partial restoration
under GCC and Clang; it deliberately uses synthetic arithmetic, not an
independent implementation of Stan's Newton solve. The full non-native
regression passed: **506 passed, 2 intentional skips** (70.97 s). Ruff 0.17.6
lint and formatting passed. The full native cold-cache regression was also
started; the focused comparisons above establish the new algorithm behavior,
not universal bitwise equality across arbitrary models and platforms.

The native ABI is 22; the Python bridge and model binaries must be rebuilt
for deferred step-size searches. New partial journal generations use schemas
8 (multipath) and 9 (step-size search). Completed native payload layouts
remain unchanged. Newton Hessian/solve, Pathfinder proposal generation and
final PSIS output, model evaluations and NUTS merges remain atomic. Windows
and macOS validation is outstanding.

### Stage 9.9: checkpoint metadata and scheduling optimization

Linux x86-64, Python 3.13.5, Clang 17 `-O2`, Stan 2.40.0 / Math 5.4.0,
pybind11 3.1.0. No native numerical code or ABI changes. Cached metadata
preserves the original canonical v1 standalone checkpoint envelope. Shared
binary digests are reused only within each collection save. New compact draw
journals opt in to schemas 10 and 11 and remain fully checksummed.

The 19 focused tests passed (11.34 s): 10 metadata/storage/scheduling tests
and 9 real-Stan cases. They cover exact canonical checkpoint bytes, detached
metadata, legacy/compact round trips, shared manifest corruption (including
following a successful read), interrupted publication, trace prefix bounds,
worker reuse and failure barriers, adaptive static HMC and multichain NUTS
with deferred step-size searches, all three optimizers, both ADVI families,
multipath Pathfinder, and pausing/reopening an in-flight trajectory. The new
native cases compare actual final payload bytes, saved outputs and complete
untruncated event sequences with strict or ordinary execution.

The paired benchmark archived parent `fc37a55dd306b8e8d4fb0e13abe6b740aba4db8f`
and used the same compiler, native bridge, Stan tree, model, input data, RNG,
block size (4 leapfrogs), two parallel chains, 12 warmup and 16 posterior draws
per chain, rolling retention (2 states), and three repetitions per variant.
All 72 runs (30 baseline, 42 optimized) matched the ordinary reference's warmup,
posterior and final raw native state digests, including across revisions.
Median posterior seconds and logical final journal bytes:

| Parameters | Baseline strict s | Optimized strict s | Compact s | Compact/grouped s | Baseline bytes | Compact bytes | Compact/grouped bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.484859 | 0.359582 | 0.382803 | 0.187271 | 207910 | 159202 | 108504 |
| 128 | 11.095975 | 4.111189 | 3.849183 | 0.859237 | 6380354 | 651584 | 464209 |

At dimension 128 the strict format retains all 445 generations; the grouped
configuration retains 57 generation records, with a 0.1-second interval target.
Median result assembly decreases from 0.129518 s to 0.013566 s for the strict
compact configuration. Time grouping is not a hard deadline; it trades the
maximum uncommitted work for fewer publications. The cheap Gaussian models
are not representative of all inference workloads. No new RSS measurements
were made in this paired benchmark. The complete historical journal is still
verified; shared files are hashed once per distinct digest per verification
pass. The new format does not combine old draw files, change standalone native
checkpoints, or move the continuation loop into C++.

Full regression after all changes: **516 non-native passed, 2 intentional
skips** (68.57 s), **287 native passed** (88.21 s), no failures. Both Ruff
0.17.6 checks passed (141 formatted files). No additional native rebuild is
needed for these Python-only changes. Cross-platform performance and behavior
remain for CI; this validation uses the local Linux environment.

### Stage 9.9: physical draw segments and incremental historical verification

Validated on Linux x86-64, Python 3.13.5, Clang 17 `-O2`, Stan 2.40.0 /
Math 5.4.0, using the existing native bridge and model binaries. The journal
changes are Python-only. The original generation records, native checkpoints,
and per-archive SHA-256 digests are preserved during consolidation. The
optional segment index is separately checksummed; older readers cannot read
packed draws after removal of their original loose archives.

The 22 new focused tests passed (5.29 s), including two real-Stan multichain
NUTS cases with warmup, partial trajectory generations and event archives.
They cover exact original NPZ bytes, retained native state, warmup and
posterior draws, memory-mapped assembly, partial and legacy/compact journals,
limits and singleton groups, resumed appends, malformed indices, corrupted
source and segment payloads, and process termination before index publication,
after publication, and after the first original archive is unlinked. Failed
cleanup with a damaged segment preserves redundant source files. Incremental
verification tests cover fresh and repeated passes, appends, mutation of
verified files, failure invalidation and an artificially unchanged stat
signature; full verification still detects the latter. The cache is in-memory
and intentionally not trusted across reopened run objects. There is no
power-loss or untrusted-filesystem guarantee.

Real-Stan journal-history benchmark: two parallel chains, eight parameters,
four warmup and 512 posterior draws per chain, four draws per block, 129 draw
archives, rolling two-state retention, 32 blocks per segment, three repeated
read/verification measurements. Both generated-quantity configurations passed
exact ordinary-reference draw and final native-state digest comparisons,
including after reopening and appending four more draws. Consolidation
produced four segments plus one loose singleton (five draw files), preserving
all 130 generations. Times below are medians, in milliseconds, except for the
single reopen and consolidation observations; filesystem caches were warm.

| Generated quantities | Full verify, loose | Full verify, packed | Incremental, packed | Fit, loose | Fit, packed | Consolidation |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 20.530 | 16.324 | 15.473 | 39.651 | 39.392 | 32.961 |
| 4096 | 46.258 | 39.055 | 15.080 | 134.263 | 115.602 | 116.099 |

Logical draw bytes were unchanged (396432 and 34213008 bytes respectively).
POSIX allocated draw bytes decreased from 528384 to 409600 and from 34344960
to 34226176, respectively. Index metadata adds approximately 11 kB per case;
consolidation is not compression and does not remove generation directories.
The large-output incremental pass was 2.59 times faster than the packed full
pass, while the small-output pass was only 1.05 times faster. The benchmark
measures repeated verification on the same object; all commit records are
still read and validated, and the first pass after reopening cannot reuse an
old cache. These are local observations, not guaranteed filesystem speedups.

Full regression: **537 non-native passed, two intentional skips** (72.75 s),
**302 native passed** (59.46 s), zero failures. Ruff 0.17.6 lint and formatting
passed (149 formatted files). Windows/macOS validation and cold-storage and
power-loss testing remain outstanding.

## Asynchronous completion and cancellation regression (2026-12-10)

The supplied `logs_131178948719.zip` records one non-native failure on
Windows MSVC / Python 3.13 (`test_controller_state_without_frontend`),
while the Linux and Windows clang-cl jobs passed. Ruff passed in every
job running it. The failed dashboard await raised the worker's exception
before the queued done callback had updated the controller state. A later
successful run does not exclude this scheduling race. The supplied archive
contains no macOS ARM64 execution log.

The notebook controller now finalizes a completed worker before `wait()`
returns or raises, with a job-identity and terminal-state guard to make
late or duplicate callbacks harmless. Cancelling a waiter still does not
cancel the worker. Four deterministic completion/restart regressions fail
against the old implementation and pass against the fixed implementation;
100 repetitions of each passed locally. Other tests synchronize worker
start/release and cancellation explicitly, exercise both coalesced and split
publication, and keep the real Jupyter kernel fixture active until cancelled.
The native fixture's cancellation rendezvous is test-only. No numerical
algorithm, production native bridge, ABI, or checkpoint format changed.

Local validation: 145 focused tests passed, including real kernel and
persistent notebook tests. The full non-native suite passed (549 passed,
2 skipped, 302 deselected, 72.67 s). Three targeted real-Stan tests passed
(background inference, native checkpoint dashboard and partial-session
cancellation). Ruff 0.17.6 lint and formatting passed. The main CI workflow
now separates Ruff formatting, lint, dependency imports, non-native tests,
and native tests in all three platform job definitions; local YAML checks
passed. Cross-platform execution of this patch is still pending. The local
patch base is `ee0d593`; the supplied CI run checked out `0fa7b68f`.


### Explicit inference thread budgets

- Recovered source snapshot plus 21 development patches through the async race fix.
- Optional ABI-22 explicit state thread capacity; default one thread and old
  checkpoint settings unchanged. Unsupported multi-thread requests fail closed.
- Real Stan 2.40.0 / Math 5.4.0, Linux x86-64, Clang 17, -O1, Python 3.13.5:
  five real-Stan cases passed on a `reduce_sum_static` model, including exact
  mid-trajectory NUTS restoration, multichain native-batched durable journal
  continuation, and optimizer/ADVI/Pathfinder checkpoint equality.
- Focused non-native regression: 136 passed. Includes six method-specific old
  library rejection cases and one automatic parallel worker-budget test.
- No throughput claim, no cross-platform validation, and no new portable
  checkpoint guarantees. OpenCL and standalone Stan-function exposure remain
  separate development targets.

### Experimental OpenCL model builds

- Opt-in OpenCL source generation and device-specific compilation for Stan
  2.40.0 / Math 5.4.0, with explicit device capability and context/queue checks.
- Linux x86-64, Clang 17, -O1, Python 3.13.5: actual OpenCL-enabled density and
  NUTS shared libraries compiled, linked and loaded using both Make and direct
  build backends. The local OpenCL loader exposes no devices, so kernel
  execution and numerical comparisons have not been validated locally.
- Non-native regression: 534 passed, 40 skipped initially; after installing
  optional dependencies from the supplied local wheel archive and setting the
  Eigen include directory, rerunning those 40 cases gave 38 passed and two
  expected skips (572 unique passing cases, two skips overall).
- Five targeted real-Stan CPU threading and continuation tests passed after
  this change. The full native suite was not rerun.
- The manual OpenCL validation workflow installs POCL and tests the actual
  kernel path on CPU OpenCL, comparing density and gradients with CPU Stan
  and an analytic Gaussian GLM reference. This workflow has not yet run.
- Windows and macOS OpenCL build configuration remains unverified. No physical
  GPU throughput or numerical equivalence claim. Explicit-state GPU sessions,
  concurrent GPU tasks within a model, and GPU checkpointing remain disabled.
  CPU checkpoints retain their existing exact binary compatibility checks.

### Standalone Stan function libraries

- `compile_functions` and `StanModel.expose_functions` use the pinned stanc3
  `--standalone-functions` concrete wrappers, frozen include snapshots, and
  a function-only variant of the existing native cache. No model instance,
  service objects, new Python dependency, or inference ABI change is needed.
- A separate ABI-1 library uses the existing bounded little-endian binary
  codec. The initial prototype using the RapidJSON 1.1 DOM header encountered
  a Clang compile error; the final implementation does not use that header or
  modify upstream dependencies.
- Linux x86-64, Python 3.13.5, Clang 17, -O1, Stan 2.40.0 / Math 5.4.0:
  all seven new real-Stan tests passed using each of the Make and direct
  backends (14 executions of seven cases). Coverage includes scalar and array
  overloads, matrix shapes and layout, normal log density with constants,
  IEEE binary64 bit patterns including a NaN payload, 32-bit integer limits,
  RNG reproducibility, native exceptions and messages, concurrent callers,
  threaded reduce_sum_static, native cache reuse, and model include snapshots.
  An initial integration test used a list instead of the existing constrained
  parameter mapping for model.log_prob; this test was corrected and both
  final native runs passed.
- Full non-native regression: 585 passed, two expected skips, 315 deselected
  (111.49 seconds), including 13 new standalone-function unit tests.
  Ruff 0.17.6 lint/format: passed, 154 Python files formatted.
- Built a Linux CPython 3.13 wheel, installed it into a separate target
  directory, checked the packaged C++ template, and compiled/called a native
  function outside the source tree using the installed dependency environment.
  The existing clean-environment CI wheel checker now exercises this feature.
- The full existing native inference suite, GCC, Windows and macOS execution
  were not rerun locally. Existing native inference binaries and checkpoints
  remain compatible. Complex/tuple overloads, implicit model accumulators,
  custom external function bindings, GPU function calls, and standalone
  derivatives/batch evaluation are outside this initial interface's scope.

### Standalone scalar-result gradients

- Lazy derivative variants reuse the function-only cache and ABI-1 transport,
  instantiate the pinned stanc3 templated functions with Stan reverse-mode
  scalars, and return a scalar value and a flat float64 gradient. No model
  ABI, service, inference algorithm, or checkpoint-format change. Integer
  inputs are passive; choose `wrt` to keep data-only real inputs passive.
- Reconstructed the previous standalone-function baseline from the supplied
  repository archive and patch series, and restored the pinned native sources
  and compiler from the supplied offline archives. Linux x86-64, Python
  3.13.5, Clang 17, -O0 with PCH, Stan 2.40.0 / Math 5.4.0: all three new
  native integration tests passed (63.87 seconds). Tests cover analytical
  derivatives, ordered active argument selection, overloads, vector/matrix/
  nested-array inputs, empty vectors, probability normalization and recovery
  after rejection.
- Targeted native regression: nine passed, including the three new tests and
  six previous value-only tests (6.88 seconds with the warmed cache).
  The existing native frozen-model-source integration test was excluded from
  this rerun. Targeted non-native regression: 16 passed, 10 deselected.
  Full-tree Ruff 0.17.6 lint and format checks passed (157 files).
- The full inference suite, both native build backends, alternate optimization
  levels, GCC, Windows/macOS execution and fresh-wheel installation were not
  revalidated in this revision. Standalone Jacobians, Hessians, HVPs and
  batching remain out of scope. Native compiler errors for unsupported AD
  operations are reported without a finite-difference fallback.

### Standalone Jacobians and scalar-result Hessians

- Added `StanFunction.jacobian` and `StanFunction.hessian` with the existing
  argument selection, overload resolution, thread arena and lazy derivative
  cache. Jacobians preserve the ordinary value shape and return an output-by-
  input matrix in C order; Hessians return value, gradient and dense input-by-
  input curvature. Jacobians use repeated reverse sweeps on a shared tape;
  Hessians instantiate Stan Math's mixed forward-over-reverse `hessian` functor.
  No finite differences or forced Hessian symmetry. Unsupported native AD
  instantiations raise a method-specific build error. The standalone ABI and
  inference ABI, services and checkpoint formats are unchanged.
- Native environment: Linux x86-64, Python 3.13.5, Clang 17, -O0 with PCH,
  Make build backend, Stan 2.40.0 / Math 5.4.0. Restored the existing gradient
  commit and offline sources. All seven new native test cases passed, covering
  scalar, vector, row-vector, matrix and nested-array Jacobians, repeated output
  variables, mixed partials with distinct C-order coordinates, selected and
  passive arguments, normalized log density, empty dimensions, print messages,
  rejection and error recovery. Also compared the mixed-mode gradient against
  the independent first-order reverse-mode API. The final targeted native
  suite passed 16 tests (seven new, three previous gradient and six previous
  value-only function tests); the frozen-model-source integration test and
  full native inference suite were not rerun. Final run: 8.89 seconds with
  warm caches and the additional coordinate-order case compiled from scratch.
- Targeted non-native regression (`test_function_gradient`,
  `test_function_jacobian_hessian`, `test_functions`, `test_documentation`,
  `test_public_interface`, excluding native markers): 32 passed, one skipped
  (h5netcdf unavailable), 17 deselected. Ruff 0.17.6 lint and format passed
  across 158 Python files. The full non-native suite, alternative build
  backends/compilers/optimization levels, Windows/macOS execution and wheel
  installation were not revalidated for this change.
- Scope: deterministic real-valued outputs for Jacobians and scalar `real`
  outputs for Hessians. Dense derivatives are subject to the 1 GiB transport
  limit, not a memory guarantee. Higher-order AD is limited to the Stan
  operations that support mixed-mode scalar types. Vector-output Hessian
  tensors, Hessian-vector products, complex/tuple values and native batches
  remain future extensions; no derivative throughput benchmark was run.

### Matrix-free Hessian-vector products and native function batches

- Added `StanFunction.hvp`, returning value, gradient and `H @ direction`
  from a single mixed-mode evaluation and two reverse sweeps with reset
  adjoints. No dense Hessian or numerical differencing is used. It supports
  ordered active arguments, passive data and empty coordinate vectors.
- Added `StanFunction.batch` for deterministic, homogeneous numeric outputs
  and all four derivative methods. The standalone library exports an additive
  `ps_functions_batch` symbol while retaining ABI 1 and ordinary call behavior.
  Length-framed input rows have independent decoders and nested AD scopes;
  the native loop acquires the library lock and TBB arena once. Errors identify
  the failing row and discard the native result. The Python API enforces
  matching batch axes, explicit broadcast indices and output shapes. HVP
  directions may be shared or batched. The model ABI and checkpoint formats
  are not changed.
- Reconstructed the prior Jacobian/Hessian checkout from the saved source
  archive and patches. Verified the SHA-256 digests of the Stan 2.40.0,
  Math 5.4.0, RapidJSON and stanc3 archives/binary. Local tests used Linux
  x86-64, Python 3.13.5, NumPy 2.3.5, Clang 17.0.0, direct build backend,
  fast-build (-O1), PCH and real Stan-generated C++.
- Seven new native integration tests passed on a cold build (145.55 s).
  Analytical scalar and nonlinear matrix HVPs agree with dense Hessians,
  including reordered active coordinates and zero directions. A 12,000-input
  HVP succeeds where the dense Hessian exceeds the transport limit. The tests
  verify all five batch modes, shared arguments and directions, per-row
  directions, empty coordinates, integer values, unequal output shapes,
  malformed input framing, rejection and subsequent recovery, print order
  and concurrent callers. Combined targeted native regression: 23 passed,
  22 deselected (seven new plus 16 previous standalone cases; 102.41 s).
  Targeted non-native function, derivative,  documentation and public-interface tests: 34 passed, one skipped
  (optional storage dependency), 24 deselected. Ruff 0.17.6 lint and format
  checks passed across the complete repository (159 files).
- An exploratory warm-call benchmark (five-repeat medians, single-thread
  Stan arena, compilation excluded) compared scalar loops and batches for
  a two-scalar quadratic and dense Hessians versus HVPs for a scaled sum of
  squares. For 1,000 quadratic rows the four measured modes were approximately
  5.5--6.4x faster batched. At 512 active coordinates the HVP was approximately
  173x faster than the dense Hessian in this simple function. Other native
  regression compilation was occurring concurrently, so these numbers are
  illustrative only; they are not a controlled throughput benchmark or a
  guarantee for other models/hardware. No memory profile was collected.
- Scope: batches are sequential within the native call; `threads` still
  controls the Stan arena. Shared inputs are transmitted per row, data are
  copied and the existing 1 GiB transport limits apply. Empty batches,
  all-broadcast/no-argument calls, RNG and void batches, ragged output shapes,
  complex/tuple values and vector-output Hessian tensors remain unsupported.
  Higher-order AD is limited to Stan operations supporting `fvar<var>`.
  Windows/macOS, the full inference suite, frozen-model-source integration,
  alternate build profiles/backends and fresh-wheel installation were not
  revalidated in this revision.


### Structured standalone functions, compact batches and paired benchmarks

- Exposed `complex`, `complex_vector`, `complex_row_vector`, `complex_matrix`,
  numeric arrays, heterogeneous/nested tuples and arrays of tuples. The codec
  represents complex values as adjacent binary64 real/imaginary words and
  tuple values fieldwise. Python returns typed NumPy arrays and actual tuples,
  not object arrays. Ordinary scalar and numerical-array transport is unchanged.
- Real-coordinate AD supports complex and tuple inputs to scalar-real gradient,
  Hessian and HVP methods and complex/tuple results with Jacobians. Tuple integer
  leaves are passive and excluded from derivative axes. Complex coordinates
  are interleaved `(real, imaginary)` per element in C order, not Wirtinger
  derivatives. `wrt` selects whole arguments. Tests include non-holomorphic
  conjugation, complex matrix permutations with distinct coordinate ordering,
  tuple inputs and outputs, nested tuples, arrays of tuples, mixed scalar and
  vector fields, empty arrays, and second-order structured batches.
- Added `ps_functions_batch_shared`, an additive standalone ABI-1 entry point.
  Shared argument frames (including HVP direction) are sent once, batch rows
  are lazy views, Python passes the bytearray without an extra full-payload
  copy, and native rows are reconstructed in reusable scratch storage. The
  older framed batch entry point remains available and is tested alongside
  the compact path. Native evaluations are sequential, and both layouts
  still decode each row and copy the outputs. Malformed counts/flags/frames,
  truncated input, trailing bytes, row-indexed errors and recovery are tested.
- Reconstructed the preceding HVP/batch commit from the saved repository and
  format-patches. All four archived source/binary SHA-256 checks passed.
  Environment: Linux x86-64, Python 3.13.5, NumPy 2.3.5, Clang 17.0.0, Make
  backend, -O1, PCH, Stan 2.40.0 / Math 5.4.0, stanc3 v2.40.0. Actual native
  standalone regression: **30 passed** (seven new structured tests and 23
  previous value/derivative/batch tests), 32 deselected, 132.07 seconds. Built
  the pybind11 3.1.0 bridge with CMake and separately ran the frozen-model-source
  integration test: **1 passed**, 16.75 seconds. Targeted non-native function,
  documentation and public-interface tests: **44 passed, 1 skipped** (optional
  h5netcdf dependency), 31 deselected. Ruff 0.17.6 lint and formatting passed.
- Ran `python -m benchmarks.standalone --repeats 5 --build-jobs 1` after the
  native regression completed. All **39** paired cases passed equivalence
  checks. Timing uses two warmups per variant, alternating paired order, five
  wall-clock repetitions, Stan `threads=1`, and excludes compilation. JSON
  includes individual runs, medians, extrema, environment and exact wire sizes.
  Native libraries were compiled with -O1; this is a synthetic workload study,
  not a guarantee of application performance. No other regression compilation
  was running during the measurement.

  For 1,024 rows, batch versus individual-call median speedups were:

  | Workload | Speedup |
  | --- | ---: |
  | Quadratic value | 2.97x |
  | Quadratic gradient | 4.24x |
  | Quadratic Hessian | 4.03x |
  | Quadratic HVP | 5.19x |
  | Real vector Jacobian | 3.04x |
  | Complex scalar Jacobian | 2.67x |
  | Tuple-result Jacobian | 2.19x |

  For a scaled sum of squares, dense-Hessian/HVP median speedups at
  16, 64, 256, 512 and 1,024 coordinates were 1.41x, 8.40x, 51.52x, 94.26x
  and 260.38x respectively. At 1,024 coordinates, medians were 124.406 ms
  versus 0.478 ms. The batch-size-one results demonstrate that batching is
  not universally faster than individual calls.

  For 1,024 rows sharing an 8,192-element vector, repeated versus compact
  input payloads were 67,133,448 versus 81,968 bytes (819.02x reduction).
  Python `tracemalloc` packing peaks were 68,135,353 versus 132,124 bytes
  (515.69x reduction), and median end-to-end transport times were 234.288 ms
  versus 36.705 ms (6.38x speedup). This comparison uses both framing paths
  in the same updated library and lazy row representation; it is not an
  independent older-revision benchmark. Packing peaks are not process RSS
  or measurements of native AD memory. The shared vector is still decoded
  and computed on once per row. For smaller shared values the speedup is
  much smaller, while payload reduction remains substantial.
- Limitations: no complex-valued Hessian tensors, Wirtinger API, tuple-field
  `wrt`, RNG batches, automatic batch chunking, parallel execution of rows or
  zero-copy output. Standalone support does not extend model parameter or
  draw extraction types. Stan operations must support the requested AD
  instantiation; failures remain explicit. Windows/macOS, alternative build
  profiles, clean-wheel installation and the full inference/non-native suite
  were not rerun for this revision.


### Zero-size standalone containers and legacy extraction

- Empty numeric arguments now use the selected Stan dtype, not NumPy's
  default float64 for an untyped empty sequence. Numeric empty ndarrays retain
  their dtype preference for overload resolution, and a default-float empty
  ndarray may satisfy a declared integer array. Untyped empty sequences no
  longer resolve equal-rank integer/real/complex/tuple overloads by accidental
  float inference; ambiguous calls require explicit selection. Nonempty
  invalid dtype, rank, rectangularity and integer range checks remain strict.
- Complete missing trailing dimensions after a zero-length axis with zeros;
  preserve explicit matrix extents and all observable nested-array extents.
  The existing native codec cannot preserve dimensions beyond an empty outer
  std::vector, so those unknown extents remain canonical zeros. Empty numeric
  and object ndarrays can also represent arrays of tuples with no elements.
- Zero-row batches return typed empty arrays/structures and derivative arrays
  without calling or compiling a native AD function. Dynamic output shapes
  must be declared with `result_shape`; dynamic varying tuple-field input
  dimensions cannot be inferred without rows. Broadcasting or excluding the
  unknown argument allows the supported cases. Ordinary nonempty batches with
  zero-coordinate arguments execute their primal/AD functions normally.
- Legacy `fit.extract(permuted=True)` preserves declared empty variables,
  including explicit dtype overrides, rather than silently skipping them.
  No changes to the native model or standalone ABI or checkpoint formats.
- Real Stan 2.40.0 / Math 5.4.0, stanc3 2.40.0, Clang 17, Python 3.13,
  cached Linux -O1 builds: **35 passed** targeted native tests, 55 deselected.
  Includes all 31 previous standalone/model-exposure regression tests plus
  four new native cases (empty value/container conversion, empty derivatives,
  complex/tuple containers, and model-data/parameter zero-size shapes using
  both Python lists and default-float ndarrays). Targeted non-native function,
  fit, public-interface and documentation tests: **79 passed, 3 skipped**,
  35 deselected. Skips: ArviZ 0.x-only compatibility and two tests requiring
  h5netcdf. Ruff 0.17.6 lint and formatting passed (162 files). Native model test
  includes an ordinary nonempty scalar parameter alongside empty parameters;
  complete zero-parameter inference algorithms are not claimed validated.
  Full inference suite, Windows/macOS and clean-wheel installation not rerun.

### Parallel standalone batches, memory-aware chunks and Jacobian products

- Add opt-in native TBB parallel row evaluation to both batch framing paths,
  retaining serial defaults, ordered results/messages, row-local AD scopes,
  and indexed failures. Parallel rows require `threads=1` to avoid nested
  independent thread budgets. Existing serial ABI entry points remain intact.
- JVP uses a single forward-mode pass; VJP accumulates output adjoints and
  performs a single reverse sweep. Both retain real/imaginary complex and
  nested tuple coordinate conventions, including empty derivative axes.
- Automatic chunks target combined encoded input/output bytes and row count;
  dynamic result shape is obtained from the first actual row. Preallocated
  output and shared argument encoding preserve order and avoid retaining
  all intermediate results. Fixed the ctypes cast/from_buffer ownership
  cycle that retained entire payloads until cyclic GC. The regression test
  confirms immediate release of the buffer export with cyclic GC disabled.
- Native Stan 2.40.0 / Math 5.4.0, stanc3 2.40.0, Clang 17, Python 3.13.5,
  Linux -O1: **43 passed**, 68 deselected in the targeted native suite, and
  **92 passed, 3 skipped**, 43 deselected in the targeted non-native suite.
  Includes all seven evaluation modes, 12,000-coordinate products, nested
  reduce_sum, malformed wire frames, concurrent callers, zero axes, ordered
  error recovery and batches spanning default chunk boundaries. Ruff 0.17.6
  lint and format checks passed (164 files).
- Reproducible benchmark: `python -m benchmarks.standalone_parallel --repeats 5`.
  Seven cases passed numerical equivalence checks. Warm-call paired median
  timings: for an elementwise nonlinear vector function at 1,024 coordinates,
  dense Jacobian + direction took 30.882 ms versus JVP 0.353 ms (87.45x),
  dense Jacobian + cotangent took 31.268 ms versus VJP 0.313 ms (99.76x).
  For 256 gradients of a nonlinear 1,024-coordinate function with 12 loop
  steps, 1/2/4 batch workers took 116.353/75.193/41.720 ms (2.79x at four).
  At 512 rows of 2,048 coordinates, 64 MiB vs 512 KiB chunk budgets yielded
  peak traced Python allocations of 9,464,752 vs 599,611 bytes (15.78x lower),
  excluding the preallocated input and native memory; median batch times
  were 10.749 vs 9.838 ms. Five alternating warm repetitions, no compilation
  timed, BLAS restricted to one thread. Synthetic measurements are not general
  speedup guarantees.
- The chunk budget is a wire-size target, not a hard memory cap for the
  process, individual row, native AD arena or materialized output. Final
  results remain subject to the 1 GiB limit. Parallel RNG/void batches,
  streaming outputs, and zero-copy output are not included. Windows/macOS,
  the full inference suite and a clean-wheel install were not rerun.

### Persistent standalone bundles, borrowed buffers and streaming output

- Save/load frozen Stan source snapshots and derivative signatures in a
  checksummed, versioned ZIP. `prepare()` builds selected variants without
  running the primal. A compatible native cache can be reused; `warm=True`
  restores saved derivative variants. Archives contain no executable binaries
  and require a compatible toolchain, including when a cache miss occurs.
  Source checksums are integrity checks, not authentication; compile trusted
  sources only. Tests verify a deleted original include file, archive
  corruption rejection, lazy resave and native library cache reuse.
- Opt-in `copy=False` borrows compatible NumPy buffers through segmented
  native requests and exposes read-only native-owned numerical views. Legacy
  ABI-1 calls and copied, writable output defaults remain. Unsupported input
  layouts, conversions and some structured results still copy. Multiple
  materialized chunks require assembly into final storage. Tests verify wire
  equivalence, pointer identity, native allocation lifetime and exact-once
  free, malformed requests, exception recovery and concurrent callers. Input
  buffers must not be mutated or invalidated during borrowed execution.
- `iter_batch()` streams ordered chunks with explicit half-open row ranges;
  all seven methods and empty cases retain existing coordinate conventions.
  Chunk budgets target transport sizes, not native AD or process RSS. Input
  columns remain held; users must consume/release output chunks to realize
  the memory benefit. Successfully yielded chunks and their messages remain
  visible if a later row fails. Materialized `batch()` retains the aggregate
  1 GiB limit and buffered message behavior. In a real native echo test, 513
  rows of 262,144 float64 coordinates produced 1,075,838,976 output bytes in
  65 chunks (largest numerical chunk 16,777,216 bytes). Every row matched its
  input and the materialized call correctly rejected the aggregate size.
- Linux Stan 2.40.0 / Math 5.4.0, stanc3 2.40.0, Clang 17, Python 3.13.5,
  NumPy 2.3.5, -O1: targeted native suite **48 passed**, 93 deselected; targeted
  non-native function, public-interface, fit, documentation and model-bundle
  suite **117 passed, 3 skipped**, 48 deselected. Initial cold regression
  invocation lacked the model bridge; rebuilt pybind11 bridge and repeated
  the entire native suite successfully. Ruff 0.17.6 lint/format (167 files).
- Reproduce paired warm measurements with
  `python -m benchmarks.standalone_streaming --repeats 5`. All four cases
  passed reference equivalence checks. Single 1,048,576-coordinate vector:
  copy/borrow median 29.012/19.048 ms, traced Python peaks 16,786,503/26,946
  bytes. Gradient batch of 256 x 8,192 coordinates: 68.856/55.765 ms,
  35,227,809/565,003 bytes. Shared 8,192-coordinate input and 256 scalar rows:
  12.108/12.733 ms, 135,708/401,111 bytes (descriptor overhead can dominate).
  For reducing a 256 x 8,192 vector batch, materialized/stream-copy/stream-
  borrow median 35.304/34.007/30.814 ms, traced peaks 18,964,834/3,238,994/
  373,765 bytes. Five warm alternating runs, no concurrent native
  compilation, BLAS one thread; synthetic timings and traced Python peaks
  do not measure total native allocations or guarantee speedup.
- Windows/macOS, clean wheel installation and full inference regressions
  were not rerun. Seeded RNG batching and third-order derivatives remain
  outside this revision's scope.

### Seeded RNG batches and contracted third derivatives

- Add seed-aware packed, compact, parallel and segmented standalone entry
  points without changing the existing ABI-1 calls. Each batch row uses
  Stan's RNG constructor with the explicit uint32 seed and its consecutive
  chain ID; validate the full nonempty range before dispatch. Chunk offsets
  preserve the sequence, including the first dynamic-shape evaluation.
  No-argument and entirely broadcast batches accept explicit `batch_size`.
  RNG calls are value-only. Reproducibility requires a compatible native
  build and deterministic non-RNG arithmetic; overlapping seed/chain ranges
  repeat streams. The copied all-shared layout still repeats argument frames.
- `third_product` contracts two fixed real directions into the third
  derivative of a scalar real function and returns the primal, gradient
  and contracted vector. Use one nested `fvar<fvar<var>>` evaluation and
  two reverse sweeps, without finite differences or a dense Hessian/tensor.
  Supports selected arguments, complex real coordinates, tuples, empty axes,
  common or per-row directions, parallel batches, streaming, borrowed buffers
  and portable bundle preparation. Only operations with the necessary Stan
  Math AD instantiation compile. This is not a bound-model third-derivative
  or RMHMC metric API.
- Fixed the standalone parser's treatment of multiline C++ tuple argument
  types emitted by stanc. Regression tests cover the parser and real
  structured third-order compilation.
- Linux Stan 2.40.0 / Math 5.4.0, stanc3 2.40.0, Clang 17, Python 3.13.5,
  NumPy 2.3.5, -O1: targeted new native tests **7 passed**, 4 deselected;
  targeted non-native function, public-interface, fit, documentation and
  model-bundle tests **121 passed, 3 skipped**, 55 deselected. Previous native
  standalone regression run **54 passed**, 97 deselected (48 existing plus
  six new tests; the enhanced seven-test run includes those six). Native tests
  include exact RNG stream equivalence, resuming, scheduling, empty/dynamic
  shapes, error recovery, legacy-symbol fallback, chain overflow and
  concurrent callers; analytical polynomial, lognormal, complex/tuple,
  constant-branch and 12,000-coordinate nonlinear derivative references.
  Ruff 0.17.6 lint/format (169 files) and `git diff --check` passed.
- Windows/macOS, clean wheel installation and full inference regressions
  were not rerun.
- Reproduce paired warm timings with
  `python -m benchmarks.standalone_rng_third --repeats 5`. All five cases
  passed exact RNG or analytical derivative checks. For 4,096 scalar normal
  draws, individual/serial-batch/four-worker-batch/four-worker-borrowed
  medians were 135.574/79.599/40.226/59.567 ms (3.37x for four workers
  versus individual calls). For 256 rows of 64 normal draws, corresponding
  times were 9.696/4.994/3.247/4.358 ms (2.99x). For a sum of exponentials
  at 128/1,024/12,000 active coordinates, HVP medians were 0.056/0.173/1.545 ms,
  third product medians 0.087/0.504/3.818 ms. The latter returns 96,000 bytes
  for the contracted derivative at 12,000 coordinates, versus 13.824 TB
  for a hypothetical dense third tensor. Five alternating warm repetitions,
  no concurrent regression compilation, BLAS one thread; synthetic timings
  exclude compilation and are not general speedup guarantees.

## Bound-model third derivatives, parallel curvature and SoftAbs

- Opt-in `derivatives="third"` instantiates the concrete generated Stan model
  with `fvar<fvar<var>>`. Two reverse sweeps return the primal, gradient and
  D^3 log_density[u,v,.]; no dense third tensor or finite differences. The
  ABI-22 third-product export is optional for compatibility with existing
  model libraries. First/second modes and numerical curvature retain their
  semantics. Portable model bundles record the requested derivative mode.
  External callbacks do not yet provide third derivatives; OpenCL is still
  first-order only. Nested AD support is specific to the Stan Math operations
  used by a model.
- Added native materialized Hessian/HVP/third-product batches, shared and
  varying input directions, and selected/full directional Hessian derivatives.
  Independent bound contexts enable ordered parallel evaluation and replicate
  model data. Zero-dimensional parameters and empty batches are supported.
- Added dense SoftAbs metric, stable spectral divided differences, solves,
  logdet, momentum draws, directional derivative and Hamiltonian gradients.
  Uses the negative log-density Hessian and spectral factorization of the
  metric-force contraction (at most D third products). No complete RMHMC
  integrator or sampler is implemented. Dense metric construction and storage
  still cost O(D^3) eigendecomposition and O(D^2) memory.
- The external callback regression exposed a pre-existing stanc translation
  bug: the loop over frozen source names shadowed the requested C++ model
  name. Fixed that variable and included the intended name in the translation
  cache identity. The corrected test includes lazy NUTS execution with native
  scalar callbacks. Existing cached generated code is intentionally rebuilt.
- Linux Stan 2.40.0 / Math 5.4.0, stanc3 2.40.0, Clang 17, Python 3.13.5,
  NumPy 2.3.5, -O1: initially 13 focused tests passed. Broad non-native suite
  before the namespace correction: **673 passed, 4 skipped, 370 deselected**.
  Initial expanded run: 23 passed, one failed (external callback namespace).
  Final corrected targeted run: **26 passed**, including derivative order
  compatibility, analytic constrained-model derivatives under all four flag
  combinations, normal likelihood, empty coordinates, concurrent batches,
  SoftAbs repeated/zero/indefinite spectra, Hamiltonian finite-difference and
  analytic references, custom headers, native callbacks and lazy NUTS,
  legacy ABI loading, translation cache and benchmark harness tests. Three
  additional native standalone smoke tests passed after the name correction.
- Same-host CmdStan 2.40.0 comparison: 28/28 timed cases matched analytical
  references. Five interleaved warm repetitions per case; Clang 17 -O1,
  one BLAS thread, four batch workers where requested. Each case evaluates
  64 points of the same synthetic nonlinear regression model. Medians in ms:

  | Method | N=128, D=8 | N=1024, D=32 |
  | --- | ---: | ---: |
  | Individual density + gradient | 0.2496 | 1.0739 |
  | Serial density + gradient batch | 0.0659 | 0.7879 |
  | Four-worker density + gradient batch | 0.7359 | 1.3480 |
  | CmdStan CLI density + gradient | 3.7111 | 16.3991 |
  | Dense Hessian batch | 9.5830 | 312.2057 |
  | Serial HVP batch | 1.2454 | 9.6427 |
  | Four-worker HVP batch | 1.1855 | 4.6327 |
  | Serial third product batch | 5.3488 | 42.3683 |
  | Four-worker third product batch | 2.6069 | 12.8007 |

  These timings exclude compilation and include each API's normal transport
  overhead. CmdStan includes process startup, JSON input and CSV output;
  its timing is not a measurement of pure native AD performance. Parallel
  gradients are slower for these small workloads. PyStan3/httpstan could not
  be installed in this runtime; an isolated-interpreter comparison adapter
  and a mock adapter test are provided, but no real PyStan3 measurements are
  claimed. Reproduce with `python -m benchmarks.bound_density --repeats 5`
  and optional `--cmdstan-home` and `--pystan3-python` arguments.
- Added a manual Linux (GCC/Clang), Windows (clang-cl/MSVC) and macOS
  (Intel/ARM64) focused native validation workflow, with an optional isolated
  external-engine comparison. Its YAML parsed locally, but hosted jobs have
  not been executed. Full inference suite, clean wheels, and cross-platform
  native validation are not established by this run.
- Ruff 0.17.6 lint/format (173 files) and `git diff --check` passed.

## Windows explicit-state construction: earlier CI run 131646678371

The supplied logs checked out merge `421145a`. Both Linux jobs reported
354 passed, five failed and four skipped native tests. Their five external
C++ function lookup failures match the translation namespace bug addressed
in the bound-third/SoftAbs revision; that revision reran the external callback
and header bundle tests, not all five failing tests. All non-native jobs
passed. Both Windows clang-cl jobs failed in TBB 2020.3's non-void
`task_arena::execute` delegate when returning a move-only `unique_ptr`.
The MSVC native job stopped with an access violation in the corrupt ADVI
checkpoint restore test. The bundled TBB implementation's delegate destroys
its result storage unconditionally, including after a factory exception
before a result exists. This is a plausible common cause of the two symptoms,
not a confirmed Windows crash diagnosis from a native debugger.

Use a void arena delegate with caller-owned result and exception storage.
Transfer the completed state only after the arena returns, and rethrow the
original exception outside the arena. No ABI or checkpoint format changes.
The ADVI corruption test now covers both variational families and thread
counts one and two, restores a valid checkpoint after each malformed restore,
and advances the restored state.

Local validation: the focused C++ fixture passed with GCC and Clang (2 tests);
the actual helper also compiled against the recovered TBB 2020.3 headers
with both compilers. Ruff 0.17.6 lint and formatting passed for the changed
Python files. The four expanded native corruption cases were collected, not
executed. Windows compilation/runtime and the complete Stan native suite
remain to be verified in CI.

## Experimental SoftAbs RMHMC

Implemented a Python generalized implicit leapfrog over the bound native
third-order backend, with componentwise residual checks, bounded iteration
counts, momentum resampling, a momentum-flip reverse trajectory check,
Metropolis energy correction, atomic failed-proposal rejection, seeded
independent chains, and bounded warmup-only dual averaging. The sampler
always includes the unconstrained transform Jacobian. `StanModel.sample_rmhmc`
and `BoundModel.sample_rmhmc` are separate opt-in APIs; the returned
`RMHMCResult` is not a native Stan fit. It supports constrained and unconstrained
arrays, optional warmup, sample statistics and xarray/ArviZ export. Chains run
serially; bound-model batch workers can parallelize third-order contractions.
The existing SoftAbs force calculation is reused, caching the metric at an
identical position during momentum iterations.

Final local validation: recovered the December 9 repository snapshot and all
35 intervening format-patches through the external-comparison venv fix.
Verified the Stan archive checksums, compiled the pybind11 3.1.0 bridge and
Stan 2.40.0 / Math 5.4.0 with Linux Clang 17 (`-O1`, fast-build).

- Final focused suite: **27 passed, no skips** (24 new Python/analytical tests,
  two new real-Stan RMHMC tests and the prior real-Stan SoftAbs force test).
  Includes fixed-point equations, reduction to explicit leapfrog for constant
  metrics, local cubic energy-error scaling, signed time reversal,
  momentum-flip involution, finite-difference determinant and symplectic-form
  checks, seeded Gaussian and quadrature-referenced non-Gaussian sampling,
  failed and loose solves, domain rejection, cancellation, step-size freezing,
  result export, zero-size parameters and parallel contraction equivalence.
- Related documentation, public interface and non-native SoftAbs regressions:
  **12 passed, 8 deselected**. Ruff 0.17.6 lint/format (176 files) passed.
- Separate real-Stan smoke run on the proper target `x` proportional to
  `exp(-x^2/2 - 0.1*x^4)`, independent `s ~ exponential(1)`: two chains,
  75 warmup and 300 saved draws per chain, seed 42, initial step 0.15,
  upper step bound 0.4, uniformly selected 3--7 steps, alpha 1. Both final steps
  were 0.4; zero divergences in warmup or sampling. Mean acceptance probability
  0.98515 and realized acceptance 0.98833. Observed x mean 0.01593 (reference 0),
  variance 0.55491 (quadrature 0.61553), s mean 0.96752 (reference 1), variance
  0.78300 (reference 1). The smoke measurements are descriptive, not convergence
  or calibration guarantees. The native phase-space map was also checked at
  two states and three step sizes against a central-difference Jacobian.

Reproduce the focused test suite with a prepared Stan toolchain:

```sh
PYSTAN_RUN_NATIVE=1 python -m pytest -v tests/test_rmhmc.py tests/test_bound_third.py::test_bound_softabs_hamiltonian
```

The manual Bound density and SoftAbs validation workflow includes the new test
file. Hosted Windows/macOS and GCC execution of this revision, full inference
regressions and clean-wheel installation have not yet been rerun. No claim of
formal proof or exact finite-precision detailed balance: the exact implicit
map has the desired geometric properties, but numerical solve/reverse checks
are tolerance-dependent and finite-difference geometry tests are local.
No automatic initial step search, metric adaptation, dynamic trajectory
construction, generated quantities, existing native checkpoint integration,
or high-dimensional scaling validation is included.

## RMHMC continuation, automatic initialization and persistent workers

Reconstructed the December 9 `update/restucture2` snapshot through all 38
intervening format-patches, ending at the external-comparison setuptools fix.
Verified the recovered Stan source/stanc SHA-256 checksums. Built the actual
pybind11 3.1.0 bridge and Stan 2.40.0 / Stan Math 5.4.0 with Linux Clang 17
(`-O1`, fast-build), Python 3.13.5, NumPy 2.3.5. No native ABI changes.

- `step_size="auto"` performs a bounded initial one-step search at fixed
  probe momentum, using a distinct SeedSequence child stream. The ordinary
  fixed-step initialization is unchanged. No posterior transition retries.
- Bound-model parallel batch operations reuse a bounded Python executor
  executing native calls, with a submission lock and failure join barrier.
  Independent RMHMC chain lanes own separate native data bindings and one
  cached metric per lane. Thread counts multiply, and are opt-in.
- A separate `rmhmc-v1` checksummed Python-state checkpoint holds RNG,
  positions, dual-averaging state, settings, diagnostics and the retained
  prefix. Writes are atomic at synchronized blocks with a file lock. The
  manifest preview does not load the payload; full restores check its hash,
  identity, header/shape/dtype, tuning bounds and continuation position.
  Resume can extend sampling but not restart adaptation. Archives require the
  exact target, library, data, binding seed and within-chain worker count.
  Trusted local snapshots rewrite retained history and retain the existing
  1 GiB payload limit; this is not a streaming journal or a native Stan
  service checkpoint. Registered external callbacks and OpenCL are excluded
  from parallel chain execution and checkpoint restore.

Final focused tests:

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_rmhmc.py tests/test_checkpoint_performance.py -m 'not native'
PYSTAN_RUN_NATIVE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_rmhmc.py tests/test_bound_third.py -m native
```

- **46 passed**, 4 deselected in the Python run, including old numerical
  geometry/moment tests, search bracketing and independent RNG, zero-dimensional
  schedules, serial/parallel equivalence, split warmup and sampling, extension,
  injected failure/cancellation, wrong target, checksum/header corruption,
  manifest-only read, concurrent writer rejection and worker failure barrier.
- **12 passed**, 41 deselected in the actual native run, including exact
  three-chain resume with two native contraction workers per lane, automatic
  initialization, native pool reuse/error recovery/concurrent callers, prior
  first/second/third-order bound-model functionality and RMHMC geometry/sampling.
- Reproducible warm benchmark: `python -m benchmarks.rmhmc_continuation --repeats 3 --draws 12 --output rmhmc.json`.
  All outputs matched the references exactly. For 128 repeated two-direction
  native derivative calls, persistent pool median 9.02 ms versus 48.80 ms
  when closed/recreated every call (5.41x). Four chains with four warmup and
  12 posterior transitions each on the cheap two-parameter target took
  0.531 s serial versus 0.794 s with four parallel lanes (0.67x speedup).
  This measures end-to-end warm calls, including chain binding and
  initialization, not pure AD kernels; no claim of general parallel scaling.
- Ruff 0.17.6 lint and formatting passed. Hosted Windows/macOS, full inference
  suite, clean wheels and PosteriorDB sampling/calibration were not rerun.
  The existing manual bound-density validation workflow already includes
  `tests/test_rmhmc.py`. Finite-tolerance RMHMC remains experimental.

PosteriorDB recovery: the prior `axiomad-stan-inputs.zip` contains 120 Stan
models and 148 posterior metadata JSON files from commit
`299b77cfbf813ba581620622b2826592512b5d98` but no observed datasets or reference
posterior draws. The prior `reference50.json` is a proposed 50-case manifest
from commit `91027f9cdd13b7e76283fec3f2898f59d4b83ec4`, not an executable or
fully verified reference set. The earlier smoke plan also contains checksums
but no data or reference draws. Obtain matching-revision models/data/draws
for the later calibration campaign; no additional data was needed for these
synthetic continuation tests.

## Modern public API, stage 1

The compile/bind facade and method-specific result wrappers use the original
native inference implementation; no C++ source, algorithm or ABI has changed.
Legacy root exports move to `pystan.compatibility`, including advanced sessions,
while historical implementation module paths and native archive schemas remain.
The migration includes imports in regression subprocesses, examples, benchmarks,
notebooks, reference documentation and wheel smoke checks.

Local validation environment: Linux, Python 3.13.5, NumPy 2.3.5, pybind11 3.1.0,
Stan 2.40.0 / Stan Math 5.4.0, Clang 17, xarray 2026.4.0, ArviZ 1.1.0,
h5netcdf 1.8.3, Zarr 3.4.2, Ruff 0.17.6.

- Nine focused non-native API tests cover the root/compatibility distinction,
  optional imports, argument dispatch, native-storage sharing, chain-first
  sample arrays, independent approximation and point shapes, empty axes,
  dimension order and coordinate conflicts, explicit inference groups, and
  NetCDF/Zarr archive compatibility.
- The real Stan facade integration test covers exact draw equality with the
  pre-redesign sampler including thinning, gradient/Hessian/HVP and batched
  derivative checks, model bundle reload, optimization, generated quantities,
  ADVI, Pathfinder, Laplace and fixed-parameter simulation. It passed, including
  a cold service compilation run and a warm rerun after final facade changes.
- Ruff lint and formatting passed. The ordinary CI workflow discovers the
  new tests through the existing native/non-native pytest selection.
- No complete real-Stan regression campaign, hosted Windows/macOS matrix or
  clean wheel installation was executed. Local ArviZ is older than the current
  optional extra minimum. Synchronous modern inference is the scope of this
  stage; advanced sessions and checkpointing remain in compatibility.
  The existing native density batch transport is materializing, and the bound
  density worker configuration is set at binding. Modern result archives use
  NetCDF/Zarr, not a new ZIP format. See docs/modern-api.md for the contract.
- Full non-native regression run after correcting all legacy imports in
  subprocess tests: **730 passed, 8 skipped, 383 deselected**. An earlier run
  identified 14 subprocess import failures; all were resolved by moving those
  embedded imports to the explicit compatibility namespace. The last minor
  result-wrapper refinements were also checked by rerunning the nine focused
  tests and the real-Stan facade integration test.

## Modern public API, execution and persistence

The second redesign stage completes the planned facade layers over the
existing native services and transactional sessions. Ordinary background
runs use the original algorithms and are not retroactively checkpointable;
durable runs explicitly select a stateful engine before the first update.
The existing native state schema is unchanged. The pybind11 bridge adds a
batched unconstrain entry point using the existing model ABI callback.

Local validation: Linux, Python 3.13.5, NumPy 2.3.5, xarray 2026.4.0,
pybind11 3.1.0, Clang 17, Stan 2.40.0 / Stan Math 5.4.0, Ruff 0.17.6.

- Full non-native pytest selection: **756 passed, 8 skipped, 383 deselected**.
- Final focused run (modern API and execution tests, including the native
  facade integration): **36 passed**. The C++ bridge fixtures cover all five
  ordinary background service families, exact journal continuation for
  sampling, optimization, ADVI, single and multi-path Pathfinder, error
  propagation, cancellation, awaitable execution, data mismatch rejection,
  live history and normalized immutable records. The same run verifies
  chunked density operations and empty batches, borrowed-buffer lifetimes,
  NumPy-only result ZIP round trips and checksum failure, and reconstructed
  unconstrained coordinates with labeled output.
- Actual Stan integration: equivalent ordinary modern and compatibility
  sampling, identical synchronous and background draws, exact split/resume
  through warmup and posterior sampling, all existing native inference
  services, asynchronous generated quantities, ZIP reload, and labeled
  unconstrained output. All comparisons passed. The native integration test
  was rerun after adding the real-model checkpoint comparison; the full
  non-native suite did not include that native-only test.
- The generated API index includes the modern execution and streaming APIs.
  Ruff lint and formatting and Git whitespace checks passed.
- Hosted Windows/macOS, the full native suite and clean wheels are pending.
  Live history retains only a bounded recent tail; the existing journal
  retains its committed history. Exact continuation uses the compatible
  explicit native stateful engine, not ordinary service calls. Laplace,
  fixed-parameter simulation and generated quantities are not checkpointable
  through this facade. Experimental RMHMC retains its own API. Unconstrained
  result exports reconstruct coordinates, not exact integrator states.
  Model streaming bounds temporary numerical chunks, not total memory or
  Stan AD allocations. Existing historical tutorials use explicit
  compatibility imports; the modern guide covers the new interface.
