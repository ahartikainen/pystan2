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
