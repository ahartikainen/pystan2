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
