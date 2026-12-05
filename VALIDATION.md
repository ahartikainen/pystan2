# Validation status - 2026-12-05

Package version: `2.2026.12.5` (unofficial PyStan 2 proof of concept).

## Prior repository: supplied GitHub Actions logs

The supplied `logs_128382293253.zip` contains successful real Stan 2.40.0
compilation and four native integration tests (sampling, fixed parameter,
optimization and latest ArviZ NetCDF round trip) on each of Linux GCC/Python
3.12, Linux Clang/Python 3.14 and macOS Clang/Python 3.13. All six installed
compiler jobs passed Ruff. The three Windows installed-profile builds failed
at the Stan Math 5.4.0 precompiled header: MSVC's string_view iterator is not
a raw pointer acceptable to std::from_chars. The portable Windows jobs were
not demonstrated by the supplied logs.

This revision adds a private include overlay using string_view.data() and
size(), preserving the end-pointer validation and leaving the downloaded
Stan tree untouched. This is a targeted fix for the reported error, not proof
that all Windows compilation or linking errors have been resolved.

## Executed locally for this revision

- Compiled the revised ABI v2 pybind11 bridge with GCC and locally available
  pybind11 headers, independent of Stan. Compiled and loaded the C++ fixture
  library. Tested native calls, data-bound density/gradient/Hessian buffers,
  parameter transformations, legacy fit density methods, point estimates,
  approximate output shapes, GQ reconstruction and external adapter dispatch.
  The fixture has synthetic, deterministic results: it is not Stan inference.
- `python -m pytest -q -m "not native"`: **23 passed, 2 skipped, 9 deselected**.
  Skipped: legacy ArviZ 0.x converter and NetCDF (missing h5netcdf). Real Stan
  tests are deselected. One expected warning about small chain/draw dimensions.
- Actual GCC/Clang/Make PCH and object-cache fixture tests still pass. The
  Windows-target clang-cl and lld-link fixture tests exercise COFF/PCH/DLL
  generation and reuse without Windows SDK or real Stan headers.
- Tested that the from_chars overlay changes the expected source patterns,
  retains the range check and does not change the original header.
- Portable ZIP tests check static nested Stan/C++ includes, source checksums,
  version mismatch, cache hits, and mock translation on a separate Stan root
  after removing original input files.
- Ruff **0.17.6**: `ruff check . --fix`, `ruff format .`, `ruff check .` and
  `ruff format --check .` passed (19 Python files).
- Locally installed ArviZ 1.1.0 supports fixture DataTree conversion, including
  method attributes and removal of the ADVI placeholder lp from sample_stats.

## Not executed for this revision

The actual pinned Stan source tree is unavailable locally. New native C++
services were reviewed against Stan 2.40.0 API source, but have not been
compiled or run here. In particular, BFGS/Newton, ADVI, Laplace, Pathfinder,
real gradients/Hessians, external header autodiff and full model ZIP reload
must pass the nine native integration tests before relying on them. Previous
CI successes apply only to the earlier repository, not the new ABI or code.
Windows SDK builds and portable compiler profiles require native CI.

The local environment lacks the exact pinned pybind11 3.1.0 and ArviZ 1.3.x /
h5netcdf installation; CI targets these versions. The optional nutpie helper
was not run against real nutpie/BridgeStan. No claim is made about direct
nuts-rs ABI integration, Hessian accuracy on arbitrary targets, optimizer
convergence, or native performance. Single-path Pathfinder is implemented;
multi-path/PSIS resampling, dense/unit metrics and static HMC remain out of
scope. Model ZIPs contain trusted source, not a sandbox or portable binary.
