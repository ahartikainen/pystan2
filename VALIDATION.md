# Validation status — 2026-12-05

Package version: `2.2026.12.5` (unofficial PyStan 2 proof of concept).

## Executed locally

- Compiled `cpp/bindings.cpp` as a Linux CPython 3.13 extension with GCC 14.2
  and the available pybind11 3.0.1 headers, rather than the pinned 3.1.0.
- Compiled and loaded a small independent C++ fixture implementing the private
  C ABI. Ran the actual pybind bridge and Python chain executor against that
  fixture. This validates bridge/buffer mechanics, not Stan inference.
- Python unit/fixture suite: **18 passed, 2 skipped, 4 deselected**. The skips
  are the old ArviZ 0.x converter and NetCDF round trip (missing h5netcdf);
  four real Stan integration tests were deselected. A warning about fewer
  warmup draws than chains is expected for the small ArviZ fixture.
- Four build-graph tests use the real GNU Make recipes and small C++ stand-ins
  for Stan headers and services, with GCC and Clang, PCH on and off. They verify
  the cold build graph, actual GCC PCH use, Clang PCH loading, the linked output
  and unchanged shared-object/header timestamps across subsequent builds.
- Windows tests verify toolchain selection, the prior httpstan portable layout,
  digest checking, simulated installer reuse and failure cleanup. The available
  Linux clang-cl driver and lld-link compiled a small **Windows-target** COFF
  object, native `.pch`, and PE x64 DLL using the actual PCH build commands,
  including paths containing spaces. Cache reuse was checked. This fixture has
  no SDK or Stan dependencies and was not executed on Windows.
- Ruff **0.17.6** from the previously supplied Linux wheel: `ruff format .`,
  `ruff check . --fix`, `ruff format --check .` and `ruff check .` completed.
  Final checks use E/F/I/UP/B with E501 ignored; 16 Python files are formatted.
- Local runtime: NumPy 2.3.5, ArviZ/arviz-base 1.1.0, xarray 2026.4.0, pandas
  2.2.3, pytest 9.0.2. Tested DataTree construction, group/coordinate shapes,
  legacy-shaped extraction, memory sharing, and `arviz.summary` on the DataTree.

## Reviewed against current upstream APIs

- PyPI lists ArviZ 1.3.0 and arviz-base 1.3.1 as the current stable releases.
  The current documentation and converter source support nested `from_dict`,
  `DataTree` and NetCDF read/write. Direct `from_pystan` dispatch is not
  implemented in ArviZ 1.x; this package deliberately uses `fit.to_datatree()`
  instead of monkey-patching the upstream converter.
- The Windows profiles reuse the earlier httpstan portable LLVM/MSVC setup and
  adapt its SUNDIALS header changes, TBB import library handling and native C
  compilation. The pinned portable LLVM version is 20.1.8; installed LLVM can
  be newer. No MinGW or MSYS2 in the Windows backend. This is a new integration
  with Stan 2.40 and Eigen 5, not a claim that the earlier httpstan work proves it.

## Not executed locally

- Real Stan 2.40.0 / Math 5.4.0 model compilation and service execution.
  The supplied repository contained no populated Stan submodule, and the
  sandbox cannot download the release archive.
- Actual ArviZ 1.3.0 / arviz-base 1.3.1 execution, NetCDF export/read, and wheel
  packaging with the exact pybind11 3.1.0 + scikit-build-core: installation of
  the necessary packages was unavailable. Current API source was reviewed;
  CI requires ArviZ >=1.3, arviz-base >=1.3.1, and h5netcdf/h5py. It contains
  fixture and real Stan NetCDF round-trip tests; the tests also run ArviZ summary
  on restored data and compare every group, rather than only testing file existence.
- macOS and Windows SDK compilation, Windows DLL loading, portable installer
  download/activation and legacy ArviZ 0.x `from_pystan` integration. These are
  unverified. Portable Windows CI requires explicit Microsoft license opt-in.
- Native performance, numerical correctness, memory usage and comparison to
  CmdStanPy/httpstan are unmeasured. Use the real native tests and benchmark
  before relying on results. There is no claim of production readiness.

The GitHub Actions workflow is included but has not run. The first successful
native matrix is an important prerequisite for using this implementation for
real analysis.
