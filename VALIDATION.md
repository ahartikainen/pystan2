# Validation status — 2026-12-05

## Executed locally

- Compiled `cpp/bindings.cpp` as a Linux CPython 3.13 extension with GCC 14.2
  and the locally available pybind11 3.0.1 headers, rather than the pinned 3.1.0.
- Compiled and loaded a small independent C++ fixture implementing the private
  C ABI. Ran the actual pybind bridge and Python chain executor against that
  fixture. This validates bridge/buffer mechanics, not Stan inference.
- Python unit tests: **8 passed, 1 skipped, 3 deselected**. The skipped test is the
  legacy ArviZ converter; three native Stan tests were deselected. A warning about
  fewer warmup draws than chains is expected for the small ArviZ fixture.
- Local runtime: NumPy 2.3.5, ArviZ/arviz-base 1.1.0, xarray 2026.4.0, pandas
  2.2.3, pytest 9.0.2. This tests the DataTree interface against an earlier
  implementation than the pinned analysis extra.

## Not executed locally

- Real Stan 2.40.0 / Math 5.4.0 model compilation and service execution.
  The supplied repository contained no populated Stan submodule, and the native
  build environment cannot resolve GitHub or download the release archive.
- The exact pybind11 3.1.0 + scikit-build-core wheel build and the exact current
  ArviZ versions: these packages are not installed locally.
- macOS and Windows compilation, Windows cross-toolchain DLL loading, and
  ArviZ 0.x `from_pystan` integration. These are CI targets, not verified support.
- Ruff is not installed locally. CI runs its E4/E7/E9/F checks.
- Native performance, numerical correctness, memory usage and comparison to
  CmdStanPy/httpstan are unmeasured. Use the real native tests and benchmark before
  relying on results. There is no claim of production readiness.

The workflow is included but has not run. The first successful native matrix is
an important prerequisite for using this implementation for real analysis.
