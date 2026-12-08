# Public interface compatibility

This experimental release has one native compiler/runtime and three Python
surfaces. Prefer the modern top-level `pystan` API for new code; use the two
adapters only when their specific conventions are desirable. Neither adapter
pretends to be a complete drop-in replacement for a historical binary package.

| Capability | Modern `pystan` | `pystan.pystan2api` | `pystan.pystan3api` |
| --- | --- | --- | --- |
| Compile model | `StanModel` | `StanModel`, `stan`, `stanc` | `build` |
| NUTS / fixed parameter | `sample`, `sampling` | `sampling` | `sample`, `fixed_param`, `hmc_nuts_diag_e_adapt` |
| Sampling dimensions | `(draw, chain, ...)` | Permuted `(draw * chain, ...)` by default | `(..., draw * chain)`; scalar `(1, draw * chain)` |
| Warmup | Explicit, off by default in `sample` | Legacy `sampling` retains by default | Included in adapter arrays if saved |
| Optimize | `optimize`, `optimizing` | Same, legacy mapping available | Native result via `optimize` extension |
| ADVI | `vi`, `variational`, `vb` | Same, legacy `vb` mapping | Native result via `vi` / `variational` extension |
| Pathfinder / Laplace | Single path / native Laplace | Same | Native result extensions |
| Generated quantities | Fit or supported CSV source | Same | Extension accepts adapter or native result |
| Density / transforms | `bind`, fit operations | Same | Bound-model operations |
| Model persistence | Source bundle | Source bundle | Source bundle; re-supply data |
| Fit persistence | DataTree, NetCDF, Zarr | Same; extraction flag saved | Native fit archive; sampling wrapper on load |
| Analysis | NumPy summaries, optional diagnostic backend | Legacy-shaped tables | Via native fit |
| Notebook and session | Native | Same | Bound-data extensions |

## Result protocol

All native inference results expose a mapping of model variable names, shapes,
structured NumPy values, metadata, labeled xarray output and portable persistence.
Optimization is a point result, not a one-draw posterior. VI, Laplace and
Pathfinder are approximations, not MCMC convergence chains. Native `to_dict()`
retains ordered arrays even under the legacy adapter. Optional diagnostics for
sampling use ArviZ Stats or a compatible legacy ArviZ; NumPy-only summaries do
not estimate ESS/R-hat. Plots are optional. No ArviZ dependency is required to
compile, infer, extract or save results.

## Known limits

- Historical Cython model/fit pickles, exact historical permutations and all
  legacy `misc`, `diagnostics` and Cython-specific attributes are not emulated.
- Full PyStan 3/httpstan asynchronous and generated service APIs are not
  replicated. New non-sampling methods in the adapter are extensions.
- Static HMC, raw diagnostic CSV, CSV append and multipath/PSIS Pathfinder are
  not implemented. Legacy `check_hmc_diagnostics`/`verbose` remain placeholders;
  use explicit diagnostics and progress interfaces.
- CSV supports the documented numerical column schemas and own exporter;
  actual CmdStanPy interoperability needs independent tests. Unknown optimizer
  convergence is represented by `None`; missing metadata is not fabricated.
- Native histories and tuning are more detailed than CSV. Use fit archives for
  full preservation. New optional archive fields are additive in schema 3;
  older readers may reject these fields, whereas this reader handles old files.
- Sessions suspend a running service; dynamically extended budgets, exact
  cross-process algorithm checkpoints, and all optimizer/VI/Pathfinder internal
  histories remain separate work. There is no WASM backend in this release.
- Real pinned Stan/Math builds and optional storage/plotting packages need CI
  validation. See `VALIDATION.md` for exact local test scope.
