# Public interface compatibility

The redesign introduces a new root-level API (`compile_model`, `bind`, and
method-specific result views). See the [modern API contract](docs/modern-api.md).
The pre-redesign root-level interface is available unchanged from
`pystan.compatibility`. Existing code can migrate by changing its import to
`import pystan.compatibility as pystan`. The stricter historical PyStan 2 and
PyStan 3 adapters are available as `from pystan.compatibility import pystan2api`
or `pystan3api`. Original implementation module paths remain importable for
archive/pickle compatibility. Neither adapter is a complete drop-in replacement
for a historical binary package. The table below describes the **compatibility
surfaces**, not the new root-level API.
See the [user guide](docs/index.md) and [result format guide](docs/results.md)
for runnable examples, axes and persistence. Linux and Windows CI are active;
macOS build and benchmark jobs are temporarily disabled.

The modern API uses `InferenceRun` for ordinary background inference and
`ResumableRun` for explicit transactional sessions. Ordinary services cannot
be checkpointed retroactively. The modern `load_result` understands
checksummed NumPy-only result ZIPs as well as native NetCDF/Zarr archives;
these are distinct from checkpoints. The pre-redesign loaders and existing
native journal schemas are unchanged. `posterior.log_density` supports
chunked streaming and compatible borrowed buffers, and `fit.to_unconstrained`
reconstructs coordinates rather than recovering exact integrator states.

| Capability | `pystan.compatibility` | `pystan2api` adapter | `pystan3api` adapter |
| --- | --- | --- | --- |
| Compile model | `StanModel` | `StanModel`, `stan`, `stanc` | `build` |
| NUTS / static HMC / fixed parameter | `sample`, `sampling` | `sampling` | `sample`, `fixed_param`, `hmc_nuts_diag_e_adapt` |
| Sampling dimensions | `(draw, chain, ...)` | Permuted `(draw * chain, ...)` by default | `(..., draw * chain)`; scalar `(1, draw * chain)` |
| Warmup | Explicit, off by default in `sample` | Legacy `sampling` retains by default | Included in adapter arrays if saved |
| Optimize | `optimize`, `optimizing` | Same, legacy mapping available | Native result via `optimize` extension |
| ADVI | `vi`, `variational`, `vb` | Same, legacy `vb` mapping | Native result via `vi` / `variational` extension |
| Pathfinder / Laplace | Single path, multi-path PSIS or raw proposals / native Laplace | Same | Native result extensions |
| Generated quantities | Fit or supported CSV source | Same | Extension accepts adapter or native result |
| Standalone Stan functions | `compile_functions`, `StanModel.expose_functions`, `StanFunction.gradient`, `jacobian`, `hessian`, `hvp`, `jvp`, `vjp`, `third_product`, `batch`, `iter_batch`, `load_functions`; complex/tuple values, real-coordinate AD, seeded RNG batches, borrowed buffers and portable function bundles | Inherited model method | Use top-level modern API |
| Density / transforms | `bind`, fit operations | Same | Bound-model operations |
| Model persistence | Source bundle | Source bundle | Source bundle; re-supply data |
| Fit persistence | DataTree, NetCDF, Zarr | Same; extraction flag saved | Native fit archive; sampling wrapper on load |
| Analysis | NumPy summaries, optional diagnostic backend | Legacy-shaped tables and HMC checks | Delegated conversion, via native fit |
| ArviZ | `to_arviz()` / `inference_tree()` | Same, legacy `sim` shim | `Fit.to_arviz()` |
| Async | Notebook awaitable / sessions | Same | `build_async`, `sample_async`, method-specific async extensions |
| R dump | Safe numeric read/write | `misc`, `stan_rdump`, `read_rdump` | Native utilities |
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
  legacy Cython-specific attributes are not emulated. The `misc` module handles
  finite numeric R dump syntax, not arbitrary R expressions or every legacy
  utility. The legacy HMC checks delegate ESS and R-hat to the optional modern
  diagnostic estimators; these are not the historical Cython implementations.
- The PyStan 3 adapter does not provide the httpstan REST protocol or every
  upstream generated service name. Explicit `*_async` methods offload existing
  inference calls and request cooperative cancellation when cancelled. Native
  compilation cannot be interrupted.
- Raw diagnostic CSV and CSV append are not implemented. Multi-path Pathfinder
  supports PSIS or unresampled proposals, with optional per-path histories. Raw
  mode requires all paths to succeed and does not expose an ArviZ posterior.
  Static HMC has native integration-time/energy diagnostics, not NUTS tree depth
  or divergence flags. Legacy `check_hmc_diagnostics` and `verbose` are functional;
  logging is not an exact reproduction of the historical console output.
- CSV supports the documented numerical column schemas and own exporter;
  actual CmdStanPy NUTS interoperability has independent opt-in tests; results are pending. Unknown optimizer
  convergence is represented by `None`; missing metadata is not fabricated.
- Native histories and tuning are more detailed than CSV. Use fit archives for
  full preservation. Schema 5 adds ADVI eta trials and Pathfinder detailed
  trace metadata; this reader also handles schemas 1 through 4.
- Sessions suspend running services, including independently gated sampling chains; dynamically extended budgets, exact
  cross-process algorithm checkpoints remain separate work.
  BFGS/LBFGS/Newton evaluation, ADVI distribution-state and Pathfinder
  approximation traces are opt-in, with bounded disk storage, live callbacks
  and separate labeled groups. ADVI eta tuning trials are returned on completion.
  These observational traces are not checkpoints. `history_path` stores existing numerical
  history schemas directly in a memory map. `read_partial()` and
  `session.cancel_and_collect()` preserve only published rows, with separate
  chain/run lengths; `open_fit()` reads saved arrays lazily without changing
  the eager `load_fit()` contract. There is no WASM backend in this release.
- Real pinned Stan/Math builds and optional storage/plotting packages need CI
  validation. See `VALIDATION.md` for exact local test scope.

## ArviZ interoperability contract

`fit.to_datatree()` and `pystan.inference_tree(posterior=fit, prior=prior)`
construct xarray objects independently of ArviZ. `fit.to_arviz()` returns a
DataTree with ArviZ 1.x and InferenceData with ArviZ 0.x, chosen by version,
not the presence of migration aliases. `to_inference_data()` is a compatibility
spelling with saved warmup excluded by default. `to_arviz()` recognizes
`log_lik` unless explicitly disabled; `to_datatree()` requires an explicit
mapping or opt-in (or a saved mapping). For example:

```python
import arviz as az

idata = fit.to_arviz(
    log_likelihood={"y": "log_lik"},
    observed_data="y",
    posterior_predictive="y_rep",
    dims={"y": "obs", "y_rep": "obs"},
)
print(az.summary(idata))
print(az.loo(idata, pointwise=True))
```

Separate prior draws are supplied explicitly. Their chain/draw coordinates
are not aligned with the posterior. Predictions can use separate `pred_dims`
and `pred_coords`. Set `dtypes` for integer generated quantities when needed;
Stan's raw numerical buffer is float64. Sampler stats use ArviZ names, and
`reached_max_treedepth` is included only when the actual limit was recorded.
Fixed-parameter draws remain simulation output unless explicitly assigned to
prior. Optimization remains a point estimate. ADVI, Laplace and Pathfinder
use `sample`, not `chain`/`draw`, in modern output. For descriptive summaries
of these independent draws use `az.summary(data, kind="stats", sample_dims=["sample"])`
with ArviZ 1.x. Older ArviZ needs a singleton storage-chain axis; this is marked
`independent_samples` and does not imply MCMC convergence diagnostics apply.

Use the explicit conversion for all three Python interfaces. ArviZ 1.x does
not require or provide the old `az.from_pystan` dispatch. The legacy converter
is separately checked for native sampling results in the ArviZ 0.x CI job.

### Explicit algorithm state (experimental)

`StanModel.optimizer()` and `pystan.load_checkpoint()` extend the modern API.
L-BFGS, BFGS and Newton have owned native minimizers, growable step counts and numerical
state checkpoints at completed iterations. This is not a legacy PyStan 2 or
PyStan 3 API and not a checkpoint of `model.session()`. Existing inference
method signatures and result archive schemas are unchanged.

`StanModel.variational_session()` extends this lifecycle to meanfield/fullrank
ADVI with caller-controlled stochastic-ascent budgets and
independent snapshot draws. `defer_adaptation=True` additionally exposes
checkpointable eta-search updates through `adapt(n)`. `StanModel.sampler()` provides single-chain NUTS
and static HMC with fixed or adaptive unit, diagonal or dense metrics and
transition-boundary checkpoints. `StanModel.samplers()` owns synchronized
collections of independent chains, with atomic checkpoints and serial or parallel
blocks. `draws_path` and block iterators provide disk-backed explicit draws;
`iter_states()` exposes completed optimizer/ADVI state snapshots.
Neither is an exact checkpoint of the ordinary blocking inference service.
Adaptive warmup is an explicit, fixed-length schedule (`num_warmup`, `warmup(n)`);
posterior `advance(n)` is unbounded after adaptation. The warmup-only DataTree
never labels warmup as posterior. Checkpoints retain the dual-averaging and
metric-estimator state, effective window schedule and RNG, plus the actual static
HMC leapfrog count where applicable. In-flight algorithm
checkpoints and extension of the warmup schedule are not supported. Actual
native equality is checked separately in the real-Stan CI tests.
The explicit APIs produce existing result classes; no new fit archive schema
or mandatory Python dependency is needed.

`StanModel.pathfinder_session()` and `StanModel.pathfinders()` provide
explicit L-BFGS iteration-boundary checkpoints, independent snapshots and
atomic collections with optional native PSIS resampling. The explicit
Pathfinder search is not a bitwise recreation of the blocking service.
Raw multipath proposals are not treated as posterior draws. Native ABI 22
requires rebuilding extensions and model libraries. No new required dependency.
