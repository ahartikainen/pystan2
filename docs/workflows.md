# Interactive and repeatable inference workflows

[User guide](index.md) · [Result formats](results.md) · [Technical reference](reference.md)

The snippets below start with `model` and `data` from the [Normal tutorial](normal.md).
All inference occurs on the local machine. Install `.[notebook]` for interactive
notebooks, or `.[progress]`/`.[rich]` for terminal displays.

## Progress and history callbacks

```python
fit = model.sample(
    data, chains=4, iter_warmup=500, iter_sampling=1000, parallel_chains=2, seed=42, progress="rich"
)


def history_received(batch):
    print(batch.method, batch.start, batch.stop, batch.values.shape)


vi = model.vi(data, eval_elbo=10, draws=1000, seed=43, on_history=history_received)
print(vi.history)
```

`on_history` is supported for optimization, ADVI and Pathfinder. It receives
copied immutable numerical batches on the calling thread, including the final
batch. `start` and `stop` are row offsets, not necessarily native iteration
numbers. Retained history is already stored on the finished result, so avoid
keeping duplicate copies of all batches. ADVI emits only the evaluated ELBOs.
MCMC has its own `on_draws` callback. Progress and histories may not update at
identical boundaries.

## JupyterLab dashboard

```python
dashboard = model.notebook(
    data, method="mcmc", chains=4, warmup=500, draws=1000, trace="mu", parallel_chains=2
)
```

Click **Start new run** in the widget, inspect per-chain progress and a bounded
trace, and retrieve `dashboard.result` once finished. In a notebook you can
also await the active run with `fit = await dashboard.wait()`. Leave the event
loop free for widget messages. Use `dashboard.close()` when done.

```python
# Separate dashboard for a variational run.
vi_dashboard = model.notebook(
    data, method="vi", algorithm="fullrank", trace="elbo", eval_elbo=10, draws=1000
)
```

For optimization choose `method="optimize", trace="lp__"`; for Pathfinder
choose a supported numerical history column, e.g. `trace="center.1"`. The
widget retains only the recent scalar trace, but the result retains the
captured history. Stop requests are cooperative. Long native operations can
finish before observing cancellation. **More draws (restart)** uses saved
MCMC tuning and last positions, a new seed and no additional adaptation. It
produces a separate fit; it does not append draws or restore the same RNG.
For exact native continuation, use the [persistent notebook dashboard](#persistent-notebook-dashboard)
instead.

## Independent optimization/VI restarts

```python
runs = model.optimize_restarts(data, runs=4, parallel_runs=2, threads=1, seed=42, save_history=True)
print(runs.seeds, runs.scores)
print(runs[1].history)  # run IDs are one-based
best = runs.best  # converged, finite objective only

vi_runs = model.vi_restarts(
    data, runs=4, parallel_runs=2, seed=43, algorithm="fullrank", draws=1000
)
print(vi_runs.scores)
print(vi_runs.to_datatree())
vi_runs.save("vi-restarts.zarr")
```

Compare objectives only under an identical target and Jacobian setting. VI
scores are noisy final ELBO estimates; automatic `best` is intentionally
unavailable for VI. Restart collections are not pooled posterior draws.
Control the total CPU budget through the number of parallel runs/chains and
the native threads per run; avoid oversubscription. Seeds are assigned before
scheduling, but numerical equality across different machines is not promised.

## Suspended native sessions and partial results

```python
with model.session(
    data, method="sample", chains=1, iter_warmup=200, iter_sampling=500, save_warmup=True, seed=42
) as session:
    print(session.advance(100))
    print(session.status)
    fit = session.finish()
```

The native algorithm and RNG stay alive within the current process. The
session pauses at iteration boundaries for sampling/optimization and ELBO
boundaries for ADVI. Multiple sampling chains have separate pause gates: each `advance` permits
the same number of transitions per active chain. All chains must run
concurrently. The maximum budget is fixed at creation. The session is not a cross-process checkpoint. Finish or close it;
do not leave the native worker suspended indefinitely.

For large MCMC output, use `draws_path` with a fresh `.npy` destination. For
recoverable published batches, use a fresh `batch_directory` in a session:

```python
with model.session(
    data,
    chains=1,
    iter_warmup=100,
    iter_sampling=1000,
    seed=42,
    save_warmup=True,
    draws_path="draws.npy",
    batch_directory="batches",
) as session:
    session.advance(200)
    session.cancel()

for batch in pystan.read_batches("batches"):
    print(batch.start, batch.stop, batch.values.shape)
```

After cancellation, the raw allocation can contain incomplete rows; consume
only the published batches. The batch journal is recoverable numerical output,
not a full fit or sufficient data for exact restart. Use `read_partial()` to
reconstruct independent, labeled streams without padding shorter chains.

```python
partial = pystan.read_partial("batches")
for chain_id, chain in partial.chains.items():
    print(chain_id, chain.num_rows, chain.num_warmup)
    print(chain.variable("mu"))
print(partial.to_datatree())
```

A live session also provides `partial_result()` (a snapshot of rows published
so far, which can lag a pause) and `cancel_and_collect()` (request cancellation,
join the worker, then assemble the snapshot). Histories use their own run
IDs; approximate draws are under `partial.approximations`, not MCMC chains.
The partial DataTree has no posterior group and should not be used for
convergence diagnostics. A bare journal has no recorded terminal state, so
`read_partial()` reports `state="unknown"`. Chains without published rows are
absent; neither original model/data provenance nor a resumable state can be
recovered from the journal alone. The structured reader materializes all
published rows; iterate `read_batches()` for bounded-memory access.

## Historical API adapters

For historical PyStan 2 conventions (including permuted extraction by default):

```python
from pystan.compatibility import pystan2api as legacy

legacy_model = legacy.StanModel(file="examples/models/normal.stan")
legacy_fit = legacy_model.sampling(data=data, chains=4, iter=2000, warmup=1000, seed=42)
print(legacy_fit.extract()["mu"].shape)  # (4000,)
legacy.check_hmc_diagnostics(legacy_fit)
```

For a PyStan 3-style data-bound interface, including local async execution:

```python
from pystan.compatibility import pystan3api as stan
from pathlib import Path

code = Path("examples/models/normal.stan").read_text(encoding="utf-8")
posterior = stan.build(code, data=data, random_seed=42)
fit3 = posterior.sample(num_chains=4, num_warmup=1000, num_samples=1000)
print(fit3["mu"].shape)  # (1, 4000) for scalar mu when warmup isn't saved
print(fit3.native_fit.to_xarray())
```

In an async context, such as a notebook, use:

```python
posterior = await stan.build_async(code, data=data, random_seed=42)
fit3 = await posterior.sample_async(num_chains=4, num_samples=1000)
print(fit3.to_arviz())
```

These are compatibility adapters, not full emulations of historical binaries
or httpstan's HTTP service. Use the modern native result objects for
method-specific approximate inference, histories and portable persistence.


### Large approximation output and optimizer history analysis

```python
vi = model.vi(data, draws=10000, draws_path="vi.npy")
pf = model.pathfinder(data, num_paths=4, num_draws=500, draws_path="pathfinder.npy")
opt = model.optimize(data, save_history=True)
trace = opt.evaluate_history_gradients(model)
trace.gradient_norm.plot()
```

VI, Laplace and Pathfinder accept a fresh `.npy` draw allocation, like MCMC.
ADVI's raw file includes the center row before the approximate draws; the
result excludes that row without copying the draw matrix. These files are raw
numerical buffers, not portable fit archives. Labels, transformations and
analysis may allocate additional arrays. Optimizer gradient evaluation repeats
log-density calculations at accepted history points, not rejected line-search
points. Native intermediate Pathfinder proposals remain in memory.

### Native optimizer evaluations and ADVI distribution states

```python
opt = model.optimize(
    data,
    algorithm="LBFGS",
    save_history=True,
    save_evaluations=True,
    max_evaluations=100000,
    evaluation_path="evaluations.npy",
)
trace = opt.evaluation_history
trace.lp.plot()
rejected = trace.where(~trace.accepted, drop=True)
print(opt.trace_seen, opt.trace_truncated)

vi = model.vi(
    data,
    algorithm="fullrank",
    iter=10000,
    save_state=True,
    state_stride=10,
    state_path="vi-state.npy",
)
print(vi.state_history)
print(vi.state_covariance(index=-1))
```

BFGS/LBFGS traces contain the successful initial optimizer evaluation and
subsequent Wolfe line-search trials, including unsuccessful evaluations and
trials that were not accepted. The initial evaluation has search ID zero.
Search IDs increase when Stan retries a search. `lp` and `gradient` use the
log-density sign convention, not the minimizer's negative objective. Failed
model evaluations retain the tested position and alpha, with NaN objective
and gradient rather than stale values. Initial random-position checks before
the optimizer is constructed are not included. `max_evaluations` bounds
storage, not computation: `trace_seen` counts all evaluations and
`trace_truncated` indicates an omitted tail. Newton is supported too: its
base (alpha zero) and backtracking candidate evaluations use the same schema.
The Newton Hessian and earlier service initialization checks are not retained.
The `accepted` flag follows the native backtracking condition; inspect `status`
as well when determining whether an evaluation succeeded.

ADVI states are in Stan's unconstrained coordinate order. State zero is the
post-eta-adaptation starting distribution. We save every `state_stride` steps
and the final distribution, independently of ELBO logging. The eta tuning trials are available separately with `save_eta_history=True`.
`eta` in the state trajectory is the scalar schedule rather than
the effective per-coordinate step size. Meanfield stores `log_scale`;
fullrank stores the lower-triangular factor in packed row-major order. The
factor's diagonal can be signed; covariance is `L @ L.T`. Reconstruct a
single covariance with `state_covariance(index=...)` instead of expanding
all factors to dense matrices. Fullrank history still scales quadratically
with the number of unconstrained parameters, so choose the stride carefully.

The native overlay adds observational hooks to a private, content-addressed
copy of the pinned Stan headers. It does not modify the downloaded sources,
change line-search or convergence rules, or introduce density evaluations,
gradient calculations or random draws. Actual numerical equivalence is tested
in native CI. These are inspection histories, not serializable checkpoints.
Detailed optimizer, ADVI-state and Pathfinder traces are accessible on
completed results and through `on_trace` (read-only `HistoryBatch` objects
published on the Python caller thread). Existing `on_history` callbacks retain
their original schemas. The dashboard accepts e.g. `trace="detail:lp"`,
`trace="detail:mean.1"`, or `trace="detail:elbo"`. ADVI eta tuning is returned
only on completion. Detailed trace callbacks are not part of the session
cancellation journal.

Both `evaluation_path` and `state_path` enable capture directly into a fresh
memory map, with a `.json` sidecar and incomplete marker as for `history_path`.
The sidecar additionally records `seen_rows`. `open_history()` exposes only
the stored prefix. Use `evaluation_directory` for optimizer restarts and
`state_directory` for ADVI restarts to keep each run's file independent.
NetCDF/Zarr result archives retain these detailed traces; CSV does not.

### ADVI eta tuning and Pathfinder approximation diagnostics

```python
opt = model.optimize(data, algorithm="Newton", save_evaluations=True)
vi = model.vi(data, save_eta_history=True, save_state=True)
print(vi.eta_adaptation)

pf = model.pathfinder(
    data,
    num_paths=4,
    save_approximation=True,
    save_matrices=True,
    approximation_path="pf-details.npy",
)
print(pf.approximation_for_path(1))
pf.approximation_for_path(1).elbo.plot(x="iteration")
```

Eta tuning retains the actual initial ELBO, tested candidate step sizes,
trial ELBOs, failure flags and the eta selected by Stan. An explicitly disabled
adaptation produces an empty trial axis. It does not record every stochastic
gradient inside each tuning trial.

The Pathfinder approximation trace is independent of `save_history` and the
proposal or posterior draws. It retains each path's ELBO, previous best ELBO,
function-call count, best-update indicator and factor diagnostics. Initial or
missing values are NaN; actual infinite ELBO estimates are preserved.
`became_best` means that the approximation replaced the previous best at that
step, not that it was necessarily the final selected approximation. Per-path
iteration coordinates can repeat after unsuccessful steps.

`save_matrices=True` additionally captures the native center, alpha, Cholesky
factor and low-rank Q basis, padded to the bounded maximum factor rank with
NaNs. The actual rank and dense/sparse flag identify the valid blocks. Use
`pf.approximation_covariance(index=...)` on a record with a valid factor to
reconstruct one proposal covariance, not the covariance of the posterior.
Dense mode uses `L.T @ L`; low-rank mode uses Stan's native sampling
transformation. Matrix storage can scale quadratically in dimension: omit it
for ELBO-only plots. The temporary quasi-Newton update matrices are not saved.
`approximation_path` enables direct disk-backed capture, readable via
`open_history()`.

```python
model.notebook(data, method="pathfinder", trace="detail:elbo", num_paths=4)
```

Live dashboard traces retain separate paths. As with other histories, this
is numerical inspection, not serialization of the complete algorithm state.

### Disk-backed histories and approximation journals

```python
opt = model.optimize(data, history_path="optimizer-history.npy")
vi = model.vi(data, draws=10000, draws_path="vi-draws.npy", history_path="vi-history.npy")
trace = pystan.open_history("vi-history.npy")
print(trace.columns, trace.values.shape)
```

`history_path` enables capture even if `save_history=False`. It works with
LBFGS, BFGS, Newton, meanfield/fullrank ADVI, single- and multi-path
Pathfinder and Laplace. Native callbacks write directly to a C-contiguous float64 memory map;
`fit.history_array` is a read-only view over the committed prefix. A history
allocation reserves the maximum number of rows for the configured iteration
budget. The adjacent `.json` file records the valid row count and scalar
column names. Keep both files together. Never read a raw allocation with an
`.incomplete` marker as a completed result. `open_history()` refuses those
files; use an independent journal to recover their published prefix.

```python
journal = pystan.BatchJournal("vi-batches")
vi = model.vi(data, on_draws=journal, on_history=journal, history_path="vi-trace.npy")
partial = pystan.read_partial("vi-batches")
print(partial.approximations[1].variable("mu"))
```

VI, single- and multi-path Pathfinder and Laplace now accept `on_draws`.
ADVI center rows are not published as approximate draws. Laplace also accepts
`on_history`, although its single diagnostic record is emitted only after
successful service completion. All numerical batch callbacks run on the
calling Python thread. Publication uses copies of committed rows, split into
batches of approximately 8 MiB or less (an indivisible wider row is the
exception). Python analysis and serialization may still allocate memory;
this feature moves native history storage, not every intermediate, to disk.
Multipath history records include `path__`. Plot or inspect each path separately:

```python
pf = model.pathfinder(data, num_paths=4, save_history=True, threads=4)
pf.history_for_path(1).log_det_chol_hk.plot(x="iteration")
```

Set `psis_resample=False` to return raw proposals instead of a posterior
approximation. Raw output may also be memory mapped or journaled; use
`read_partial(path).proposals`, not `.approximations`, to inspect its committed
rows. All paths must succeed to finalize the raw allocation. See the
[technical reference](reference.md#static-hmc-and-multi-path-pathfinder) for
output groups and interpretation.

For independent restarts, use fresh directories, rather than a shared file:

```python
runs = model.vi_restarts(
    data,
    runs=4,
    parallel_runs=2,
    seed=42,
    history_directory="restart-histories",
    draws_directory="restart-draws",
)
```

Each run owns `run_0001.npy`, `run_0002.npy`, etc. in its respective
folder. Optimizer restarts accept `history_directory` as well. VI restart
callbacks preserve run identity and are dispatched on the calling thread.

### Selective access to a saved fit

```python
with pystan.open_fit("posterior.zarr") as archive:
    mu = archive.group("posterior").mu.isel(draw=slice(0, 100)).load()
    raw = archive.native_values().isel(native_row=slice(0, 100)).load()
    history = archive.history_values()  # None if not captured
    trace = archive.trace_values()  # Detailed optimizer/ADVI trace, if captured
    # archive.load() would reconstruct the complete fit in memory.
```

`open_fit()` reads NetCDF/Zarr archive metadata and provides lazy xarray
backend access without reconstructing the complete fit or requiring Dask.
Apply `.isel()` or `.sel()` before loading values. Pass `chunks="auto"` or
an appropriate dimension mapping if you have Dask and want chunked arrays.
Use `run=1` (one-based) for a restart collection. `archive.load(run=1)` loads
only that result; `archive.load()` loads the complete collection. Load any
selections you need before leaving the context manager. `load_fit()` retains
its existing eager behavior. This is a storage reader, not a lazy native
`StanFit` or a live inference checkpoint.

## Explicit optimizer state and exact checkpoints

Use `model.optimizer()` to create a native L-BFGS, BFGS or Newton minimizer without
starting a service thread or choosing a fixed maximum iteration count:

```python
with model.optimizer(data, initial={"mu": 0.0}, seed=42) as optimizer:
    optimizer.advance(5)
    state = optimizer.state.to_xarray()
    optimizer.advance(20)
    fit = optimizer.result()
    optimizer.save("optimizer-checkpoint.zip")

with pystan.load_checkpoint("optimizer-checkpoint.zip", model=model) as optimizer:
    optimizer.advance(100)
    fit = optimizer.result()
```

`initial` is a complete constrained mapping (or JSON file), an unconstrained
vector in native coordinate order, or `None` for zero unconstrained coordinates.
The state reports actual log density and gradient at the current iterate,
evaluation count and native termination code. `advance(n)` stops on convergence
or line-search failure. Checkpointing a failed line search or nonfinite state is
not supported. `result()` produces a point estimate, not a posterior; it does
not imply convergence. Optional generated quantities use an independent seed
and do not alter the optimizer state.

L-BFGS/BFGS checkpoints retain the previous iterate, search direction, previous
step length and curvature updates, not just the point estimate. Newton retains
the accepted point and gradient, proportional objective, evaluation counters
and termination status; each complete step uses Stan's original Hessian and
backtracking routine. Newton accepts `tol_obj` (default `1e-8`, absolute log
density change); other quasi-Newton settings must retain their defaults.
The checkpoint is a trusted-input
archive containing the original data, settings, model fingerprint, binary hash,
layout hash and checksums. Reuse the exact compiled library and compatible runtime
(including numerical libraries and CPU floating-point behavior). It is not a
portable model bundle, history archive, or cross-platform bitwise guarantee.
No executable code is embedded. Keep the model bundle and compiled cache as well
as the checkpoint. `save()` refuses existing output paths unless
`overwrite=True`; the destination filesystem must support atomic publication.
Custom C++ headers and external native callbacks are not supported.

`session(method="optimize")` continues to provide service-thread suspension
and ordinary streamed histories. The new explicit optimizer is independent of
that API and currently does not stream internal histories or allow restoring
inside a line search.

## Explicit variational state and HMC

`variational_session()` owns Stan's variational family, gradient and squared
gradient accumulator, current eta, iteration count and the entire training RNG.
It performs native eta adaptation at creation, then uses the upstream stochastic
ascent schedule. The caller chooses the number of updates, without the ordinary
ADVI service's budget-dependent convergence window. The most recent ELBO is
recorded at the requested cadence; it is not recomputed on inspection.

```python
with model.variational_session(data, algorithm="fullrank", seed=42) as vi:
    vi.advance(1000)
    print(vi.state.to_xarray())
    vi.save("vi-checkpoint.zip")

with model.load_checkpoint("vi-checkpoint.zip") as vi:
    vi.advance(1000)
    fit = vi.result(draws=1000, seed=123)
```

Snapshot draws and generated quantities use an independent RNG. Checkpoints
are supported during eta adaptation when `defer_adaptation=True` is selected,
and after adaptation in either mode. The meanfield scale
is log standard deviation; fullrank scale is the lower covariance factor.
`state.covariance()` constructs the covariance on demand.

`sampler()` owns a single explicit NUTS or static HMC chain. With `num_warmup=0` (the
backward-compatible default), it uses fixed tuning. You may first obtain
suitable tuning from ordinary adapted sampling, then start a new chain:

```python
tuned = model.sample(data, chains=1, iter_warmup=1000, iter_sampling=100)
with model.sampler(
    data,
    initial=tuned.last_position[0],
    metric=tuned.tuning.metric,
    inverse_metric=tuned.inverse_metric[0],
    stepsize=tuned.step_size[0],
    seed=43,
) as sampler:
    first = sampler.advance(500)
    sampler.save("nuts-checkpoint.zip")

with model.load_checkpoint("nuts-checkpoint.zip") as sampler:
    second = sampler.advance(500)
    print(sampler.state.to_xarray())
```

This is not exact continuation of the ordinary adapted service. It starts a
new explicit chain, whose subsequent transitions and RNG are checkpointable.
The unit, diagonal and dense metrics are supported. Each advance returns only
its new, consecutive draws, including generated quantities and native sampler
statistics. Save the blocks separately. They are **not independent chains**;
concatenate compatible blocks along draw with consecutive coordinates, not
along chain. The checkpoint does not contain previous output blocks.

### Checkpoint during adaptive warmup

With `num_warmup > 0`, the explicit session uses the corresponding upstream
adaptive unit, diagonal or dense NUTS or static HMC sampler. It performs native step-size
initialization once at creation. `warmup(n)` writes a block of adaptive
transitions; `warmup()` finishes the remaining schedule. After the final
warmup transition the native adapter finalizes the step size and disengages.
`advance(n)` then returns posterior draws. Neither call crosses the phase
boundary, and an invalid phase/budget request does not advance the RNG.

```python
with model.sampler(data, num_warmup=1000, metric="dense_e", seed=42) as sampler:
    first = sampler.warmup(300)
    print(sampler.state.warmup_remaining)
    sampler.save("warmup-state.zip")

with model.load_checkpoint("warmup-state.zip") as sampler:
    second = sampler.warmup()
    fit = sampler.advance(2000)
    sampler.save("sampling-state.zip")
```

The native codec retains dual-averaging's counter, moving averages and mu,
the effective Stan adaptation schedule and current window, plus the Welford
count, mean and second-moment vector/matrix. The original hyperparameters,
initial inverse metric and total warmup length are checked against the
checkpoint. The current inverse metric and unjittered step size are retained
at full native precision. The numerical runtime must remain compatible.

The warmup schedule is fixed when the session is created; extending it would
change the adaptation windows. Posterior draws have an extensible budget.
Warmup always writes transformed parameters and generated quantities, and
therefore consumes RNG for generated quantities at each saved transition.
An uninterrupted explicit session is the reference for checkpoint equality;
an ordinary service with different initialization or `save_warmup=False`
can follow a different RNG trajectory.

Warmup returns a DataTree containing `warmup_posterior` and
`warmup_sample_stats`, not a posterior fit. Draw coordinates are absolute
zero-based warmup transition indices, so concatenate compatible blocks along
`draw`. Save warmup blocks separately, for example with `first.to_netcdf()`
or `first.to_zarr()`; they are xarray trees, not versioned PyStan fit archives.
`sampler.state` reports `num_warmup`, `warmup_completed`, `warmup_remaining`,
`adapting` and `sampling_iteration`, and exposes the current native inverse
metric and nominal step size. Posterior blocks carry the final tuning.

These APIs are experimental. Checkpoints require the exact compiled model
binary, compatible runtime, original settings and trusted input, as described
above. Cross-process continuation has been tested with a synthetic native
plugin; real Stan numerical equivalence is a separate CI requirement. Explicit
chains default to one thread. Use `threads_per_chain` with `sampler()` or
`samplers()` to enable within-chain parallelism (see below). In-flight cancellation, ordinary service history callbacks,
and checkpoints inside a line search or a Hamiltonian transition
are not supported. Use ordinary inference services for those existing features
that do not require explicit checkpoints. Native ABI 22 includes checkpointable deferred ADVI adaptation and explicit
Pathfinder. The state draw interface supports strided output. NUTS uses native
payload version 2, static HMC version 3, Newton version 1, ADVI version 2 and
Pathfinder version 1. Earlier checkpoints require their exact older
compiled model and compatible extension; do not expect to restore them after a
rebuild.

### Static HMC and multichain checkpoint collections

Use `algorithm="hmc"` (or `"static"`) and positive `int_time` (default 1.0 in
explicit sessions) for static HMC. `max_depth` applies only to NUTS. The state
preserves the actual leapfrog count, including after final adaptation, rather
than deriving it from the nominal step size. `state.integration_time` and
`state.leapfrog_steps` report these native settings. All three metrics support
fixed and adaptive tuning.

```python
with model.samplers(
    data,
    chain_ids=[1, 3, 5, 7],
    parallel_chains=4,
    algorithm="hmc",
    int_time=1.0,
    num_warmup=1000,
    seed=42,
) as group:
    group.warmup(300)
    group.save("chains-checkpoint.zip")

with model.load_checkpoint("chains-checkpoint.zip") as group:
    group.warmup()
    fit = group.advance(500, draws_path="posterior.npy")
    print([state.step_size for state in group.state])
```

A collection owns independent chains with a common data, seed, algorithm and
warmup schedule. Chain IDs select independent Stan RNG streams. Supply
`initials`, a vector of `stepsize` values or one `inverse_metric` per chain for
chain-specific settings. `parallel_chains=1` executes the same chains serially.
Each block advances all chains by the same number of transitions. A single
checksummed archive holds every synchronized chain's numerical state. A failed
block poisons the session or collection; restore a prior saved checkpoint, not a
partially advanced group. The raw `.npy` incomplete marker prevents treating
unwritten rows as draws. Checkpoints do not include previously returned blocks.

### Boundary snapshots and disk-backed explicit output

`warmup()` and `advance()` on either a single sampler or a collection accept
`draws_path` for direct writes to a new Fortran-order float64 `.npy` file with
shape `(draw, chain, column)`. The array is not copied per chain. The result
uses the allocated buffer; analysis and conversion may still allocate memory.

```python
with model.samplers(data, chains=4, seed=42) as group:
    for block in group.iter_draws(5000, block_size=500, draws_directory="blocks"):
        print(block.draws().shape)
        group.save("latest-state.zip", overwrite=True)
```

`iter_warmup()` similarly yields warmup-only trees. Use one consumer per
session; stop iterating to suspend at a completed block boundary. Posterior
blocks have consecutive zero-based posterior draw coordinates. Concatenate
along `draw`, not `chain`. The raw `.npy` allocation is not a full fit archive;
keep the labeled fit metadata or export the result separately. New output paths
are required. `optimizer.iter_states(n)` and `vi.iter_states(n)` yield detached
numerical snapshots at completed steps (use `block_size` to control cadence).
`vi.result(draws=..., draws_path=...)` writes the native variational center and
snapshot draws directly into a disk-backed buffer. Its returned fit excludes the
center row, and drawing does not mutate the training RNG. These synchronous
iterators are building blocks for live displays, not the existing notebook
service dashboard. Do not expect callbacks within a native step.


### Checkpointable ADVI eta adaptation

The default `variational_session()` still runs the native eta search eagerly.
Opt in to deferred adaptation to inspect it or checkpoint between stochastic
updates, including inside a candidate's update schedule:

```python
with model.variational_session(
    data, algorithm="fullrank", defer_adaptation=True, adapt_iter=50, seed=42
) as vi:
    vi.adapt(25)
    print(vi.state.adaptation.to_xarray())
    vi.save("eta.zip")

with model.load_checkpoint("eta.zip") as vi:
    vi.adapt()  # Finish the remaining eta search; does not train afterwards.
    vi.advance(1000)
    fit = vi.result(draws=2000, seed=123, draws_path="vi.npy")
```

The native candidate grid is 100, 10, 1, 0.1 and 0.01. The controller
retains the initial ELBO, candidate ELBOs, selection comparison, iteration
counter, distribution, gradient accumulators and MIXMAX RNG state. Failed
candidate ELBOs appear as missing values rather than successful scores.
`state.adaptation` is `None` when the deferred interface was not requested.
`state.iteration` counts training updates only. While adaptation is active,
`advance()` and `result()` are refused. `adapt(n)` stops at selection even
if the requested budget remains. Checkpointing cannot interrupt a gradient
calculation or an ELBO evaluation. Deferred mode rejects nonfinite intermediate
numerical states; the eager Stan service retains its own divergence handling.
Real-Stan equality with eager adaptation is tested separately in CI.

### Explicit Pathfinder searches and path collections

The explicit search owns Stan's L-BFGS minimizer and calls its Taylor and
ELBO routines at complete optimization iterations. The best successful
Gaussian approximation, curvature pairs, diagonal curvature and RNG are
checkpointed along with the minimizer. The displayed search `lp` and gradient
are the proportional log density and its gradient in unconstrained coordinates.
The Taylor approximation consistently uses differences of minimized negative
log-density gradients from the first iteration. It is not a byte-for-byte
reproduction of the ordinary Pathfinder service: snapshots use fresh proposal
and generated-quantity draws, not the ELBO evaluation draws. Failed native
steps may poison the session; restore a prior checkpoint in that case.

```python
with model.pathfinder_session(data, seed=42, history_size=5) as path:
    path.advance(5)
    print(path.state.to_xarray())
    path.save("path.zip")

with model.load_checkpoint("path.zip") as path:
    path.advance(20)
    fit = path.result(draws=1000, seed=123)
    covariance = path.state.covariance()
```

Check `state.has_approximation` before requesting draws or covariance.
Dense and low-rank factor layouts are retained. The covariance is of the
selected Gaussian approximation, not the covariance of posterior draws.
`iter_states()` yields completed state snapshots. Convergence or a failed
line search ends a path; its last valid approximation may still be inspected.
Explicit initial positions default to zero, as for the other explicit APIs.
For diverse paths, supply `initials` explicitly. Distinct IDs select different
search and snapshot RNG streams; the path's initialization need not depend on
its ID.

```python
with model.pathfinders(data, num_paths=4, parallel_paths=2, seed=42) as paths:
    paths.advance(5)
    paths.save("paths.zip")

with model.load_checkpoint("paths.zip") as paths:
    paths.advance(20)
    proposals = paths.result(draws=1000, seed=123)
    fit = paths.result(
        draws=1000,
        seed=123,
        psis_resample=True,
        num_multi_draws=2000,
        proposal_path="proposals.npy",
        draws_path="resampled.npy",
    )
```

Collections can contain paths at different iteration counts. Advancement
allocates the requested budget to every active path; snapshots require a
successful approximation from every path. Raw output has the
`pathfinder_proposals` group, not `posterior`. Optional PSIS uses Stan's own
weights over the path-specific log importance ratios, excluding zero-density
proposals and rejecting undefined ratios. The resampling RNG has a separate
seed derived from the snapshot seed (or specify `resample_seed`); warnings
from Stan are retained in `fit.messages`. `draws` is per path; the final
resampled count is `num_multi_draws`. Disk-backed proposal and result arrays
are supported, but importance ratios, weights and index arrays still occupy
memory. Neither drawing nor resampling advances the search. These APIs
checkpoint between complete iterations, not inside line searches or proposal
ELBO evaluations. Live explicit-session notebook controls and recovery of
valid sub-blocks after a failed native operation remain outside this update.

## Persistent explicit inference runs

The `checkpoint_run()` API orchestrates the explicit native algorithm sessions
above. Unlike a cooperative service session or an ordinary fit, a run stores
both the numerical algorithm checkpoint and all completed sampler output blocks
on disk. Continue with the same model binary, data, tuning and RNG, including
across Python processes. This layer does not change native ABI 22.

```python
with model.checkpoint_run("chain-run", data, chains=4, num_warmup=500, seed=42) as run:
    run.warmup(block_size=25)
    run.advance(500, block_size=50)
    print(run.status, run.checkpoint_path)

with model.resume_run("chain-run") as run:
    run.advance(1000, block_size=50)
    fit = run.fit()
    print(fit.num_draws_sampling)  # 1500 draws per chain, not only the latest 1000
    fit.save("continued.nc")
```

The `directory` must be new at construction. `sample`/`mcmc`/`samplers` use
`model.samplers()`; `sampler` uses the single-chain constructor. `optimizer`
(or `optimize`), `vi` (or `variational`), `pathfinder` and `pathfinders` use
their corresponding explicit native sessions. Constructor keyword arguments
are those of the explicit session, not the batch service. There is no fixed
posterior or optimizer step budget. Warmup still has the fixed Stan schedule
chosen at construction. Deferred ADVI adaptation must be requested explicitly;
otherwise the eager eta search happens before the first checkpoint.

```python
with model.checkpoint_run(
    "advi-run", data, method="vi", defer_adaptation=True, adapt_iter=50, seed=42
) as run:
    run.adapt(block_size=10)
    run.advance(100, block_size=10)
    vi = run.result(draws=1000, seed=123)
```

`advance()`, `warmup()` and `adapt()` return a `RunStatus`. `submit()` uses the
same block runner on a background Python thread and returns a
`concurrent.futures.Future`; `phase="warmup"` and `phase="adapt"` select the
other phases. Use `await asyncio.wrap_future(future)` in asynchronous code.
There is only one active job per run. `pause()` stops between committed blocks,
not inside an active native operation. A running Future cannot be cancelled;
call `pause()` and wait for `future.result()` before submitting another job.
A context manager pauses and joins its worker on exit.

```python
with model.resume_run("chain-run") as run:
    future = run.submit(1000, block_size=25)
    print(run.status)  # nonblocking, most recently committed progress
    run.pause()
    progress = future.result()
    print(progress.committed_budget)
```

`committed_budget` counts the requested budgets of successfully committed
blocks in the latest job; optimizer/Pathfinder convergence or completed ADVI
adaptation may consume fewer actual iterations. Inspect `run.state` for
committed native iteration counts, convergence codes, and adaptation state.
`run.iter_states()` reconstructs the historical native snapshots from the
original binary, one at a time; it is more expensive than a numerical trace.

Sampling blocks retain raw float64 draws, original chain IDs and full result
metadata. `run.iter_blocks()` returns labeled warmup DataTrees and detached
posterior fits, without accumulating the whole run in memory. `run.fit()`
requires at least one posterior block and combines all committed warmup and
posterior draws. Pass `include_warmup=False` to omit the saved warmup rows, or
`draws_path="combined.npy"` to assemble into a memory-mapped array. Apply custom
`coords` and `dims` at this point. Use the existing NetCDF/Zarr result APIs for
portable analysis archives. For optimizer, ADVI and Pathfinder, `result()`
returns the current approximation/estimate; separate approximation draws are
not concatenated into a synthetic MCMC chain.

Each new generation directory contains a native `state.zip`, a checksummed
`commit.json`, and (for sampling) a non-pickle NumPy `draws.npz` file.
New non-sampling generations instead store a checksummed `diagnostics.json`
with scalar observations. A numbered generation becomes visible only after all of its files are written
and the staging directory is atomically renamed. Abandoned `.pending-*`
directories are ignored on resume. A failed block poisons the live run;
`recover()` discards its uncommitted state, or close and reopen using
`resume_run()`. No automatic retry of a deterministic failing step is attempted.
A process failure loses at most the uncommitted block after the last published
generation. Use `block_size=1` for the finest available checkpoint boundary.
Ordinary blockwise execution does not checkpoint inside a native transition
or update. The opt-in substep modes below offer finer boundaries; individual
model evaluations and initial native context construction remain atomic.

The journal is designed for a trusted local filesystem supporting atomic
same-directory rename and OS file locks. It is not a power-loss-safe or
network-filesystem transaction database. Use one writer; a second writer is
rejected. Resume checks the manifest chain and latest native state; sampling
blocks and older native snapshots are checked when read. `verify()` checks the
commit chain, retained states, retirement markers, and all output files. It cannot
recheck deleted native state bytes. Smaller blocks cost more I/O, verification and
disk space. By default every checkpoint is retained.

### Native checkpoint retention and compaction

Long runs can retain fewer native states without sacrificing any committed draws.
Select an opt-in rolling policy when creating a run:

```python
from pystan.compatibility import CheckpointRetention

policy = CheckpointRetention(keep_last=2, keep_every=20, keep_initial=True)
with model.checkpoint_run("rolling-run", data, chains=4, num_warmup=500, retention=policy) as run:
    run.warmup(block_size=25)
    run.advance(1000, block_size=50)
    print(run.retained_checkpoints)
    print(run.storage())
    fit = run.fit()
```

Generation zero is the initial state. `keep_last` always includes the newest
committed state; `keep_every` retains generation numbers divisible by its value
(not transitions or draw counts). `keep_initial=False` allows generation zero to
be retired. `keep_last=None` retains every future state, the default. Policies
are saved in the run directory and restored automatically after process exit.
The same `retention=policy` option works when creating a persistent notebook run.

To compact an existing idle journal once, or change its automatic policy:

```python
with model.resume_run("rolling-run") as run:
    before = run.storage()
    after = run.compact(CheckpointRetention(keep_last=1, keep_initial=False))
    print(before.total_bytes - after.total_bytes)
    run.set_retention(CheckpointRetention(keep_last=2))
    # Disable future automatic retirement, without resurrecting old states.
    run.set_retention(None)
    run.verify()
```

`compact()` without an argument applies the current policy and completes any
interrupted cleanup; an explicit argument applies that policy once, without
changing the stored automatic policy. Retiring a state is irreversible. Only
`state.zip` files are removed; the numbered generation directories, commit
records, and all warmup/posterior draw archives stay byte-for-byte unchanged.
For optimizer, ADVI and Pathfinder, retired native states remove the ability
to reconstruct the full historical algorithm snapshots. The new scalar diagnostic
archives remain intact. The latest result is unaffected.
No approximation outputs are synthesized or saved by compaction.

Before removing a state the writer verifies its hash and publishes a retirement
marker bound to its original commit checksum. A crash before publication leaves
the state required; a crash afterward can leave an extra file but not a missing
required state. Reopening completes any marked deletion and enforces the stored
policy. A failed automatic retirement occurs *after* the new generation was
committed: `recover()` restores that generation, not its predecessor. Inspect
`status.committed_budget` before resubmitting the remainder. Manual compaction
may complete only a subset if interrupted; reissue the same policy to finish.
`state_at(index)` restores a retained generation, and `iter_states()` skips
retired ones. A path from `checkpoint_path` may be retired by the next commit;
use `export_checkpoint()` for an independent stable copy. Do not read historical
native states from an old closed run concurrently with another writer's compaction.

`storage()` reports logical file sizes in bytes for native states, draw archives,
scalar diagnostic archives (`diagnostic_bytes`) and metadata (not filesystem
allocation, locks, or abandoned staging files).
Compaction does not merge or compress draw blocks or reduce generation count.
Keep in mind that writing each complete state is still required for transactional
recovery; retention reduces storage, not necessarily execution time.

Benchmark the trade-offs with the same compiled model and fixed seeds:

```bash
python -m benchmarks.checkpoints --stan-home /path/to/stan --block-sizes 10 50 200 --draws 1000 --repeats 3 --output checkpoints.json
```

The report compares direct explicit sampling, full retention and rolling
retention, including exact raw-draw digests and native checkpoint identity,
phase timings, reopen time, in-memory and memory-mapped assembly, verification,
compaction and logical storage. Add `--rss-interval 0.02` with optional `psutil`
to sample process RSS; short-lived peaks can be missed, memory maps can still
consume RAM, and same-process allocator caching affects measurements. Select
`checkpoints` in the manually triggered performance workflow to run on CI.

### Committed progress events and diagnostic traces

Pass `on_progress` when creating or reopening a run, or override it on an
individual `submit`, `advance`, `warmup` or `adapt` call. The callback receives
one `CheckpointEvent` per successfully committed block, with a generation,
phase, requested and committed job budget, per-task `ProgressEvent` objects and
detached `CheckpointTrace` batches. No callback is sent for generation zero or
an uncommitted block.

```python
from pystan.compatibility import CheckpointRetention


def progress(event):
    for task in event.tasks:
        print(event.generation, task.run_id, task.phase, task.metrics)


with model.checkpoint_run(
    "telemetry",
    data,
    chains=4,
    num_warmup=500,
    seed=42,
    retention=CheckpointRetention(keep_last=2),
    on_progress=progress,
) as run:
    run.warmup(block_size=25)
    run.advance(1000, block_size=50)
    for trace in run.iter_diagnostics(phase="posterior"):
        print(trace.task_id, trace.columns, trace.values.shape)
```

Callbacks run on the Python checkpoint worker, outside the journal lock, even
when called through a synchronous method. A callback may inspect the committed
state or request `run.pause()`. It must not synchronously wait for or submit
another job on the same run. For notebook/UI work, dispatch to the owning event
loop instead of directly touching widgets. A slow callback slows the run; an
exception from a callback stops the job and propagates through the future (or
synchronous call), but does **not** invalidate the committed checkpoint. Resume
with a working callback. Callbacks are not persisted across processes and are
not a durable delivery queue: the journal is authoritative if a process exits
or post-commit retention fails before notification.

Sampling diagnostics include every committed warmup/posterior transition, using
exactly the existing Stan output columns. NUTS supplies acceptance, tree depth,
leapfrog counts, divergence and energy. Static HMC supplies its actual output
columns, including integration time and energy; no trajectory energy error or
per-transition leapfrog count is synthesized from those values. The last native
static integration settings and leapfrog count appear in the task metrics.
Block summaries are computed only over the corresponding block, not over the
whole run. `CheckpointTrace` uses an absolute one-based transition counter
(including warmup); `posterior_tail` retains its posterior-only draw index.

Non-sampling runs default to recording one scalar observation per task per
committed block. Set `trace_steps=True` on a job to observe each completed native
step, without changing its transaction boundaries:

```python
with model.checkpoint_run(
    "vi-telemetry",
    data,
    method="vi",
    seed=42,
    defer_adaptation=True,
    retention=CheckpointRetention(keep_last=2),
) as run:
    run.adapt(block_size=20, trace_steps=True)
    run.advance(500, block_size=50, trace_steps=True)
    for trace in run.iter_diagnostics(phase="advance"):
        print(trace.to_xarray())
    print(run.diagnostic_tail("elbo", max_points=20))
    print(run.diagnostic_tail("eta_updates", phase="adapt"))
```

Optimizer observations include objective (`lp`), gradient norm, cumulative
native evaluation count and termination code. ADVI records the most recent
ELBO and its actual evaluation iteration, eta, gradient norms outside adaptation,
and deferred eta-search candidate counters/outcomes. Pathfinder records objective,
gradient norm, evaluation counts, best/last ELBO and best iteration, separately
for each path. An already terminated path is skipped on subsequent individual
steps. Missing numeric observations are NaN. `diagnostic_tail` collapses repeated
ELBO observations at the same actual evaluation iteration, and uses the eta-search
update counter during adaptation (which can jump when a candidate fails).

The `trace_steps` option can cost additional Python/native calls and state copies,
particularly for fullrank ADVI and parallel Pathfinder. It records scalar rows,
not full historical parameter/covariance arrays or all gradient calls, line-search
trials, ELBO draws or leapfrog substeps. No additional density or RNG evaluations
are requested. It is not a checkpoint inside a native step. Memory used for
publishing/reading diagnostics is bounded by the chosen block and task count, not
the entire run; retain batches yourself only if needed. Sampling journal reads
still decode one full saved draw block at a time.

`diagnostics_at(generation)` and `iter_diagnostics(phase=..., include_initial=True)`
read the durable batches, even after a new-format journal is closed. Each batch
has a `resolution` of `transition`, `step` or `block`, a numeric array of shape
`(observation, column)` and `to_xarray()` for optional labeled analysis. Sampling
initialization does not have a draw row. The schema-2 non-sampling commit binds
its diagnostic archive hash to the native state in the same atomic publication.
Schema-1 journals remain readable, including mixed old and new generations.
Legacy non-sampling observations can be reconstructed from retained native states
while the run is open, but retired legacy states have no recoverable history.
New non-sampling commits cannot be read by older versions of the journal reader.
No native ABI or standalone native checkpoint schema change is required.

## Persistent notebook dashboard

The existing `model.notebook()` service dashboard is unchanged. Set
`checkpoint_dir` to use the transactional runner instead. No extra frontend
extension beyond the existing `pystan[notebook]` dependencies is required.

```python
dashboard = model.notebook(
    data,
    checkpoint_dir="chain-run",
    method="sample",
    chains=4,
    parallel_chains=4,
    num_warmup=500,
    steps=1000,
    block_size=25,
    seed=42,
    trace="mu",
)
```

**Start run** initializes the journal and completes any remaining warmup or
ADVI eta adaptation before advancing `steps` main-phase operations per chain
or path. `num_warmup` defaults to 1000 for this dashboard; explicitly pass
zero for fixed-tuning sampling. Explicit-session keywords are used (not
`iter_warmup`, `iter_sampling`, `warmup` or `draws` from the service dashboard).
For ADVI, deferred eta adaptation defaults to enabled when adaptation is
engaged. Change the step and block sizes in the widget when permitted.

- **Pause** requests a stop at the next committed boundary. During initial
  model construction the request prevents starting the first block, but
  cannot interrupt construction itself.
- **Resume** finishes the outstanding in-memory step request. If a native
  block failed, it restores the latest committed state before continuing.
  The amount of completed work is not repeated. The original error remains
  available as `dashboard.error` until the next request.
- **More draws** (or **More steps** for other methods) advances a new budget
  on the same algorithm. It is not a warm restart. For MCMC, the result
  includes the previously committed posterior draws and saved warmup.
- **Save checkpoint** with a blank export field reports the already committed
  native checkpoint path. Enter a new output path to copy that state file
  without overwriting an existing file. The native ZIP alone does not include
  accumulated sampling output. Retain the entire journal directory for that.
- **Freeze charts** freezes the display, not the native work. Final progress
  is refreshed even when frozen.

```python
# The same controls can be called programmatically from the notebook.
dashboard.start()
fit = await dashboard.wait()
dashboard.more_draws(500)
fit = await dashboard.wait()
checkpoint = await dashboard.save_checkpoint("sampler-snapshot.zip")
await dashboard.aclose()
```

`auto_start=True` starts immediately. `wait()` shields the underlying job
from cancellation of an asyncio waiter. `dashboard.close()` requests a pause
and closes the widgets without blocking the kernel. Use `await dashboard.aclose()` to ensure the journal writer lock is released before
reopening. Do not separately advance, close, or mutate `dashboard.run` while
it is owned by a dashboard. `dashboard.result` retains the last successfully
assembled result; a failed request does not replace it.

After restarting the kernel, use the same compatible compiled model and
reopen the entire journal. Supply no new data or algorithm options; those are
restored from the saved checkpoint. `steps=0` opens without advancing. Choose
a fresh additional budget because the widget's unfinished request is not
stored in the journal.

```python
dashboard = model.notebook(
    checkpoint_dir="chain-run", resume=True, steps=0, trace="mu", auto_start=True
)
fit = await dashboard.wait()
dashboard.more_draws(1000)
fit = await dashboard.wait()
await dashboard.aclose()
```

Use `method="sampler"` for one chain, `method="optimize"`, `method="vi"`,
`method="pathfinder"` or `method="pathfinders"` for other explicit algorithms.
`steps` is a budget, not necessarily the actual iteration count for algorithms
that can terminate early. `result_options` supplies keyword arguments to the
explicit `result()` method, e.g. `{"draws": 1000, "seed": 13}` for ADVI or
Pathfinder. Approximation draws use separate result RNGs, not an appended MCMC
history. MCMC traces show the most recent committed posterior rows per original
chain ID, including after reopening. Other traces (`lp`, `gradient_norm`, `elbo`,
`eta`, `best_elbo`, `last_elbo`, where applicable) are reconstructed from durable
scalar observations, not the UI polling cadence. Use `trace_steps=True` (or the
**Record each step** checkbox) to record individual completed steps in future
blocks. **Trace phase** selects warmup, posterior, advance, adaptation or initial
observations. `trace_phase="auto"` selects posterior for sampling and advance for
other methods. Change the column/phase during an active run to update the chart;
when idle, call `await dashboard.refresh_chart()` after changing the selection.
For example, `trace="eta_updates", trace_phase="adapt"` displays saved deferred
eta adaptation. These are not complete within-step evaluation histories.

For large MCMC runs, disable automatic combined-fit construction. The journal
continues to preserve all draws, and a manual fit can be assembled out of core
when the dashboard is idle:

```python
large = model.notebook(
    checkpoint_dir="chain-run",
    resume=True,
    steps=10000,
    auto_result=False,
    auto_start=True,
)
await large.wait()  # No automatic result allocation.
import asyncio

fit = await asyncio.to_thread(large.run.fit, draws_path="combined.npy")
await large.aclose()
```

Automatic result assembly uses memory for the combined fit; a new result may
coexist with the previous one until the reference is released. Use a fresh
`draws_path` for every manual disk-backed allocation. Checkpoint exports and
posterior-tail reads are independent of uncommitted native output; the tail
reader decodes one complete journal block at a time. The dashboard is still
limited to block boundaries, one local writer, and the same trusted-model and
filesystem requirements as `checkpoint_run()`. The examples use the native
`StanModel` interface; for a PyStan 3-style bound model, access
`model.native_model.notebook()` to reopen the saved data and options.

### Internal native evaluation events

Explicit sessions can collect scalar observations from individual native
algorithm operations. This is opt-in and does not change the completed-step
checkpoint boundary. For example:

```python
with model.optimizer(data, seed=42) as optimizer:
    state, trace = optimizer.advance_traced(10, max_events=5000)
    evaluations = trace.to_xarray()

with model.checkpoint_run("trace-run", data, chains=4, seed=42, num_warmup=500) as run:
    run.warmup(block_size=25, native_trace_limit=20000)
    run.advance(100, block_size=25, native_trace_limit=20000)
    for trace in run.iter_evaluations(phase="posterior"):
        print(trace.task_id, trace.generation, trace.seen, trace.truncated)
        ds = trace.to_xarray()
```

`advance_traced` returns `(result, trace)` (a state or fit according to the
session). Multichain and multipath sessions return a tuple of traces in task
order. `warmup_traced` returns labeled warmup and trace(s); ADVI's
`adapt_traced` observes deferred eta adaptation. Direct traces have no journal
generation. Persistent traces are available in `CheckpointEvent.evaluations`
after the complete block is published, and via `evaluations_at(generation)`.
They survive checkpoint retention and compaction. Normal completed-step
diagnostics remain available. `native_trace_limit` and `trace_steps` are
currently mutually exclusive. In the persistent notebook, set
`native_trace_limit=10000` or set **Native events** to a positive integer
(0 disables recording); the latest commit reports per-task retained and total
event counts. Read the actual arrays from `dashboard.run.iter_evaluations()`.

Every `EvaluationTrace.values` row has nine float64 columns: `iteration`,
`event`, `trial`, `status`, `accepted`, `step_scale`, `value`, `gradient_norm`,
`auxiliary`. The first coordinate counts absolute algorithm steps (including
warmup for sampling); during deferred eta adaptation it counts adaptation
updates instead. `EvaluationKind` defines the event codes. The remaining
columns depend on the event; unused fields are NaN.

| Event | Trial | Status / accepted | Step scale | Value | Gradient norm / auxiliary |
| --- | --- | --- | --- | --- | --- |
| Optimizer evaluation | Line-search ID, local to step | Native return status / accepted trial (Newton includes the base point) | Line-search alpha | Log density | Gradient norm |
| ADVI gradient | Eta candidate ID, if adapting | Domain-error flag | Eta | - | Mean and scale gradient norms |
| ADVI ELBO | Eta candidate ID, if adapting | Domain-error flag | Eta | ELBO | - |
| ADVI gradient sample | MC attempt including retries | Dropped sample flag | Eta | Log density on success | Raw mean-gradient contribution norm / candidate ID |
| ADVI density sample | MC attempt including retries | Dropped sample flag | Eta | Log density on success | Candidate ID in auxiliary |
| Pathfinder density | Proposal evaluation number within step | Domain-error flag | - | Log density on success | - |
| Pathfinder candidate | - | Invalid ELBO/factor flag / selected new best | - | Candidate ELBO if valid | Native function-call count in auxiliary |
| Leapfrog | Leapfrog counter | NUTS divergence flag or static HMC nonfinite-energy flag | Signed integration step size | Hamiltonian | H minus initial H in auxiliary |
| NUTS subtree, criterion, expansion | Tree depth | Divergence flag / validity or continuation criterion | - | - | Native leapfrog counter in auxiliary |
| Step-size probe | Probe number | Search completion flag | Trial epsilon | Initial H minus trial H | Search direction in auxiliary |

A successful call can still produce nonfinite observations. A NUTS criterion
is not an acceptance decision for the final proposal. The recursive subtree
hook observes reached merge criteria, not every early-return frame. These
traces omit ordinary initialization and step-size searches, constructor-time
ADVI adaptation and post-inference approximation draws. Explicit deferred
step-size searches emit their own probe events. They are scalar summaries,
not full parameter vectors or a replay log. Aborted blocks publish no partial
event archive. Callback exceptions after publication leave the committed state
valid. Direct native calls have no transaction rollback on errors.

The native bridge retains the first `max_events` events per task per call;
`seen` counts all emitted events and `truncated` reports overflow. The valid
limit is 1 through 1,000,000. The retained array alone uses 72 bytes per row,
with additional temporary copies and base64 journal encoding; use modest
limits for many parallel tasks. Hooks do not request new density/gradient or
RNG evaluations. Recording still incurs copying, norm calculations and, for
static HMC, an additional Hamiltonian calculation after each leapfrog using
its existing phase-space state. The underlying algorithm's arithmetic and
RNG sequence must be checked against an uninstrumented run on each supported
platform. The real-Stan equivalence tests exercise these paths.

The additive tracing entry points require a rebuilt Python native extension
and model binaries. The numeric ABI version and standalone checkpoint
format are unchanged. Older ABI-compatible binaries continue to support the
previous untraced calls but cannot emit these events. A saved checkpoint
still requires its exact original model-binary digest. Journal schema 3 is
used for blocks with native events; older readers cannot read these blocks.
Schema 1 and 2 journals remain readable.

### Design for resumable internal operations

Native events are deliberately separate from continuation state. A scalar
event, even without truncation, is insufficient to reconstruct the live C++
stack, partially accumulated numerical objects, or random-number state.
Static HMC and multinomial NUTS (fixed tuning and adaptive warmup) support
durable boundaries between full leapfrogs. Explicit ADVI supports Monte Carlo
attempts; BFGS/LBFGS, Newton and single-/multipath Pathfinder support
line-search or proposal evaluations. Deferred sampler step-size searches
also support individual probe boundaries. Each continuation explicitly represents its in-flight phase and
serializes state in addition to the completed-step state:

| Algorithm | State needed at a proposed suspension boundary |
| --- | --- |
| Static HMC | Initial sample and Hamiltonian, current position, momentum, potential, gradient, metric, actual step size, leapfrog cursor and length, RNG, pending acceptance and output phase |
| ADVI | Current phase, MC attempt/accepted/drop counters, partially accumulated mean/scale gradients or ELBO, current variational family and adaptation state, RNG and any live distribution state |
| Optimization | Active line-search phase, bracket endpoints, trial position/objective/gradient, interpolation and retry state, current Hessian approximation and outer iteration state |
| Pathfinder | Optimizer continuation state, approximation factors, generated proposal data or exact generation cursor, accumulated log ratios and density evaluations, current and best candidate, RNG |
| NUTS | Explicit recursive tree frames, endpoint/proposal phase-space states, signed directions, depth and leapfrog counts, weights and acceptance sums, turning/divergence tests, RNG and pending merge decisions |

The implemented static HMC continuation owns the initial rejection point and
current phase-space point, initial Hamiltonian, actual jittered epsilon and
leapfrog cursor. The existing native checkpoint includes the current metric,
integration length, completed sample, RNG and warmup adaptation state. A versioned suffix stores
only an active trajectory; a completed-transition payload has its original
layout. IEEE infinities and NaNs inside a rejected proposal are preserved rather
than repaired, while the original finite completed-state checks remain in force.
The unmodified ordinary Stan transition path remains the default. The opt-in
continuation uses the same momentum sampling and integrator, with the original
Metropolis calculation and conditional uniform draw at the end. Generated
quantities are written only after acceptance/rejection, using the existing RNG.
During warmup, the continuation executes the same post-transition adaptation
operations as Stan 2.40 (dual averaging, metric-window updates, step-size search
and restart). These operations and final warmup disengagement occur exactly
once after the trajectory finishes, never at an intermediate leapfrog
checkpoint. With deferred step-size search, a metric-window update can
remain pending until the search completes and the warmup draw is published.

NUTS uses an explicit depth-first stack, preserving the original subtree
proposal-selection RNG order and the three turning tests at every merge.
Merges and expansion decisions after a leaf are atomic. Checkpointing inside
a model evaluation or a single half-kick/drift/kick operation is not supported.
The optional deferred step-size search described below suspends between full
probes, not inside their integrator or model calls.

### Resumable static HMC leapfrogs

For a static HMC session (fixed tuning or adaptive warmup), with any supported
Euclidean metric (unit, diagonal or dense), call `advance_leapfrogs(n)` to
execute at most `n` full leapfrogs of the next transition. The first call draws
momentum and samples the actual step size. Later calls continue the same
trajectory, without repeating initialization, momentum sampling or jitter.
`state.leapfrogs_completed` is zero when idle, positive while a trajectory is in
flight, and `None` for old binaries or unsupported algorithms. The `state`
position, log density and iteration still describe the **last completed**
transition. `trajectory_ready` indicates that all leapfrogs have completed but
the acceptance decision and output are pending. Calls made at that boundary
are no-ops; `warmup(1)` during warmup or `advance(1)` during posterior sampling
finalizes the pending transition and returns its draw. Both methods also work
when a trajectory is in flight: they finish that one first, then perform the
remaining transitions normally. The public metric, nominal epsilon and warmup
count are not updated until the pending transition is finalized.

```python
with model.sampler(
    data, algorithm="static", num_warmup=0, stepsize=0.1, int_time=1.0, seed=42
) as chain:
    partial = chain.advance_leapfrogs(3)
    assert partial.trajectory_in_flight
    chain.save("partial-hmc.zip")

with model.load_checkpoint("partial-hmc.zip") as chain:
    state, trace = chain.advance_leapfrogs_traced(2, max_events=100)
    print(state.leapfrogs_completed, state.leapfrog_steps)
    fit = chain.advance(10)
```

The standalone checkpoint does not contain prior draws. For a durable journal,
use `method="sampler"` for a single chain or `method="sample"` for a
collection. `run.advance_leapfrogs(n)` publishes a state-only generation and
returns the committed snapshot. It does not dispatch job progress callbacks.
To automate substep commits, pass `leapfrog_block_size` to `warmup()`,
`advance()` or `submit()`. This option commits at most that many leapfrogs, pauses at the next
committed boundary, then commits the Metropolis decision and one draw separately.
`block_size` is ignored in this mode. The requested and committed job budgets
continue to count **draws**, not leapfrogs. A process interruption can roll back
at most the uncommitted leapfrog block (or the final acceptance/output operation).
A state-only generation is never counted as a draw or included in a posterior fit.

```python
from pystan.compatibility import CheckpointRetention

with model.checkpoint_run(
    "hmc-run",
    data,
    method="sampler",
    algorithm="static",
    num_warmup=0,
    stepsize=0.1,
    int_time=1.0,
    seed=42,
    retention=CheckpointRetention(keep_last=2),
) as run:
    run.advance_leapfrogs(3)
    run.advance(100, leapfrog_block_size=2, native_trace_limit=100)
    fit = run.fit()

with model.resume_run("hmc-run") as run:
    run.advance(50, leapfrog_block_size=2)
    fit = run.fit()
    run.verify()
```

For adaptive warmup, use the same journal with `num_warmup > 0`:

```python
with model.checkpoint_run(
    "adaptive-hmc",
    data,
    method="sampler",
    algorithm="static",
    metric="dense_e",
    num_warmup=500,
    stepsize=0.1,
    int_time=1.0,
    seed=42,
    retention=CheckpointRetention(keep_last=2),
) as run:
    run.warmup(leapfrog_block_size=5)
    run.advance(100, leapfrog_block_size=5)
    fit = run.fit()
```

When resuming manually, call `run.warmup()` if `run.state.warmup_remaining`
is positive, then `run.advance()`. The notebook applies the leapfrog-block
setting during both phases automatically. Warmup partial commits use the same
schema-4 layout for a single chain (schema 6 for collections), with the distinct phase name `"warmup_leapfrog"`; this prevents
an unfinished warmup trajectory from being interpreted as a posterior draw.

Progress callbacks receive a `CheckpointEvent` with phase `"warmup_leapfrog"`
during warmup or `"leapfrog"` during posterior sampling for state-only commits.
Its task metrics include `leapfrogs_completed`,
`trajectory_in_flight` and `trajectory_ready`; the draw budget is unchanged.
When native tracing is enabled, partial batches are available from
`iter_evaluations(phase="warmup_leapfrog")` or `iter_evaluations(phase="leapfrog")`.
Their event iteration names the **pending**
transition; a trace on the subsequent draw may be empty if all integration was
already recorded. Ordinary posterior diagnostic rows are still published once,
with the draw. Retention can retire earlier in-flight states without removing
native event archives or completed draws.

The persistent Jupyter dashboard has a `Leapfrog block` control (zero disables
it), and reports the cursor in its progress table. For example:

```python
dashboard = model.notebook(
    data,
    checkpoint_dir="hmc-notebook",
    method="sampler",
    algorithm="static",
    num_warmup=0,
    stepsize=0.1,
    int_time=1.0,
    steps=100,
    leapfrog_block_size=2,
    auto_start=True,
)
fit = await dashboard.wait()
```

As before, an unfinished UI draw request is not persisted across kernel
restarts; the in-flight algorithm and completed draw history are persisted.
Resuming with ordinary `warmup()` or `advance()` also completes an in-flight transition.

This feature uses the existing ABI-22 state-step/inspect functions, but requires
rebuilding the model binary. Checkpoints require their exact original model
binary, so an already saved run cannot be upgraded by replacing that binary.
Partial journal generations use schema 4 for a single chain and schema 6 for
collections; older readers cannot reopen the newer journal schemas. The
original complete-block format and paths are unchanged. NUTS and chain
collections are described in the next section. Frequent commits cost
additional filesystem operations and storage; the in-flight codec stores six
parameter-sized vectors (roughly 48 extra bytes per unconstrained parameter
before archive overhead). Use rolling retention for long runs. The local
filesystem process-failure contract is unchanged; power-loss durability is not
guaranteed.


### Resumable ADVI Monte Carlo evaluations

Both explicit ADVI families (`meanfield` and `fullrank`) support stopping
between Monte Carlo attempts during stochastic ascent and deferred eta-grid
search updates. The independent ordinary Stan `calc_ELBO_grad` and `calc_ELBO`
paths remain the default. The opt-in continuation uses the same sampling calls,
ordered gradient sums, entropy corrections, update schedule, and retry rules.
An attempt that is dropped counts against the requested attempt budget. Stan's
gradient retry limit is ten times `grad_samples`; its ELBO retry limit is
`elbo_samples`. Successful evaluations, not all attempts, determine the Monte
Carlo average. Retry exhaustion in main ascent fails the session as before;
during deferred tuning, the existing domain-error fallback is preserved.

```python
with model.variational_session(
    data,
    algorithm="fullrank",
    adapt_engaged=False,
    eta=0.1,
    grad_samples=10,
    elbo_samples=100,
    eval_elbo=1,
    seed=42,
) as vi:
    partial = vi.advance_evaluations(3)
    assert partial.iteration == 0
    assert partial.update_in_flight
    vi.save("partial-vi.zip")

with model.load_checkpoint("partial-vi.zip") as vi:
    partial, events = vi.advance_evaluations_traced(5, max_events=100)
    vi.advance(100)  # includes the unfinished update, not 100 extra updates
    fit = vi.result(draws=1000, seed=3)
```

`advance_evaluations(n)` runs at most `n` attempts of **one** update; it stops
when that update completes, even if budget remains. Once all required gradient
samples are available, the deterministic ascent update is computed; if an ELBO
estimate is scheduled, that estimate must finish before the approximation is
published. `state.evaluation_phase` is `"gradient"`, `"elbo"`, or `None`.
`evaluations_completed` and `evaluations_dropped` count accepted and failed
samples in the current phase; `evaluation_attempts` counts both phases of the
current update. The counters reset at the completed update. The approximation,
iteration, last ELBO and `result()` describe the last completed update. The
separate result RNG never advances the training RNG. `adapt()` similarly
finishes an interrupted deferred eta update before continuing its search. The
initial adaptation ELBO, computed during creation, is not interruptible.

For persistent runs, `evaluation_block_size` is opt-in. The update budget is
still measured in **completed updates**; a partial attempt block commits no
update or completed-step diagnostic row. An entire update is committed separately
when finished. `block_size` is not used in this mode.

```python
from pystan.compatibility import CheckpointRetention

with model.checkpoint_run(
    "vi-run",
    data,
    method="vi",
    algorithm="meanfield",
    defer_adaptation=True,
    grad_samples=10,
    elbo_samples=100,
    retention=CheckpointRetention(keep_last=2),
    seed=42,
) as run:
    run.adapt(evaluation_block_size=5)
    run.advance(100, evaluation_block_size=5, native_trace_limit=100)

with model.resume_run("vi-run") as run:
    run.advance(100, evaluation_block_size=5)
    fit = run.result(draws=1000)
```

Manual `run.advance_evaluations(n)` commits a single attempt block; ordinary
`run.advance(n)` or `run.adapt(n)` can finish a partial update without further
substep commits. In-progress event archives and callback phases are
`mc_advance` or `mc_adapt`; the final block uses `advance` or `adapt`. To read
all internal events in order, use `iter_evaluations()` without a phase filter.
Only completed updates enter the regular diagnostic history. Native scalar
progress metrics `mc_phase` (0 idle, 1 gradient, 2 ELBO), `mc_successes`,
`mc_dropped` and `mc_attempts` report the current partial cursor. Retention and
crash recovery apply to every committed attempt block.

The persistent Jupyter dashboard accepts `evaluation_block_size` and displays
an `Evaluation block` control; zero disables further substep checkpoints. Its
pause/resume controls retain the in-flight update and unspent update budget
within the current kernel. Reopening retains the native state, not the UI job
budget.

```python
dashboard = model.notebook(
    data,
    checkpoint_dir="vi-notebook",
    method="vi",
    algorithm="fullrank",
    grad_samples=10,
    elbo_samples=100,
    steps=200,
    evaluation_block_size=5,
    trace="elbo",
    auto_start=True,
)
fit = await dashboard.wait()
```

The optional native evaluation entry point requires rebuilding both the Python
bridge and model binary; ABI remains 22 and ordinary operations with older
binaries remain supported. Native completed-update payloads retain the same
layout. The active-update suffix stores the phase, counters and raw ordered
Monte Carlo sums (or the tentative gradient, squared-gradient accumulator and
partial ELBO sum); the tentative distribution is reconstructed by the same
deterministic update expression without model or RNG calls. Partial journal
commits use schema 5. Existing checkpoints still require their exact original
model binary. This feature does not checkpoint inside a single model gradient
or log-density evaluation, eager adaptation, the initial deferred adaptation
ELBO, or result generation. More frequent commits and fullrank matrix copies
can be expensive; use larger attempt blocks and retention for large models.


### Resumable Wolfe line searches and Pathfinder proposals

Explicit BFGS and LBFGS optimizers support suspension after each model
function/gradient trial in Stan's Wolfe search, including bracket expansion,
zoom interpolation and Hessian reset/retry. The opt-in state machine saves the
trial position/gradient, bracket, search counters and tentative direction.
The ordinary optimizer path is retained for numerical comparison. The public
position, gradient, objective and completed iteration remain at the previous
accepted iterate; the evaluation count includes attempts already performed.

```python
with model.optimizer(data, algorithm="LBFGS", seed=42) as opt:
    partial, events = opt.advance_evaluations_traced(1, max_events=100)
    if partial.update_in_flight:
        opt.save("partial-search.zip")
```

Single-path Pathfinder uses the same resumable LBFGS search. After a successful
step, the candidate Gaussian factor and the complete generated proposal matrix
are saved with the evaluated density prefix. The remaining density calls use
these original proposals without drawing them again. The best approximation
and completed iteration remain unchanged until the candidate is evaluated and
selected. Candidate construction and batched Gaussian generation are atomic.
Memory and checkpoint size grow with the number of proposals times the model
dimension, plus the approximation factors.

```python
with model.pathfinder_session(data, num_elbo_draws=25, seed=42) as pf:
    partial = pf.advance_evaluations(3)
    if partial.update_in_flight:
        print(partial.evaluation_phase, partial.proposals_evaluated)
        pf.save("partial-candidate.zip")
```

`advance_evaluations(n)` consumes at most n trials or density calls of one
update, stopping when that update completes. `state.update_in_flight` and
`evaluation_attempts` describe the pending operation. Pathfinder additionally
reports `evaluation_phase` (line_search or proposal) and `proposals_evaluated`;
optimizer state reports `search_number` (one or two, including a retry).
`advance(n)` finishes a pending update first, counting it in the requested n
steps. State-only generations use journal schema 7 and phase
`evaluation_advance`; completed steps retain the original commit layout.

```python
with model.checkpoint_run(
    "pathfinder-run", data, method="pathfinder", num_elbo_draws=25, seed=42
) as run:
    run.advance(10, evaluation_block_size=4, native_trace_limit=100)

with model.resume_run("pathfinder-run") as run:
    run.advance(10, evaluation_block_size=4)
    fit = run.result(draws=1000, seed=43)
```

The persistent notebook's Evaluation block control supports optimization,
Pathfinder and ADVI. Only completed updates enter the regular scalar diagnostic
history. A terminal optimizer line-search failure retains the existing native
error/checkpoint contract, not a new successful update.

### Multipath Pathfinder and Newton evaluation blocks

`model.pathfinders()` and persistent `method="pathfinders"` support the same
bounded evaluation API as a single path. Each call advances at most n trials
or density evaluations per unfinished path in the current coordinated round.
Paths completing their current update wait without further RNG or density calls;
terminated paths also remain fixed. `state` is a tuple in original path order.
When all active paths complete the round, the journal counts one completed
update budget. `advance(n)` finishes the current round, if present, counting
it toward n. A failed operation requires restoring the last checkpoint;
journal schema 8 stores each path's iteration, evaluation cursor and termination
code in partial rounds. Raw proposal and native PSIS output generation remain
atomic operations.

```python
with model.checkpoint_run(
    "multipath-run",
    data,
    method="pathfinders",
    num_paths=4,
    parallel_paths=2,
    seed=42,
) as run:
    run.advance(100, evaluation_block_size=5, native_trace_limit=100)
    fit = run.result(draws=1000)
```

Newton supports the same `advance_evaluations()` and traced methods. Its base
Hessian evaluation and direction solve count together as one indivisible
operation; subsequent backtracking trials are individual evaluation boundaries.
The direction, base objective/gradient, current alpha and trial count are
serialized, while the public completed iterate stays unchanged. As with other
optimizers, `advance()` completes a pending update first. Partial journal
commits use schema 7. The ordinary upstream Newton function remains the default.
The resumable driver explicitly rejects nonfinite base objectives and base
objectives at or below Stan's backtracking rejection sentinel (-1e100), rather
than trying to interpret an invalid accepted trial.

```python
with model.optimizer(data, algorithm="Newton", seed=42) as opt:
    opt.advance_evaluations(1)
    opt.save("partial-newton.zip")
```

### Deferred sampler step-size probes

Set `defer_stepsize_search=True` on an explicit adaptive HMC or NUTS sampler
(or collection) to defer Stan's initial step-size search. Each call to
`advance_stepsize_evaluations(n)` or its `_traced` variant completes at most n
probes of the current search. This requires adaptive warmup and a rebuilt
model binary and Python bridge. It does not defer ordinary model initialization.
The saved base phase-space point, nominal epsilon, RNG, search direction and
cursor reproduce the pinned Stan doubling/halving rule. A traced probe emits
`EvaluationKind.STEPSIZE_PROBE`; ordinary search calls do not emit these events.

```python
with model.sampler(data, num_warmup=500, defer_stepsize_search=True) as s:
    while s.state.stepsize_search_active:
        s.advance_stepsize_evaluations(1)
        s.save("initial-search.zip", overwrite=True)
    s.warmup()
    fit = s.advance(1000)
```

During warmup, complete the trajectory with `advance_leapfrogs()` before
calling `advance_stepsize_evaluations()` to finish acceptance and apply
adaptation. If a metric update needs a step-size search, its probes can be
suspended. `pending_warmup_draw` is true even when the search is already
complete; the next `warmup(1)` publishes that draw exactly once, without
repeating acceptance or adaptation. `position` and iteration remain at the
last published sample, but metric and nominal step size can already reflect
pending adaptation. `stepsize_search_phase`, `stepsize_probes` and
`stepsize_search_active` describe the current search. In a collection, shorter
searches wait for their peers. Ordinary `warmup()` completes any pending
search or draw, then follows the original transition path.

```python
with model.checkpoint_run(
    "adaptive-nuts",
    data,
    method="sample",
    chains=4,
    num_warmup=500,
    defer_stepsize_search=True,
    seed=42,
) as run:
    run.warmup(leapfrog_block_size=2, native_trace_limit=100)
    run.advance(1000, leapfrog_block_size=10)
    fit = run.fit()
```

The persistent journal and notebook reuse the Leapfrog block setting as the
per-chain probe budget during warmup when deferred search is enabled. Schema 9
records a zero-draw `stepsize_search` generation with the per-chain probe and
pending-draw cursors. The normal warmup budget changes only at draw publication.
Manual `run.advance_stepsize_evaluations(n)` publishes a probe block without
consuming a warmup draw. Completed native payload layouts remain unchanged.

### Resumable NUTS trees and synchronized chains

`advance_leapfrogs(n)` also works for NUTS, including adaptive warmup. NUTS
has no predetermined trajectory length; `leapfrog_steps` is None and
`leapfrogs_completed` is the actual leaf count. After each full leapfrog, all
reached subtree merges, turning/divergence tests and associated RNG selections
are processed before returning. The in-flight state retains the pending
recursion stack (storage scales with depth times parameter count, not the
number of explored leaves), phase-space endpoints, proposal weights, acceptance
sum and direction. Once `trajectory_ready` is true, the next warmup or
posterior operation publishes the selected draw and applies any adaptation.
There is no second Metropolis decision for NUTS.

For `model.samplers()` and persistent `method="sample"` collections, each
leapfrog block advances every unfinished chain by at most n leaves. A chain
that has finished its trajectory waits, with no further integration or RNG
calls, for its peers. Completed-transition counts stay synchronized. One
collection checkpoint stores all the member states atomically; different
per-chain cursors are normal. A failed block cannot publish a mixture of
new and old chain states; restore the last committed checkpoint.

```python
with model.checkpoint_run(
    "nuts-run",
    data,
    method="sample",
    chains=4,
    parallel_chains=2,
    num_warmup=500,
    max_depth=10,
    seed=42,
) as run:
    run.warmup(leapfrog_block_size=10)
    run.advance(1000, leapfrog_block_size=10, native_trace_limit=100)
    fit = run.fit()
```

Collection substep generations use schema 6 and store an ordered cursor per
chain; single-chain NUTS uses schema 4. Each draw commit contains one draw
per chain, so the existing posterior and warmup arrays are unchanged.
Progress and native event archives retain each chain's ID and partial cursor.
`state` is a tuple for collections; `trajectory_ready` can differ among chains.
Ordinary `warmup()` and `advance()` also finish in-flight trajectories, then
continue by their original synchronized transition budgets.

All these substep modes are opt-in. The native ABI remains 22; rebuilding
model binaries is necessary, and evaluation continuation needs the optional
bridge entry point introduced with ADVI. Existing complete-step calls remain
supported with older model binaries. A checkpoint requires its exact original
compiled binary. Only full leapfrog/evaluation boundaries are interruptible;
model initialization, non-deferred step-size searches, single native model
evaluations, Newton Hessian/solve, final output generation and NUTS merges
between leaves are atomic. The
filesystem and retention contract is unchanged.

### Stage 9: validate interruption schedules and measure their cost

The native randomized suite uses independent, deterministic scheduling seeds.
It varies the substep budget, restores the executing session repeatedly, and
mixes partial continuation with the ordinary completion API. Ordinary Stan
execution is the reference, not another run using the continuation code.
Compare completed native payloads and draw bytes on the same compiled model,
check event counts and values, and preserve chain IDs and adaptation state.
The suite also injects pre-publication I/O failures into synchronized warmup
and sampling journals with rolling retention, and exercises malformed native
extensions after deliberately recomputing the enclosing archive checksums.

```bash
PYSTAN_RUN_NATIVE=1 python -m pytest -v tests/test_checkpoint_randomized.py
PYSTAN_RUN_NATIVE=1 python -m pytest -v -m native
python -m pytest -q -m 'not native'
```

The full CI test extra includes the NetCDF backend and notebook dependencies.
The same-build equivalence tests run in ordinary native CI; they do not assert
bitwise equality between different platforms, compilers or floating-point
configurations. These are regression and structural integrity tests, not a
proof of correctness or an assurance that checkpoints from untrusted sources
are safe to execute.

The performance workflow has a separate `substeps` comparison. To run it
locally with a prepared Stan installation:

```bash
python -m pip install psutil
python -m benchmarks.substeps --dimensions 8 128 --warmup 24 --draws 40 --repeats 3 --block-sizes 4 16 --rss-interval 0.01 --output substeps.json
```

Every repetition uses the same model, initial state, seed and warmup schedule,
with variant order independently randomized. Variants are:

- `ordinary`: bulk warmup and posterior calls using the original transition.
- `stepwise`: ordinary transitions called individually; isolates the additional
  Python/API overhead of one call per completed transition.
- `substeps`: explicit in-memory leapfrog blocks followed by draw publication.
- `journal-transition`: rolling retention, one durable commit per completed
  transition, with no leapfrog continuation.
- `journal`: rolling retention, partial leapfrog commits plus one draw commit
  per completed transition.

All variants must match the ordinary path's warmup and posterior array
identities (shape, dtype and bytes), completed native-state checksum, chain
IDs, columns and leapfrog counts. Compile/preparation work is outside the
measured regions. The benchmark separately records creation, warmup,
posterior, and (where applicable) journal assembly/verification wall time.
Sampled process RSS is optional; it includes existing allocations and may
miss short-lived peaks. A separate untimed probe records completed and
maximum observed partial native payload sizes over one post-warmup
trajectory. These are raw codec sizes, not an exhaustive bound on working
memory or compressed archive size. Journal storage includes repeated metadata
and all committed draws; retention removes old native states only.

`--no-journals` isolates the in-memory variants for larger dimensions. Do not
interpret a small correlated Gaussian benchmark as a universal performance
result. Model cost, depth, chain imbalance, parameter dimension, metric,
filesystem, generated quantities and recording frequency all affect overhead.

### Large-dimensional memory stress testing

The performance workflow also offers a `memory-stress` comparison, with a
selectable `memory_profile` input. Its standard profile runs in a separate process for each variant, to avoid
attributing an earlier variant's allocator high-water mark to a later one.
A larger opt-in profile covers up to 16,384 parameters with four diagonal
metric chains, depth-10 NUTS, two 2,048-parameter dense metric chains,
adaptive warmup and a 64-draw-per-chain repeated-substep workload with a restore.
The model is an independent Gaussian with scalar input dimensions, so input
data does not introduce a separate quadratic covariance matrix.

```bash
python -m pip install psutil
python -m benchmarks.memory_stress --profile large --rss-limit-mib 2304 --output memory-stress.json
```

The `smoke`, `standard` and `large` profiles use fixed reproducible cases.
The model and native services are prepared before the isolated workers run.
Each substep worker observes serialized payload sizes at block boundaries
and restores an actual unfinished trajectory before continuing. A selected
case also uses durable partial journal commits. A separate pair of output
workloads keeps model dimension small while increasing generated quantities
and saved draws. The same journal is assembled in two fresh workers, once
with an ordinary in-memory result and once with a `.npy` memory-mapped
result. Both must match the independent ordinary Stan draws and completed
native-state checksum, and the mapped array's actual backing file is checked.

The report distinguishes:

- Whole-worker operating-system peak RSS (including startup, native code and
  Python state inspection), and sampled per-phase RSS start/end/peak/growth.
- Linux anonymous versus file-backed RSS, where available. A memory map can
  have high RSS while its pages are resident; a lower anonymous allocation
  is the useful distinction. RSS alone does not measure disk-backed savings.
- Raw completed and maximum observed partial codec sizes, not an upper bound
  on in-flight stack memory. The sample interval and leapfrog block size can
  miss short-lived peaks and larger intermediate payloads.
- Actual depth and leapfrog counts, digests, restoration count, journal disk
  use, and per-phase timings. Compilation is excluded from timed phases.

`--block-size` sets the requested leapfrog budget; for shallow trees the probe
reduces it to expose unfinished frames. `--draw-block` sets the journal output
block size. `--rss-interval` controls sampling, `--timeout` is a per-worker
wall-clock guard, and `--rss-limit-mib` is a best-effort sampled worker RSS
ceiling (0 disables it). These guards are not OS resource limits and cannot
prevent every instantaneous allocation or account for all child processes.
The JSON report is updated as workers finish, including failure diagnostics,
and the command fails if a worker fails or a required identity differs.
Temporary checkpoints, mapped arrays and journals are removed after the case.
No fixed RSS or timing threshold is imposed on the ordinary CI smoke test.

The large profile is intended for a machine with several GiB of RAM and
adequate temporary disk space. Dense metric storage and repeated validation
remain quadratic (factorizations can be cubic); do not infer a maximum safe
model dimension or a production performance guarantee from this Gaussian
benchmark. ADVI/optimizer/Pathfinder memory scaling and cross-platform peak
memory measurements require separate experiments.

### Reducing journal overhead

Ordinary blockwise checkpoints and strict substep commits remain the defaults.
Checkpoint preparation reuses immutable native metadata and collection worker
pools. Each save still checks the current model binary, hashing a shared binary
only once per collection save. Standalone native archives remain self-contained.

New sampling journals can opt into a shared draw manifest:

```python
from pystan.compatibility import CheckpointRetention

with model.checkpoint_run(
    "efficient-run",
    data,
    chains=4,
    num_warmup=500,
    seed=42,
    compact_draws=True,
    retention=CheckpointRetention(keep_last=2),
) as run:
    run.warmup(leapfrog_block_size=4, checkpoint_interval=0.1)
    run.advance(1000, leapfrog_block_size=4, checkpoint_interval=0.1)
    run.verify()
    fit = run.fit()
```

`compact_draws=True` stores shared model/data/layout information and identical
sampling-tuning records once in content-addressed `manifests/*.json` files.
Draw archives retain the original numerical values, with references to these
checksummed files. `storage().shared_manifest_bytes` accounts for the shared
files. Assembly caches at most the last base and tuning record within one read
operation; independent reads verify the content again. `verify()` checks each
referenced manifest once per verification pass, as well as the entire commit
chain, state and output checksums and retirement records. A failed publication
can leave an unreferenced manifest; these files are not reclaimed
implicitly. Back up the entire journal directory, including `manifests/`.
Schemas 10 and 11 are not readable by older PyStan releases. Existing journals
remain readable and retain their original commit format. Optional physical
consolidation of existing draw archives is described below.

`checkpoint_interval` is a positive target duration in seconds, available on
`warmup`, `adapt`, `advance`, `submit` and the persistent notebook configuration
when a leapfrog or evaluation block size is supplied. The runner groups partial
native calls into a durable commit, stopping the group when the interval is
reached, an algorithm boundary is ready, or pause is requested. Completed draws
or updates are still committed separately. This does not impose a hard
latency bound: one native call, serialization and filesystem work can take
longer than the interval. A crash can discard more uncommitted substeps than
strict per-call checkpointing; previously published generations are unaffected.
Manual substep calls retain their original commit behavior. Native trace limits
apply per task per grouped commit, with exact emitted-event counts and the
retained prefix. Grouping changes the generation boundaries of traces, not the
underlying numerical operations. When supported, the optional native batch
driver below removes repeated Python/native boundary calls.

For paired strict, compact and time-grouped benchmark variants:

```sh
python -m benchmarks.substeps --dimensions 8 128 --warmup 12 --draws 16 --block-sizes 4 --repeats 3 --journal-optimizations --checkpoint-interval 0.1 --output journal.json
```

### Scalar continuation cursors and native time grouping

Use `session.cursor` (a `ContinuationCursor`) when only the continuation
position is needed. It reports exact integer iteration and attempt counters,
static-HMC leapfrog limit, step-size probe count, termination code and flags
such as `in_flight`, `ready` and `adapting`, without exporting position,
gradient, metric or approximation arrays. Collections return a tuple in
chain/path order. `run.cursor` instead reports the **last committed** cursor
without copying the full snapshot or querying an uncommitted live algorithm.

```python
with model.sampler(data, num_warmup=0, seed=42) as sampler:
    sampler.advance_leapfrogs(2)
    cursor = sampler.cursor
    print(cursor.iteration, cursor.attempts, cursor.ready)
```

When `checkpoint_interval` is set and the compiled model and Python bridge
support the optional native driver, time grouping executes successive bounded
chunks inside one C++ arena, checks readiness, time and a cooperative pause
flag between chunks, and exports only one full snapshot per active task at
the end. Tracing retains the same bounded prefix and exact event count.
All sampler metrics, initial and metric-window step-size searches, ADVI
(including deferred eta adaptation), Newton/BFGS/LBFGS and single/multipath
Pathfinder are supported. Ready or terminated tasks do not advance twice.
Collections share a time target, not a simultaneous barrier after every
chunk; each unfinished task performs at least one bounded chunk, so queued
or long-running tasks can exceed the target. No completed draw or update is
published early. An unsuccessful group is recovered from the previous
committed generation, as before.

Use `native_batch=False` on `submit`, `advance`, `warmup`, `adapt` or the
persistent notebook to compare with the previous Python grouping. Existing
compiled models automatically use Python grouping if the optional native
symbols are missing. The standalone `session.cursor` requires those symbols;
`run.cursor` also works with older journals because it uses committed scalar
fields. Strict checkpointing without a time interval and all existing
checkpoint schemas retain their previous semantics. New functionality
requires rebuilding the bridge and model binaries, but the ABI version and
serialized checkpoint formats have not changed. Existing checkpoints still
require their exact original binary.

The `--journal-optimizations` benchmark now includes both
`journal-coalesced-python` and `journal-coalesced` (native), with identical
algorithm configuration and a common time target. Timing differences need
not imply identical numbers of partial generations; compare the recorded
commit counts as well as exact numerical digests.

The inspection-only benchmark measures both cursor and full-state reads on
an O(K)-input Gaussian model with diagonal and dense metrics, checks the
cursor against the full state, and verifies the native state digest before
and after all reads:

```sh
python -m benchmarks.cursors --diagonal-dimensions 128 4096 16384 --dense-dimensions 128 1024 2048 --calls 50 --repeats 3 --output cursors.json
```

### Physical draw consolidation and historical verification

A run with many small sampling blocks can have thousands of individual draw
archives. While the writer is idle, pack these into bounded immutable segments:

```python
with model.resume_run("efficient-run") as run:
    before = run.storage()
    after = run.consolidate_draws(max_blocks=128, max_bytes=64 * 1024**2)
    print(before.draw_files, after.draw_files, after.draw_segments)
    run.verify()
    run.advance(100, block_size=20)
    run.consolidate_draws()
    fit = run.fit()
```

This works with both original and compact sampling journals. It is an explicit,
optional maintenance operation, independent of `compact_draws` (shared
metadata) and `compact()` (native-state retention). Each segment stores the
exact original NPZ bytes and contains at least two blocks, up to the requested
block and byte limits. Singleton groups and oversized blocks stay loose for
later consolidation or normal reads. `storage().packed_blocks` counts the
sampling generations represented by segments; `draw_files` includes loose
archives and referenced segment files. The logical draw-byte total is unchanged
once redundant copies have been removed. The index adds metadata bytes; fewer
files can reduce allocated disk blocks, but logical compression is not the goal.

A segment is streamed to a temporary file, synced, published and read back for
hash verification. The atomically replaced `draw-segments.json` index then
makes that segment authoritative; only afterward are the original archives
unlinked. Each range is bound to the original commit's SHA-256, with contiguous
coverage and strictly ordered, unique generation identifiers. Neither commit
records, native states, diagnostic archives nor draws are rewritten. Reopening
retries interrupted cleanup only after verifying the referenced segment; an
unpublished segment is not authoritative. No previously published segment is
repacked or removed by this operation. Appending new generations still uses
the ordinary transaction protocol. Consolidation needs temporary disk space
for one additional segment and its index. All data reads retain checksum
verification, with a bounded seekable view into the segment instead of loading
a complete segment into memory. As with the rest of the journal, use a trusted
local filesystem and a single writer; this does not guarantee power-loss
recovery. If cleanup encounters a file-sharing error, retry after closing
other readers. Generation directories and native diagnostic files are not
consolidated. No automatic migration or auto-compaction is performed.

**Back up the entire journal**, including `draw-segments.json` and the
`draw-segments/` directory. Older PyStan versions cannot read consolidated
generations whose loose files have been removed, even though the original
commit schemas and native checkpoints have not changed.

`verify()` remains a full-content check of authoritative committed payloads,
including every original archive inside a segment. A successfully published
segment is authoritative even if redundant loose archives remain after
interrupted deletion. `verify(incremental=True)` is an opt-in fast path for
repeated checks on the same run object:

```python
with model.resume_run("efficient-run") as run:
    run.verify()  # Read every authoritative file; seeds the in-memory cache.
    run.advance(100, block_size=20)
    run.verify(incremental=True)  # Hash new or changed files; recheck all commits.
```

Both modes validate the complete commit chain, retirement markers, retention
policy, segment index and referenced file presence every time. Incremental mode
can skip previously successful payload checks only when the file's observable
identity (device, inode, size, modification and change timestamps) and expected
hash or segment ranges are unchanged. Cache entries are local to the current
run object, discarded on verification failure, and never persisted to disk.
They do not apply to ordinary draw, state or diagnostic reads. On reopening,
the first verification is full even when `incremental=True` is requested.
This is not a tamper-proof cache: filesystems may fail to expose mutations in
these stat fields, and file metadata can be manipulated. Always use default
full verification after transfer, backup restoration or suspected corruption.

Measure the same journal before and after consolidation, full/incremental
verification, result assembly, reopen and append costs against an ordinary
Stan reference:

```sh
python -m benchmarks.journal_history --generated 0 4096 --blocks 128 --draws-per-block 4 --max-blocks 32 --repeats 3 --output journal-history.json
```

These are warm-filesystem measurements, not cold-disk or power-loss tests.
Allocated draw bytes are reported when the filesystem exposes POSIX block
counts; directory and other filesystem metadata are not included. The
`journal-history` comparison is also selectable in the performance workflow.


### Within-chain threading in explicit sessions

Ordinary sampling already uses `threads_per_chain` and independent parallel
chains. Explicit sampling, including persistent journals, also accepts a
positive `threads_per_chain` with a rebuilt bridge and model plugin:

```python
with model.checkpoint_run(
    "threaded-run",
    data,
    chains=4,
    parallel_chains=4,
    threads_per_chain=2,
    num_warmup=500,
    seed=42,
) as run:
    run.warmup(leapfrog_block_size=4, checkpoint_interval=0.1)
    run.advance(1000, leapfrog_block_size=4, checkpoint_interval=0.1)
    fit = run.fit()

with model.resume_run("threaded-run") as run:
    run.advance(500)
```

`optimizer()`, `variational_session()`, `pathfinder_session()` and
`pathfinders()` use `threads=2` (per optimizer, variational session or path).
Each native state creation, step, evaluation batch and stateful draw runs
inside its own TBB arena with that capacity. This is a capacity, not a
reservation of CPU cores. Additional within-task threads only help Stan
programs using parallelizable operations such as `reduce_sum` or `map_rect`.
Auxiliary bound-model evaluation is unchanged.

When `parallel_chains` or `parallel_paths` is omitted, the collection uses
at most `max(1, available_cpus // threads_per_task)` workers, bounded by the
number of tasks. Explicit worker counts can oversubscribe the machine.
The thread count is fixed for the session and recorded in checkpoints and
result metadata. One-thread settings retain their existing checkpoint metadata
representation. An older model plugin or Python bridge cannot silently accept
a multi-threaded explicit session. Rebuild both before enabling it. Checkpoints
still require the exact original compatible binary; do not rebuild an in-use
model and expect to resume its older checkpoints.

Parallel reductions can change the numerical trajectory, including across
scheduling choices or thread budgets. Prefer `reduce_sum_static` where
reproducibility matters; this does not establish general bitwise equality for
all parallel models or platforms. The original same-binary and runtime
compatibility checks are unchanged.

### Experimental OpenCL acceleration

OpenCL is an opt-in model build, using the pinned stanc3 `--use-opencl`
translation and Stan Math's bundled OpenCL headers. Ordinary CPU builds do not
load an OpenCL driver or require a GPU package. No CmdStan installation is
needed.

```python
import pystan.compatibility as pystan

for device in pystan.opencl_devices():
    print(device.ids, device.name, device.vendor, device.supported)

model = pystan.StanModel(
    model_code=code,
    opencl=True,
    opencl_device=(0, 0),  # platform ID, device ID in the enumeration above
    services="lazy",
)
fit = model.sample(data, chains=4, parallel_chains=1, seed=42)
```

Discovery includes CPU OpenCL implementations as well as GPUs. No available
loader or platform produces an empty tuple. Choose an available device with an
OpenCL 1.2+ compiler, FP64 support and at least three work-item dimensions.
Construction checks the selected device, context and command queue. The
`supported` property is a capability screen, not proof that all Stan kernels
will work on that driver. `model.opencl_device` describes the selected device
and its driver. An absent or unsuitable device is an error, never a silent
CPU fallback.

On Linux, install the vendor's FP64-capable OpenCL ICD and the OpenCL loader
(`libOpenCL.so.1`). A software implementation such as POCL can be used to
validate kernels without a physical GPU. The Linux Make and direct build
backends use the same pinned header set. On Windows, install a compatible
vendor driver and provide the x64 import library `OpenCL.lib` using the
`PYSTAN_OPENCL_LIBRARY` environment variable. If not set, the native builder
looks under `CUDA_PATH/lib/x64/OpenCL.lib`. The CUDA toolkit itself is not a
runtime requirement; the Windows OpenCL loader and import library suffice.
The macOS Make backend links the system OpenCL framework, but many Apple
Silicon GPUs do not offer the required FP64 capability. Windows and macOS
OpenCL execution have not yet been validated.

The target device is fixed at model build time. CPU and OpenCL translations,
PCHs and model libraries are cached separately; changing device IDs builds a
separate native variant. Source bundles preserve the OpenCL build setting.
They may be reopened with a different device or deliberately rebuilt for CPU:

```python
model.save("model.zip")
other_gpu = pystan.StanModel.load("model.zip", opencl_device=(1, 0))
cpu = pystan.StanModel.load("model.zip", opencl=False)
```

OpenCL offloads eligible vectorized likelihoods and matrix calculations, not
the entire NUTS sampler. Small models, non-vectorized functions, and devices
with poor FP64 throughput may be slower than CPU execution. This increment
conservatively serializes model-library calls and uses one CPU thread per
OpenCL task, including bound density evaluations. Concurrent chains and
restarts, multi-path Pathfinder, cooperative sessions, explicit-state
inference and durable checkpoints, custom C++ callbacks/headers, and
second-order autodiff builds are not supported with OpenCL in this increment.
Multiple chains/restarts can still execute serially. CPU-only models retain
existing threading and checkpoint features. First-order derivatives are
available via `bind()`; numerical Hessians use gradients. Exact CPU/GPU
trajectory equality is not promised. As with other in-process native
execution, a driver or native-library crash can terminate Python.

To validate actual OpenCL execution locally, prepare the normal Stan source
tree, then set `PYSTAN_RUN_OPENCL=1` and run
`python -m pytest -vv tests/test_opencl.py`. On Windows cmd.exe use
`set PYSTAN_RUN_OPENCL=1`; on a POSIX shell use
`export PYSTAN_RUN_OPENCL=1`. This mode fails if no supported device is found.
The manually dispatched **OpenCL validation** Actions workflow installs POCL
on Linux and runs the same tests using both build backends. POCL validates
OpenCL operations, not physical GPU throughput. Real-device accuracy and
performance still need hardware-specific testing. If the workflow is not
visible in Actions, register it on the default branch before dispatching it
from a development branch.
