# Live progress, diagnostics and inner records

Observability is separate from the inference algorithm. The usual synchronous
call does not allocate new telemetry buffers or collect extra native traces.
Use `progress` for a display, `telemetry` for live data, and `timing` for
measurement. Durable journals and ordinary background runs use the same display
names but do not use the same inference engine.

## Progress bars

```python
fit = posterior.sample(chains=4, warmup=1000, draws=2000, progress="tqdm")
```

`True`/`"auto"` selects a suitable display, `"console"` uses terminal tqdm,
`"notebook"` uses notebook tqdm, `"rich"` uses Rich, `"rich-notebook"` uses a
notebook HTML display and `"rich-widget"` uses Rich's notebook renderer.
`"html"`, `"plain"`, `"logging"`, `False` and a callable are also supported.
Install the optional extras `pystan[progress]`, `pystan[rich]` or
`pystan[notebook]` as appropriate. These names also work for durable jobs.

Callbacks receive `ProgressEvent` values. A progress count is a completed
transition count for ordinary sampling; other methods may count published rows
rather than optimization iterations. Unknown totals stay unknown. A callback
is executed on the inference coordinator or checkpoint worker, so keep it
short and never wait for the same run in the callback. Background and durable
visual displays coalesce repeated same-phase updates within 0.25 seconds per
task; phase changes and final pending events are rendered. Callbacks are not
coalesced by the display. The ordinary sampler's own `refresh` option still
controls the iteration interval for publishing progress.

```python
def observe(event):
    print(event.run_id, event.phase, event.completed, event.total, event.metrics)


fit = posterior.sample(progress=observe, refresh=50)
```

## Choose the telemetry level

| Level | Ordinary background inference | Durable inference |
| --- | --- | --- |
| `basic` (default) | Latest progress per task; existing explicitly requested histories remain available | Progress and existing committed diagnostics |
| `detailed` | Recent published draws, method history, and observed progress rates | Recent committed diagnostics, explicitly captured native events, and observed progress rates |
| `trace` | Supported native optimization, ADVI and Pathfinder records, plus detailed telemetry | Request bounded native evaluation traces at each committed block |

Ordinary detailed/trace telemetry requires `background=True` so there is a
live handle to inspect. Ordinary NUTS/HMC and Laplace do not expose all native
inner operations; requesting `trace` for those services raises an error rather
than inventing information. Use the explicit sampler engine for leapfrog and
NUTS tree events. Laplace detailed mode does not implicitly retain a potentially
large Hessian; request `save_history=True` if needed. The mode optimization has
its own `mode:*` phase when Laplace finds the mode internally.

```python
import pystan

config = pystan.TelemetryConfig("detailed", max_bytes=8 * 1024**2, max_batches=128)
run = posterior.sample(
    chains=4,
    warmup=1000,
    draws=2000,
    background=True,
    progress="rich",
    telemetry=config,
    refresh=25,
)
print(run.progress)
snapshot = run.telemetry
print(snapshot.task_rates)
print(snapshot.retained_bytes, snapshot.dropped_records)
fit = run.result()
```

The `task_rates` are based on wall time **between Python-observed progress
publications**, not exact native chain times. Rates reset at phase changes;
`None` means no rate was measured. Polling, scheduler and publication delays
are included. A count per second is not always draws per second. Use
`timing="detailed"` and the completed result's native `draw_timing` for actual
MCMC draw completion timestamps; see [timing](timing.md).

The live buffer has a shared FIFO array-payload budget and batch-count budget.
Oversized batches with explicit row offsets are cropped to a recent tail;
other oversized batches are omitted intact. Evictions are counted. The limits
do not cap Python object overhead, caller-retained snapshots, native histories,
model memory, or the final inference result. In basic mode `run.history`
continues using its original small retention window; detailed/trace mode shares
the telemetry budget. `snapshot.draws`, `snapshot.history`, `snapshot.traces`
and `snapshot.evaluations` are separate streams with original task IDs and
available offsets, phases or generations. Read-only arrays are shared rather
than concatenated into a fit. Retention is not an unbiased sampling scheme.

## Notebook dashboard

In a running Jupyter event loop, display recent parameter and diagnostic traces
without launching another inference job:

```python
run = posterior.sample(
    chains=4,
    warmup=500,
    draws=1000,
    background=True,
    telemetry="detailed",
    save_warmup=True,
)
view = run.dashboard(columns=["mu", "lp__", "energy__", "n_leapfrog__"], refresh=0.25)
fit = await run.result_async()
view.close()
```

Use native flat column names (`beta.1`, not a NumPy slice). Default plots vary
by method. The widget polls bounded snapshots at approximately 4 Hz, with
rendering and optional journal reads off the notebook event loop. Closing the
display does not cancel inference. Stop/pause requests cooperative cancellation
for ordinary runs or pause at a durable commit boundary. Durable dashboards
remain open across multiple jobs, so close them explicitly. A terminal caller
can inspect the same data without notebook dependencies; `LiveDashboard.html()`
returns an HTML snapshot. Do not call a blocking `result()` on the notebook
loop if you want live widget refreshes; use `await run.result_async()`.

## Partial results and export

```python
snapshot = run.telemetry
for batch in snapshot.draws:
    print(batch.chain_id, batch.start, batch.stop, batch.columns, batch.values.shape)

recent = snapshot.tail("mu", max_points=100)
arrays = snapshot.to_numpy()
tree = snapshot.to_datatree()  # optional xarray
snapshot.save("observations.npz")
```

`run.partial_draws` is an alias for the recent published draw batches. Warmup
rows are identified by `warmup_rows`; `tail` excludes them by default. It does
not require rectangular chains or invent missing draws. Native histories use
iteration coordinates where available. Multi-path Pathfinder histories and
traces can be grouped by the recorded path ID. Raw proposals remain proposals;
resampled approximation draws are not regrouped into MCMC chains.

The NPZ file stores numeric arrays with JSON metadata (load using
`np.load(..., allow_pickle=False)`). DataTree groups are per batch, not a
posterior group for ArviZ. Neither export is an inference result or a checkpoint.
For complete inference use `run.result()`, existing result storage, or the
committed journal. Do not compute convergence diagnostics on an evicted tail.

## Native inner records

```python
run = posterior.optimize(background=True, telemetry="trace", seed=42)
view = run.dashboard(columns=["lp", "alpha"])
fit = await run.result_async()
view.close()
print(fit.trace_columns, fit.trace_seen, fit.trace_truncated)
print(fit.trace_array)
```

Ordinary optimization captures actual line-search or Newton evaluations and
can cap their number with `native_trace_limit` (or `max_evaluations`). ADVI
captures variational state records; the facade chooses a stride from the
iteration budget and `native_trace_limit` unless `state_stride` is supplied.
Initial/final states can add records beyond the target. Full-rank states may be
large. Pathfinder captures complete approximation histories for each path,
including ELBO, best approximation and evaluation counts. Its native capture
is bounded by the native iteration/path budget, not the live FIFO limit; use
`save_matrices` only if you need the native factors. Native capture can consume
substantial memory; use existing disk-backed `evaluation_path`, `state_path`
or `approximation_path` options when appropriate.

`fit.trace_seen` and `fit.trace_truncated` describe native capture rather than
live-buffer eviction. Trace records are observations, not optimization or
sampler state suitable for restart. No additional density or gradient
calculations are performed merely to populate these records.

## Durable sampling and fine-grained stepping

```python
with posterior.checkpoint_run(
    "trace-journal",
    method="sample",
    chains=2,
    warmup=100,
    seed=42,
    progress="tqdm",
    telemetry=pystan.TelemetryConfig("trace", native_trace_limit=64),
) as run:
    run.warmup(block_size=20)
    run.advance(20, block_size=5, background=True)
    run.wait()
    snapshot = run.telemetry
    for batch in snapshot.evaluations:
        print(batch.phase, batch.seen, batch.truncated)
    for batch in run.iter_draws(phase="posterior"):
        print(batch.chain_id, batch.start, batch.stop)
    fit = run.result()
```

The durable trace level supplies a per-task/per-block `native_trace_limit`
unless an explicit limit or `trace_steps=True` is supplied. Native evaluation
batches distinguish leapfrog steps, NUTS subtrees/criteria/expansions,
step-size probes, optimizer evaluations, ADVI Monte Carlo and ELBO events,
and Pathfinder density/candidate events. Availability depends on engine and
phase. `iter_evaluations()` streams all recorded committed events, independent
of the recent telemetry buffer. The journal's full diagnostic stream is
`iter_history()`. `iter_draws(phase="posterior")` or `phase="warmup"` streams
complete sampling blocks with phase-local offsets and without waiting for the
active job to finish. The snapshot includes only committed blocks present when
iteration begins. `posterior_tail(column, max_points=250)` reads a bounded
scalar tail directly from disk. A durable sampling dashboard refreshes journal
tails when a new generation commits.

Use `leapfrog_block_size` and `evaluation_block_size` for smaller committed
substeps where supported, as described in [execution](execution.md). Enabling
trace alone does not force a checkpoint at every leapfrog. Intermediate states
are never reported as posterior draws. Resume with
`posterior.resume(directory, telemetry="trace", progress="rich")` to continue
recording; telemetry display settings are not part of the mathematical state.

## Generated quantities

```python
run = posterior.generate_quantities(fit, seed=42, chunk_rows=256, background=True, progress="tqdm")
quantities = run.result()
```

The optional chunk size enables progress and cooperative cancellation between
native blocks. The default uses the original single native batch. The same
chain/row seeds and output shapes are retained, but callbacks with side effects
may observe a different evaluation order when chunking. This is not a durable
checkpoint mechanism, and an individual block is not interruptible.

## Performance and limitations

Timing and telemetry are independent. Default synchronous inference does not
activate the new telemetry buffers, observer clock or additional trace capture.
Detailed background telemetry copies published rows; traced native records
and durable I/O may increase time and memory considerably. To measure this
on a particular model, use `python -m benchmarks.observability_overhead` from
the checkout (see `--help`). Use the same binary, data, seeds and thread budget;
compare repeated measurements and check numerical equality. Turn visual
rendering off for computation-only benchmarks.

Stan source-level `profile("name")` blocks are a separate mechanism from
PyStan's existing service profiling. Their counters include mutable per-thread
forward/reverse AD measurements. A safe, scoped PyStan export of those counters
is not provided by this update; reading them concurrently with native writes
would be unsafe. Ordinary NUTS tree internals, Laplace factorization internals,
experimental RMHMC telemetry, and exact individual Pathfinder wall times also
need dedicated instrumentation. Existing hooks can be enabled without model
recompilation; adding new native probes requires rebuilding the affected code.
