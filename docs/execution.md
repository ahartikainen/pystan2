# Execution, partial runs and checkpoints

## Observe a running ordinary service

```python
with posterior.sample(
    chains=4, draws=1000, seed=42, background=True, progress=True, save_history=True
) as run:
    print(run.status, run.progress, run.timing)
    for batch in run.history:
        print(batch.columns, batch.values.shape)
    fit = run.result()
```

`run.wait()` returns the handle, `run.result()` the fit. In an async context use `await run` to wait or `await run.result_async()` to collect. A timeout does not cancel native work. `cancel()` is cooperative; closing joins the worker. Compilation and native generated-quantity batches have limited cancellation boundaries. A progress callback must not wait on, close or advance its own run. `progress` holds the most recent event per task; `history` is bounded live observations, not the entire execution trace. Saved history is in the result. `RunHistoryBatch.to_xarray()` labels the recorded columns.

Ordinary runs cannot become exactly resumable by saving the fit. Decide before starting whether to use the stateful engine.

## A durable sampling run

```python
with posterior.checkpoint_run(
    "journal", method="sample", chains=2, warmup=200, seed=42, timing="detailed"
) as run:
    run.warmup(100, block_size=20)
    print(run.committed, run.state, run.timing)
    directory = run.checkpoint()

# Restart Python if necessary; reconstruct the same model and bind the same data.
with posterior.resume(directory) as run:
    run.warmup()
    run.advance(100, block_size=20)
    partial_fit = run.result()  # committed posterior draws, not a final convergence claim
    run.advance(900, block_size=50, background=True)
    run.wait()
    fit = run.result()
    print(run.verify(), run.timing)
```

Every block is committed to a single-writer journal. `cancel()` requests a pause at a commit boundary, not a roll back of committed draws. A crash or error may require `recover()` after verifying storage. Keep the directory, not just the exported state. `checkpoint()` returns the journal directory; `export_state(path)` writes only the latest native state and is not accepted by modern `resume`. Matching source, data and compatible native builds are required; cross-platform bitwise reproducibility is not guaranteed. Journal timing describes this handle's jobs, not previous process lifetimes.

## Stateful optimization, variational and Pathfinder

```python
with posterior.checkpoint_run("optimizer-journal", method="optimize", seed=42) as run:
    run.advance(20)
    point = run.result()
```

The durable interface also supports the existing explicit ADVI and Pathfinder engines. Use `adapt()` for a separate adaptation phase when applicable; `advance(count)` counts algorithm updates, not posterior samples, except in sampling. Approximation `result(draws=..., seed=...)` constructs a result from committed state. Converged optimizers can finish before the requested update count. Laplace, fixed-parameter simulation and generated quantities have no durable stateful engine. Experimental RMHMC has its own continuation interface. See [stateful workflows](workflows.md) for exact supported algorithms and arguments.

## Inspect inner results without confusing them with draws

```python
with posterior.checkpoint_run(
    "trace-journal", method="sample", chains=1, warmup=100, seed=42
) as run:
    run.warmup(block_size=10, leapfrog_block_size=4, native_trace_limit=64)
    run.advance(10, leapfrog_block_size=4, native_trace_limit=64)
    for block in run.iter_history():
        print(block.phase, block.generation, block.values.shape)
    for trace in run.iter_evaluations():
        print(trace.columns, trace.values.shape)
```

A native trace is bounded recorded evaluation events; it may omit events after the limit. Leapfrog states and line-search probes are not posterior samples. Block commits can include zero completed draws. Trace collection and frequent commits add substantial allocation and I/O; leave disabled for throughput measurements. `evaluation_block_size` supports eligible optimization/ADVI/Pathfinder evaluation boundaries; `leapfrog_block_size` supports explicit sampling. For manual inner stepping, use the lower-level `model.native_model.checkpoint_run(...)` methods `advance_leapfrogs`, `advance_stepsize_evaluations` and `advance_evaluations` only when the corresponding engine/phase allows them. See the [inner-step reference](workflows.md) and [API index](api-index.md) for exact signatures and phase constraints.

## Partial results without exact continuation

The compatibility `InferenceSession`, `BatchJournal`, `read_partial`, `read_batches`, `open_history`, notebook helpers and independent restarts expose existing streamed outputs. They are useful for postmortem analysis, not a way to turn an arbitrary service into a native state checkpoint. Use the [original interactive workflows](workflows.md) for journal verification, retention, recovery, notebook examples, histories, stateful substeps and tuning transfer. See [compatibility guide](compatibility-guide.md) for imports.

See [live progress and diagnostics](observability.md) for telemetry levels, the
notebook dashboard, partial draw snapshots and native event export.
