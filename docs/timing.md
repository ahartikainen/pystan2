# Timing and reproducible performance measurements

## Choose a measurement scope first

All elapsed times are seconds. Python measures elapsed time using the monotonic `time.perf_counter_ns()` clock. Do not subtract UTC timestamps for benchmarking. See [Python clocks](https://docs.python.org/3/library/time.html). Process CPU seconds, elapsed wall seconds and summed per-chain elapsed seconds measure different things.

| Level | What is measured | Intended use |
| --- | --- | --- |
| `timing="off"` | No new facade clocks or automatic profiling | Compare overhead or omit timing |
| `timing="basic"` (default) | Coarse elapsed time at API boundaries | Ordinary inference, compilation, binding, durable jobs |
| `timing="detailed"` | Named facade/service phases, native sampling profile and optional per-draw clocks | Diagnose performance, not default throughput |
| `pystan.measure(...)` | Explicit whole-operation wall time; optional process CPU time | Any interface, numerical batch, file I/O, external sampler |

The default does not read a new clock at every gradient, leapfrog step or draw. It does not enable profiling, history, callbacks or extra draw buffers. Timing reports are observational, not inputs to adaptation. An existing native compiler may still record its own build timings even with facade timing disabled. No model recompilation is required just to change timing level with the current runtime: the native sampling profiler and draw clocks are runtime options. Lazy derivative and service builds can still occur on first use. Adding new C++ probes or editing Stan source does require the relevant rebuild.

## Compilation, binding and inference

```python
import pystan

with pystan.measure("compile") as compile_time:
    model = pystan.compile_model(
        file="examples/models/normal.stan", services="lazy", timing="detailed"
    )
with pystan.measure("bind") as binding_time:
    posterior = model.bind({"N": 3, "y": [1.0, 2.0, 3.0]}, timing="detailed")
fit = posterior.sample(chains=4, warmup=500, draws=1000, seed=42, timing="detailed")
print(compile_time.to_dict(), model.timing, model.build_info)
print(binding_time.to_dict(), posterior.timing)
print(fit.timing)
```

The facade report includes `operation`, `level`, `wall_seconds`, `status`, `clock`, and detailed `phases` where available. Compile/build reports may include existing compiler task information separately in `build_info`. A report's outer elapsed window is not necessarily identical to the sum of named phases; validation before the facade timer and final reporting can be outside that scope. To measure exactly the caller-visible complete call, wrap it in `measure`. Cached builds and cold builds must be reported separately. Lazy compilation can appear inside the first service call; use a dry run to isolate steady-state inference.

All ordinary inference methods support the timing levels. Detailed single-service timing (optimization, ADVI, Pathfinder, Laplace) records input and initialization, service loading/build, metadata and buffers, callback setup, native execution/publication and finalization where instrumented. Nested optimizer and Laplace work are separate service entries. Generated quantities record native context preparation, input points/seeds, native batch and result finalization. These are elapsed intervals including Python overhead and waiting, not per-iteration native CPU profiles. No clocks are automatically inserted inside every ELBO, line search or AD evaluation.

## NUTS and HMC: native timings and draw prefixes

```python
fit = posterior.sample(
    chains=4, warmup=500, draws=1000, seed=42, parallel_chains=2, timing="detailed"
)
print(fit.sampling_profile)
t = fit.draw_timing
print(t.elapsed_per_chain[:, -1])
print(t.chain_seconds[-1], t.wall_seconds[-1], t.warmup_inclusive_seconds[-1])
```

Detailed sampling defaults to `profile=True` and `draw_timing=True`. Set either option explicitly to false to measure only the remaining parts, or opt into one with basic timing. The native profile describes per-chain setup, warmup, sampling, output and available model-evaluation subscopes/counters; consult its actual fields and the [sampling reference](reference.md). The optional `DrawTiming.completed` array is recorded when the chain publishes each retained draw, not estimated by polling or interpolating final time. Its dimensions are `(chain, draw)`. `elapsed_per_chain` excludes each chain's warmup, `chain_seconds` sums those elapsed intervals, `wall_seconds` measures from the earliest sampling start until every chain reaches the matched prefix, and `warmup_inclusive_seconds` starts at the earliest first transition. With sequential chains the wall curve includes scheduling and other chains' later warmup. Summed chain times are not CPU seconds. Never sum overlapping parallel phases and label them wall time.

Detailed probes add overhead, especially for cheap models. Compare identical seed/init, chains, threads, cache state and settings with/without instrumentation. No bitwise equivalence across platforms or different runtime scheduling is promised. Scalar timing metadata and available sampling profile survive result archive round-trips; per-draw clock arrays are live instrumentation and should be exported separately if needed:

```python
import numpy as np

np.savez(
    "draw-times.npz",
    completed=t.completed,
    first_transition=t.first_transition,
    sampling_start=t.sampling_start,
)
```

Stan source-level `profile("name") { ... }` scopes are a different profiler, with forward/reverse AD timing support in CmdStan. Our existing native sampling model probes do not expose arbitrary Stan source profile maps. For those measurements, use a supported CmdStan profiler and rebuild the modified source; see [CmdStanR profiling](https://mc-stan.org/cmdstanr/articles/profiling.html). CmdStanR's [`$time()`](https://mc-stan.org/cmdstanr/reference/fit-method-time.html) also distinguishes total wall time and chain time. Its Laplace time does not include separately run optimization; our full-call time includes automatic mode search when requested.

## Background and durable execution

```python
with pystan.measure("submit-and-collect") as total:
    run = posterior.sample(chains=2, draws=500, background=True, timing="basic")
    fit = run.result()
print(total.to_dict(), run.timing, fit.timing)
```

Timing a background submission alone measures submission, not inference. Wait/collect inside the measurement scope to measure completion. A failed or cancelled background run has a status and elapsed time on the handle. Durable runs report open/restore time, accumulated completed job wall time, a bounded list of recent jobs and active elapsed time. Detailed jobs additionally retain the last 32 committed-event intervals and total `commits_seen`. These intervals include native work, scheduling, journal writes and preceding callback work; they are not isolated leapfrog or evaluation times. These include journal writes, callback work and waits, exclude idle intervals between jobs and do not reconstruct times from earlier process lifetimes. `run.result().timing` measures result materialization after waiting, not the whole journal's sampling time. Use explicit scopes for checkpoint export, verification, recovery and reading histories.

```python
with posterior.checkpoint_run(
    "timed-journal", method="sample", chains=2, warmup=200, seed=42
) as run:
    with pystan.measure("warmup-and-commit") as warmup_time:
        run.warmup()
    with pystan.measure("sample-and-commit") as draw_time:
        run.advance(500, block_size=50)
    with pystan.measure("collect") as result_time:
        fit = run.result()
    print(run.timing, warmup_time.to_dict(), draw_time.to_dict(), result_time.to_dict())
```

## Numerical functions, external samplers and storage

Use explicit scopes rather than timing every evaluation automatically. This works with the modern, compatibility and external sampler interfaces without wrapping the gradient hot loop.

```python
import numpy as np

f = posterior.log_density
q = np.zeros(posterior.num_unconstrained_parameters)
X = np.tile(q, (4096, 1))
f.value_and_gradient(q)  # prime lazy builds and native context
f.batch(X[:16], method="value_and_gradient", batch_workers=2)  # prime workers
with pystan.measure("gradient batch", cpu=True) as batch_time:
    values, gradients = f.batch(X, method="value_and_gradient", batch_workers=2)
print(len(X) / batch_time.wall_seconds, batch_time.to_dict())
```

Time generator consumption, not creation. If materializing results or summing values is part of the workload, include it and label the scope. Prime standalone derivative kernels with `f.prepare(...)` before steady-state timing; report first-call time separately.

```python
with pystan.measure("stream") as stream_time:
    rows = 0
    for chunk in f.iter_batch(X, method="gradient", chunk_rows=256):
        rows += chunk.stop - chunk.start
with pystan.measure("save") as save_time:
    fit.save("timed-fit.zip")
with pystan.measure("load") as load_time:
    loaded = pystan.load_result("timed-fit.zip")
```

Process CPU timing is optional, process-wide and excludes child compiler/CLI subprocess CPU usage. It can include other Python/native worker activity in the same process, and exceed wall time. It is not GPU device time. Use appropriate accelerator and system profilers when kernel-level measurements are required. `Measurement` is single-use, exposes failure status on exception, and does not swallow exceptions.

## Compare samplers fairly

For one parameter and matched prefix of `n` retained draws in each of `C` chains, `ESS/n_total = ESS / (C*n)`. Use wall-time prefixes for end-user throughput or label summed chain elapsed time explicitly. Compute ESS and other diagnostics outside the measured sampler window. Do not count warmup as posterior draws or discard rejected positions. Tail ESS and bulk ESS assess different aspects of accuracy. Report time including warmup and end-to-end time separately; ESS/s on divergent or nonconverged chains is not sufficient evidence of accuracy.

Use the same model/data/reference hashes, initial positions, hardware and thread budget, and repeat paired comparisons in randomized order on the same runner. Report compiler, Stan, Python, BLAS/thread settings, cache state and profiling level. Record all individual repetitions and robust summaries rather than selecting the fastest run. Use [PosteriorDB](posteriordb.md) for reference comparisons and the [existing benchmark](posteriordb-benchmark.md) for paired ESS curves. To isolate overhead, compare the ordinary basic/off runs and the detailed diagnostic run on identical workloads; do not subtract unrelated timing windows to estimate a native kernel cost.
