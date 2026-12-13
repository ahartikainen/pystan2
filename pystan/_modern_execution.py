"""Modern execution handles over native services and transactional journals.

Ordinary runs are cooperatively cancellable, not resumable. Durable runs use
explicit stateful engines from their first transition; no algorithm is silently
substituted when a checkpoint is requested.
"""

import asyncio
from collections import deque
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import RLock, Thread, current_thread

import numpy as np

from ._cancel import CancellationToken, InferenceCancelled
from ._checkpoint import canonical_json
from ._modern_results import _wrap_result
from ._progress import ProgressReporter
from ._telemetry import _config, _TelemetryBuffer
from ._timing import _attach_timing, _Timer


@dataclass(frozen=True, eq=False)
class RunHistoryBatch:
    """One read-only batch of observed diagnostics from an inference task.

    Offsets index retained records, not necessarily iterations. Durable runs
    instead identify each block by generation and phase. Iteration numbers,
    when available, are taken from the native diagnostic columns.
    """

    task_id: int
    method: str
    columns: tuple[str, ...]
    values: np.ndarray
    start: int | None = None
    stop: int | None = None
    generation: int | None = None
    phase: str | None = None
    resolution: str | None = None

    def to_xarray(self):
        import xarray as xr

        attrs = {
            k: v for k, v in vars(self).items() if k not in {"columns", "values"} and v is not None
        }
        return xr.DataArray(
            self.values,
            dims=("record", "column"),
            coords={"column": list(self.columns)},
            attrs=attrs,
            name="history",
        )


def _history_batch(batch):
    if isinstance(batch, RunHistoryBatch):
        return batch
    if hasattr(batch, "generation"):
        return RunHistoryBatch(
            batch.task_id,
            batch.method,
            batch.columns,
            batch.values,
            generation=batch.generation,
            phase=batch.phase,
            resolution=batch.resolution,
        )
    return RunHistoryBatch(
        batch.run_id,
        batch.method,
        batch.columns,
        batch.values,
        start=batch.start,
        stop=batch.stop,
        resolution="record",
    )


class _LiveObservations:
    def __init__(self, telemetry="basic"):
        self._lock = RLock()
        self._telemetry_config = _config(telemetry)
        self._telemetry = _TelemetryBuffer(self._telemetry_config)
        self._progress = {}
        # Bounded live history, not a second complete copy of inference output.
        self._history = deque(maxlen=32)

    @property
    def progress(self):
        """Latest progress event for each task, in task ID order."""
        with self._lock:
            return tuple(deepcopy(self._progress[k]) for k in sorted(self._progress))

    @property
    def history(self):
        """Recent immutable history batches (at most 32); detailed runs share the telemetry budget."""
        with self._lock:
            if self._telemetry_config.level != "basic":
                return tuple(
                    batch for category, batch in self._telemetry.records if category == "history"
                )[-32:]
            return tuple(self._history)

    @property
    def telemetry(self):
        """Bounded recent observations; not a complete inference result."""
        with self._lock:
            return self._telemetry.snapshot(self.progress)

    @property
    def partial_draws(self):
        """Recent published draw batches, including their original row offsets."""
        return self.telemetry.draws

    def dashboard(self, *, columns=None, refresh=0.25, max_points=250):
        """Display an optional notebook dashboard on the caller's asyncio loop."""
        from ._live_dashboard import LiveDashboard

        return LiveDashboard(self, columns=columns, refresh=refresh, max_points=max_points).show()

    def _observe_batch(self, category, batch):
        with self._lock:
            self._telemetry.add(category, batch)

    def _observe(self, event):
        with self._lock:
            self._progress[event.run_id] = deepcopy(event)
            self._telemetry.observe(event)

    def _observe_history(self, batch):
        # Backend supplies detached read-only rows. Keep only the recent tail,
        # bounded by both number of batches and bytes (one row may be larger).
        with self._lock:
            batch = _history_batch(batch)
            if self._telemetry_config.level != "basic":
                self._telemetry.add("history", batch)
                return
            self._history.append(batch)
            while (
                len(self._history) > 1 and sum(b.values.nbytes for b in self._history) > 8 * 1024**2
            ):
                self._history.popleft()


class InferenceRun(_LiveObservations):
    """One ordinary background inference call.

    ``result()`` waits and re-raises the original error. ``cancel()`` requests
    cooperative interruption; it cannot force-kill native code. Awaiting a run
    does not cancel the underlying work if the asyncio waiter is cancelled.
    """

    def __init__(self, method, operation, *, token=None, timing="basic", telemetry="basic"):
        super().__init__(telemetry)
        self.method = method
        self._token = token if token is not None else CancellationToken()
        if not isinstance(self._token, CancellationToken):
            raise TypeError("cancel_token must be a CancellationToken")
        self._future = Future()
        self._timer = _Timer(method, timing)
        self._timing = None
        self._thread = Thread(target=self._work, args=(operation,), name=f"pystan-{method}")
        self._thread.start()

    def _work(self, operation):
        if not self._future.set_running_or_notify_cancel():
            return
        try:
            self._token.check()
            result = operation(self)
        except BaseException as exc:
            self._timing = self._timer.report(
                status="cancelled" if isinstance(exc, InferenceCancelled) else "failed"
            )
            self._future.set_exception(exc)
        else:
            self._timing = self._timer.report()
            self._future.set_result(result)

    @property
    def timing(self):
        """Elapsed background lifetime, including waiting and progress callbacks."""
        return (
            deepcopy(self._timing)
            if self._timing is not None
            else self._timer.report(status="running")
        )

    @property
    def status(self):
        if not self._future.done():
            return (
                "cancelling"
                if self._token.requested
                else ("running" if self._future.running() else "pending")
            )
        if self._future.cancelled() or isinstance(self._future.exception(), InferenceCancelled):
            return "cancelled"
        return "failed" if self._future.exception() is not None else "completed"

    @property
    def done(self):
        return self._future.done()

    def cancel(self):
        if self.done:
            return False
        self._token.request()
        return True

    def result(self, timeout=None):
        if current_thread() is self._thread and not self.done:
            raise RuntimeError("Cannot wait for a run from its own callback")
        return self._future.result(timeout=timeout)

    def wait(self, timeout=None):
        self.result(timeout=timeout)
        return self

    async def _await_result(self, timeout=None):
        return await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(self._future)), timeout)

    async def wait_async(self, timeout=None):
        await self._await_result(timeout)
        return self

    async def result_async(self, timeout=None):
        return await self._await_result(timeout)

    def __await__(self):
        return self.wait_async().__await__()

    def checkpoint(self):
        raise RuntimeError(
            "Ordinary inference cannot be checkpointed; use posterior.checkpoint_run()"
        )

    def close(self):
        if current_thread() is self._thread:
            raise RuntimeError("Cannot close a run from its own callback")
        self.cancel()
        self._thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def start_service(method, call, options, *, timing="basic", telemetry="basic"):
    """Reuse the existing progress callbacks, cancellation and result wrappers."""
    config = _config(telemetry)
    detailed = config.level != "basic"
    options = dict(options)
    if config.level == "trace" and method not in {"optimize", "variational", "pathfinder"}:
        raise ValueError(
            "Native trace telemetry is available for optimize, variational and pathfinder; use a checkpoint run for sampling traces"
        )
    if config.level == "trace" and method == "optimize":
        options.setdefault("max_evaluations", config.native_trace_limit)
    if config.level == "trace" and method == "variational":
        options.setdefault(
            "state_stride",
            max(1, (options["iter"] + config.native_trace_limit - 1) // config.native_trace_limit),
        )
    token = options.pop("cancel_token", None)
    progress = options.pop("progress", False)
    history = options.get("on_history")
    draw_callback = options.get("on_draws")
    trace_callback = options.get("on_trace")
    sampling_history = method == "sample" and (
        options.pop("_live_sample_history", False) or detailed
    )
    # Avoid leaking a facade-only option on non-sampling services.
    options.pop("_live_sample_history", None)
    capture_draws = detailed and method in {"sample", "variational", "pathfinder", "laplace_sample"}
    # No extra full history capture by default: native optimize/Laplace only
    # record it if requested; ADVI/Pathfinder retain their existing defaults.
    capture_history = method in {"optimize", "variational", "pathfinder", "laplace_sample"} and (
        (detailed and method != "laplace_sample")
        or options.get("save_history", method == "variational")
        or history is not None
        or options.get("history_path") is not None
    )

    def operation(run):
        opts = dict(options, cancel_token=run._token)
        ids = [1]
        total = None
        if method == "sample":
            from .model import _chain_ids

            ids = _chain_ids(opts["chains"], opts.get("chain_ids"))
            total = opts["iter_warmup"] + opts["iter_sampling"]
        reporter = ProgressReporter(progress, ids, total, method=method, min_interval=0.25)

        def observe(event):
            run._observe(event)
            reporter.update(event)

        def observe_history(batch):
            run._observe_history(batch)
            if history is not None:
                history(batch)

        def observe_trace(batch):
            run._observe_batch("traces", _history_batch(batch))
            if trace_callback is not None:
                trace_callback(batch)

        def observe_draws(batch):
            if capture_draws:
                run._observe_batch("draws", batch)
            if not sampling_history:
                if draw_callback is not None:
                    draw_callback(batch)
                return
            # Native sampling publishes its diagnostics before parameter columns.
            from .fit import FIXED_COLUMNS, NUTS_COLUMNS, STATIC_COLUMNS

            columns = (
                FIXED_COLUMNS
                if batch.method == "fixed_param"
                else STATIC_COLUMNS
                if "int_time__" in batch.columns
                else NUTS_COLUMNS
            )
            if batch.columns[: len(columns)] != columns:
                raise RuntimeError("Unexpected native sampling diagnostics")
            # Split saved warmup from posterior at a possibly shared batch boundary.
            for phase, lo, hi in (
                ("warmup", batch.start, min(batch.stop, batch.warmup_rows)),
                ("posterior", max(batch.start, batch.warmup_rows), batch.stop),
            ):
                if lo < hi:
                    values = batch.values[
                        lo - batch.start : hi - batch.start, : len(columns)
                    ].copy()
                    values.setflags(write=False)
                    run._observe_history(
                        RunHistoryBatch(
                            batch.chain_id,
                            batch.method,
                            columns,
                            values,
                            start=lo,
                            stop=hi,
                            phase=phase,
                            resolution="draw",
                        )
                    )
            if draw_callback is not None:
                draw_callback(batch)

        opts["progress"] = observe
        if sampling_history or capture_draws:
            opts["on_draws"] = observe_draws
        if config.level == "trace" or trace_callback is not None:
            if method in {"optimize", "variational", "pathfinder"}:
                opts["on_trace"] = observe_trace
        if capture_history:
            opts["on_history"] = observe_history
        try:
            return call(opts)
        finally:
            reporter.close()

    return InferenceRun(
        method.removesuffix("_sample"), operation, token=token, timing=timing, telemetry=config
    )


class ResumableRun(_LiveObservations):
    """A durable explicit inference session with a single journal writer.

    The same handle survives multiple warmup/adapt/advance jobs. Each operation
    can run synchronously or in the background. Cancellation pauses at a
    committed boundary, and result() collects only committed output.
    """

    def __init__(self, journal, posterior, *, progress=False, timing="basic", telemetry="basic"):
        super().__init__(telemetry)
        self._journal = journal
        self._posterior = posterior
        self._future = None
        self._job_lock = RLock()
        self._timing_level = timing
        self._open_timing = None
        self._job_timings = deque(maxlen=32)
        self._job_timer = None
        self._jobs_timed = 0
        self._job_seconds = 0.0
        self._progress_callback = progress
        self._reporter = None
        _validate_checkpoint_progress(progress)
        self.method = {
            "sampler": "sample",
            "sampler_collection": "sample",
            "optimizer": "optimize",
            "variational": "variational",
            "pathfinder": "pathfinder",
            "pathfinder_collection": "pathfinder",
        }[journal.kind]
        # These are already validated by the native checkpoint reader. Check
        # the caller's binding too: native restore takes data from the archive.
        metadata = journal._session.metadata
        members = metadata.get("members", [metadata])
        expected = canonical_json(posterior.data)
        if not all(canonical_json(member["data"]) == expected for member in members):
            raise ValueError("Checkpoint data do not match the bound model")

    @property
    def status(self):
        return self._journal.status.lifecycle

    @property
    def done(self):
        return self._future is None or self._future.done()

    @property
    def state(self):
        """Detached algorithm state at the last committed boundary."""
        return self._journal.state

    @property
    def directory(self):
        return self._journal.directory

    @property
    def committed(self):
        return self._journal.status

    def _on_commit(self, event):
        if self._timing_level == "detailed":
            # Publication is outside the native journal lock. The submission
            # lock ensures the timer is installed even for very short jobs.
            with self._job_lock:
                if self._job_timer is not None:
                    self._job_timer.observe_commit(event)
        for trace in event.traces:
            self._observe_history(trace)
        if self._telemetry_config.level != "basic":
            for trace in event.evaluations:
                self._observe_batch("evaluations", trace)
        for task in event.tasks:
            self._observe(task)
            if self._reporter is not None:
                self._reporter.update(task)

    @property
    def timing(self):
        """Current handle only: open/restore, completed jobs, and active elapsed time.

        Idle time between jobs and times from an earlier process are not included.
        Job times include journal I/O and callbacks, not just native computation.
        """
        if self._timing_level == "off":
            return None
        with self._job_lock:
            if self._future is not None and self._future.done():
                self._finish_job_timing(self._future, self._job_timer)
            return {
                "level": self._timing_level,
                "open": deepcopy(self._open_timing),
                "jobs_completed": self._jobs_timed,
                "job_wall_seconds": self._job_seconds,
                "recent_jobs": deepcopy(list(self._job_timings)),
                "active": self._job_timer.report(status="running") if self._job_timer else None,
            }

    def _close_job_reporter(self, future):
        with self._job_lock:
            if future is self._future:
                self._close_reporter()

    def _close_reporter(self):
        if self._reporter is not None:
            self._reporter.close()
            self._reporter = None

    def iter_draws(self, *, phase="posterior"):
        """Stream complete committed sampling blocks, without waiting for the job.

        Offsets are relative to the selected phase; no uncommitted trajectory
        positions or full in-memory fit is manufactured. Each block contains
        one DrawBatch per chain. Only sampler journals have draw blocks.
        """
        from ._progress import DrawBatch

        if phase not in {"posterior", "warmup"}:
            raise ValueError("phase must be posterior or warmup")
        records = self._journal._sampling_records()
        offset = 0
        shared_cache = {}
        warmup = (
            sum(r["rows"] for r in records if r["phase"] == "warmup") if phase == "warmup" else 0
        )
        for record in records:
            if record["phase"] != phase:
                continue
            manifest, raw = self._journal._read_draw_fit(record, shared_cache=shared_cache)
            columns = (*manifest["layout"]["diagnostics"], *manifest["layout"]["flat"])
            count = record["rows"]
            for i, chain in enumerate(manifest["chain_ids"]):
                values = raw[:, i, :].copy()
                values.setflags(write=False)
                yield DrawBatch(chain, offset, offset + count, warmup, columns, values, "sample")
            offset += count

    def posterior_tail(self, column, max_points=250):
        """Read recent committed posterior rows directly from the journal."""
        return self._journal.posterior_tail(column, max_points)

    def _finish_job_timing(self, future, timer):
        with self._job_lock:
            if timer is None or timer is not self._job_timer:
                return
            status = (
                "cancelled"
                if future.cancelled()
                else "failed"
                if future.exception()
                else "completed"
            )
            report = timer.report(status=status)
            if report is not None:
                self._job_timings.append(report)
                self._job_seconds += report["wall_seconds"]
                self._jobs_timed += 1
            self._job_timer = None

    def _submit(self, phase, count, *, background, block_size, **options):
        if type(background) is not bool:
            raise TypeError("background must be a bool")
        if current_thread() is self._journal._thread:
            raise RuntimeError("Cannot submit a job from its own callback")
        # A previous failed Future must not be silently lost. Serialize submit
        # and future assignment, without holding the lock during callbacks.
        with self._job_lock:
            if self._future is not None:
                if not self._future.done():
                    raise RuntimeError("Checkpoint run already has an active job")
                self._future.result()
                self._finish_job_timing(self._future, self._job_timer)
            self._close_reporter()
            if self._telemetry_config.level == "trace" and not options.get("trace_steps", False):
                options.setdefault("native_trace_limit", self._telemetry_config.native_trace_limit)
            timer = _Timer(phase, self._timing_level)
            self._reporter = ProgressReporter(
                self._progress_callback, (), None, method=self.method, min_interval=0.25
            )
            try:
                self._future = self._journal.submit(
                    count,
                    phase=phase,
                    block_size=block_size,
                    on_progress=self._on_commit,
                    **options,
                )
            except BaseException:
                self._close_reporter()
                raise
            self._future.add_done_callback(self._close_job_reporter)
            if self._timing_level != "off":
                self._job_timer = timer
                self._future.add_done_callback(
                    lambda future: self._finish_job_timing(future, timer)
                )
        return self if background else self.wait()

    def advance(self, count, *, background=False, block_size=100, **options):
        """Advance by at most count draws per chain or optimizer/ascent/search updates."""
        return self._submit(
            "advance", count, background=background, block_size=block_size, **options
        )

    def warmup(self, count=None, *, background=False, block_size=100, **options):
        return self._submit(
            "warmup", count, background=background, block_size=block_size, **options
        )

    def adapt(self, count=None, *, background=False, block_size=100, **options):
        return self._submit("adapt", count, background=background, block_size=block_size, **options)

    def wait(self, timeout=None):
        if current_thread() is self._journal._thread:
            raise RuntimeError("Cannot wait for a checkpoint run from its own callback")
        with self._job_lock:
            future = self._future
        if future is not None:
            future.result(timeout=timeout)
        return self

    async def wait_async(self, timeout=None):
        if self._future is not None:
            await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(self._future)), timeout)
        return self

    async def result_async(self, timeout=None, **options):
        await self.wait_async(timeout)
        return await asyncio.to_thread(self.result, **options)

    def __await__(self):
        return self.wait_async().__await__()

    def cancel(self):
        if self._journal.status.lifecycle != "running":
            return False
        self._journal.pause()
        return True

    pause = cancel

    def checkpoint(self):
        """Return the durable journal directory used by posterior.resume()."""
        return self.directory

    def export_state(self, path):
        """Export native state only, without journal history (not a resumable journal)."""
        return self._journal.export_checkpoint(path)

    def iter_history(self, *, phase=None):
        for batch in self._journal.iter_diagnostics(phase=phase):
            yield _history_batch(batch)

    def iter_evaluations(self, *, phase=None):
        yield from self._journal.iter_evaluations(phase=phase)

    def result(self, timeout=None, **options):
        self.wait(timeout)
        timer = _Timer("checkpoint_result", self._timing_level)
        if self.method == "pathfinder":
            draws = options.pop("draws", 1000)
            proposals = options.pop("proposals_per_path", None)
            resample = options.pop("psis_resample", True)
            if self._journal.kind == "pathfinder_collection":
                if not resample and (draws is not None or proposals is None):
                    raise ValueError("Raw proposals require draws=None and proposals_per_path")
                if resample and draws is None:
                    raise ValueError("Specify draws for the posterior approximation")
                options.update(
                    draws=draws if proposals is None else proposals,
                    psis_resample=resample,
                    num_multi_draws=draws if resample else None,
                )
            else:
                if not resample or draws is None or proposals not in (None, draws):
                    raise ValueError("Single-path Pathfinder returns its proposal count")
                options["draws"] = draws
        result = _wrap_result(
            self._journal.result(
                dims=self._posterior.dims, coords=self._posterior.coords, **options
            )
        )
        return _attach_timing(result, timer)

    def verify(self):
        return self._journal.verify()

    def recover(self):
        self._journal.recover()
        self._future = None
        return self

    def close(self):
        if current_thread() is self._journal._thread:
            raise RuntimeError("Cannot close a checkpoint run from its own callback")
        self._journal.close()
        with self._job_lock:
            self._close_reporter()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _validate_checkpoint_progress(progress):
    from ._progress import validate_progress

    validate_progress(progress)


def checkpoint_run(
    posterior,
    directory,
    *,
    method,
    init,
    seed,
    threads,
    progress,
    options,
    timing="basic",
    telemetry="basic",
):
    """Translate common modern names into the explicit engine constructor."""
    timer = _Timer("checkpoint_open", timing)
    _validate_checkpoint_progress(progress)
    config = _config(telemetry)
    legacy = {
        "jacobian",
        "initials",
        "initial",
        "inits",
        "num_warmup",
        "threads_per_chain",
        "stepsize",
        "num_paths",
        "on_progress",
    }
    if legacy & options.keys():
        raise TypeError(f"Use modern argument names, not {sorted(legacy & options.keys())}")
    opts = dict(options)
    from ._modern_initialization import checkpoint_initialization

    if method == "optimize":
        adjustment = opts.get("jacobian_adjustment", False)
        if type(adjustment) is not bool:
            raise TypeError("jacobian_adjustment must be a bool")
    elif "jacobian_adjustment" in opts:
        raise TypeError("jacobian_adjustment is supported for optimization only")
    opts.update(checkpoint_initialization(posterior, method, init, seed, opts))
    if method == "optimize":
        opts["jacobian"] = opts.pop("jacobian_adjustment", False)
    if method == "sample":
        opts["threads_per_chain"] = threads
        warmup = opts.pop("warmup", None)
        opts["num_warmup"] = 1000 if warmup is None else warmup
        if "step_size" in opts:
            opts["stepsize"] = opts.pop("step_size")
    elif method in {"optimize", "variational", "pathfinder"}:
        opts["threads"] = threads
        if method == "pathfinder":
            paths = opts.pop("paths", 4)
            if paths != 1:
                method = "pathfinders"
                opts["num_paths"] = paths
    else:
        raise ValueError("Checkpointable methods: sample, optimize, variational, pathfinder")
    journal = posterior.model.native_model.checkpoint_run(
        directory, posterior.data, method=method, **opts
    )
    try:
        run = ResumableRun(journal, posterior, progress=progress, timing=timing, telemetry=config)
        run._open_timing = timer.report()
        return run
    except BaseException:
        journal.close()
        raise


def resume_run(posterior, directory, *, progress=False, timing="basic", telemetry="basic"):
    timer = _Timer("checkpoint_restore", timing)
    _validate_checkpoint_progress(progress)
    config = _config(telemetry)
    if not Path(directory).is_dir():
        raise ValueError(
            "Resume requires a checkpoint journal directory, not a result or state ZIP"
        )
    journal = posterior.model.native_model.resume_run(directory)
    try:
        run = ResumableRun(journal, posterior, progress=progress, timing=timing, telemetry=config)
        run._open_timing = timer.report()
        return run
    except BaseException:
        journal.close()
        raise
