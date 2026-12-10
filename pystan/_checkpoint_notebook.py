"""Nonblocking notebook controls for durable, explicit inference runs."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from copy import deepcopy
from html import escape
from pathlib import Path

from ._checkpoint_progress import _METHOD as _TRACE_METHOD
from ._checkpoint_progress import _state_metrics, _states, _task_id, _trace_metrics
from ._checkpoint_run import _METHODS, _SAMPLERS
from ._evaluation_trace import _MAX_EVENTS, _limit
from ._notebook import _close_widgets, _trace_html
from .model import _int, _real

_TERMINATING = {"optimizer", "pathfinder", "pathfinder_collection"}
_TRACE_PHASES = ("auto", "warmup", "posterior", "advance", "adapt", "initial")


def _terminal(kind, states):
    return kind in _TERMINATING and all(s.termination_code != 0 for s in states)


def _result_ready(kind, states):
    if kind in _SAMPLERS:
        return all(s.sampling_iteration > 0 for s in states)
    if kind == "variational":
        return not states[0].adapting and states[0].iteration > 0
    if kind in {"pathfinder", "pathfinder_collection"}:
        return all(s.has_approximation for s in states)
    return states[0].iteration > 0 or states[0].termination_code != 0


def _progress_rows(kind, states, traces=()):
    rows = {}
    metrics = {trace.task_id: _trace_metrics(trace) for trace in traces}
    for index, state in enumerate(states):
        task = _task_id(state, index)
        row = _state_metrics(kind, state)
        if kind in _SAMPLERS:
            row["warmup"] = f"{state.warmup_completed}/{state.num_warmup}"
            row.update(metrics.get(task, {}))
        elif kind in _TERMINATING:
            row["status"] = state.status
        # Keep the table readable; less common/absent scalar values remain
        # accessible through the diagnostic trace column selector.
        rows[task] = {key: value for key, value in row.items() if value is not None}
    return rows


def _progress_html(status, rows, remaining):
    columns = list(dict.fromkeys(key for row in rows.values() for key in row))
    header = "".join(f"<th>{escape(key)}</th>" for key in columns)

    def cell(value):
        if value is None:
            return "&mdash;"
        return escape(f"{value:.6g}" if isinstance(value, float) else str(value))

    body = "".join(
        f"<tr><td>{task}</td>"
        + "".join(f"<td>{cell(row.get(key))}</td>" for key in columns)
        + "</tr>"
        for task, row in rows.items()
    )
    return (
        f"<p>Committed blocks: {status.committed_blocks}; "
        f"phase: {escape(status.phase or 'initial')}; "
        f"latest phase budget: {status.committed_budget}/{status.requested}; "
        f"main-phase budget remaining: {remaining}.</p>"
        '<div style="overflow-x:auto"><table><thead><tr><th>Task</th>'
        + header
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


class CheckpointNotebookInference:
    """One persistent run, controlled from the Jupyter event loop.

    Native initialization, recovery, result assembly and journal reads run off
    the event loop. Pause stops after a complete journal block. Resume finishes
    the current request; more_steps starts a new budget on the same algorithm.
    A reopened journal has no saved UI job budget; choose new additional steps.
    """

    def __init__(
        self,
        model,
        directory,
        data=None,
        *,
        method=None,
        resume=False,
        steps=1000,
        block_size=25,
        trace=None,
        trace_points=250,
        trace_phase="auto",
        trace_steps=False,
        native_trace_limit=None,
        leapfrog_block_size=None,
        evaluation_block_size=None,
        checkpoint_interval=None,
        native_batch=True,
        on_progress=None,
        auto_result=True,
        result_options=None,
        **options,
    ):
        try:
            import ipywidgets as widgets
        except ImportError as exc:
            raise ImportError("Install pystan[notebook] for the interactive dashboard") from exc
        if resume and (method is not None or data is not None or options):
            raise ValueError("Reopening uses saved method, data and algorithm options")
        if not resume:
            method = "sample" if method is None else method
            if method not in _METHODS:
                raise ValueError(f"Unsupported checkpoint run method: {method}")
            if _METHODS[method] in {"sampler", "samplers"}:
                options.setdefault("num_warmup", 1000)
            if _METHODS[method] == "variational_session" and options.get("adapt_engaged", True):
                options.setdefault("defer_adaptation", True)
        if trace is not None and (not isinstance(trace, str) or not trace.strip()):
            raise ValueError("trace must be a nonempty scalar column name or None")
        if trace_phase not in _TRACE_PHASES:
            raise ValueError("Invalid trace_phase")
        if type(trace_steps) is not bool:
            raise TypeError("trace_steps must be a bool")
        if native_trace_limit is not None:
            native_trace_limit = _limit(native_trace_limit)
            if trace_steps:
                raise ValueError("Choose trace_steps or native_trace_limit, not both")
        if on_progress is not None and not callable(on_progress):
            raise TypeError("on_progress must be callable or None")
        if type(native_batch) is not bool:
            raise TypeError("native_batch must be a bool")
        self._native_batch = native_batch
        self._on_progress = on_progress
        self._checkpoint_interval = (
            None
            if checkpoint_interval is None
            else _real(checkpoint_interval, "checkpoint_interval", strict=True)
        )
        self.directory = Path(directory).expanduser().absolute()
        self._model, self._data, self._method = model, data, method
        self._options, self._reopen = dict(options), resume
        self._auto_result = auto_result
        self._result_options = dict(result_options or {})
        if auto_result and {"draws_path", "proposal_path"} & self._result_options.keys():
            raise ValueError("Use auto_result=False and a fresh output path for each manual result")
        self._trace_points = _int(trace_points, "trace_points", 2, 10000)
        self._run = None
        self._task = self._close_task = self._save_task = None
        self._closed = self._shown = self._pause_requested = False
        self._remaining = 0
        self._active_phase = None
        self._terminated = False
        self._rows_generation = None
        self._evaluation_summary = ()
        self._rows, self._tails = {}, {}
        self._trace_key = None
        self._trace_name = None
        self._trace_phase = None
        self._missing = False
        self.state, self.result, self.error = "idle", None, None
        self.monitor_error = None
        self.steps_field = widgets.BoundedIntText(
            value=_int(steps, "steps", 0), min=0, max=2**31 - 1, description="Steps"
        )
        self.block_field = widgets.BoundedIntText(
            value=_int(block_size, "block_size", 1), min=1, max=2**31 - 1, description="Block size"
        )
        self.trace_field = widgets.Text(value=trace or "", description="Trace column")
        self.trace_phase = widgets.Dropdown(
            options=_TRACE_PHASES, value=trace_phase, description="Trace phase"
        )
        self.trace_steps = widgets.Checkbox(value=trace_steps, description="Record each step")
        self.native_trace_field = widgets.BoundedIntText(
            value=native_trace_limit or 0, min=0, max=_MAX_EVENTS, description="Native events"
        )
        self.leapfrog_field = widgets.BoundedIntText(
            value=0
            if leapfrog_block_size is None
            else _int(leapfrog_block_size, "leapfrog_block_size", 1),
            min=0,
            max=2**31 - 1,
            description="Leapfrog block",
        )
        self.evaluation_block_field = widgets.BoundedIntText(
            value=0
            if evaluation_block_size is None
            else _int(evaluation_block_size, "evaluation_block_size", 1),
            min=0,
            max=2**31 - 1,
            description="Evaluation block",
        )
        self.checkpoint_field = widgets.Text(value="", description="Export path")
        self.start_button = widgets.Button(
            description="Open run" if resume else "Start run", button_style="primary"
        )
        self.pause_button = widgets.Button(
            description="Pause", button_style="warning", disabled=True
        )
        self.resume_button = widgets.Button(description="Resume", disabled=True)
        self.more_button = widgets.Button(description="More steps", disabled=True)
        self.save_button = widgets.Button(description="Save checkpoint", disabled=True)
        self.pause_updates = widgets.Checkbox(value=False, description="Freeze charts")
        self.status = widgets.HTML(value=f"<b>Ready.</b> {escape(str(self.directory))}")
        self.progress = widgets.HTML()
        self.trace_view = widgets.HTML()
        self.evaluation_view = widgets.HTML()
        self.checkpoint_status = widgets.HTML()
        self.start_button.on_click(lambda _: self._action(self.start))
        self.pause_button.on_click(lambda _: self.pause())
        self.resume_button.on_click(lambda _: self._action(self.resume))
        self.more_button.on_click(lambda _: self._action(self.more_steps))
        self.save_button.on_click(lambda _: self._action(self._start_export))
        self._controls = widgets.HBox(
            [
                self.steps_field,
                self.block_field,
                self.trace_field,
                self.trace_phase,
                self.trace_steps,
                self.native_trace_field,
                self.leapfrog_field,
                self.evaluation_block_field,
            ],
            layout=widgets.Layout(flex_flow="row wrap"),
        )
        self._buttons = widgets.HBox(
            [
                self.start_button,
                self.pause_button,
                self.resume_button,
                self.more_button,
                self.pause_updates,
            ],
            layout=widgets.Layout(flex_flow="row wrap"),
        )
        self._exports = widgets.HBox(
            [self.checkpoint_field, self.save_button], layout=widgets.Layout(flex_flow="row wrap")
        )
        self.widget = widgets.VBox(
            [
                self.status,
                self._controls,
                self._buttons,
                self.progress,
                self.trace_view,
                self.evaluation_view,
                self._exports,
                self.checkpoint_status,
            ]
        )

    @property
    def run(self):
        """The owned CheckpointRun, or None before initialization completes."""
        return self._run

    @property
    def remaining_steps(self):
        """Unfinished main-phase request, excluding warmup or eta adaptation."""
        return self._remaining

    def show(self):
        if self._closed:
            raise RuntimeError("Dashboard is closed")
        if not self._shown:
            from IPython.display import display

            display(self.widget)
            self._shown = True
        return self

    def _action(self, action):
        try:
            action()
        except Exception as exc:
            self.status.value = f"<b>Cannot perform action:</b> {escape(str(exc))}"

    def _busy(self):
        return self._task is not None and not self._task.done()

    def _require_idle(self):
        if self._closed:
            raise RuntimeError("Dashboard is closed")
        if self._busy():
            raise RuntimeError("An inference job is already active")

    def _buttons_state(self, busy):
        if self._closed:
            return
        self.trace_steps.disabled = busy
        self.leapfrog_field.disabled = busy
        self.evaluation_block_field.disabled = busy
        self.native_trace_field.disabled = busy
        attached = self._run is not None
        self.start_button.disabled = busy or attached
        self.pause_button.disabled = not busy or self.state != "running"
        self.resume_button.disabled = (
            busy or not attached or not (self._remaining or self.state == "failed")
        )
        self.more_button.disabled = (
            busy
            or not attached
            or bool(self._remaining)
            or (self.state == "failed" or self._terminated)
        )
        self.more_button.description = (
            "More draws" if attached and self._run.kind in _SAMPLERS else "More steps"
        )
        self.save_button.disabled = not attached or (
            self._save_task is not None and not self._save_task.done()
        )
        self.steps_field.disabled = busy or bool(self._remaining)
        self.block_field.disabled = busy
        self.trace_field.disabled = False

    def _launch(self, steps):
        self._require_idle()
        loop = asyncio.get_running_loop()
        self._remaining = _int(steps, "steps", 0)
        size = _int(self.block_field.value, "block_size", 1)
        self._pause_requested = False
        self.state, self.error = "running", None
        self.status.value = "<b>Preparing or continuing inference.</b>"
        self._task = loop.create_task(self._drive(size))
        # Retrieve exceptions even when the widget is used without await wait().
        self._task.add_done_callback(_consume_exception)
        self._buttons_state(True)
        return self

    def start(self):
        """Create or reopen the journal once, then run the requested budget."""
        self._require_idle()
        if self._run is not None:
            raise RuntimeError("This journal is already open; use resume() or more_steps()")
        return self._launch(self.steps_field.value)

    def pause(self):
        """Request a stop after a committed block, including during preparation."""
        if not self._busy() or self.state not in {"running", "pausing"}:
            return False
        self._pause_requested = True
        if self._run is not None:
            self._run.pause()
        self.state = "pausing"
        if not self._closed:
            self.status.value = "<b>Pause requested.</b> Waiting for a committed boundary."
            self._buttons_state(True)
        return True

    def resume(self):
        """Finish the uncompleted request; recover a failed block if necessary."""
        self._require_idle()
        if self._run is None or not (self._remaining or self.state == "failed"):
            raise RuntimeError("No unfinished request; use start() or more_steps()")
        return self._launch(self._remaining)

    def more_steps(self, n=None):
        """Advance a fresh budget on the same native algorithm and RNG state."""
        self._require_idle()
        if self._run is None or self._remaining or self.state == "failed" or self._terminated:
            raise RuntimeError("Finish or recover the current request before adding steps")
        n = self.steps_field.value if n is None else n
        return self._launch(_int(n, "steps", 1))

    def more_draws(self, n=None):
        """MCMC-only spelling of more_steps(); never a warm restart."""
        if self._run is None or self._run.kind not in _SAMPLERS:
            raise RuntimeError("More draws requires an open sampler run")
        return self.more_steps(n)

    async def _phase(self, phase, n, size):
        # All submits and pause requests are coordinated on the kernel loop;
        # no pause request can be lost when crossing a phase boundary.
        if self._pause_requested:
            return
        future = self._run.submit(
            n,
            phase=phase,
            block_size=size,
            trace_steps=self.trace_steps.value,
            native_trace_limit=self.native_trace_field.value or None,
            leapfrog_block_size=self.leapfrog_field.value or None,
            evaluation_block_size=self.evaluation_block_field.value or None,
            checkpoint_interval=(
                self._checkpoint_interval
                if self.leapfrog_field.value or self.evaluation_block_field.value
                else None
            ),
            native_batch=self._native_batch,
            on_progress=self._on_progress,
        )
        self._active_phase = phase
        try:
            await asyncio.wrap_future(future)
        finally:
            if phase == "advance":
                self._remaining -= self._run.status.committed_budget
            self._active_phase = None

    async def _drive(self, size):
        monitor = asyncio.create_task(self._monitor())
        try:
            if self._run is None:
                if self._reopen:
                    self._run = await asyncio.to_thread(self._model.resume_run, self.directory)
                else:
                    self._run = await asyncio.to_thread(
                        self._model.checkpoint_run,
                        self.directory,
                        self._data,
                        method=self._method,
                        **self._options,
                    )
            if self._run.status.lifecycle == "failed":
                await asyncio.to_thread(self._run.recover)
            self._buttons_state(True)
            kind = self._run.kind
            states = _states(await asyncio.to_thread(lambda: self._run.state))
            if self._remaining and not self._pause_requested:
                if kind in _SAMPLERS and states[0].warmup_remaining:
                    await self._phase("warmup", None, size)
                elif kind == "variational" and states[0].adapting:
                    await self._phase("adapt", None, size)
                if not self._pause_requested and not _terminal(kind, states):
                    await self._phase("advance", self._remaining, size)
            states = _states(await asyncio.to_thread(lambda: self._run.state))
            self._terminated = _terminal(kind, states)
            if self._terminated:
                self._remaining = 0
            # Materialization can be expensive; do it once per completed or
            # paused request, never inside a UI refresh or native callback.
            if self._auto_result and not self._closed and _result_ready(kind, states):
                self.state = "collecting"
                self._buttons_state(True)
                self.status.value = "<b>Assembling committed result.</b>"
                self.result = await asyncio.to_thread(self._run.result, **self._result_options)
            self.state = "paused" if self._remaining else "completed"
            return self.result
        except Exception as exc:
            self.state, self.error = "failed", exc
            raise
        finally:
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor
            if not self._closed:
                await self._refresh(final=True)
            if not self._closed:
                if self.error is not None:
                    self.status.value = f"<b>Failed:</b> {escape(str(self.error))}"
                else:
                    self.status.value = (
                        f"<b>{self.state.capitalize()}.</b> "
                        f"{self._remaining} requested steps remaining. "
                        "Committed journal is retained."
                    )
                self._buttons_state(False)

    async def _monitor(self):
        while True:
            await self._refresh()
            await asyncio.sleep(0.2)

    async def _refresh(self, *, final=False):
        if self._closed or self._run is None:
            return
        self._buttons_state(not final)
        if self.pause_updates.value and not final:
            return
        run = self._run
        trace = self.trace_field.value.strip()
        try:
            status = run.status
            # A dense metric or fullrank ADVI state can be large. Do not copy
            # numerical state on every timer tick when no block has committed.
            phase = self.trace_phase.value
            if phase == "auto":
                phase = "posterior" if run.kind in _SAMPLERS else "advance"
            changed = (trace, phase) != (self._trace_name, self._trace_phase)
            if self._rows_generation != status.committed_blocks or changed:
                status, state = await asyncio.to_thread(run.snapshot)
                states = _states(state)
                traces = (
                    await asyncio.to_thread(run.diagnostics_at, status.committed_blocks)
                    if run.kind in _SAMPLERS
                    else ()
                )
                rows = _progress_rows(run.kind, states, traces)
            else:
                states = ()
                rows = self._rows
            key = (trace, phase, status.committed_blocks)
            if changed:
                self._tails, self._missing = {}, False
                self._trace_name, self._trace_phase = trace, phase
                self._trace_key = None
            if trace and key != self._trace_key:
                try:
                    if run.kind in _SAMPLERS and phase == "posterior":
                        tails = await asyncio.to_thread(
                            run.posterior_tail, trace, self._trace_points
                        )
                    else:
                        if run.kind not in _SAMPLERS and states:
                            column = "lp" if trace == "lp__" else trace
                            if column not in _state_metrics(run.kind, states[0]):
                                raise KeyError(trace)
                        tails = await asyncio.to_thread(
                            run.diagnostic_tail, trace, self._trace_points, phase=phase
                        )
                except KeyError:
                    tails, self._missing = {}, True
                else:
                    self._missing = False
                self._tails, self._trace_key = tails, key
            if self._rows_generation != status.committed_blocks:
                batches = await asyncio.to_thread(run.evaluations_at, status.committed_blocks)
                summary = tuple((t.task_id, len(t.values), t.seen) for t in batches)
                del batches
                self._evaluation_summary = summary
            if self._closed:
                return
            self.evaluation_view.value = (
                "<b>Native events, latest committed block:</b> "
                + "; ".join(
                    f"Task {task}: {kept}/{seen} recorded" + (" (truncated)" if kept < seen else "")
                    for task, kept, seen in self._evaluation_summary
                )
                if self._evaluation_summary
                else ""
            )
            self._rows, self._rows_generation = rows, status.committed_blocks
            remaining = self._remaining
            if self._active_phase == "advance" and status.phase == "advance":
                remaining = max(0, remaining - status.committed_budget)
            self.progress.value = _progress_html(status, rows, remaining)
            if trace:
                note = (
                    ""
                    if run.kind in _SAMPLERS
                    else "<p>Observed committed states (block or step resolution), not every native evaluation.</p>"
                )
                if phase != ("posterior" if run.kind in _SAMPLERS else "advance"):
                    note += f"<p>Trace phase: {escape(phase)}.</p>"
                if phase == "adapt":
                    note += "<p>Horizontal axis: eta-search update counter.</p>"
                self.trace_view.value = note + _trace_html(
                    trace, self._tails, self._missing, method=_TRACE_METHOD[run.kind]
                )
            else:
                self.trace_view.value = ""
            self.monitor_error = None
        except Exception as exc:
            self.monitor_error = exc
            if not self._closed:
                self.trace_view.value = f"<b>Display update failed:</b> {escape(str(exc))}"

    async def wait(self):
        """Wait for the current request without allowing waiter cancellation to stop it."""
        if self._task is None:
            raise RuntimeError("No inference job has been started")
        return await asyncio.shield(self._task)

    async def refresh_chart(self):
        """Refresh selected trace columns/phases after changing them on an idle dashboard."""
        self._require_idle()
        if self._run is None:
            raise RuntimeError("No open checkpoint run")
        await self._refresh(final=True)
        return self.trace_snapshot()

    def progress_snapshot(self):
        """Detached scalar progress rows from the last UI refresh."""
        return deepcopy(self._rows)

    def trace_snapshot(self):
        """Detached, bounded trace for each chain or path from the latest refresh."""
        return dict(self._tails)

    async def save_checkpoint(self, destination=None):
        """Return an already durable state path, or export it to a new file."""
        if self._closed or self._run is None:
            raise RuntimeError("No open checkpoint run")
        if destination is None:
            return self._run.checkpoint_path
        return await asyncio.to_thread(self._run.export_checkpoint, destination)

    def _start_export(self):
        if self._save_task is not None and not self._save_task.done():
            raise RuntimeError("A checkpoint export is already active")
        destination = self.checkpoint_field.value.strip() or None
        self._save_task = asyncio.create_task(self._export(destination))
        self._buttons_state(self._busy())

    async def _export(self, destination):
        try:
            path = await self.save_checkpoint(destination)
            text = f"<b>Saved native checkpoint:</b> {escape(str(path))}"
        except Exception as exc:
            text = f"<b>Checkpoint export failed:</b> {escape(str(exc))}"
        if not self._closed:
            self.checkpoint_status.value = text
            self.save_button.disabled = False

    async def _release(self):
        if self._task is not None:
            with suppress(Exception):
                await asyncio.shield(self._task)
        if self._save_task is not None:
            await asyncio.shield(self._save_task)
        if self._run is not None:
            await asyncio.to_thread(self._run.close)
        self.state = "closed"

    def close(self):
        """Request pause and close comms without blocking on native work."""
        if self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._busy() and loop is not self._task.get_loop():
            raise RuntimeError("Close the active dashboard on its owning event loop")
        self.pause()
        self._closed = True
        _close_widgets(
            [
                self.steps_field,
                self.block_field,
                self.trace_field,
                self.trace_phase,
                self.trace_steps,
                self.native_trace_field,
                self.leapfrog_field,
                self.evaluation_block_field,
                self.checkpoint_field,
                self.start_button,
                self.pause_button,
                self.resume_button,
                self.more_button,
                self.save_button,
                self.pause_updates,
                self.status,
                self.progress,
                self.trace_view,
                self.evaluation_view,
                self.checkpoint_status,
                self._controls,
                self._buttons,
                self._exports,
                self.widget,
            ]
        )
        if loop is None:
            if self._run is not None:
                self._run.close()
            self.state = "closed"
        else:
            self._close_task = loop.create_task(self._release())
            self._close_task.add_done_callback(_consume_exception)

    async def aclose(self):
        """Close and await release of the native state and journal writer lock."""
        self.close()
        if self._close_task is not None:
            await asyncio.shield(self._close_task)


def _consume_exception(task):
    if not task.cancelled():
        task.exception()
