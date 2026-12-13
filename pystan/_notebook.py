"""Interactive notebook inference without blocking the kernel's widget event loop."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from copy import deepcopy
from html import escape
from threading import Lock

import numpy as np

from ._cancel import CancellationToken, InferenceCancelled
from ._progress import _metrics_text
from .fit import StanMCMC

# Canonical call names and user-editable iteration settings. The existing model
# methods remain responsible for validating all inference-specific options.
_METHODS = {
    "sample": (("iter_warmup", "Warmup", 1000, 0), ("iter_sampling", "Draws", 1000, 1)),
    "optimize": (("iter", "Iterations", 2000, 1),),
    "variational": (("iter", "Iterations", 10000, 1), ("output_samples", "Draws", 1000, 1)),
    "laplace_sample": (("draws", "Draws", 1000, 1),),
    "pathfinder": (("max_lbfgs_iters", "Iterations", 1000, 1), ("num_draws", "Draws", 1000, 1)),
}
_ALIASES = {"mcmc": "sample", "vi": "variational", "laplace": "laplace_sample"}
_HISTORY_METHODS = {"optimize", "variational", "pathfinder"}
_TRACE_METHODS = {"sample", *_HISTORY_METHODS}
_COLORS = ("#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9", "#d55e00")


def _normalize(method, options):
    method = _ALIASES.get(method, method)
    if method not in _METHODS:
        raise ValueError(f"Unsupported notebook method: {method}")
    options = dict(options)
    reserved = {"progress", "cancel_token"} & options.keys()
    if reserved:
        raise ValueError(f"Notebook manages {', '.join(sorted(reserved))}")
    aliases = (
        {"warmup": "iter_warmup", "draws": "iter_sampling"}
        if method == "sample"
        else {"draws": "output_samples"}
        if method == "variational"
        else {}
    )
    for alias, name in aliases.items():
        if alias in options:
            if name in options:
                raise TypeError(f"Specify only one spelling of {name}")
            options[name] = options.pop(alias)
    if method == "sample" and options.get("refresh", 1) == 0:
        raise ValueError("Notebook progress requires refresh > 0")
    if method != "sample" and "on_draws" in options:
        raise ValueError("Live draw batches are currently available for sampling only")
    if options.get("on_draws") is not None and not callable(options["on_draws"]):
        raise TypeError("on_draws must be callable")
    if method not in _HISTORY_METHODS and "on_history" in options:
        raise ValueError("Live history batches are available for optimization, ADVI and Pathfinder")
    if options.get("on_history") is not None and not callable(options["on_history"]):
        raise TypeError("on_history must be callable")
    if method not in _HISTORY_METHODS and "on_trace" in options:
        raise ValueError("Live detailed traces are available for optimization, ADVI and Pathfinder")
    if options.get("on_trace") is not None and not callable(options["on_trace"]):
        raise TypeError("on_trace must be callable")
    return method, options


class _Job:
    """One background call and a bounded mailbox; never touch widgets here."""

    def __init__(self, loop, call, data, options, trace, trace_points, *, method="sample"):
        self.token = CancellationToken()
        self.started = time.monotonic()
        self.options = dict(options)
        self.trace = trace
        self.method = method
        self.trace_points = trace_points
        self._lock = Lock()
        self._events = {}
        self._tails = defaultdict(lambda: deque(maxlen=trace_points))
        self._missing = False
        self.future = loop.run_in_executor(None, self._run, call, data)

    def _run(self, call, data):
        options = dict(self.options)
        options.update(progress=self._progress, cancel_token=self.token)
        if self.trace and self.method == "sample":
            downstream = options.get("on_draws")

            def on_draws(batch):
                self._draws(batch)
                if downstream is not None:
                    downstream(batch)

            options["on_draws"] = on_draws
        elif self.trace and self.method in _HISTORY_METHODS:
            stream = "on_trace" if self.trace.startswith("detail:") else "on_history"
            downstream = options.get(stream)

            def on_history(batch):
                self._history(batch)
                if downstream is not None:
                    downstream(batch)

            options[stream] = on_history
        self.token.check()
        return call(data, **options)

    def _progress(self, event):
        with self._lock:
            self._events[event.run_id] = event

    def _draws(self, batch):
        # Only published, copied rows are visible to Python. Retain at most
        # trace_points posterior scalar values per chain, never warmup rows.
        try:
            column = batch.columns.index(self.trace)
        except ValueError:
            with self._lock:
                self._missing = True
            return
        start = max(batch.start, batch.warmup_rows, batch.stop - self.trace_points)
        if start >= batch.stop:
            return
        values = batch.values[start - batch.start :, column]
        points = zip(
            range(start - batch.warmup_rows + 1, batch.stop - batch.warmup_rows + 1),
            values,
            strict=True,
        )
        with self._lock:
            self._tails[batch.chain_id].extend((index, float(value)) for index, value in points)

    def _history(self, batch):
        try:
            column = batch.columns.index(self.trace.removeprefix("detail:"))
        except ValueError:
            with self._lock:
                self._missing = True
            return
        if self.method == "pathfinder" and ("path__" in batch.columns or "path" in batch.columns):
            # Keep a bounded tail per actual path, not a single interleaved trace.
            path_column = batch.columns.index("path__" if "path__" in batch.columns else "path")
            iteration_column = batch.columns.index("iteration")
            with self._lock:
                for path in np.unique(batch.values[:, path_column]):
                    rows = batch.values[batch.values[:, path_column] == path][-self.trace_points :]
                    self._tails[int(path)].extend(
                        (int(row[iteration_column]), float(row[column])) for row in rows
                    )
            return
        rows = batch.values[-self.trace_points :]
        if self.method in {"variational", "pathfinder"}:
            indices = rows[:, batch.columns.index("iteration")].astype(np.int64)
        else:
            indices = range(batch.stop - len(rows), batch.stop)
        with self._lock:
            self._tails[batch.run_id].extend(
                (int(i), float(v)) for i, v in zip(indices, rows[:, column], strict=True)
            )

    def snapshot(self):
        with self._lock:
            return (
                dict(self._events),
                {key: tuple(value) for key, value in self._tails.items()},
                self._missing,
            )

    async def wait(self):
        # Cancelling an asyncio waiter must not detach a running native job.
        return await asyncio.shield(self.future)


def _progress_html(events):
    if not events:
        return "<p>Preparing inference (including any lazy compilation).</p>"
    rows = []
    for task, event in sorted(events.items()):
        count = str(event.completed)
        if event.total is not None:
            count += f" / {event.total}"
        bar = (
            f'<progress value="{event.completed}" max="{event.total}"></progress>'
            if event.total is not None and event.total > 0
            else '<progress value="1" max="1"></progress>'
            if event.phase == "done"
            else "<progress></progress>"
        )
        rows.append(
            f"<tr><td>{task}</td><td>{escape(event.phase)}</td><td>{bar}</td>"
            f"<td>{count}</td><td>{event.saved}</td><td>{escape(_metrics_text(event.metrics))}</td></tr>"
        )
    return (
        '<div style="overflow-x:auto"><table><thead><tr><th>Task</th><th>Phase</th>'
        "<th>Progress</th><th>Completed</th><th>Saved rows</th><th>Diagnostics</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _trace_html(
    name, tails, missing, *, method="sample", record_label=None, axis_label=None, task_label=None
):
    is_history = method in _HISTORY_METHODS
    kind = (
        "optimizer states"
        if method == "optimize"
        else "ELBO evaluations"
        if method == "variational"
        else "Pathfinder diagnostic records"
        if method == "pathfinder"
        else "saved posterior rows"
    )
    axis = "Iteration" if is_history else "Saved draw"
    if is_history and name.startswith("detail:"):
        kind = "detailed native evaluations" if method == "optimize" else "detailed native records"
        if method == "optimize":
            axis = "Evaluation"
    label = "Path" if method == "pathfinder" else "Run" if is_history else "Chain"
    kind = record_label or kind
    axis = axis_label or axis
    label = task_label or label
    if missing:
        return f"<p>Column {escape(name)} is not present in the saved output.</p>"
    finite = [(i, v) for points in tails.values() for i, v in points if np.isfinite(v)]
    if not finite:
        return f"<p>Waiting for finite values of {escape(name)}.</p>"
    lo, hi = min(v for _, v in finite), max(v for _, v in finite)
    first, last = min(i for i, _ in finite), max(i for i, _ in finite)
    # Scale before subtracting to avoid overflow for extreme finite values.
    scale = max(abs(lo), abs(hi), np.finfo(float).tiny)
    low, high = lo / scale, hi / scale
    span = high - low
    paths, legend = [], []
    for index, (chain, points) in enumerate(sorted(tails.items())):
        color = _COLORS[index % len(_COLORS)]
        line, started = [], False
        for i, v in points:
            if not np.isfinite(v):
                started = False
                continue
            x = 40 + 520 * (i - first) / max(last - first, 1)
            y = 90 if not span else 155 - 130 * (v / scale - low) / span
            line.append(f"{'L' if started else 'M'}{x:.2f},{y:.2f}")
            # A dot also makes a singleton or isolated finite sample visible.
            paths.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.5" fill="{color}"/>')
            started = True
        paths.append(
            f'<path d="{" ".join(line)}" fill="none" stroke="{color}" stroke-width="1.4"/>'
        )
        legend.append(f'<span style="color:{color};margin-right:12px">{label} {chain}</span>')
    return (
        f"<p><b>{escape(name)}</b> &mdash; recent {kind}</p>"
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 180" width="100%" '
        'style="max-width:760px" role="img" aria-label="Recent trace">'
        '<path d="M40 25 V155 H560" stroke="currentColor" fill="none" stroke-opacity=".5"/>'
        + "".join(paths)
        + "</svg>"
        + f"<p>{axis} {first}–{last}; finite range [{lo:.5g}, {hi:.5g}]</p>"
        + "".join(legend)
    )


def _restart_options(fit, options, draws):
    if not isinstance(fit, StanMCMC) or fit.tuning is None:
        raise ValueError("Warm restart requires a completed NUTS fit with tuning")
    options = dict(options)
    for name in (
        "metric",
        "inverse_metric",
        "step_size",
        "initialization",
        "initialization_options",
    ):
        options.pop(name, None)
    control = dict(options.pop("control", None) or {})
    control.pop("metric", None)
    control.pop("stepsize", None)
    control["adapt_engaged"] = False
    return {
        **options,
        "chains": fit.chains,
        "chain_ids": fit.tuning.chain_ids,
        "iter_warmup": 0,
        "iter_sampling": draws,
        "save_warmup": False,
        "seed": None,
        "tuning": fit.tuning,
        "inits": fit.last_position,
        "control": control,
    }


class NotebookInference:
    """Interactive Jupyter controller for the existing native Stan services.

    A widget click schedules one worker call, then returns control to the
    kernel. Only the kernel event loop updates widgets. Use ``await wait()``
    for the current result; ``result`` keeps the most recent successful fit.
    Do not mutate input data or model state while a job is active. User init
    and draw callbacks run on the inference worker, not the widget thread.
    """

    def __init__(self, model, data=None, *, method="mcmc", trace=None, trace_points=250, **kwargs):
        from .model import _int

        try:
            import ipywidgets as widgets
        except ImportError as exc:
            raise ImportError("Install pystan[notebook] for the interactive dashboard") from exc
        self.method, self._options = _normalize(method, kwargs)
        if self.method == "sample" and self._options.get("fixed_param"):
            self._options.setdefault("iter_warmup", 0)
        self._model, self._data = model, data
        self._trace_points = _int(trace_points, "trace_points", 2, 10000)
        if trace is not None and (not isinstance(trace, str) or not trace):
            raise ValueError("trace must be a nonempty scalar column name or None")
        if self.method not in _TRACE_METHODS and trace is not None:
            raise ValueError("Live traces require sampling, optimization, ADVI or Pathfinder")
        self.result = None
        self.error = None
        self.state = "idle"
        self._job = None
        self._last_options = None
        self._timer = None
        self._closed = False
        self._shown = False
        self._fields = {}
        for name, label, default, minimum in _METHODS[self.method]:
            value = self._options.get(name, default)
            self._fields[name] = widgets.BoundedIntText(
                value=_int(value, name, minimum), min=minimum, max=2**31 - 1, description=label
            )
        self.trace_field = widgets.Text(value=trace or "", description="Trace column")
        self.trace_field.disabled = self.method not in _TRACE_METHODS
        self.start_button = widgets.Button(description="Start new run", button_style="primary")
        self.stop_button = widgets.Button(description="Stop", button_style="danger", disabled=True)
        self.more_button = widgets.Button(
            description="More draws (restart)", disabled=True, layout=widgets.Layout(width="auto")
        )
        self.pause_updates = widgets.Checkbox(value=False, description="Freeze charts")
        self.status = widgets.HTML(value="<b>Ready.</b>")
        self.progress = widgets.HTML()
        self.trace_view = widgets.HTML()
        self.start_button.on_click(lambda _: self._action(self.start))
        self.stop_button.on_click(lambda _: self.stop())
        self.more_button.on_click(lambda _: self._action(self.more_draws))
        self._controls = widgets.HBox(
            [*self._fields.values()], layout=widgets.Layout(flex_flow="row wrap")
        )
        self._buttons = widgets.HBox(
            [self.start_button, self.stop_button, self.more_button, self.pause_updates],
            layout=widgets.Layout(flex_flow="row wrap"),
        )
        self.widget = widgets.VBox(
            [
                self.status,
                self._controls,
                self.trace_field,
                self._buttons,
                self.progress,
                self.trace_view,
            ]
        )

    def _action(self, action):
        try:
            action()
        except Exception as exc:
            self.status.value = f"<b>Cannot start:</b> {escape(str(exc))}"

    def show(self):
        """Display the widget once; subsequent progress changes use comms."""
        if self._closed:
            raise RuntimeError("Dashboard is closed")
        if not self._shown:
            from IPython.display import display

            display(self.widget)
            self._shown = True
        return self

    def _buttons_state(self, busy):
        self.start_button.disabled = busy
        self.stop_button.disabled = not busy or self.state == "stopping"
        self.more_button.disabled = (
            busy or not isinstance(self.result, StanMCMC) or self.result.tuning is None
        )
        for field in self._fields.values():
            field.disabled = busy
        self.trace_field.disabled = busy or self.method not in _TRACE_METHODS

    def _launch(self, data, options, *, restart=False):
        if self._closed:
            raise RuntimeError("Dashboard is closed")
        if self.state in {"running", "stopping"}:
            raise RuntimeError("An inference run is already active")
        # JupyterLab/ipykernel supplies a running asyncio loop. Do not start a
        # blocking private event loop, which would prevent widget click delivery.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            raise RuntimeError("Start the dashboard in a running Jupyter asyncio kernel") from exc
        trace = self.trace_field.value.strip() or None
        if self.method not in _TRACE_METHODS and trace:
            raise ValueError("Live traces require sampling, optimization, ADVI or Pathfinder")
        job = _Job(
            loop,
            getattr(self._model, self.method),
            data,
            options,
            trace,
            self._trace_points,
            method=self.method,
        )
        self._job = job
        self.state, self.error = "running", None
        self._run_label = "Warm restart" if restart else "New run"
        job.future.add_done_callback(lambda future: self._finish(job, future))
        self._buttons_state(True)
        self.trace_view.value = ""
        self.progress.value = ""
        self._refresh()
        return self

    def start(self):
        """Start a new run using the displayed iteration settings."""
        options = {**self._options, **{name: field.value for name, field in self._fields.items()}}
        return self._launch(self._data, options)

    def more_draws(self):
        """Start a new NUTS run from saved positions/tuning with zero warmup.

        This is a new run with a fresh seed, not continuation of the native
        RNG state. It does not merge or modify the previous fit.
        """
        if self.method != "sample" or self.result is None:
            raise ValueError("No completed MCMC result to restart")
        options = _restart_options(
            self.result, self._last_options, self._fields["iter_sampling"].value
        )
        return self._launch(self.result.data, options, restart=True)

    def stop(self):
        """Request a cooperative stop; returns immediately, not a partial fit."""
        if (
            self._job is None
            or self._job.future.done()
            or self.state not in {"running", "stopping"}
        ):
            return False
        self._job.token.request()
        self.state = "stopping"
        if not self._closed:
            self._buttons_state(True)
            self.status.value = "<b>Stop requested.</b> Waiting for a native interrupt boundary."
        return True

    def _refresh(self, *, final=False):
        if self._closed:
            return
        job = self._job
        if not self.pause_updates.value or final:
            events, tails, missing = job.snapshot()
            self.progress.value = _progress_html(events)
            if job.trace:
                self.trace_view.value = _trace_html(job.trace, tails, missing, method=job.method)
        if self.state == "running":
            elapsed = time.monotonic() - job.started
            self.status.value = (
                f"<b>{self._run_label}: {escape(self.method)}</b> &mdash; {elapsed:.1f} s"
            )
        if not final:
            self._timer = asyncio.get_running_loop().call_later(0.2, self._refresh)

    def _finish(self, job, future):
        # Both the scheduled done callback and wait() may finalize a run.
        # Ignore duplicate callbacks, especially after an immediate restart.
        if job is not self._job or self.state not in {"running", "stopping"}:
            return
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        elapsed = time.monotonic() - job.started
        try:
            result = future.result()
        except InferenceCancelled as exc:
            self.state, self.error = "cancelled", exc
            text = "<b>Stopped.</b> No complete fit produced by this run."
        except BaseException as exc:
            self.state, self.error = "failed", exc
            text = f"<b>Failed:</b> {escape(str(exc))}"
            if job.token.requested:
                text += " (a stop request was also pending)"
        else:
            self.state, self.result = "completed", result
            self._last_options = job.options
            text = f"<b>Completed.</b> {escape(type(result).__name__)}; {elapsed:.2f} s. Use .result to retrieve the fit."
        if not self._closed:
            self._refresh(final=True)
            self.status.value = text
            self._buttons_state(False)

    async def wait(self):
        """Await the run and its terminal dashboard state without stopping the worker."""
        if self._job is None:
            raise RuntimeError("No inference run has been started")
        job = self._job
        try:
            return await job.wait()
        finally:
            # Awaiting an already-completed asyncio future does not yield to
            # its queued done callbacks. Publish the terminal state before
            # returning the result or raising the worker's exception. A
            # cancelled waiter must not finalize an unfinished worker.
            if job.future.done():
                self._finish(job, job.future)

    def progress_snapshot(self):
        """Return detached latest progress events, one per task."""
        return {} if self._job is None else deepcopy(self._job.snapshot()[0])

    def trace_snapshot(self):
        """Return detached per-task (draw/iteration coordinate, scalar value) tails."""
        return {} if self._job is None else self._job.snapshot()[1]

    def close(self):
        """Close widget comms and request cancellation of any active run."""
        if self._closed:
            return
        self.stop()
        self._closed = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        widgets = [
            *self._fields.values(),
            self.trace_field,
            self.start_button,
            self.stop_button,
            self.more_button,
            self.pause_updates,
            self.status,
            self.progress,
            self.trace_view,
            self._controls,
            self._buttons,
            self.widget,
        ]
        _close_widgets(widgets)


def _close_widgets(widgets):
    # Layout and Style are separate widget models with their own comms.
    seen = set()
    for widget in widgets:
        for item in (widget, getattr(widget, "layout", None), getattr(widget, "style", None)):
            if item is not None and id(item) not in seen and hasattr(item, "close"):
                seen.add(id(item))
                item.close()
