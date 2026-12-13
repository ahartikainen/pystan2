"""Notebook rendering on the user event loop, separate from inference workers."""

import asyncio
import math
from html import escape
from numbers import Integral

from ._telemetry import _dashboard_html

_DEFAULT_COLUMNS = {
    "sample": ("lp__", "energy__", "accept_stat__", "treedepth__", "stepsize__"),
    "optimize": ("lp__", "lp", "alpha"),
    "variational": ("elbo", "eta"),
    "pathfinder": ("elbo", "lp__", "fn_calls"),
    "laplace": ("lp_mode", "lp__"),
}


class LiveDashboard:
    """Poll a modern run without launching a second inference job.

    Call show() inside an active notebook event loop. Closing the dashboard
    stops only rendering, not inference. Stop requests cooperative cancellation
    for ordinary runs or pause at a committed boundary for durable runs.
    """

    def __init__(self, run, *, columns=None, refresh=0.25, max_points=250):
        if not math.isfinite(refresh) or refresh < 0.1:
            raise ValueError("refresh must be at least 0.1 seconds")
        if isinstance(max_points, bool) or not isinstance(max_points, Integral) or max_points < 1:
            raise ValueError("max_points must be a positive integer")
        self.run = run
        self.columns = tuple(
            _DEFAULT_COLUMNS.get(run.method, ())
            if columns is None
            else (columns,)
            if isinstance(columns, str)
            else columns
        )
        if not all(isinstance(c, str) and c for c in self.columns):
            raise ValueError("columns must contain nonempty strings")
        self.refresh = float(refresh)
        self.max_points = max_points
        self._task = None
        self._widgets = None
        self._closed = False
        self._journal_generation = None
        self._journal_tails = {}

    def html(self):
        """Render a detached snapshot without importing notebook dependencies."""
        snapshot = self.run.telemetry
        # Durable posterior data already live in the journal. Only read a new
        # tail when a committed generation changes, not at every widget refresh.
        if self.run.method == "sample" and hasattr(self.run, "committed"):
            generation = self.run.committed.committed_blocks
            if self._journal_generation != generation:
                self._journal_tails = {}
                for column in self.columns:
                    try:
                        self._journal_tails[column] = self.run.posterior_tail(
                            column, self.max_points
                        )
                    except KeyError:
                        pass
                self._journal_generation = generation
        return _dashboard_html(
            self.run, snapshot, self.columns, self.max_points, self._journal_tails
        )

    def show(self):
        """Display one widget and start a bounded-rate poll on the current loop."""
        if self._closed:
            raise RuntimeError("Dashboard is closed")
        if self._task is not None:
            return self
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            raise RuntimeError("Dashboard requires a running notebook asyncio loop") from exc
        import ipywidgets as widgets
        from IPython.display import display

        body = widgets.HTML(value="Connecting to inference...")
        stop = widgets.Button(description="Stop / pause")
        close = widgets.Button(description="Close display")
        stop.on_click(lambda _: self.run.cancel())
        close.on_click(lambda _: self.close())
        buttons = widgets.HBox([stop, close])
        panel = widgets.VBox([body, buttons])
        self._widgets = (body, stop, close, buttons, panel)
        display(panel)
        self._task = loop.create_task(self._poll())
        return self

    async def _poll(self):
        # A durable handle may accept another job after it is idle, so keep
        # polling until closed. An ordinary completed run has a final frame.
        from ._modern_execution import InferenceRun

        while not self._closed:
            body, stop, *_ = self._widgets
            try:
                html = await asyncio.to_thread(self.html)
            except Exception as exc:
                if not self._closed:
                    body.value = f"<p>Dashboard error: {escape(str(exc))}</p>"
                return
            if self._closed:
                return
            body.value = html
            stop.disabled = self.run.done
            if isinstance(self.run, InferenceRun) and self.run.done:
                return
            await asyncio.sleep(self.refresh)

    def close(self):
        """Release the rendering task/widgets without cancelling inference."""
        if self._closed:
            return
        self._closed = True
        if self._task is not None:
            self._task.cancel()
        if self._widgets is not None:
            for widget in reversed(self._widgets):
                widget.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
