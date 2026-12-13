"""Optional inference progress and immutable native draw batches."""

import io
import logging
import time
from dataclasses import dataclass, field
from html import escape

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProgressEvent:
    """Progress published on the calling thread (checkpoint worker for explicit runs).

    MCMC completion counts iterations; other services count saved rows when
    a reliable iteration count is unavailable. An unknown total is None.
    """

    chain_id: int
    phase: str
    completed: int
    total: int | None
    saved: int
    method: str = "sample"
    metrics: dict = field(default_factory=dict)

    @property
    def run_id(self):
        """Task identifier; equivalent to chain_id for sampling."""
        return self.chain_id


@dataclass(frozen=True)
class DrawBatch:
    """Newly published complete rows; indices include any stored warmup."""

    chain_id: int
    start: int
    stop: int
    warmup_rows: int
    columns: tuple[str, ...]
    values: np.ndarray
    method: str | None = None  # old journals did not record the method


@dataclass(frozen=True)
class HistoryBatch:
    """Complete copied native diagnostic rows, independent of the final result.

    ``start`` and ``stop`` are zero-based row offsets, not iteration counts.
    For ADVI, the actual iteration is in the ``iteration`` column.
    """

    run_id: int
    method: str
    start: int
    stop: int
    columns: tuple[str, ...]
    values: np.ndarray


def batch_rows(width):
    """Keep publication copies near 8 MiB (one indivisible row may exceed it)."""
    return max(1, (8 * 1024**2) // max(1, width * 8))


def _metrics_text(metrics):
    return "  ".join(
        f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}"
        for key, value in metrics.items()
    )


_MODES = {
    "auto",
    "tqdm",
    "console",
    "notebook",
    "html",
    "plain",
    "logging",
    "rich",
    "rich-notebook",
    "rich-widget",
}


def validate_progress(mode):
    if mode is not False and mode is not None and mode is not True and not callable(mode):
        if not isinstance(mode, str) or mode not in _MODES:
            raise ValueError("Invalid progress mode")


class _RichRenderer:
    """Render Rich on demand, including a display-id based notebook fallback."""

    def __init__(self, mode, ids, total, label):
        from rich.console import Console
        from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

        console = Console(force_jupyter=True) if mode == "rich-widget" else Console()
        self.notebook_html = mode == "rich-notebook" or (mode == "rich" and console.is_jupyter)
        self.handle = None
        self.started = False
        self.label = label
        if mode == "rich-widget":
            import ipywidgets  # noqa: F401 - required by Rich Live's notebook renderer
        self.progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.fields[count]}"),
            TimeElapsedColumn(),
            TextColumn("{task.fields[metrics]}"),
            console=console,
            auto_refresh=False,
            redirect_stdout=False,
            redirect_stderr=False,
            expand=True,
        )
        self.tasks = {
            chain: self.progress.add_task(
                f"{label} {chain} initializing",
                total=total,
                count="0" if total is None else f"0/{total}",
                metrics="",
            )
            for chain in ids
        }
        try:
            if self.notebook_html:
                from IPython.display import HTML, display

                self.html = HTML
                self.handle = display(HTML(self._render_html()), display_id=True)
                if self.handle is None:
                    raise RuntimeError(
                        "rich-notebook requires an IPython display supporting display IDs"
                    )
            else:
                self.progress.start()
                self.started = True
        except BaseException:
            self.close()
            raise

    def _render_html(self):
        from rich.console import Console

        # No terminal escape sequences are sent to the notebook; only one
        # display ID is updated. This does not require the widgets extension.
        output = io.StringIO()
        console = Console(
            file=output,
            record=True,
            force_terminal=True,
            force_jupyter=False,
            color_system="truecolor",
            width=110,
        )
        console.print(self.progress.get_renderable())
        return console.export_html(
            inline_styles=True,
            code_format=(
                '<div style="overflow-x:auto"><pre style="color:{foreground};background-color:{background};'
                'font-family:monospace;margin:0;padding:8px">{code}</pre></div>'
            ),
        )

    def update(self, event):
        from rich.markup import escape as rich_escape

        if event.chain_id not in self.tasks:
            self.tasks[event.chain_id] = self.progress.add_task(
                f"{self.label} {event.chain_id}", total=event.total, count="", metrics=""
            )
        count = str(event.completed) if event.total is None else f"{event.completed}/{event.total}"
        total = event.total
        if event.phase == "done" and total is None:
            total = max(event.completed, 1)
        task_id = self.tasks[event.chain_id]
        # Rich's update(total=None) preserves an old total. Replace a task
        # when its counter resets or a previously known total becomes unknown.
        previous = next(t for t in self.progress.tasks if t.id == task_id)
        if event.completed < previous.completed or (total is None and previous.total is not None):
            self.progress.remove_task(task_id)
            task_id = self.progress.add_task(
                f"{self.label} {event.chain_id}", total=total, count="", metrics=""
            )
            self.tasks[event.chain_id] = task_id
        self.progress.update(
            task_id,
            completed=event.completed,
            total=total,
            description=rich_escape(f"{self.label} {event.chain_id} {event.phase}"),
            count=count,
            metrics=rich_escape(_metrics_text(event.metrics)),
            refresh=False,
        )
        if self.handle is not None:
            self.handle.update(self.html(self._render_html()))
        elif self.started:
            self.progress.refresh()

    def close(self):
        if self.started:
            self.started = False
            self.progress.stop()


class ProgressReporter:
    """Render on the calling thread, never the native inference threads."""

    def __init__(self, mode, ids, total, *, method="sample", min_interval=0.0):
        validate_progress(mode)
        if mode is True:
            mode = "auto"
        self.enabled = mode is not False and mode is not None
        self.callback = mode if callable(mode) else None
        self.bars = {}
        self.tqdm = None
        self.mode = mode
        self.html = None
        self.rich = None
        self.events = {}
        self._interval = min_interval
        self._last_rendered = {}
        self._pending = {}
        self.label = "Chain" if method in {"sample", "fixed_param"} else "Run"
        if not self.enabled or self.callback:
            return
        if mode in {"rich", "rich-notebook", "rich-widget"}:
            try:
                self.rich = _RichRenderer(mode, ids, total, self.label)
            except ImportError as exc:
                raise ImportError(
                    "Install pystan[rich] or pystan[notebook] for Rich progress"
                ) from exc
        elif mode == "html":
            from IPython.display import HTML, display

            self.html = (HTML, display(HTML("Starting Stan inference..."), display_id=True))
        elif mode not in {"plain", "logging"}:
            try:
                if mode == "console":
                    from tqdm import tqdm
                elif mode == "notebook":
                    from tqdm.notebook import tqdm
                else:
                    from tqdm.auto import tqdm
            except ImportError:
                if mode != "auto":
                    raise ImportError("Install pystan[progress] for tqdm") from None
                self.mode = "plain"
            else:
                self.tqdm = tqdm
                try:
                    for position, chain in enumerate(ids):
                        self.bars[chain] = tqdm(
                            total=total, desc=f"{self.label} {chain}", position=position
                        )
                except BaseException:
                    self.close()
                    raise

    def update(self, event):
        if not self.enabled:
            return
        if self.callback:
            self.callback(event)
            return
        if self._interval and self.mode not in {"plain", "logging"}:
            now = time.monotonic()
            previous = self._last_rendered.get(event.chain_id)
            if (
                previous is not None
                and event.phase == previous[1]
                and event.phase != "done"
                and now - previous[0] < self._interval
            ):
                self._pending[event.chain_id] = event
                return
            self._pending.pop(event.chain_id, None)
            self._last_rendered[event.chain_id] = (now, event.phase)
        self._render(event)

    def _render(self, event):
        if self.rich:
            self.rich.update(event)
        elif self.tqdm is not None:
            if event.chain_id not in self.bars:
                self.bars[event.chain_id] = self.tqdm(
                    total=event.total,
                    desc=f"{self.label} {event.chain_id}",
                    position=len(self.bars),
                )
            bar = self.bars[event.chain_id]
            # Durable jobs may restart a phase counter or change a known total.
            if event.completed < bar.n:
                bar.reset(total=event.total)
            bar.total = event.total
            bar.set_description_str(f"{self.label} {event.chain_id} {event.phase}", refresh=False)
            if event.metrics:
                bar.set_postfix_str(_metrics_text(event.metrics), refresh=False)
            bar.update(max(0, event.completed - bar.n))
        elif self.html:
            self.events[event.chain_id] = event
            html, handle = self.html
            rows = []
            for e in self.events.values():
                bar = (
                    f'<progress value="{e.completed}" max="{e.total}"></progress> '
                    if e.total is not None and e.total > 0
                    else "<progress></progress> "
                    if e.phase != "done"
                    else ""
                )
                rows.append(
                    f"<div>{self.label} {e.chain_id}: {escape(e.phase)} {bar}"
                    f"{e.completed}{'/' + str(e.total) if e.total is not None else ''} "
                    f"{escape(_metrics_text(e.metrics))}</div>"
                )
            handle.update(html("".join(rows)))
        elif self.mode in {"plain", "logging"}:
            text = f"{self.label} {event.chain_id}: {event.phase} {event.completed}"
            if event.total is not None:
                text += f"/{event.total}"
            text += " " + _metrics_text(event.metrics)
            if self.mode == "logging":
                logger.info("%s", text)
            else:
                print(text)

    def close(self):
        # Flush the latest coalesced counters before closing a display.
        pending, self._pending = self._pending, {}
        try:
            for event in pending.values():
                self._render(event)
        finally:
            for bar in self.bars.values():
                bar.close()
            self.bars.clear()
            self.tqdm = None
            if self.rich:
                self.rich.close()
                self.rich = None
