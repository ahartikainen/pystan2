"""Optional sampling progress and immutable native draw batches."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProgressEvent:
    """Conservative completed iterations, independent of thinning and warmup storage."""

    chain_id: int
    phase: str
    completed: int
    total: int
    saved: int


@dataclass(frozen=True)
class DrawBatch:
    """Newly published complete rows; indices include any stored warmup."""

    chain_id: int
    start: int
    stop: int
    warmup_rows: int
    columns: tuple[str, ...]
    values: np.ndarray


class ProgressReporter:
    """Render on the calling thread, never the native sampling threads."""

    def __init__(self, mode, ids, total):
        if mode is True:
            mode = "auto"
        self.enabled = mode is not False and mode is not None
        self.callback = mode if callable(mode) else None
        self.bars = {}
        self.mode = mode
        self.html = None
        self.events = {}
        if not self.enabled or self.callback:
            return
        if mode not in {"auto", "console", "notebook", "html", "plain"}:
            raise ValueError("Invalid progress mode")
        if mode == "html":
            from IPython.display import HTML, display

            self.html = (HTML, display(HTML("Starting Stan chains..."), display_id=True))
        elif mode != "plain":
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
                try:
                    for position, chain in enumerate(ids):
                        self.bars[chain] = tqdm(
                            total=total, desc=f"Chain {chain}", position=position
                        )
                except BaseException:
                    self.close()
                    raise

    def update(self, event):
        if self.callback:
            self.callback(event)
        elif event.chain_id in self.bars:
            bar = self.bars[event.chain_id]
            bar.set_description_str(f"Chain {event.chain_id} {event.phase}", refresh=False)
            bar.update(max(0, event.completed - bar.n))
        elif self.html:
            self.events[event.chain_id] = event
            html, handle = self.html
            handle.update(
                html(
                    "".join(
                        f"<div>Chain {e.chain_id}: {e.phase} "
                        f'<progress value="{e.completed}" max="{e.total}"></progress> '
                        f"{e.completed}/{e.total}</div>"
                        for e in self.events.values()
                    )
                )
            )
        elif self.mode == "plain":
            print(f"Chain {event.chain_id}: {event.phase} {event.completed}/{event.total}")

    def close(self):
        for bar in self.bars.values():
            bar.close()
