"""Disk-backed output buffers and independently readable batch journals."""

import json
from pathlib import Path
from threading import Lock

import numpy as np

from ._progress import DrawBatch, HistoryBatch


class BatchJournal:
    """Append-only numerical batch callback; no pickle and no uninitialized rows.

    Creates a new directory. Each published batch is committed atomically to a
    separate file. Reopening with read_batches works after cancellation or an
    interrupted run; the journal is not a native checkpoint or a complete fit.
    """

    def __init__(self, path):
        self.path = Path(path).absolute()
        self.path.mkdir(parents=True, exist_ok=False)
        self._next = 0
        self._lock = Lock()

    def __call__(self, batch):
        if not isinstance(batch, DrawBatch | HistoryBatch):
            raise TypeError("Expected a DrawBatch or HistoryBatch")
        # Avoid dataclasses.asdict copying the potentially large values array.
        fields = {k: v for k, v in vars(batch).items() if k != "values"}
        record = json.dumps({"type": type(batch).__name__, "fields": fields})
        with self._lock:
            target = self.path / f"{self._next:012d}.npz"
            temporary = target.with_suffix(".tmp")
            try:
                with temporary.open("xb") as stream:
                    np.savez(stream, values=batch.values, metadata=np.asarray(record))
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            self._next += 1

    def __iter__(self):
        return read_batches(self.path)


def read_batches(path):
    """Yield committed batches in publication order, loading one file at a time."""
    path = Path(path)
    if not path.is_dir():
        raise NotADirectoryError(path)
    for number, item in enumerate(sorted(path.glob("*.npz"))):
        if item.name != f"{number:012d}.npz":
            raise ValueError(f"Missing or unexpected journal batch: {item.name}")
        with np.load(item, allow_pickle=False) as archive:
            record = json.loads(archive["metadata"].item())
            cls = {"DrawBatch": DrawBatch, "HistoryBatch": HistoryBatch}.get(record["type"])
            fields = record["fields"]
            fields["columns"] = tuple(fields["columns"])
            values = archive["values"]
            if (
                cls is None
                or values.dtype != np.float64
                or values.ndim != 2
                or values.shape != (fields["stop"] - fields["start"], len(fields["columns"]))
                or fields["start"] < 0
            ):
                raise ValueError(f"Invalid journal batch: {item.name}")
            values.setflags(write=False)
            yield cls(**fields, values=values)


def allocate_draws(shape, path=None):
    if path is None:
        return np.empty(shape, dtype=np.float64, order="F"), None
    path = Path(path).absolute()
    marker = path.with_name(path.name + ".incomplete")
    # Never overwrite output from another invocation. A cancelled/failed run
    # retains the marker; its raw allocation is NOT a valid complete result.
    with marker.open("x", encoding="utf-8") as stream:
        stream.write("Raw draw allocation is incomplete. Do not use as a complete fit.\n")
    try:
        with path.open("xb"):
            pass
    except BaseException:
        marker.unlink()
        raise
    try:
        array = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float64, shape=shape, fortran_order=True
        )
    except BaseException:
        path.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        raise
    return array, marker


def complete_draws(array, marker):
    if marker is not None:
        array.flush()
        marker.unlink()
