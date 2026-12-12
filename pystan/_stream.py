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


def _allocate(shape, path, *, fortran_order, kind):
    if path is None:
        return np.empty(shape, dtype=np.float64, order="F" if fortran_order else "C"), None
    path = Path(path).absolute()
    marker = path.with_name(path.name + ".incomplete")
    # Never overwrite output from another invocation. A cancelled/failed run
    # retains the marker; its raw allocation is NOT a valid complete result.
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(f"Raw {kind} allocation is incomplete. Do not use as a complete result.\n")
    try:
        with path.open("xb"):
            pass
    except BaseException:
        marker.unlink()
        raise
    try:
        array = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float64, shape=shape, fortran_order=fortran_order
        )
    except BaseException:
        path.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        raise
    return array, marker


def allocate_draws(shape, path=None):
    return _allocate(shape, path, fortran_order=True, kind="draw")


def allocate_history(shape, path):
    path = Path(path).absolute()
    if path.with_name(path.name + ".json").exists():
        raise FileExistsError(path.with_name(path.name + ".json"))
    return _allocate(shape, path, fortran_order=False, kind="history")


def complete_history(array, marker, rows, columns, method, *, seen_rows=None):
    """Publish the valid row count only after the native service has returned."""
    array.flush()
    path = Path(array.filename)
    record = {
        "schema": 1,
        "method": method,
        "columns": list(columns),
        "capacity": array.shape[0],
        "valid_rows": rows,
    }
    if seen_rows is not None:
        record["seen_rows"] = seen_rows
    # The incomplete marker remains until both data and metadata are available.
    sidecar = path.with_name(path.name + ".json")
    with sidecar.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, allow_nan=False)
    marker.unlink()


def open_history(path):
    """Open completed native history as a read-only labeled memory mapping.

    Returns a HistoryBatch. Unused preallocated rows are never exposed. A
    cancelled history allocation is deliberately not readable here; recover
    published rows through a BatchJournal instead.
    """
    path = Path(path).expanduser().absolute()
    if path.with_name(path.name + ".incomplete").exists():
        raise ValueError("History allocation is incomplete; read the batch journal instead")
    record = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
    columns = tuple(record["columns"])
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    rows = record["valid_rows"]
    if (
        record["schema"] != 1
        or not isinstance(record["method"], str)
        or not all(isinstance(c, str) and c for c in columns)
        or not columns
        or len(set(columns)) != len(columns)
        or type(rows) is not int
        or raw.dtype != np.float64
        or raw.ndim != 2
        or raw.shape != (record["capacity"], len(columns))
        or not 0 <= rows <= raw.shape[0]
    ):
        raise ValueError("Invalid native history allocation metadata")
    values = raw if rows == raw.shape[0] else raw[:rows]
    values.setflags(write=False)
    return HistoryBatch(1, record["method"], 0, rows, columns, values)


def complete_draws(array, marker):
    if marker is not None:
        array.flush()
        marker.unlink()
