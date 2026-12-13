"""Bounded observations of already-computed inference output, not sampler state."""

import json
import time
from collections import Counter, deque
from dataclasses import dataclass, fields, replace
from html import escape
from numbers import Integral
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TelemetryConfig:
    """Live retention policy; native history/trace allocation is separate.

    ``basic`` observes progress, ``detailed`` includes published draws and
    histories, ``trace`` requests supported native inner records. A byte budget
    counts array payloads, not Python objects or native inference memory.
    """

    level: str = "basic"
    max_bytes: int = 8 * 1024**2
    max_batches: int = 128
    native_trace_limit: int = 4096

    def __post_init__(self):
        if self.level not in ("basic", "detailed", "trace"):
            raise ValueError("telemetry must be basic, detailed or trace")
        for name in ("max_bytes", "max_batches", "native_trace_limit"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if self.native_trace_limit > 1_000_000:
            raise ValueError("native_trace_limit must not exceed 1000000")


def _config(value):
    return value if isinstance(value, TelemetryConfig) else TelemetryConfig(level=value)


@dataclass(frozen=True, eq=False)
class TelemetrySnapshot:
    """Detached recent observations, potentially incomplete or unequal by task.

    ``dropped_records`` counts evictions from this Python handle. Native trace
    truncation is represented separately by EvaluationTrace.seen/limit.
    No rows are padded, reordered into chains, or represented as a fit.
    """

    progress: tuple
    draws: tuple
    history: tuple
    traces: tuple
    evaluations: tuple
    dropped_records: dict
    retained_bytes: int
    level: str
    task_rates: dict

    def to_numpy(self):
        """Return per-stream tuples of read-only numeric arrays (no concatenation)."""
        return {
            name: tuple(batch.values for batch in getattr(self, name))
            for name in ("draws", "history", "traces", "evaluations")
        }

    def to_datatree(self):
        """Labeled records with separate groups for batches and task IDs."""
        import xarray as xr

        tree = xr.DataTree(
            xr.Dataset(
                attrs={
                    "telemetry_level": self.level,
                    "dropped_records": json.dumps(self.dropped_records),
                    "retained_bytes": self.retained_bytes,
                    "task_rates": json.dumps(self.task_rates),
                }
            )
        )
        for category in self.to_numpy():
            for i, batch in enumerate(getattr(self, category)):
                attrs = _metadata(batch)
                attrs.pop("columns", None)
                # Store scalar metadata as JSON; no object coordinates or None attrs.
                ds = xr.Dataset(
                    {"values": (("record", "column"), batch.values)},
                    coords={"column": list(batch.columns)},
                    attrs={"batch_metadata": json.dumps(attrs)},
                )
                tree[f"{category}_{i}"] = xr.DataTree(ds)
        tree.attrs["progress"] = json.dumps([_metadata(e) for e in self.progress], default=str)
        return tree

    def save(self, path):
        """Write a NumPy NPZ snapshot with JSON metadata; not a checkpoint."""
        path = Path(path)
        if path.suffix.lower() != ".npz":
            raise ValueError("Telemetry snapshot path must end in .npz")
        metadata = {
            "schema": 1,
            "level": self.level,
            "dropped_records": self.dropped_records,
            "progress": [_metadata(e) for e in self.progress],
            "task_rates": self.task_rates,
            "batches": {},
        }
        arrays = {}
        for category in self.to_numpy():
            for i, batch in enumerate(getattr(self, category)):
                key = f"{category}_{i}"
                arrays[key] = batch.values
                metadata["batches"][key] = _metadata(batch)
        arrays["metadata"] = np.asarray(json.dumps(metadata, default=str))
        # Never silently replace an existing observation file.
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        return path

    def tail(self, column, *, category="draws", max_points=250, posterior_only=True):
        """Recent finite or nonfinite scalar records by task; preserve source offsets.

        ``posterior_only`` excludes stored MCMC warmup, not approximation draws.
        For histories/evaluations native iteration counters are used where
        present; otherwise use row offsets or committed generation numbers.
        """
        if category not in self.to_numpy():
            raise ValueError("Unknown telemetry category")
        if isinstance(max_points, bool) or not isinstance(max_points, Integral) or max_points < 1:
            raise ValueError("max_points must be a positive integer")
        tails = {}
        for batch in getattr(self, category):
            if column not in batch.columns:
                continue
            task = getattr(
                batch, "chain_id", getattr(batch, "task_id", getattr(batch, "run_id", 1))
            )
            start = getattr(batch, "start", None)
            values = batch.values
            indices = np.arange(len(values)) + (start if start is not None else 0) + 1
            if category != "draws" and "iteration" in batch.columns:
                indices = values[:, batch.columns.index("iteration")]
            elif start is None and getattr(batch, "generation", None) is not None:
                indices = np.full(len(values), batch.generation)
            # Native multi-path services publish one stream with a path column;
            # resampled Pathfinder draws have a source path, not separate chains.
            path_column = next((name for name in ("path", "path__") if name in batch.columns), None)
            split_paths = (
                path_column is not None
                and str(batch.method if hasattr(batch, "method") else "").startswith("pathfinder")
                and (category != "draws" or batch.method == "pathfinder_proposals")
            )
            path_ids = values[:, batch.columns.index(path_column)] if split_paths else None
            tasks = np.unique(path_ids[np.isfinite(path_ids)]) if split_paths else (task,)
            for path in tasks:
                mask = np.ones(len(values), dtype=bool) if not split_paths else path_ids == path
                if category == "draws" and posterior_only:
                    mask &= indices > batch.warmup_rows
                positions = np.flatnonzero(mask)[-max_points:]
                x = indices[positions]
                if category == "draws" and posterior_only:
                    x = x - batch.warmup_rows
                y = values[positions, batch.columns.index(column)]
                points = tails.setdefault(int(path), deque(maxlen=max_points))
                points.extend(
                    (int(i), float(v)) for i, v in zip(x, y, strict=True) if np.isfinite(i)
                )
        return {k: tuple(v) for k, v in tails.items() if v}


def _metadata(batch):
    result = {f.name: getattr(batch, f.name) for f in fields(batch) if f.name != "values"}
    if hasattr(batch, "columns"):
        result["columns"] = list(batch.columns)
    return result


class _TelemetryBuffer:
    """Caller holds the run lock; no rendering, disk I/O or native calls here."""

    def __init__(self, config):
        self.config = config
        self.records = deque()
        self.bytes = 0
        self.dropped = Counter()
        self.observed = {}
        self.rates = {}

    def observe(self, event):
        # Only opt-in telemetry reads the observer clock. This is not a native
        # chain timer; the intervals include publication and polling latency.
        if self.config.level == "basic":
            return
        now = time.monotonic()
        previous = self.observed.get(event.run_id)
        if previous is None or previous[0] != event.phase or previous[1] > event.completed:
            first = now
            rate = None
        else:
            first = previous[3]
            interval = now - previous[2]
            rate = (event.completed - previous[1]) / interval if interval > 0 else None
        self.observed[event.run_id] = (event.phase, event.completed, now, first)
        self.rates[event.run_id] = {
            "phase": event.phase,
            "observed_seconds": now - first,
            "completed_per_second": rate,
        }

    def add(self, category, batch):
        size = batch.values.nbytes
        if not len(batch.values):
            return
        if size > self.config.max_bytes:
            # Keep recent rows where native row offsets can be preserved.
            start = getattr(batch, "start", None)
            keep = self.config.max_bytes // max(1, batch.values[0].nbytes)
            if start is None or keep == 0:
                self.dropped[category] += len(batch.values)
                return
            skipped = len(batch.values) - keep
            values = batch.values[-keep:].copy()
            values.setflags(write=False)
            batch = replace(batch, start=start + skipped, values=values)
            self.dropped[category] += skipped
            size = values.nbytes
        while self.records and (
            len(self.records) >= self.config.max_batches
            or self.bytes + size > self.config.max_bytes
        ):
            old_category, old = self.records.popleft()
            self.bytes -= old.values.nbytes
            self.dropped[old_category] += len(old.values)
        self.records.append((category, batch))
        self.bytes += size

    def snapshot(self, progress):
        grouped = {name: [] for name in ("draws", "history", "traces", "evaluations")}
        for name, batch in self.records:
            grouped[name].append(batch)
        return TelemetrySnapshot(
            progress,
            **{k: tuple(v) for k, v in grouped.items()},
            dropped_records=dict(self.dropped),
            retained_bytes=self.bytes,
            level=self.config.level,
            task_rates={k: dict(v) for k, v in self.rates.items()},
        )


def _dashboard_html(run, snapshot, columns, max_points, journal_tails=None):
    from ._notebook import _trace_html

    rows = [f"<h3>{escape(run.method)} &mdash; {escape(run.status)}</h3>"]
    for event in snapshot.progress:
        total = "" if event.total is None else f" / {event.total}"
        metrics = ", ".join(
            f"{k}: {v:.4g}" if isinstance(v, float) else f"{k}: {v}"
            for k, v in event.metrics.items()
        )
        rate = snapshot.task_rates.get(event.run_id, {}).get("completed_per_second")
        if rate is not None:
            metrics += f"; observed progress/s: {rate:.3g}"
        bar = (
            f'<progress value="{event.completed}" max="{event.total}"></progress> '
            if event.total is not None and event.total > 0
            else ""
        )
        rows.append(
            f"<p>{bar}Task {event.run_id}: {escape(event.phase)} {event.completed}{total} &nbsp; {escape(metrics)}</p>"
        )
    if snapshot.dropped_records:
        rows.append(f"<p>Evicted records: {escape(str(snapshot.dropped_records))}</p>")
    for column in columns:
        if journal_tails and journal_tails.get(column):
            rows.append(
                "<p>Committed posterior rows</p>"
                + _trace_html(column, journal_tails[column], False, method="sample")
            )
            continue
        for category in ("draws", "history", "traces", "evaluations"):
            tails = snapshot.tail(column, category=category, max_points=max_points)
            if tails:
                rows.append(
                    f"<p>{category}</p>"
                    + _trace_html(
                        column,
                        tails,
                        False,
                        method=run.method,
                        record_label="published posterior/approximation rows"
                        if category == "draws"
                        else "published diagnostic records",
                        axis_label="Saved row"
                        if category == "draws"
                        else "Native iteration or record",
                        task_label="Task",
                    )
                )
                break
        else:
            rows.append(f"<p>Waiting for {escape(column)}.</p>")
    return "".join(rows)
