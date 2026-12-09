"""Recover published numerical output without claiming it is a complete fit."""

from dataclasses import dataclass

import numpy as np

from ._progress import DrawBatch, HistoryBatch
from ._stream import read_batches


@dataclass(frozen=True)
class PartialStream:
    """One chain's draws or one run's history, with independent row count.

    ``warmup_rows`` is the originally planned number of stored warmup rows,
    not the number actually reached. It is None for history streams.
    """

    kind: str
    run_id: int
    method: str | None
    columns: tuple[str, ...]
    values: np.ndarray
    warmup_rows: int | None = None

    @property
    def num_rows(self):
        return len(self.values)

    @property
    def num_warmup(self):
        return None if self.warmup_rows is None else min(self.num_rows, self.warmup_rows)

    def column(self, name):
        """One exact native scalar column, including diagnostics."""
        if name not in self.columns:
            raise KeyError(name)
        return self.values[:, self.columns.index(name)]

    def variable(self, name):
        """Recover a rectangular Stan output from its scalar names.

        Only draw streams carry Stan's constrained output layout. Empty Stan
        variables cannot be recovered from scalar-column metadata alone.
        """
        if self.kind != "draws":
            raise ValueError("Use column() for method-specific diagnostic histories")
        if name in self.columns:
            return self.column(name)
        from ._csv import _layout

        diagnostics = tuple(c for c in self.columns if c.endswith("__"))
        layout = _layout(self.columns, diagnostics)
        return layout.variable(name, self.values[:, None, :])[:, 0]

    def to_xarray(self):
        """Labeled rows; no artificial common draw dimension across chains."""
        import xarray as xr

        coords = {"row": np.arange(self.num_rows), "column": list(self.columns)}
        attrs = {"kind": self.kind, "run_id": self.run_id}
        if self.method is not None:
            attrs["method"] = self.method
        if self.warmup_rows is not None:
            coords["phase"] = (
                "row",
                np.where(
                    np.arange(self.num_rows) < self.warmup_rows,
                    "warmup",
                    "proposal"
                    if self.method == "pathfinder_proposals"
                    else "approximation"
                    if self.method in {"advi_meanfield", "advi_fullrank", "laplace", "pathfinder"}
                    else "sampling",
                ),
            )
            attrs["planned_warmup_rows"] = self.warmup_rows
        return xr.Dataset({"values": (("row", "column"), self.values)}, coords=coords, attrs=attrs)


class PartialInference:
    """Snapshot of committed batches, not a posterior fit or a checkpoint.

    No padding, truncation, or merging of unequal chain lengths is performed.
    Chains with no published rows are absent from this snapshot. Only batch
    metadata is available for old journals, not model/data provenance or RNG.
    """

    def __init__(self, batches, *, state="unknown"):
        if state not in {"unknown", "created", "paused", "running", "cancelled", "failed", "done"}:
            raise ValueError("Invalid inference state")
        records = {}
        for batch in batches:
            if isinstance(batch, DrawBatch):
                kind, run_id, method, warmup = (
                    "draws",
                    batch.chain_id,
                    batch.method,
                    batch.warmup_rows,
                )
                if method is not None and not isinstance(method, str):
                    raise ValueError("Invalid draw method")
                if method not in {
                    None,
                    "sample",
                    "fixed_param",
                    "advi_meanfield",
                    "advi_fullrank",
                    "laplace",
                    "pathfinder",
                    "pathfinder_proposals",
                }:
                    raise ValueError("Invalid draw method")
                if type(warmup) is not int or warmup < 0:
                    raise ValueError("Invalid planned warmup row count")
            elif isinstance(batch, HistoryBatch):
                kind, run_id, method, warmup = "history", batch.run_id, batch.method, None
                if not isinstance(method, str) or not method:
                    raise ValueError("Invalid history method")
            else:
                raise TypeError("Expected DrawBatch or HistoryBatch")
            columns = tuple(batch.columns)
            if (
                type(run_id) is not int
                or run_id < 1
                or type(batch.start) is not int
                or type(batch.stop) is not int
                or not 0 <= batch.start < batch.stop
                or not columns
                or not all(isinstance(c, str) and c for c in columns)
                or len(set(columns)) != len(columns)
                or not isinstance(batch.values, np.ndarray)
                or batch.values.dtype != np.float64
                or batch.values.shape != (batch.stop - batch.start, len(columns))
            ):
                raise ValueError("Invalid partial inference batch")
            key = kind, run_id, method
            if key not in records:
                records[key] = (columns, warmup, 0, [])
            previous_columns, previous_warmup, stop, arrays = records[key]
            if batch.start != stop or previous_columns != columns or previous_warmup != warmup:
                raise ValueError(f"Noncontiguous or inconsistent batches for {key}")
            arrays.append(batch.values)
            records[key] = (columns, warmup, batch.stop, arrays)
        streams = []
        for (kind, run_id, method), (columns, warmup, _, arrays) in sorted(
            records.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or "")
        ):
            values = np.concatenate(arrays, axis=0)
            values.setflags(write=False)
            streams.append(PartialStream(kind, run_id, method, columns, values, warmup))
        chains = [s.run_id for s in streams if s.kind == "draws"]
        if len(set(chains)) != len(chains):
            raise ValueError("Multiple draw methods for one chain in a partial inference")
        self._streams = tuple(streams)
        self._state = state

    @property
    def state(self):
        """Lifecycle state when captured, or unknown for a bare journal."""
        return self._state

    @property
    def streams(self):
        return self._streams

    @property
    def draws(self):
        """Mapping of IDs to published sampling or approximation draw streams."""
        return {s.run_id: s for s in self.streams if s.kind == "draws"}

    @property
    def chains(self):
        """Mapping of chain IDs to MCMC or fixed-parameter streams."""
        return {i: s for i, s in self.draws.items() if s.method in {None, "sample", "fixed_param"}}

    @property
    def approximations(self):
        """Mapping of run IDs to non-MCMC approximate draws."""
        return {
            i: s
            for i, s in self.draws.items()
            if s.method in {"advi_meanfield", "advi_fullrank", "laplace", "pathfinder"}
        }

    @property
    def proposals(self):
        """Raw Pathfinder proposal streams, not posterior approximations."""
        return {i: s for i, s in self.draws.items() if s.method == "pathfinder_proposals"}

    @property
    def histories(self):
        """Mapping of (method, run ID) to published diagnostic streams."""
        return {(s.method, s.run_id): s for s in self.streams if s.kind == "history"}

    def to_datatree(self):
        """Separate groups for each stream; deliberately no posterior group."""
        import xarray as xr

        tree = xr.DataTree(xr.Dataset(attrs={"partial_inference": 1, "state": self.state}))
        for i, stream in enumerate(self.streams, 1):
            if stream.kind == "draws":
                prefix = (
                    "chain"
                    if stream.run_id in self.chains
                    else "proposals"
                    if stream.method == "pathfinder_proposals"
                    else "approximation"
                )
                name = f"{prefix}_{stream.run_id}"
            else:
                name = f"history_{i}"
            tree[name] = xr.DataTree(stream.to_xarray())
        return tree


def read_partial(path):
    """Materialize a structured snapshot from an existing batch journal."""
    return PartialInference(read_batches(path))
