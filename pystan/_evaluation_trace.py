"""Bounded scalar events emitted by explicit native inference algorithms."""

from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar

import numpy as np

from .model import _int


class EvaluationKind(IntEnum):
    """Native event codes; values are part of the journal schema."""

    OPTIMIZER_EVALUATION = 1
    ADVI_GRADIENT = 2
    ADVI_ELBO = 3
    PATHFINDER_DENSITY = 4
    PATHFINDER_CANDIDATE = 5
    ADVI_GRADIENT_SAMPLE = 6
    ADVI_DENSITY_SAMPLE = 7
    LEAPFROG = 8
    NUTS_SUBTREE = 9
    NUTS_CRITERION = 10
    NUTS_EXPANSION = 11
    STEPSIZE_PROBE = 12


_MAX_EVENTS = 1_000_000


def _limit(value):
    return _int(value, "max_events", 1, _MAX_EVENTS)


@dataclass(frozen=True, eq=False)
class EvaluationTrace:
    """One bounded native event batch, not a resumable internal algorithm state.

    ``seen`` counts all emitted events, including omitted rows after ``limit``.
    Missing or inapplicable quantities are NaN. The numeric event code defines
    the meaning of the event-specific scalar columns; see the workflows guide.
    """

    task_id: int
    phase: str
    values: np.ndarray
    seen: int
    limit: int
    generation: int | None = None
    columns: ClassVar[tuple[str, ...]] = (
        "iteration",
        "event",
        "trial",
        "status",
        "accepted",
        "step_scale",
        "value",
        "gradient_norm",
        "auxiliary",
    )

    def __post_init__(self):
        rows = self.values
        if (
            type(self.task_id) is not int
            or self.task_id < 1
            or self.phase
            not in {
                "advance",
                "adapt",
                "warmup",
                "posterior",
                "leapfrog",
                "warmup_leapfrog",
                "stepsize_search",
                "mc_advance",
                "mc_adapt",
                "evaluation_advance",
            }
            or type(self.limit) is not int
            or not 1 <= self.limit <= _MAX_EVENTS
            or type(self.seen) is not int
            or self.seen < 0
            or self.generation is not None
            and (type(self.generation) is not int or self.generation < 1)
            or not isinstance(rows, np.ndarray)
            or rows.dtype != np.float64
            or rows.shape != (min(self.seen, self.limit), len(self.columns))
        ):
            raise ValueError("Invalid native evaluation batch")
        iteration = rows[:, 0]
        if (
            not np.isfinite(iteration).all()
            or (iteration < 1).any()
            or (iteration >= 2**53).any()
            or (iteration != np.floor(iteration)).any()
            or (np.diff(iteration) < 0).any()
            or not np.isin(rows[:, 1], [int(k) for k in EvaluationKind]).all()
        ):
            raise ValueError("Invalid native evaluation coordinates")
        rows.setflags(write=False)

    @property
    def truncated(self):
        return self.seen > self.limit

    def to_xarray(self):
        """Return a labeled dataset, including truncation and event-code metadata."""
        import xarray as xr

        return xr.Dataset(
            {
                name: ("observation", self.values[:, i])
                for i, name in enumerate(self.columns[1:], 1)
            },
            coords={"iteration": ("observation", self.values[:, 0].astype(np.int64))},
            attrs={
                "task_id": self.task_id,
                "phase": self.phase,
                "generation": -1 if self.generation is None else self.generation,
                "seen": self.seen,
                "limit": self.limit,
                "truncated": int(self.truncated),
                "event_codes": ", ".join(f"{int(k)}={k.name}" for k in EvaluationKind),
            },
        )
