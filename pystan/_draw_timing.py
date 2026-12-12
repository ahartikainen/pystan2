"""Opt-in per-draw timing shared by native NUTS and experimental RMHMC."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class DrawTiming:
    """Monotonic seconds, relative to the earliest first transition.

    ``completed[c, i]`` is the instant chain c published posterior draw i.
    These timestamps are not reconstructed from polling or average draw rates.
    """

    first_transition: np.ndarray
    sampling_start: np.ndarray
    completed: np.ndarray

    def __post_init__(self):
        first = np.asarray(self.first_transition, dtype=np.float64)
        start = np.asarray(self.sampling_start, dtype=np.float64)
        done = np.asarray(self.completed, dtype=np.float64)
        if (
            first.ndim != 1
            or not len(first)
            or first.shape != start.shape
            or done.ndim != 2
            or done.shape[0] != len(first)
            or not done.shape[1]
            or not all(np.isfinite(a).all() for a in (first, start, done))
            or np.any(start < first)
            or np.any(done[:, 0] < start)
            or np.any(np.diff(done, axis=1) < 0)
        ):
            raise ValueError("Invalid or incomplete draw completion timestamps")
        origin = first.min()
        for name, array in (
            ("first_transition", first),
            ("sampling_start", start),
            ("completed", done),
        ):
            value = array - origin
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def elapsed_per_chain(self):
        """Cumulative posterior sampling time per chain, excluding warmup."""
        return self.completed - self.sampling_start[:, None]

    @property
    def chain_seconds(self):
        """Summed chain elapsed time to each matched prefix (not CPU seconds)."""
        return self.elapsed_per_chain.sum(axis=0)

    @property
    def wall_seconds(self):
        """Observed wall time until all chains reached each matched prefix.

        Starts at the earliest sampling start; includes scheduling gaps and
        other chains' later warmup. With serial chains this is not the isolated
        elapsed cost of producing that prefix in all chains.
        """
        return self.completed.max(axis=0) - self.sampling_start.min()

    @property
    def warmup_inclusive_seconds(self):
        """Observed wall time from earliest first transition, excluding setup."""
        return self.completed.max(axis=0)
