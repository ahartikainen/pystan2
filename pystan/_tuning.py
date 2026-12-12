"""Validated per-chain tuning on Stan's unconstrained parameter scale."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

METRICS = {"diag_e": 0, "unit_e": 1, "dense_e": 2}


def metric_array(metric, value, chains, dimension):
    """Return a validated (chain, D) or (chain, D, D) inverse metric."""
    if metric not in METRICS:
        raise ValueError("metric must be diag_e, unit_e or dense_e")
    shape = (dimension, dimension) if metric == "dense_e" else (dimension,)
    if value is None:
        value = np.eye(dimension) if metric == "dense_e" else np.ones(dimension)
    array = np.asarray(value, dtype=np.float64)
    if array.shape == shape:
        array = np.broadcast_to(array, (chains, *shape))
    if array.shape != (chains, *shape):
        raise ValueError(f"inverse_metric must have shape {shape} or {(chains, *shape)}")
    if not np.isfinite(array).all():
        raise ValueError("inverse_metric must be finite")
    if metric == "dense_e":
        if not np.allclose(array, array.swapaxes(-1, -2), rtol=1e-10, atol=1e-12):
            raise ValueError("Dense inverse_metric must be symmetric")
        array = 0.5 * array + 0.5 * array.swapaxes(-1, -2)
        try:
            np.linalg.cholesky(array)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Dense inverse_metric must be positive definite") from exc
    elif metric == "unit_e":
        if not np.all(array == 1):
            raise ValueError("Unit inverse_metric must contain only ones")
    elif np.any(array <= 0):
        raise ValueError("Diagonal inverse_metric must be positive")
    return np.array(array, dtype=np.float64, order="C", copy=True)


def step_array(value, chains):
    """Validate nominal (unjittered) step sizes."""
    result = np.asarray(value, dtype=np.float64)
    if result.ndim == 0:
        result = np.broadcast_to(result, (chains,))
    if result.shape != (chains,) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("step_size must be positive and finite, scalar or one value per chain")
    return result.copy()


@dataclass(frozen=True, eq=False)
class SamplingTuning:
    """Reusable Stan tuning parameters.

    Attributes
    ----------
    metric : str
        ``diag_e``, ``unit_e`` or ``dense_e``.
    inverse_metric : ndarray
        Inverse mass matrix, shape (chains, D) or (chains, D, D).
    step_size : ndarray
        Nominal unjittered step size for each chain, shape (chains,).
    chain_ids : tuple of int
        Stan chain identifiers, in stored order.
    unconstrained_param_names : tuple of str
        Exact Stan coordinate order.
    model_fingerprint : str
        Model source and compilation provenance fingerprint.
    data_fingerprint : str
        Canonical input-data fingerprint; reuse on other data is not guaranteed
        to provide a suitable metric.
    """

    metric: str
    inverse_metric: np.ndarray
    step_size: np.ndarray
    chain_ids: tuple[int, ...]
    unconstrained_param_names: tuple[str, ...]
    model_fingerprint: str
    data_fingerprint: str

    def __post_init__(self):
        ids = tuple(self.chain_ids)
        names = tuple(self.unconstrained_param_names)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Tuning chain IDs must be unique and nonempty")
        if not names or len(names) != len(set(names)):
            raise ValueError("Tuning coordinate names must be unique and nonempty")
        metric = metric_array(self.metric, self.inverse_metric, len(ids), len(names))
        step = step_array(self.step_size, len(ids))
        metric.setflags(write=False)
        step.setflags(write=False)
        object.__setattr__(self, "inverse_metric", metric)
        object.__setattr__(self, "step_size", step)
        object.__setattr__(self, "chain_ids", ids)
        object.__setattr__(self, "unconstrained_param_names", names)

    def to_dict(self):
        """Return a JSON-compatible representation with full float precision."""
        return {
            "version": 1,
            "metric": self.metric,
            "inverse_metric": self.inverse_metric.tolist(),
            "step_size": self.step_size.tolist(),
            "chain_ids": list(self.chain_ids),
            "unconstrained_param_names": list(self.unconstrained_param_names),
            "model_fingerprint": self.model_fingerprint,
            "data_fingerprint": self.data_fingerprint,
        }

    @classmethod
    def from_dict(cls, value):
        """Load and validate a tuning record."""
        value = dict(value)
        if value.pop("version", None) != 1:
            raise ValueError("Unsupported tuning record version")
        return cls(**value)

    def save(self, path):
        """Save the record to a JSON file."""
        Path(path).write_text(
            json.dumps(self.to_dict(), allow_nan=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path):
        """Load a JSON tuning file, without executing any code."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
