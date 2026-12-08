"""Method-specific public result types (legacy imports remain supported)."""

from .._restarts import InferenceRuns
from ..fit import (
    StanFit,
    StanFixedParam,
    StanGeneratedQuantities,
    StanLaplace,
    StanMCMC,
    StanOptimization,
    StanPathfinder,
    StanVariational,
)

__all__ = [
    "InferenceRuns",
    "StanFit",
    "StanMCMC",
    "StanFixedParam",
    "StanOptimization",
    "StanVariational",
    "StanLaplace",
    "StanPathfinder",
    "StanGeneratedQuantities",
]
