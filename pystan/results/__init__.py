"""Method-specific public result types (legacy imports remain supported)."""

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
    "StanFit",
    "StanMCMC",
    "StanFixedParam",
    "StanOptimization",
    "StanVariational",
    "StanLaplace",
    "StanPathfinder",
    "StanGeneratedQuantities",
]
