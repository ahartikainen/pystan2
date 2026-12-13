"""Modern, method-specific inference results."""

from .._modern_results import (
    FixedParamResult,
    GeneratedQuantitiesResult,
    InferenceResult,
    LaplaceResult,
    OptimizeResult,
    PathfinderResult,
    SampleResult,
    VariationalResult,
)

__all__ = [
    "InferenceResult",
    "SampleResult",
    "FixedParamResult",
    "OptimizeResult",
    "VariationalResult",
    "PathfinderResult",
    "LaplaceResult",
    "GeneratedQuantitiesResult",
]
