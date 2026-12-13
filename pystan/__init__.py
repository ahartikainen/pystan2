"""Compile Stan models and functions, bind data, and perform inference."""

__version__ = "2.2026.12.5"

from ._build import MATH_VERSION, STAN_VERSION, BuildError, install_stan, prepare_stan
from ._cancel import CancellationToken, InferenceCancelled
from ._evaluation_trace import EvaluationKind, EvaluationTrace
from ._external import ExternalFunction
from ._functions import FunctionBatchChunk
from ._live_dashboard import LiveDashboard
from ._modern import BoundModel, CompiledModel, LogDensity, compile_model, load_model
from ._modern_execution import InferenceRun, ResumableRun, RunHistoryBatch
from ._modern_functions import (
    CompiledFunction,
    CompiledFunctions,
    compile_functions,
    load_functions,
)
from ._modern_results import load_result
from ._opencl import OpenCLDevice, opencl_devices
from ._progress import DrawBatch, HistoryBatch, ProgressEvent
from ._telemetry import TelemetryConfig, TelemetrySnapshot
from ._timing import Measurement, measure
from .results import (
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
    "TelemetryConfig",
    "TelemetrySnapshot",
    "LiveDashboard",
    "measure",
    "Measurement",
    "compile_model",
    "load_model",
    "CompiledModel",
    "BoundModel",
    "LogDensity",
    "CompiledFunction",
    "CompiledFunctions",
    "compile_functions",
    "load_functions",
    "FunctionBatchChunk",
    "InferenceResult",
    "InferenceRun",
    "ResumableRun",
    "RunHistoryBatch",
    "ProgressEvent",
    "DrawBatch",
    "HistoryBatch",
    "EvaluationKind",
    "EvaluationTrace",
    "SampleResult",
    "FixedParamResult",
    "OptimizeResult",
    "VariationalResult",
    "PathfinderResult",
    "LaplaceResult",
    "GeneratedQuantitiesResult",
    "load_result",
    "CancellationToken",
    "InferenceCancelled",
    "ExternalFunction",
    "OpenCLDevice",
    "opencl_devices",
    "BuildError",
    "install_stan",
    "prepare_stan",
    "STAN_VERSION",
    "MATH_VERSION",
    "__version__",
]
