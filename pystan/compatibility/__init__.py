"""Pre-redesign public API; preserves original behavior and result conventions."""

from .. import __version__, diagnostics, misc, pystan2api, pystan3api
from .._arviz import inference_tree, to_arviz
from .._build import MATH_VERSION, STAN_VERSION, BuildError, install_stan, prepare_stan, stanc
from .._cancel import CancellationToken, InferenceCancelled
from .._checkpoint_notebook import CheckpointNotebookInference
from .._checkpoint_progress import CheckpointEvent, CheckpointTrace
from .._checkpoint_retention import CheckpointRetention, CheckpointStorage
from .._checkpoint_run import CheckpointRun, RunStatus
from .._continuation import ContinuationCursor
from .._csv import load_csv
from .._evaluation_trace import EvaluationKind, EvaluationTrace
from .._external import ExternalFunction
from .._functions import (
    FunctionBatchChunk,
    StanFunction,
    StanFunctions,
    compile_functions,
    load_functions,
)
from .._notebook import NotebookInference
from .._opencl import OpenCLDevice, opencl_devices
from .._optimizer_state import OptimizerSession, OptimizerState, load_checkpoint
from .._partial import PartialInference, PartialStream, read_partial
from .._pathfinder_state import PathfinderCollection, PathfinderSession, PathfinderState
from .._progress import HistoryBatch, ProgressEvent
from .._restarts import InferenceRuns
from .._result_io import FitArchive, load_fit, open_fit
from .._rmhmc import (
    IntegrationError,
    LeapfrogInfo,
    RMHMCResult,
    generalized_leapfrog,
    resume_rmhmc,
    sample_rmhmc,
)
from .._sampler_collection import SamplerCollection
from .._sampler_state import SamplerSession, SamplerState
from .._session import InferenceSession, SessionStatus
from .._softabs import SoftAbsMetric
from .._stream import BatchJournal, open_history, read_batches
from .._tuning import SamplingTuning
from .._variational_state import EtaAdaptationState, VariationalSession, VariationalState
from ..diagnostics import check_hmc_diagnostics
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
from ..misc import read_rdump, stan_rdump, stansummary
from ..model import StanModel, stan

__all__ = [
    "StanModel",
    "check_hmc_diagnostics",
    "stan_rdump",
    "read_rdump",
    "stansummary",
    "inference_tree",
    "to_arviz",
    "ExternalFunction",
    "SoftAbsMetric",
    "IntegrationError",
    "LeapfrogInfo",
    "RMHMCResult",
    "generalized_leapfrog",
    "sample_rmhmc",
    "resume_rmhmc",
    "StanFunction",
    "StanFunctions",
    "compile_functions",
    "load_functions",
    "FunctionBatchChunk",
    "OpenCLDevice",
    "opencl_devices",
    "CancellationToken",
    "InferenceCancelled",
    "NotebookInference",
    "HistoryBatch",
    "ProgressEvent",
    "CheckpointEvent",
    "CheckpointTrace",
    "EvaluationKind",
    "EvaluationTrace",
    "InferenceRuns",
    "InferenceSession",
    "CheckpointRun",
    "ContinuationCursor",
    "CheckpointRetention",
    "CheckpointStorage",
    "CheckpointNotebookInference",
    "RunStatus",
    "SamplerSession",
    "SamplerCollection",
    "SamplerState",
    "OptimizerSession",
    "OptimizerState",
    "VariationalSession",
    "VariationalState",
    "EtaAdaptationState",
    "PathfinderSession",
    "PathfinderCollection",
    "PathfinderState",
    "load_checkpoint",
    "SessionStatus",
    "BatchJournal",
    "read_batches",
    "PartialInference",
    "PartialStream",
    "read_partial",
    "open_history",
    "FitArchive",
    "open_fit",
    "StanFit",
    "StanMCMC",
    "StanFixedParam",
    "StanVariational",
    "StanLaplace",
    "StanPathfinder",
    "StanGeneratedQuantities",
    "SamplingTuning",
    "StanOptimization",
    "load_model",
    "load_fit",
    "load_csv",
    "stan",
    "stanc",
    "prepare_stan",
    "install_stan",
    "BuildError",
    "STAN_VERSION",
    "MATH_VERSION",
    "__version__",
    "diagnostics",
    "misc",
    "pystan2api",
    "pystan3api",
]

load_model = StanModel.load
