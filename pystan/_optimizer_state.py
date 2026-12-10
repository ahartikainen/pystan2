"""Stepwise native Stan optimizers and exact state checkpoints."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from os import PathLike
from threading import RLock

import numpy as np

from . import _checkpoint
from .fit import OPT_COLUMNS, StanOptimization, _Layout
from .model import _int, _json_mapping, _optimizer_options, _real, _seed

_ALGORITHMS = {"LBFGS": 2, "BFGS": 3, "NEWTON": 4}
_CODES = {
    0: "active",
    10: "converged_parameter",
    20: "converged_objective",
    21: "converged_relative_objective",
    30: "converged_gradient",
    31: "converged_relative_gradient",
    -1: "line_search_failed",
}


@dataclass(frozen=True, eq=False)
class OptimizerState:
    """Detached numerical snapshot at a completed native optimizer step."""

    iteration: int
    evaluations: int
    termination_code: int
    lp: float
    position: np.ndarray
    gradient: np.ndarray
    parameter_names: tuple[str, ...]
    evaluation_attempts: int = 0
    search_number: int = 0
    supports_evaluations: bool = False

    @property
    def update_in_flight(self):
        return self.evaluation_attempts > 0

    @property
    def status(self):
        return _CODES.get(self.termination_code, "unknown")

    @property
    def converged(self):
        return self.termination_code in {10, 20, 21, 30, 31}

    def to_xarray(self):
        """Unconstrained positions and log-density gradients in native order."""
        import xarray as xr

        return xr.Dataset(
            {
                "position": ("unconstrained_parameter", self.position),
                "gradient": ("unconstrained_parameter", self.gradient),
                "lp": self.lp,
                "iteration": self.iteration,
                "evaluations": self.evaluations,
                "termination_code": self.termination_code,
            },
            coords={"unconstrained_parameter": list(self.parameter_names)},
            attrs={
                "status": self.status,
                "evaluation_attempts": self.evaluation_attempts,
                "search_number": self.search_number,
                "update_in_flight": self.update_in_flight,
            },
        )


def _check_model(model):
    from .model import StanModel

    if not isinstance(model, StanModel):
        raise TypeError("Expected a compiled StanModel")
    if getattr(model, "_opencl", False):
        raise ValueError("OpenCL explicit-state inference and checkpoints are not yet supported")
    # Arbitrary callbacks/custom C++ can carry hidden mutable or random state.
    # Do not advertise checkpoints for such models until they define a state ABI.
    if getattr(model, "_external_names", ()) or getattr(model, "_external_functions", {}):
        raise ValueError("Explicit state does not support external native callbacks")
    if getattr(model, "_user_header", None):
        raise ValueError("Explicit state does not support custom C++ model headers")


def _settings(
    algorithm,
    jacobian,
    history_size,
    init_alpha,
    tol_obj,
    tol_rel_obj,
    tol_grad,
    tol_rel_grad,
    tol_param,
    threads=1,
):
    algorithm = algorithm.upper()
    if algorithm not in _ALGORITHMS:
        raise ValueError("Explicit optimizer supports LBFGS, BFGS and Newton")
    if tol_obj is None:
        tol_obj = 1e-8 if algorithm == "NEWTON" else 1e-12
    if algorithm == "NEWTON" and (
        history_size,
        init_alpha,
        tol_rel_obj,
        tol_grad,
        tol_rel_grad,
        tol_param,
    ) != (5, 0.001, 1e4, 1e-8, 1e7, 1e-8):
        raise ValueError(
            "Newton uses only tol_obj; quasi-Newton options must retain their defaults"
        )
    return {
        **_thread_settings(threads),
        **_optimizer_options(
            history_size, init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param
        ),
        "init_alpha": _real(init_alpha, "init_alpha", strict=True),
        "algorithm": _ALGORITHMS[algorithm],
        "jacobian": int(bool(jacobian)),
    }


def _thread_settings(value):
    threads = _int(value, "threads", 1)
    return {"threads_per_chain": threads} if threads != 1 else {}


def _check_threads(library, settings):
    if settings.get("threads_per_chain", 1) != 1 and not getattr(
        library, "supports_state_threads", False
    ):
        raise ValueError("Rebuild the model and native bridge for explicit-state threading")


def _settings_keys(settings, keys):
    return isinstance(settings, dict) and set(settings) - {"threads_per_chain"} == keys


class _ExplicitSession:
    """Private common ownership and checkpoint lifecycle."""

    @staticmethod
    def _restore_context(model, metadata, kind, service):
        _check_model(model)
        expected_keys = {
            "kind",
            "environment",
            "model_fingerprint",
            "library_sha256",
            "layout_sha256",
            "data",
            "data_sha256",
            "seed",
            "settings",
        }
        if (
            not isinstance(metadata, dict)
            or set(metadata) != expected_keys
            or metadata["kind"] != kind
        ):
            raise ValueError("Incorrect algorithm checkpoint kind")
        if metadata["environment"] != _checkpoint.environment():
            raise ValueError("Checkpoint runtime environment does not match")
        if metadata["model_fingerprint"] != model.fingerprint:
            raise ValueError("Checkpoint model fingerprint does not match")
        data = _json_mapping(metadata["data"])
        if _checkpoint.digest(_checkpoint.canonical_json(data)) != metadata["data_sha256"]:
            raise ValueError("Checkpoint data fingerprint does not match")
        seed = _int(metadata["seed"], "seed", 0, 2**32 - 1)
        library = model._service_library(service)
        if isinstance(metadata["settings"], dict):
            _check_threads(library, metadata["settings"])
        if _checkpoint.library_digest(library) != metadata["library_sha256"]:
            raise ValueError("Checkpoint requires the exact compiled model binary")
        encoded = _checkpoint.canonical_json(data).decode("utf-8")
        bound = library.bind(encoded, seed)
        if _checkpoint.digest(bound.metadata.encode("utf-8")) != metadata["layout_sha256"]:
            raise ValueError("Checkpoint parameter layout does not match")
        return library, bound, encoded

    @staticmethod
    def _metadata(kind, model, library, data, seed, settings, layout):
        return {
            "kind": kind,
            "environment": _checkpoint.environment(),
            "model_fingerprint": model.fingerprint,
            "library_sha256": _checkpoint.library_digest(library),
            "layout_sha256": _checkpoint.digest(layout.encode("utf-8")),
            "data": deepcopy(data),
            "data_sha256": _checkpoint.digest(_checkpoint.canonical_json(data)),
            "seed": seed,
            "settings": settings.copy(),
        }

    def _initial_context(self, kind, service, model, data, seed, settings, initial):
        data = _json_mapping(data)
        seed = _seed(seed)
        library = model._service_library(service)
        _check_threads(library, settings)
        encoded = _checkpoint.canonical_json(data).decode("utf-8")
        # The auxiliary context is not the minimizer's model. Binding with the
        # same seed reproduces transformed data, including its RNG operations.
        bound = library.bind(encoded, seed)
        if isinstance(initial, Mapping) or isinstance(initial, (str, PathLike)):
            initial = bound.unconstrain(_checkpoint.canonical_json(_json_mapping(initial)).decode())
        elif initial is None:
            initial = np.zeros(bound.num_params, dtype=np.float64)
        initial = np.array(initial, dtype=np.float64, order="C", copy=True)
        if initial.shape != (bound.num_params,) or not np.isfinite(initial).all():
            raise ValueError("Initial position must be a finite unconstrained vector of model size")
        metadata = self._metadata(kind, model, library, data, seed, settings, bound.metadata)
        return library, bound, encoded, initial, metadata

    def _initialize(self, model, library, metadata, native, bound):
        self._lock = RLock()
        self._model = model
        self._library = library
        self._metadata_value = metadata
        # All inference options and bound data are fixed for the session's
        # lifetime. Public metadata is always returned as a detached copy.
        self._encoded_checkpoint_metadata = None
        self._native = native
        self._bound = bound
        self._names = tuple(
            line.split("\t")[1] for line in bound.metadata.splitlines() if line.startswith("U\t")
        )
        if len(self._names) != bound.num_params:
            raise ValueError("Unconstrained parameter names do not match model dimensions")

    def _require_open(self):
        if self._native is None:
            raise RuntimeError("Algorithm session is closed")

    def _iteration(self):
        with self._lock:
            self._require_open()
            if getattr(self._native, "supports_cursor", lambda: False)():
                return self._native.cursor()[0]
            return self._native.inspect()[0]

    @property
    def cursor(self):
        """Inspect scalar continuation progress without copying numerical arrays."""
        from ._continuation import cursor

        return cursor(self)

    @property
    def metadata(self):
        """Detached checkpoint provenance, including the original bound data."""
        return deepcopy(self._metadata_value)

    def step(self):
        """Perform one native step (unless the algorithm has terminated)."""
        return self.advance(1)

    def _traced_step(self, n, max_events, phase):
        from ._evaluation_trace import EvaluationTrace, _limit

        limit = _limit(max_events)
        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            kind = self._metadata_value["kind"]
            if kind not in {"optimizer", "variational", "pathfinder"}:
                raise ValueError("Native evaluation tracing is not supported for this algorithm")
            if kind == "variational":
                snapshot = self.state
                if snapshot.adapting != (phase == "adapt"):
                    raise ValueError("Use adapt_traced during deferred eta adaptation only")
                if phase == "adapt":
                    n = min(n, snapshot.adaptation.remaining_upper_bound)
            elif phase != "advance":
                raise ValueError("Only ADVI supports an adaptation trace")
            rows, seen = self._native.step_trace(n, limit)
            task = self._metadata_value["settings"].get("chain", 1)
            trace = EvaluationTrace(task, phase, rows, seen, limit)
            return self.state, trace

    def advance_traced(self, n=1, *, max_events=10000):
        """Advance and return (state, bounded native evaluation trace)."""
        return self._traced_step(n, max_events, "advance")

    def save(self, path, *, overwrite=False):
        """Atomically save all numerical algorithm state, not just its position."""
        with self._lock:
            self._require_open()
            _checkpoint._verify_libraries((self,))
            if self._encoded_checkpoint_metadata is None:
                self._encoded_checkpoint_metadata = _checkpoint.canonical_json(self._metadata_value)
            return _checkpoint._write_encoded_checkpoint(
                path,
                self._encoded_checkpoint_metadata,
                self._native.checkpoint(),
                overwrite=overwrite,
            )

    def checkpoint(self, path, *, overwrite=False):
        """Alias for save(); checkpoints can only be made between steps."""
        return self.save(path, overwrite=overwrite)

    def close(self):
        """Release the explicit native algorithm and its auxiliary bound context."""
        with self._lock:
            self._native = None
            self._bound = None

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()


class OptimizerSession(_ExplicitSession):
    """An explicitly owned Stan LBFGS/BFGS/Newton optimizer, without a service worker.

    The native minimizer performs the same upstream steps and line searches as
    optimize(). Call advance(n) repeatedly: no fixed iteration budget is built
    into the object. Convergence or a line-search failure still terminates it.

    Only complete iteration boundaries can be checkpointed. Restore requires
    the same model binary, Stan versions, data, settings and compatible runtime
    environment. No generated quantities are evaluated during a step. Snapshot
    result() may evaluate them with a separate, explicit seed. A checkpoint
    is not a history archive and never stores or reloads executable code.
    """

    def __init__(
        self,
        model,
        data=None,
        *,
        initial=None,
        seed=None,
        algorithm="LBFGS",
        jacobian=False,
        history_size=5,
        init_alpha=0.001,
        tol_obj=None,
        tol_rel_obj=1e4,
        tol_grad=1e-8,
        tol_rel_grad=1e7,
        tol_param=1e-8,
        threads=1,
    ):
        _check_model(model)
        settings = _settings(
            algorithm,
            jacobian,
            history_size,
            init_alpha,
            tol_obj,
            tol_rel_obj,
            tol_grad,
            tol_rel_grad,
            tol_param,
            threads=threads,
        )
        library, bound, encoded, initial, metadata = self._initial_context(
            "optimizer", "optimize", model, data, seed, settings, initial
        )
        native = library.optimizer(encoded, metadata["seed"], settings, initial, None)
        self._initialize(model, library, metadata, native, bound)

    @classmethod
    def restore(cls, model, path):
        """Restore a trusted checkpoint with a compatible already-compiled model."""
        return cls._restore(model, *_checkpoint.read_checkpoint(path))

    @classmethod
    def _restore(cls, model, metadata, state):
        library, bound, encoded = cls._restore_context(model, metadata, "optimizer", "optimize")
        settings = metadata["settings"]
        if not _settings_keys(
            settings,
            {
                "algorithm",
                "jacobian",
                "history_size",
                "init_alpha",
                "tol_obj",
                "tol_rel_obj",
                "tol_grad",
                "tol_rel_grad",
                "tol_param",
            },
        ):
            raise ValueError("Invalid checkpoint optimizer settings")
        algorithms = {code: name for name, code in _ALGORITHMS.items()}
        if settings["algorithm"] not in algorithms or settings["jacobian"] not in (0, 1):
            raise ValueError("Invalid checkpoint optimizer algorithm")
        normalized = _settings(
            algorithms[settings["algorithm"]],
            settings["jacobian"],
            settings["history_size"],
            settings["init_alpha"],
            settings["tol_obj"],
            settings["tol_rel_obj"],
            settings["tol_grad"],
            settings["tol_rel_grad"],
            settings["tol_param"],
            threads=settings.get("threads_per_chain", 1),
        )
        if normalized != settings:
            raise ValueError("Invalid checkpoint optimizer settings")
        seed = metadata["seed"]
        native = library.optimizer(encoded, seed, normalized, None, state)
        result = cls.__new__(cls)
        result._initialize(model, library, metadata, native, bound)
        return result

    @property
    def state(self):
        """Copy the current iterate and native gradient without reevaluation."""
        with self._lock:
            self._require_open()
            iteration, evaluations, code, lp, x, g = self._native.inspect()
            x.setflags(write=False)
            g.setflags(write=False)
            details = self._native.details()
            supported = (
                len(details) == 2 and getattr(self._native, "supports_evaluations", lambda: False)()
            )
            attempts, search = (int(details[0]), int(details[1])) if supported else (0, 0)
            return OptimizerState(
                iteration, evaluations, code, lp, x, g, self._names, attempts, search, supported
            )

    def advance(self, n=1):
        """Perform up to n additional native steps; stop early on termination."""
        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            self._native.step(n)
            return self.state

    def _evaluation_state(self):
        state = self.state
        if not state.supports_evaluations:
            raise ValueError("Evaluation continuation requires a rebuilt optimizer model")
        if state.termination_code:
            raise ValueError("Optimizer has terminated")
        return state

    def advance_evaluations(self, n=1):
        """Advance at most n evaluations, stopping at one completed optimizer step."""
        return self._advance_evaluations(n, None)

    def advance_evaluations_traced(self, n=1, *, max_events=10000):
        """Return the state and just the newly evaluated line-search trials."""
        from ._evaluation_trace import _limit

        return self._advance_evaluations(n, _limit(max_events))

    def _advance_evaluations(self, n, limit):
        from ._evaluation_trace import EvaluationTrace

        n = _int(n, "n", 1)
        with self._lock:
            self._evaluation_state()
            rows = self._native.evaluate_steps(n, 0 if limit is None else limit)
            state = self.state
            if limit is None:
                return state
            values, seen = rows
            return state, EvaluationTrace(1, "advance", values, seen, limit)

    def iter_states(self, n, *, block_size=1):
        """Yield detached states after each completed block; stop on convergence."""
        n = _int(n, "n", 1)
        size = _int(block_size, "block_size", 1)
        while n:
            count = min(n, size)
            if self.state.termination_code != 0:
                return
            state = self.advance(count)
            yield state
            if state.termination_code != 0:
                return
            n -= count

    def result(self, *, include_generated=False, seed=None, coords=None, dims=None):
        """Produce a point-estimate result at the current iterate, even before convergence.

        Generated quantities are opt-in and use an independent seed. Calling
        this method never changes the optimization state or evaluation counter.
        """
        with self._lock:
            snapshot = self.state
            meta = self._metadata_value
            seed = meta["seed"] if seed is None else _seed(seed)
            values = self._bound.constrain(snapshot.position, seed, 1, True, include_generated)
            layout, _ = _Layout.from_metadata(
                self._bound.metadata, OPT_COLUMNS, save_generated=include_generated
            )
            parameters, _ = _Layout.from_metadata(self._bound.metadata, (), parameters_only=True)
            raw = np.concatenate(([snapshot.lp, snapshot.termination_code], values))[None, None, :]
            algorithm = next(
                k for k, v in _ALGORITHMS.items() if v == meta["settings"]["algorithm"]
            )
            fit = StanOptimization(
                raw,
                layout,
                parameters,
                jacobian=bool(meta["settings"]["jacobian"]),
                algorithm=algorithm,
                seed=meta["seed"],
                data=deepcopy(meta["data"]),
                messages=[],
                model_name=self._model.model_name,
                model_code=self._model.model_code,
            )
            fit._inference_settings = {
                **meta["settings"],
                "algorithm": algorithm,
                "iter": snapshot.iteration,
                "stateful": True,
                "evaluations": snapshot.evaluations,
                "threads": self._metadata_value["settings"].get("threads_per_chain", 1),
                "include_generated": include_generated,
                "generated_seed": seed,
            }
            return self._model._record_result_provenance(fit.set_labels(coords=coords, dims=dims))


def load_checkpoint(path, *, model):
    """Load a trusted native algorithm checkpoint for its exact model."""
    metadata, state = _checkpoint.read_checkpoint(path)
    if not isinstance(metadata, dict):
        raise ValueError("Invalid checkpoint metadata")
    if metadata.get("kind") == "optimizer":
        return OptimizerSession._restore(model, metadata, state)
    if metadata.get("kind") == "variational":
        from ._variational_state import VariationalSession

        return VariationalSession._restore(model, metadata, state)
    if metadata.get("kind") == "sampler":
        from ._sampler_state import SamplerSession

        return SamplerSession._restore(model, metadata, state)
    if metadata.get("kind") == "sampler_collection":
        from ._sampler_collection import SamplerCollection

        return SamplerCollection._restore(model, metadata, state)
    if metadata.get("kind") in {"pathfinder", "pathfinder_collection"}:
        from ._pathfinder_state import PathfinderCollection, PathfinderSession

        cls = PathfinderSession if metadata["kind"] == "pathfinder" else PathfinderCollection
        return cls._restore(model, metadata, state)
    raise ValueError("Unknown checkpoint algorithm kind")
