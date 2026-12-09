"""Stepwise native Stan quasi-Newton optimizers and exact state checkpoints."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from os import PathLike
from threading import RLock

import numpy as np

from . import _checkpoint
from .fit import OPT_COLUMNS, StanOptimization, _Layout
from .model import _int, _json_mapping, _optimizer_options, _real, _seed

_ALGORITHMS = {"LBFGS": 2, "BFGS": 3}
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
            attrs={"status": self.status},
        )


def _check_model(model):
    from .model import StanModel

    if not isinstance(model, StanModel):
        raise TypeError("Expected a compiled StanModel")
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
):
    algorithm = algorithm.upper()
    if algorithm not in _ALGORITHMS:
        raise ValueError("Explicit optimizer supports LBFGS and BFGS")
    return {
        **_optimizer_options(
            history_size, init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param
        ),
        "init_alpha": _real(init_alpha, "init_alpha", strict=True),
        "algorithm": _ALGORITHMS[algorithm],
        "jacobian": int(bool(jacobian)),
    }


class OptimizerSession:
    """An explicitly owned Stan LBFGS/BFGS minimizer, without a service worker.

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
        tol_obj=1e-12,
        tol_rel_obj=1e4,
        tol_grad=1e-8,
        tol_rel_grad=1e7,
        tol_param=1e-8,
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
        )
        data = _json_mapping(data)
        seed = _seed(seed)
        library = model._service_library("optimize")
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
        metadata = self._metadata(model, library, data, seed, settings, bound.metadata)
        native = library.optimizer(encoded, seed, settings, initial, None)
        self._initialize(model, library, metadata, native, bound)

    @staticmethod
    def _metadata(model, library, data, seed, settings, layout):
        return {
            "kind": "optimizer",
            "environment": _checkpoint.environment(),
            "model_fingerprint": model.fingerprint,
            "library_sha256": _checkpoint.library_digest(library),
            "layout_sha256": _checkpoint.digest(layout.encode("utf-8")),
            "data": deepcopy(data),
            "data_sha256": _checkpoint.digest(_checkpoint.canonical_json(data)),
            "seed": seed,
            "settings": settings.copy(),
        }

    def _initialize(self, model, library, metadata, native, bound):
        self._lock = RLock()
        self._model = model
        self._library = library
        self._metadata_value = metadata
        self._native = native
        self._bound = bound
        self._names = tuple(
            line.split("\t")[1] for line in bound.metadata.splitlines() if line.startswith("U\t")
        )
        if len(self._names) != bound.num_params:
            raise ValueError("Unconstrained parameter names do not match model dimensions")

    @classmethod
    def restore(cls, model, path):
        """Restore a trusted checkpoint with a compatible already-compiled model."""
        _check_model(model)
        metadata, state = _checkpoint.read_checkpoint(path)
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
        if set(metadata) != expected_keys or metadata["kind"] != "optimizer":
            raise ValueError("Not an optimizer checkpoint")
        if metadata["environment"] != _checkpoint.environment():
            raise ValueError("Checkpoint runtime environment does not match")
        if metadata["model_fingerprint"] != model.fingerprint:
            raise ValueError("Checkpoint model fingerprint does not match")
        data = _json_mapping(metadata["data"])
        if _checkpoint.digest(_checkpoint.canonical_json(data)) != metadata["data_sha256"]:
            raise ValueError("Checkpoint data fingerprint does not match")
        seed = _seed(metadata["seed"])
        settings = metadata["settings"]
        if not isinstance(settings, dict) or set(settings) != {
            "algorithm",
            "jacobian",
            "history_size",
            "init_alpha",
            "tol_obj",
            "tol_rel_obj",
            "tol_grad",
            "tol_rel_grad",
            "tol_param",
        }:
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
        )
        if normalized != settings:
            raise ValueError("Invalid checkpoint optimizer settings")
        library = model._service_library("optimize")
        if _checkpoint.library_digest(library) != metadata["library_sha256"]:
            raise ValueError("Checkpoint requires the exact compiled model binary")
        encoded = _checkpoint.canonical_json(data).decode("utf-8")
        bound = library.bind(encoded, seed)
        if _checkpoint.digest(bound.metadata.encode("utf-8")) != metadata["layout_sha256"]:
            raise ValueError("Checkpoint parameter layout does not match")
        native = library.optimizer(encoded, seed, normalized, None, state)
        result = cls.__new__(cls)
        result._initialize(model, library, metadata, native, bound)
        return result

    def _require_open(self):
        if self._native is None:
            raise RuntimeError("Optimizer session is closed")

    @property
    def metadata(self):
        """Detached checkpoint provenance, including the original bound data."""
        return deepcopy(self._metadata_value)

    @property
    def state(self):
        """Copy the current iterate and native gradient without reevaluation."""
        with self._lock:
            self._require_open()
            iteration, evaluations, code, lp, x, g = self._native.inspect()
            x.setflags(write=False)
            g.setflags(write=False)
            return OptimizerState(iteration, evaluations, code, lp, x, g, self._names)

    def advance(self, n=1):
        """Perform up to n additional native steps; stop early on termination."""
        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            self._native.step(n)
            return self.state

    def step(self):
        """Perform one native step, or return the already converged state."""
        return self.advance(1)

    def save(self, path, *, overwrite=False):
        """Atomically save all numerical optimizer state, not just its position."""
        with self._lock:
            self._require_open()
            if _checkpoint.library_digest(self._library) != self._metadata_value["library_sha256"]:
                raise RuntimeError("Compiled model file changed after optimizer construction")
            return _checkpoint.write_checkpoint(
                path, self._metadata_value, self._native.checkpoint(), overwrite=overwrite
            )

    def checkpoint(self, path, *, overwrite=False):
        """Alias for save(); checkpoints can only be made between steps."""
        return self.save(path, overwrite=overwrite)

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
                "threads": 1,
                "include_generated": include_generated,
                "generated_seed": seed,
            }
            return self._model._record_result_provenance(fit.set_labels(coords=coords, dims=dims))

    def close(self):
        """Release the explicit native minimizer and its auxiliary bound context."""
        with self._lock:
            self._native = None
            self._bound = None

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()


def load_checkpoint(path, *, model):
    """Load a trusted native algorithm checkpoint (currently LBFGS or BFGS)."""
    return OptimizerSession.restore(model, path)
