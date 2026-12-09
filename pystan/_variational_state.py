"""Stepwise native ADVI with stochastic ascent checkpoints."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from . import _checkpoint
from ._optimizer_state import _check_model, _ExplicitSession
from ._stream import allocate_draws
from .fit import VI_COLUMNS, _Layout
from .model import _int, _real, _seed

_ALGORITHMS = {"meanfield": 5, "fullrank": 6}


def _settings(algorithm, eta, adapt_engaged, adapt_iter, grad_samples, elbo_samples, eval_elbo):
    if not isinstance(algorithm, str) or algorithm.lower() not in _ALGORITHMS:
        raise ValueError("Explicit ADVI supports meanfield and fullrank")
    if not isinstance(adapt_engaged, (bool, np.bool_)):
        raise ValueError("adapt_engaged must be boolean")
    return {
        "algorithm": _ALGORITHMS[algorithm.lower()],
        "eta": _real(eta, "eta", strict=True),
        "adapt": int(adapt_engaged),
        "adapt_iterations": _int(adapt_iter, "adapt_iter", 1, (2**31 - 1) // 5),
        "grad_samples": _int(grad_samples, "grad_samples", 1, (2**31 - 1) // 10),
        "elbo_samples": _int(elbo_samples, "elbo_samples", 1),
        "eval_elbo": _int(eval_elbo, "eval_elbo", 1),
    }


@dataclass(frozen=True, eq=False)
class VariationalState:
    """Detached state of ADVI at a completed stochastic ascent iteration."""

    iteration: int
    elbo: float | None
    elbo_iteration: int | None
    eta: float
    algorithm: str
    mean: np.ndarray
    scale: np.ndarray
    mean_gradient: np.ndarray
    scale_gradient: np.ndarray
    mean_squared_gradient: np.ndarray
    scale_squared_gradient: np.ndarray
    parameter_names: tuple[str, ...]

    def covariance(self):
        """Reconstruct the unconstrained Gaussian covariance on demand."""
        if self.algorithm == "meanfield":
            return np.diag(np.exp(2 * self.scale))
        return self.scale @ self.scale.T

    def to_xarray(self):
        """Labeled unconstrained variational parameters and ascent accumulator."""
        import xarray as xr

        parameter = "unconstrained_parameter"
        second = "unconstrained_parameter_2"
        dims = (parameter,) if self.algorithm == "meanfield" else (parameter, second)
        coords = {parameter: list(self.parameter_names)}
        if self.algorithm == "fullrank":
            coords[second] = list(self.parameter_names)
        return xr.Dataset(
            {
                "mean": (parameter, self.mean),
                "scale": (dims, self.scale),
                "mean_gradient": (parameter, self.mean_gradient),
                "scale_gradient": (dims, self.scale_gradient),
                "mean_squared_gradient": (parameter, self.mean_squared_gradient),
                "scale_squared_gradient": (dims, self.scale_squared_gradient),
                "iteration": self.iteration,
                "eta": self.eta,
                "elbo": np.nan if self.elbo is None else self.elbo,
                "elbo_iteration": -1 if self.elbo_iteration is None else self.elbo_iteration,
            },
            coords=coords,
            attrs={
                "algorithm": self.algorithm,
                "scale_kind": "log_std" if self.algorithm == "meanfield" else "lower_factor",
            },
        )


class VariationalSession(_ExplicitSession):
    """Own Stan's ADVI distribution, squared-gradient accumulator and RNG.

    The native eta adaptation, if requested, finishes during creation. Each
    subsequent advance(n) runs exactly n stochastic-gradient updates, using
    the Stan update schedule and ELBO cadence. Unlike vi(), there is no
    automatic convergence rule tied to a predetermined maximum iteration count.
    Use the ELBO and state snapshots to decide when to stop. result() samples a
    separate RNG stream and never advances the training RNG.
    """

    def __init__(
        self,
        model,
        data=None,
        *,
        initial=None,
        seed=None,
        algorithm="meanfield",
        eta=1.0,
        adapt_engaged=True,
        adapt_iter=50,
        grad_samples=1,
        elbo_samples=100,
        eval_elbo=100,
    ):
        _check_model(model)
        settings = _settings(
            algorithm, eta, adapt_engaged, adapt_iter, grad_samples, elbo_samples, eval_elbo
        )
        library, bound, encoded, initial, metadata = self._initial_context(
            "variational", "variational", model, data, seed, settings, initial
        )
        native = library.algorithm_state(encoded, metadata["seed"], settings, initial, None)
        self._initialize(model, library, metadata, native, bound)

    @classmethod
    def restore(cls, model, path):
        """Restore ADVI at an iteration boundary with its original RNG state."""
        return cls._restore(model, *_checkpoint.read_checkpoint(path))

    @classmethod
    def _restore(cls, model, metadata, state):
        library, bound, encoded = cls._restore_context(
            model, metadata, "variational", "variational"
        )
        settings = metadata["settings"]
        if not isinstance(settings, dict) or set(settings) != {
            "algorithm",
            "eta",
            "adapt",
            "adapt_iterations",
            "grad_samples",
            "elbo_samples",
            "eval_elbo",
        }:
            raise ValueError("Invalid checkpoint ADVI settings")
        algorithms = {code: name for name, code in _ALGORITHMS.items()}
        if settings["algorithm"] not in algorithms or settings["adapt"] not in (0, 1):
            raise ValueError("Invalid checkpoint ADVI family or adaptation")
        normalized = _settings(
            algorithms[settings["algorithm"]],
            settings["eta"],
            bool(settings["adapt"]),
            settings["adapt_iterations"],
            settings["grad_samples"],
            settings["elbo_samples"],
            settings["eval_elbo"],
        )
        if normalized != settings:
            raise ValueError("Invalid checkpoint ADVI settings")
        native = library.algorithm_state(encoded, metadata["seed"], normalized, None, state)
        result = cls.__new__(cls)
        result._initialize(model, library, metadata, native, bound)
        return result

    @property
    def state(self):
        """Copy the distribution, gradient, accumulator and most recent ELBO."""
        with self._lock:
            self._require_open()
            iteration, _, _, elbo, mean, gradient = self._native.inspect()
            details = self._native.details()
            settings = self._metadata_value["settings"]
            algorithm = "meanfield" if settings["algorithm"] == 5 else "fullrank"
            n = len(self._names)
            width = n if algorithm == "meanfield" else n * n
            if len(details) != 1 + 3 * width + n:
                raise RuntimeError("Wrong native ADVI details shape")
            eta = float(details[0])
            scale, scale_grad, mean_acc, scale_acc = np.split(
                details[1:], [width, 2 * width, 2 * width + n]
            )
            if algorithm == "fullrank":
                scale, scale_grad, scale_acc = (
                    v.reshape(n, n, order="F") for v in (scale, scale_grad, scale_acc)
                )
            for values in (details, mean, gradient, scale, scale_grad, mean_acc, scale_acc):
                values.setflags(write=False)
            last = (iteration // settings["eval_elbo"]) * settings["eval_elbo"]
            return VariationalState(
                iteration,
                float(elbo) if last else None,
                last if last else None,
                eta,
                algorithm,
                mean,
                scale,
                gradient,
                scale_grad,
                mean_acc,
                scale_acc,
                self._names,
            )

    def advance(self, n=1):
        """Run n more native updates, with the original eta and RNG trajectory."""
        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            self._native.step(n)
            return self.state

    def iter_states(self, n, *, block_size=100):
        """Yield detached stochastic-ascent snapshots at completed block boundaries."""
        n = _int(n, "n", 1)
        size = _int(block_size, "block_size", 1)
        while n:
            count = min(n, size)
            yield self.advance(count)
            n -= count

    def result(self, draws=1000, *, seed=None, coords=None, dims=None, draws_path=None):
        """Draw from the current approximation using a separate output RNG."""
        draws = _int(draws, "draws", 1, 2**31 - 2)
        with self._lock:
            snapshot = self.state
            meta = self._metadata_value
            seed = _seed(seed)
            layout, _ = _Layout.from_metadata(self._bound.metadata, VI_COLUMNS)
            raw, marker = allocate_draws((draws + 1, 1, len(layout.columns)), draws_path)
            self._native.draw_into(raw, 0, seed)
            fit = self._model._service_fit(
                (
                    raw,
                    layout,
                    self._bound.metadata,
                    deepcopy(meta["data"]),
                    seed,
                    "",
                    None,
                    marker,
                    None,
                    None,
                ),
                "advi_" + snapshot.algorithm,
                drop_first=True,
            )
            fit._inference_settings = {
                "algorithm": snapshot.algorithm,
                "iter": snapshot.iteration,
                "eta": snapshot.eta,
                "eval_elbo": meta["settings"]["eval_elbo"],
                "elbo": snapshot.elbo,
                "elbo_iteration": snapshot.elbo_iteration,
                "training_seed": meta["seed"],
                "stateful": True,
                "threads": 1,
            }
            return self._model._record_result_provenance(fit.set_labels(coords=coords, dims=dims))
