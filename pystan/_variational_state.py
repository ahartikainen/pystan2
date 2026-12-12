"""Stepwise native ADVI with stochastic ascent checkpoints."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from . import _checkpoint
from ._optimizer_state import _check_model, _ExplicitSession, _settings_keys, _thread_settings
from ._stream import allocate_draws
from .fit import VI_COLUMNS, _Layout
from .model import _int, _real, _seed

_ALGORITHMS = {"meanfield": 5, "fullrank": 6}


def _settings(
    algorithm,
    eta,
    adapt_engaged,
    adapt_iter,
    grad_samples,
    elbo_samples,
    eval_elbo,
    defer_adaptation=False,
    threads=1,
):
    if not isinstance(algorithm, str) or algorithm.lower() not in _ALGORITHMS:
        raise ValueError("Explicit ADVI supports meanfield and fullrank")
    if not isinstance(adapt_engaged, (bool, np.bool_)):
        raise ValueError("adapt_engaged must be boolean")
    if not isinstance(defer_adaptation, (bool, np.bool_)) or (
        defer_adaptation and not adapt_engaged
    ):
        raise ValueError("defer_adaptation requires adapt_engaged=True")
    return {
        **_thread_settings(threads),
        "algorithm": _ALGORITHMS[algorithm.lower()],
        "eta": _real(eta, "eta", strict=True),
        "adapt": 2 if defer_adaptation else int(adapt_engaged),
        "adapt_iterations": _int(adapt_iter, "adapt_iter", 1, (2**31 - 1) // 5),
        "grad_samples": _int(grad_samples, "grad_samples", 1, (2**31 - 1) // 10),
        "elbo_samples": _int(elbo_samples, "elbo_samples", 1),
        "eval_elbo": _int(eval_elbo, "eval_elbo", 1),
    }


_ETA_GRID = (100.0, 10.0, 1.0, 0.1, 0.01)


@dataclass(frozen=True)
class EtaAdaptationState:
    """Progress of the deferred Stan eta grid search, not posterior training."""

    active: bool
    trials_completed: int
    candidate_iteration: int
    iterations_per_candidate: int
    initial_elbo: float
    candidate_elbos: tuple[float | None, ...]
    selected_eta: float | None

    @property
    def candidate_eta(self):
        return _ETA_GRID[self.trials_completed] if self.active else None

    @property
    def updates_completed(self):
        return self.trials_completed * self.iterations_per_candidate + self.candidate_iteration

    @property
    def remaining_upper_bound(self):
        return 5 * self.iterations_per_candidate - self.updates_completed if self.active else 0

    def to_xarray(self):
        """Completed grid evaluations, with failed candidates indicated separately."""
        import xarray as xr

        return xr.Dataset(
            {
                "elbo": ("candidate", [np.nan if v is None else v for v in self.candidate_elbos]),
                "failed": ("candidate", [v is None for v in self.candidate_elbos]),
            },
            coords={
                "candidate": np.arange(self.trials_completed),
                "eta": ("candidate", list(_ETA_GRID[: self.trials_completed])),
            },
            attrs={
                "initial_elbo": self.initial_elbo,
                "active": int(self.active),
                "candidate_iteration": self.candidate_iteration,
                "iterations_per_candidate": self.iterations_per_candidate,
                "selected_eta": np.nan if self.selected_eta is None else self.selected_eta,
            },
        )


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
    adaptation: EtaAdaptationState | None = None
    evaluation_phase: str | None = None
    evaluations_completed: int = 0
    evaluations_dropped: int = 0
    evaluation_attempts: int = 0
    supports_evaluations: bool = False

    @property
    def update_in_flight(self):
        """Whether a Monte Carlo update has not yet been committed."""
        return self.evaluation_phase is not None

    @property
    def adapting(self):
        return self.adaptation is not None and self.adaptation.active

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
                "adapting": int(self.adapting),
                "evaluation_phase": self.evaluation_phase or "idle",
                "evaluations_completed": self.evaluations_completed,
                "evaluations_dropped": self.evaluations_dropped,
                "evaluation_attempts": self.evaluation_attempts,
                "scale_kind": "log_std" if self.algorithm == "meanfield" else "lower_factor",
            },
        )


class VariationalSession(_ExplicitSession):
    """Own Stan's ADVI distribution, squared-gradient accumulator and RNG.

    By default, native eta adaptation finishes during creation. Set
    defer_adaptation=True to advance the adaptation with adapt(n) and save
    its state between stochastic updates. Each subsequent
    advance(n) runs exactly n stochastic-gradient updates, using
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
        defer_adaptation=False,
        grad_samples=1,
        elbo_samples=100,
        eval_elbo=100,
        threads=1,
    ):
        _check_model(model)
        settings = _settings(
            algorithm,
            eta,
            adapt_engaged,
            adapt_iter,
            grad_samples,
            elbo_samples,
            eval_elbo,
            defer_adaptation,
            threads=threads,
        )
        library, bound, encoded, initial, metadata = self._initial_context(
            "variational", "variational", model, data, seed, settings, initial
        )
        native = library.algorithm_state(encoded, metadata["seed"], settings, initial, None)
        self._initialize(model, library, metadata, native, bound)

    @classmethod
    def restore(cls, model, path):
        """Restore ADVI at an iteration or MC-attempt boundary with its original RNG state."""
        return cls._restore(model, *_checkpoint.read_checkpoint(path))

    @classmethod
    def _restore(cls, model, metadata, state):
        library, bound, encoded = cls._restore_context(
            model, metadata, "variational", "variational"
        )
        settings = metadata["settings"]
        if not _settings_keys(
            settings,
            {
                "algorithm",
                "eta",
                "adapt",
                "adapt_iterations",
                "grad_samples",
                "elbo_samples",
                "eval_elbo",
            },
        ):
            raise ValueError("Invalid checkpoint ADVI settings")
        algorithms = {code: name for name, code in _ALGORITHMS.items()}
        if settings["algorithm"] not in algorithms or settings["adapt"] not in (0, 1, 2):
            raise ValueError("Invalid checkpoint ADVI family or adaptation")
        normalized = _settings(
            algorithms[settings["algorithm"]],
            settings["eta"],
            bool(settings["adapt"]),
            settings["adapt_iterations"],
            settings["grad_samples"],
            settings["elbo_samples"],
            settings["eval_elbo"],
            settings["adapt"] == 2,
            threads=settings.get("threads_per_chain", 1),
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
            iteration, _, code, elbo, mean, gradient = self._native.inspect()
            details = self._native.details()
            settings = self._metadata_value["settings"]
            algorithm = "meanfield" if settings["algorithm"] == 5 else "fullrank"
            n = len(self._names)
            width = n if algorithm == "meanfield" else n * n
            size = 1 + 3 * width + n
            if len(details) not in (size + 9, size + 13) or code not in (0, 1):
                raise RuntimeError("Wrong native ADVI details shape")
            eta = float(details[0])
            scale, scale_grad, mean_acc, scale_acc = np.split(
                details[1:size], [width, 2 * width, 2 * width + n]
            )
            if algorithm == "fullrank":
                scale, scale_grad, scale_acc = (
                    v.reshape(n, n, order="F") for v in (scale, scale_grad, scale_acc)
                )
            for values in (details, mean, gradient, scale, scale_grad, mean_acc, scale_acc):
                values.setflags(write=False)
            adaptation = None
            if settings["adapt"] == 2:
                trials, within = (int(v) for v in details[size : size + 2])
                limit = settings["adapt_iterations"]
                if not 0 <= trials <= 5 or not 0 <= within < limit or (code and trials == 5):
                    raise RuntimeError("Invalid native adaptation counters")
                adaptation = EtaAdaptationState(
                    bool(code),
                    trials,
                    within,
                    limit,
                    float(details[size + 2]),
                    tuple(
                        None if v == -np.finfo(np.float64).max else float(v)
                        for v in details[size + 4 : size + 4 + trials]
                    ),
                    None if code else float(details[size + 3]),
                )
            elif code:
                raise RuntimeError("Unexpected native ADVI adaptation phase")
            supports = (
                len(details) == size + 13
                and getattr(self._native, "supports_evaluations", lambda: False)()
            )
            phase, completed, dropped, attempts = (0, 0, 0, 0)
            if len(details) == size + 13:
                phase, completed, dropped, attempts = map(int, details[size + 9 :])
                if phase not in (0, 1, 2) or min(completed, dropped, attempts) < 0:
                    raise RuntimeError("Invalid native ADVI evaluation cursor")
                if (
                    phase == 0 and (completed or dropped or attempts)
                ) or attempts < completed + dropped:
                    raise RuntimeError("Invalid native ADVI evaluation counters")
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
                adaptation,
                {0: None, 1: "gradient", 2: "elbo"}[phase],
                completed,
                dropped,
                attempts,
                supports,
            )

    def _evaluation_state(self):
        state = self.state
        if not state.supports_evaluations:
            raise RuntimeError(
                "Model binary or Python bridge lacks ADVI Monte Carlo continuation; rebuild both"
            )
        return state

    def advance_evaluations(self, n=1):
        """Execute at most n Monte Carlo attempts of a single ADVI update.

        Dropped evaluations count toward the budget. The last completed
        approximation remains visible until the gradient update and any
        scheduled ELBO estimate finish. Works during deferred eta tuning as
        well as main ascent. Unused budget never starts another update.
        """
        return self._advance_evaluations(n, None)

    def advance_evaluations_traced(self, n=1, *, max_events=10000):
        """Return (state, trace) of just the newly executed evaluations."""
        from ._evaluation_trace import _limit

        return self._advance_evaluations(n, _limit(max_events))

    def _advance_evaluations(self, n, limit):
        from ._evaluation_trace import EvaluationTrace

        n = _int(n, "n", 1)
        with self._lock:
            before = self._evaluation_state()
            rows = self._native.evaluate_steps(n, 0 if limit is None else limit)
            after = self.state
            if limit is None:
                return after
            values, seen = rows
            return after, EvaluationTrace(
                1, "adapt" if before.adapting else "advance", values, seen, limit
            )

    def adapt(self, n=None):
        """Advance up to n eta-search updates, or finish the remaining search.

        Stops at selection even when the requested budget exceeds the number
        of remaining updates. No posterior ascent iterations are consumed.
        """
        with self._lock:
            state = self.state
            if not state.adapting:
                raise ValueError("No deferred eta adaptation remains")
            budget = state.adaptation.remaining_upper_bound
            n = budget if n is None else min(budget, _int(n, "n", 1))
            self._native.step(n)
            return self.state

    def adapt_traced(self, n=None, *, max_events=10000):
        """Advance deferred eta adaptation and return its native evaluation trace."""
        with self._lock:
            state = self.state
            if not state.adapting:
                raise ValueError("No deferred eta adaptation remains")
            budget = state.adaptation.remaining_upper_bound
            return self._traced_step(budget if n is None else n, max_events, "adapt")

    def advance(self, n=1):
        """Run n more native updates, with the original eta and RNG trajectory."""
        n = _int(n, "n", 1)
        with self._lock:
            if self.state.adapting:
                raise ValueError("Finish eta adaptation with adapt() before advance()")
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
            if snapshot.adapting:
                raise ValueError("Finish eta adaptation before producing draws")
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
                "threads": self._metadata_value["settings"].get("threads_per_chain", 1),
            }
            return self._model._record_result_provenance(fit.set_labels(coords=coords, dims=dims))
