"""Explicit NUTS/static HMC, adaptive warmup and optional static HMC substeps."""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _build, _checkpoint
from ._optimizer_state import _check_model, _ExplicitSession, _settings_keys, _thread_settings
from ._stream import allocate_draws, complete_draws
from ._tuning import METRICS, SamplingTuning, metric_array
from .fit import NUTS_COLUMNS, STATIC_COLUMNS, StanMCMC, _Layout
from .model import _METRIC_SERVICES, _int, _real


def _settings(
    metric,
    stepsize,
    stepsize_jitter,
    max_depth,
    chain_id,
    num_warmup=0,
    adapt_delta=0.8,
    adapt_gamma=0.05,
    adapt_kappa=0.75,
    adapt_t0=10.0,
    adapt_init_buffer=75,
    adapt_term_buffer=50,
    adapt_window=25,
    *,
    algorithm="nuts",
    int_time=None,
    defer_stepsize_search=False,
    threads_per_chain=1,
):
    if algorithm not in {"nuts", "hmc", "static"}:
        raise ValueError("Explicit sampler algorithm must be nuts or static/hmc")
    static = algorithm != "nuts"
    if not static and int_time is not None:
        raise ValueError("int_time is only applicable to static HMC")
    if static and max_depth != 10:
        raise ValueError("max_depth is only applicable to NUTS")
    if metric not in METRICS:
        raise ValueError("Unknown sampler metric")
    jitter = _real(stepsize_jitter, "stepsize_jitter", upper=1)
    if jitter == 1:
        raise ValueError("stepsize_jitter must be less than one")
    warmup = _int(num_warmup, "num_warmup", 0, 1 << 29)
    if type(defer_stepsize_search) is not bool or (defer_stepsize_search and not warmup):
        raise ValueError("Deferred step-size search requires adaptive warmup")
    delta = _real(adapt_delta, "adapt_delta", upper=1, strict=True)
    if delta == 1:
        raise ValueError("adapt_delta must be less than one")
    step = _real(stepsize, "stepsize", upper=1e7 if warmup else float("inf"), strict=True)
    integration = (
        _real(1.0 if int_time is None else int_time, "int_time", strict=True) if static else None
    )
    if static and integration / step >= 2**31 - 1:
        raise ValueError("Static HMC integration time / step size exceeds integer range")
    return {
        **_thread_settings(threads_per_chain),
        "algorithm": 9 if static else 0,
        **({"defer_stepsize_search": True} if defer_stepsize_search else {}),
        **({"int_time": integration} if static else {}),
        "metric": METRICS[metric],
        "stepsize": step,
        "jitter": jitter,
        "max_depth": _int(max_depth, "max_depth", 1, 30),
        "chain": _int(chain_id, "chain_id", 1, 2**32 - 1),
        "warmup": warmup,
        "adapt": int(warmup > 0),
        "delta": delta,
        "gamma": _real(adapt_gamma, "adapt_gamma", strict=True),
        "kappa": _real(adapt_kappa, "adapt_kappa", upper=1, strict=True),
        "t0": _real(adapt_t0, "adapt_t0", strict=True),
        "init_buffer": _int(adapt_init_buffer, "adapt_init_buffer", 0, 1 << 29),
        "term_buffer": _int(adapt_term_buffer, "adapt_term_buffer", 0, 1 << 29),
        "window": _int(adapt_window, "adapt_window", 1, 1 << 29),
    }


def _service(settings):
    return "static_hmc" if settings["algorithm"] == 9 else _METRIC_SERVICES[settings["metric"]]


def _metric(settings, value, n):
    if not n or (settings["metric"] == 2 and n * n > (1 << 25)):
        raise ValueError("Unsupported explicit sampler parameter dimension")
    name = next(k for k, v in METRICS.items() if v == settings["metric"])
    return metric_array(name, value, 1, n)[0]


def _native_settings(settings):
    metric = settings["inverse_metric"]
    return {
        **settings,
        "inverse_metric_json": None
        if metric is None or settings["metric"] == 1
        else json.dumps({"inv_metric": metric}, allow_nan=False),
    }


@dataclass(frozen=True, eq=False)
class SamplerState:
    """Last completed transition, plus an optional in-flight leapfrog cursor."""

    iteration: int
    lp: float
    accept_stat: float | None
    position: np.ndarray
    parameter_names: tuple[str, ...]
    chain_id: int
    metric: str
    step_size: float
    inverse_metric: np.ndarray
    num_warmup: int = 0
    algorithm: str = "nuts"
    integration_time: float | None = None
    leapfrog_steps: int | None = None
    # None means the compiled model does not expose leapfrog continuation.
    leapfrogs_completed: int | None = None
    nuts_ready: bool = False
    supports_stepsize_search: bool = False
    stepsize_search_active: bool = False
    stepsize_probes: int = 0
    pending_warmup_draw: bool = False

    @property
    def stepsize_search_phase(self):
        if self.stepsize_search_active:
            return "metric_window" if self.pending_warmup_draw else "initial"
        return None

    @property
    def trajectory_in_flight(self):
        """Whether the next transition has started but has not produced a draw."""
        return self.leapfrogs_completed is not None and self.leapfrogs_completed > 0

    @property
    def trajectory_ready(self):
        """All leapfrogs are complete; acceptance and draw publication are pending."""
        if self.pending_warmup_draw:
            return not self.stepsize_search_active
        return self.trajectory_in_flight and (
            self.nuts_ready
            if self.algorithm == "nuts"
            else self.leapfrogs_completed == self.leapfrog_steps
        )

    @property
    def warmup_completed(self):
        return min(self.iteration, self.num_warmup)

    @property
    def warmup_remaining(self):
        return self.num_warmup - self.warmup_completed

    @property
    def adapting(self):
        return self.warmup_remaining > 0

    @property
    def sampling_iteration(self):
        return max(0, self.iteration - self.num_warmup)

    def to_xarray(self):
        import xarray as xr

        parameter = "unconstrained_parameter"
        second = "unconstrained_parameter_2"
        coords = {parameter: list(self.parameter_names)}
        dims = (parameter,)
        if self.metric == "dense_e":
            dims = (parameter, second)
            coords[second] = list(self.parameter_names)
        return xr.Dataset(
            {
                "position": (parameter, self.position),
                "inverse_metric": (dims, self.inverse_metric),
                "lp": self.lp,
                "accept_stat": np.nan if self.accept_stat is None else self.accept_stat,
                "iteration": self.iteration,
                "step_size": self.step_size,
                "warmup_completed": self.warmup_completed,
                "warmup_remaining": self.warmup_remaining,
                "sampling_iteration": self.sampling_iteration,
                **(
                    {
                        "integration_time": self.integration_time,
                        "leapfrog_steps": self.leapfrog_steps,
                        **(
                            {"leapfrogs_completed": self.leapfrogs_completed}
                            if self.leapfrogs_completed is not None
                            else {}
                        ),
                    }
                    if self.algorithm == "static"
                    else {
                        "leapfrogs_completed": self.leapfrogs_completed,
                        "trajectory_ready": self.trajectory_ready,
                    }
                    if self.leapfrogs_completed is not None
                    else {}
                ),
            },
            coords=coords,
            attrs={
                "chain_id": self.chain_id,
                "metric": self.metric,
                "algorithm": self.algorithm,
                "num_warmup": self.num_warmup,
                "adapting": int(self.adapting),
                "stepsize_search_phase": self.stepsize_search_phase or "idle",
                "stepsize_probes": self.stepsize_probes,
                "pending_warmup_draw": int(self.pending_warmup_draw),
            },
        )


class _SamplerBlocks:
    """Publish bounded blocks at complete transition boundaries."""

    def _block_state(self):
        state = self.state
        return state[0] if isinstance(state, tuple) else state

    def iter_draws(self, n, *, block_size=1000, draws_directory=None, coords=None, dims=None):
        """Yield consecutive posterior blocks; stop consuming to suspend inference.

        Each completed block may use its own new memory-mapped .npy file.
        The caller can inspect, archive or checkpoint between yields. Do not
        advance the same session from another consumer during iteration.
        """
        n = _int(n, "n", 1)
        size = _int(block_size, "block_size", 1)
        directory = Path(draws_directory) if draws_directory is not None else None
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        while n:
            rows = min(size, n)
            start = self._block_state().sampling_iteration
            path = (
                None if directory is None else directory / f"posterior-{start}-{start + rows}.npy"
            )
            yield self.advance(rows, coords=coords, dims=dims, draws_path=path)
            n -= rows

    def iter_warmup(self, n=None, *, block_size=100, draws_directory=None, coords=None, dims=None):
        """Yield bounded warmup-only DataTrees without changing the schedule."""
        remaining = self._block_state().warmup_remaining
        n = remaining if n is None else _int(n, "n", 1)
        if n > remaining:
            raise ValueError("Warmup block exceeds the configured warmup schedule")
        size = _int(block_size, "block_size", 1)
        directory = Path(draws_directory) if draws_directory is not None else None
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        while n:
            rows = min(n, size)
            start = self._block_state().warmup_completed
            path = None if directory is None else directory / f"warmup-{start}-{start + rows}.npy"
            yield self.warmup(rows, coords=coords, dims=dims, draws_path=path)
            n -= rows


def _warmup_tree(fit, before, total):
    import xarray as xr

    n = fit.num_draws_sampling
    tree = fit.to_datatree(log_likelihood=False)
    groups = {
        "warmup_" + name: tree[name].to_dataset().assign_coords(draw=np.arange(before, before + n))
        for name in ("posterior", "sample_stats")
        if name in tree.children
    }
    return xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                attrs={
                    "phase": "warmup",
                    "num_warmup": total,
                    "transition_start": before,
                    "transition_stop": before + n,
                }
            ),
            **groups,
        }
    )


class SamplerSession(_SamplerBlocks, _ExplicitSession):
    """Own a native NUTS or static HMC chain with an extensible posterior draw budget.

    With num_warmup > 0, warmup(n) advances the original Stan adaptation
    schedule and returns a DataTree containing only warmup groups. The schedule
    is fixed at creation (window boundaries depend on its total length).
    advance(n) is available after warmup and returns consecutive posterior
    draws, not independent chains. All transitions write generated quantities
    into their output, including during warmup; their RNG consumption is part
    of the exact checkpoint. Checkpoints exclude the earlier output blocks.
    num_warmup=0 retains the original fixed-tuning behavior.
    """

    def __init__(
        self,
        model,
        data=None,
        *,
        initial=None,
        seed=None,
        metric="diag_e",
        inverse_metric=None,
        stepsize=0.1,
        stepsize_jitter=0.0,
        max_depth=10,
        chain_id=1,
        num_warmup=0,
        adapt_delta=0.8,
        adapt_gamma=0.05,
        adapt_kappa=0.75,
        adapt_t0=10.0,
        adapt_init_buffer=75,
        adapt_term_buffer=50,
        adapt_window=25,
        algorithm="nuts",
        int_time=None,
        defer_stepsize_search=False,
        threads_per_chain=1,
    ):
        _check_model(model)
        settings = _settings(
            metric,
            stepsize,
            stepsize_jitter,
            max_depth,
            chain_id,
            num_warmup,
            adapt_delta,
            adapt_gamma,
            adapt_kappa,
            adapt_t0,
            adapt_init_buffer,
            adapt_term_buffer,
            adapt_window,
            algorithm=algorithm,
            int_time=int_time,
            defer_stepsize_search=defer_stepsize_search,
            threads_per_chain=threads_per_chain,
        )
        library, bound, encoded, initial, metadata = self._initial_context(
            "sampler", _service(settings), model, data, seed, settings, initial
        )
        values = _metric(settings, inverse_metric, bound.num_params)
        settings["inverse_metric"] = None if inverse_metric is None else values.tolist()
        metadata["settings"] = settings.copy()
        native = library.algorithm_state(
            encoded, metadata["seed"], _native_settings(settings), initial, None
        )
        self._initialize(model, library, metadata, native, bound)

    def _initialize(self, model, library, metadata, native, bound):
        super()._initialize(model, library, metadata, native, bound)
        self._failed = False
        if metadata["settings"].get("defer_stepsize_search"):
            try:
                _ = self.state
            except BaseException:
                self.close()
                raise

    def _require_open(self):
        super()._require_open()
        if self._failed:
            raise RuntimeError("Sampler failed during a block; restore a prior checkpoint")

    @classmethod
    def restore(cls, model, path):
        return cls._restore(model, *_checkpoint.read_checkpoint(path))

    @classmethod
    def _restore(cls, model, metadata, state):
        settings = metadata.get("settings") if isinstance(metadata, dict) else None
        expected = {
            "algorithm",
            "metric",
            "stepsize",
            "jitter",
            "max_depth",
            "chain",
            "inverse_metric",
            "warmup",
            "adapt",
            "delta",
            "gamma",
            "kappa",
            "t0",
            "init_buffer",
            "term_buffer",
            "window",
        }
        if isinstance(settings, dict) and settings.get("algorithm") == 9:
            expected.add("int_time")
        if isinstance(settings, dict) and "defer_stepsize_search" in settings:
            expected.add("defer_stepsize_search")
        if not _settings_keys(settings, expected):
            raise ValueError("Invalid sampler checkpoint settings")
        names = {code: name for name, code in METRICS.items()}
        if settings["algorithm"] not in (0, 9) or settings["metric"] not in names:
            raise ValueError("Invalid checkpoint sampler algorithm")
        normalized = _settings(
            names[settings["metric"]],
            settings["stepsize"],
            settings["jitter"],
            settings["max_depth"],
            settings["chain"],
            settings["warmup"],
            settings["delta"],
            settings["gamma"],
            settings["kappa"],
            settings["t0"],
            settings["init_buffer"],
            settings["term_buffer"],
            settings["window"],
            algorithm="static" if settings["algorithm"] == 9 else "nuts",
            int_time=settings.get("int_time"),
            defer_stepsize_search=settings.get("defer_stepsize_search", False),
            threads_per_chain=settings.get("threads_per_chain", 1),
        )
        library, bound, encoded = cls._restore_context(
            model, metadata, "sampler", _service(settings)
        )
        values = _metric(normalized, settings["inverse_metric"], bound.num_params)
        normalized["inverse_metric"] = (
            None if settings["inverse_metric"] is None else values.tolist()
        )
        if normalized != settings:
            raise ValueError("Invalid checkpoint sampler settings")
        native = library.algorithm_state(
            encoded, metadata["seed"], _native_settings(normalized), None, state
        )
        result = cls.__new__(cls)
        result._initialize(model, library, metadata, native, bound)
        return result

    @property
    def state(self):
        with self._lock:
            self._require_open()
            iteration, evaluations, code, lp, position, _ = self._native.inspect()
            details = self._native.details()
            settings = self._metadata_value["settings"]
            metric = next(k for k, v in METRICS.items() if v == settings["metric"])
            n = len(self._names)
            shape = (n, n) if metric == "dense_e" else (n,)
            static = settings["algorithm"] == 9
            end = 2 + int(np.prod(shape))
            deferred = settings.get("defer_stepsize_search", False)
            if details.shape != (end + int(static) + 3 * int(deferred),):
                if deferred:
                    raise RuntimeError(
                        "Step-size continuation requires rebuilt model and Python bridge"
                    )
                raise RuntimeError("Wrong native sampler details shape")
            active = pending = False
            probes = 0
            if deferred:
                active, probes, pending = details[-3:]
                if (
                    active not in (0, 1)
                    or pending not in (0, 1)
                    or not 0 <= probes <= 4096
                    or probes != int(probes)
                    or (not active and probes)
                    or (active and not pending and (iteration or evaluations))
                    or (pending and not evaluations)
                    or ((active or pending) and iteration >= settings["warmup"])
                ):
                    raise RuntimeError("Invalid native step-size search cursor")
                active, probes, pending = bool(active), int(probes), bool(pending)
            position.setflags(write=False)
            # Native Eigen matrix serialization is column major. Preserve the
            # actual matrix, rather than averaging its two triangles.
            values = details[2:end].reshape(shape, order="F").copy()
            steps = None
            if static:
                steps = int(details[end])
                if steps < 1 or steps != details[end]:
                    raise RuntimeError("Wrong native static HMC leapfrog count")
            cursor = None
            if static and code == 1:
                if not 0 <= evaluations <= (2**31 - 1 if pending else steps):
                    raise RuntimeError("Wrong native static HMC trajectory cursor")
                cursor = evaluations
            if not static and code in (2, 3):
                if not 0 <= evaluations < (1 << settings["max_depth"]) or (
                    code == 3 and not evaluations
                ):
                    raise RuntimeError("Wrong native NUTS trajectory cursor")
                cursor = evaluations
            values.setflags(write=False)
            return SamplerState(
                iteration,
                lp,
                float(details[0]) if iteration else None,
                position,
                self._names,
                settings["chain"],
                metric,
                float(details[1]),
                values,
                settings["warmup"],
                "static" if static else "nuts",
                settings.get("int_time"),
                steps,
                cursor,
                not static and code == 3,
                deferred,
                active,
                probes,
                pending,
            )

    def _leapfrog_state(self):
        state = self.state
        if state.leapfrogs_completed is None:
            raise RuntimeError("Model binary lacks leapfrog continuation; rebuild it")
        return state

    def _stepsize_state(self):
        state = self._leapfrog_state()
        if not state.supports_stepsize_search:
            raise ValueError("Use defer_stepsize_search=True with adaptive warmup")
        return state

    def advance_stepsize_evaluations(self, n=1):
        """Advance a deferred initial or metric-window search by at most n probes.

        To reach a metric-window boundary, first complete the warmup trajectory
        with advance_leapfrogs(). No warmup draw is published by this method.
        A completed pending draw is published by warmup(1), without repeating
        acceptance, adaptation or any search probes.
        """
        return self._advance_stepsize_evaluations(n, None)

    def advance_stepsize_evaluations_traced(self, n=1, *, max_events=10000):
        from ._evaluation_trace import _limit

        return self._advance_stepsize_evaluations(n, _limit(max_events))

    def _advance_stepsize_evaluations(self, n, limit):
        from ._evaluation_trace import EvaluationTrace

        n = _int(n, "n", 1)
        with self._lock:
            before = self._stepsize_state()
            if not before.adapting:
                raise ValueError("No adaptive warmup remains")
            if not before.stepsize_search_active and not before.trajectory_ready:
                raise ValueError("Finish the warmup trajectory before metric-window search")
            if before.pending_warmup_draw and not before.stepsize_search_active:
                if limit is None:
                    return before
                return before, EvaluationTrace(
                    before.chain_id,
                    "stepsize_search",
                    np.empty((0, len(EvaluationTrace.columns))),
                    0,
                    limit,
                )
            try:
                rows = self._native.evaluate_steps(n, 0 if limit is None else limit)
                after = self._stepsize_state()
                if after.iteration != before.iteration:
                    raise RuntimeError("Step-size search published a warmup draw")
                if limit is None:
                    return after
                values, seen = rows
                return after, EvaluationTrace(
                    before.chain_id, "stepsize_search", values, seen, limit
                )
            except BaseException:
                self._failed = True
                raise

    def advance_leapfrogs(self, n=1):
        """Advance at most n full leapfrogs of one NUTS or static HMC transition.

        Never emits a draw. NUTS subtree merges and proposal selection are
        processed as part of the leaf boundary; static HMC acceptance is deferred. ``state.position``
        remains the last completed transition's position. Once the trajectory is
        ready, further calls are no-ops; ``warmup(1)`` or ``advance(1)``
        commits the transition and any pending adaptation.
        ``save()`` may be called at every returned boundary.
        """
        return self._advance_leapfrogs(n, trace_limit=None)

    def advance_leapfrogs_traced(self, n=1, *, max_events=10000):
        """Return (state, trace) of just the newly executed leapfrog steps."""
        from ._evaluation_trace import _limit

        return self._advance_leapfrogs(n, trace_limit=_limit(max_events))

    def _advance_leapfrogs(self, n, trace_limit):
        from ._evaluation_trace import EvaluationTrace

        n = _int(n, "n", 1)
        with self._lock:
            before = self._leapfrog_state()
            if before.pending_warmup_draw and before.stepsize_search_active:
                raise ValueError("Continue the pending step-size search first")
            if trace_limit is not None and not self._native.supports_trace(False):
                raise RuntimeError("Model binary lacks explicit state tracing; rebuild it")
            phase = "warmup_leapfrog" if before.adapting else "leapfrog"
            count = (
                0
                if before.trajectory_ready
                else (
                    min(n, before.leapfrog_steps - before.leapfrogs_completed)
                    if before.algorithm == "static"
                    else n
                )
            )
            if not count:
                if trace_limit is None:
                    return before
                return before, EvaluationTrace(
                    before.chain_id,
                    phase,
                    np.empty((0, len(EvaluationTrace.columns)), dtype=np.float64),
                    0,
                    trace_limit,
                )
            try:
                if trace_limit is None:
                    self._native.step(count)
                    trace = None
                else:
                    values, seen = self._native.step_trace(count, trace_limit)
                    trace = EvaluationTrace(before.chain_id, phase, values, seen, trace_limit)
                after = self._leapfrog_state()
                progressed = after.leapfrogs_completed - before.leapfrogs_completed
                if (
                    after.iteration != before.iteration
                    or not 0 < progressed <= count
                    or (progressed != count and not after.trajectory_ready)
                ):
                    raise RuntimeError("Incomplete native leapfrog block")
                return after if trace is None else (after, trace)
            except BaseException:
                self._failed = True
                raise

    def warmup(self, n=None, *, coords=None, dims=None, draws_path=None):
        """Advance up to the fixed warmup boundary, returning labeled warmup.

        n=None completes the remaining warmup. A completed schedule cannot
        be extended: Stan's metric windows depend on its planned length.
        Every warmup transition is written, including generated quantities.
        No warmup draw is exposed through a posterior fit.
        """
        return self._warmup(n, coords=coords, dims=dims, draws_path=draws_path)

    def _warmup(
        self, n, *, coords=None, dims=None, draws_path=None, raw_fit=False, trace_limit=None
    ):
        """Internal journal access to all scalar warmup columns."""
        with self._lock:
            self._require_open()
            iteration = self._iteration()
            total = self._metadata_value["settings"]["warmup"]
            remaining = total - iteration
            if remaining <= 0:
                raise ValueError("No adaptive warmup remains")
            n = remaining if n is None else _int(n, "n", 1)
            if n > remaining:
                raise ValueError("Warmup block exceeds the configured warmup schedule")
            return self._draw_block(
                n,
                phase=1,
                coords=coords,
                dims=dims,
                draws_path=draws_path,
                raw_warmup=raw_fit,
                trace_limit=trace_limit,
            )

    def advance(self, n=1, *, coords=None, dims=None, draws_path=None):
        """Return the next n posterior transitions with the existing tuning/RNG."""
        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            if self._iteration() < self._metadata_value["settings"]["warmup"]:
                raise ValueError("Complete adaptive warmup before drawing posterior samples")
            return self._draw_block(n, phase=0, coords=coords, dims=dims, draws_path=draws_path)

    def warmup_traced(self, n=None, *, max_events=10000, coords=None, dims=None, draws_path=None):
        """Return (labeled warmup, native evaluation trace) for this block."""
        from ._evaluation_trace import _limit

        return self._warmup(
            n, coords=coords, dims=dims, draws_path=draws_path, trace_limit=_limit(max_events)
        )

    def advance_traced(self, n=1, *, max_events=10000, coords=None, dims=None, draws_path=None):
        """Return (posterior fit, native evaluation trace) for this block."""
        from ._evaluation_trace import _limit

        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            if self._iteration() < self._metadata_value["settings"]["warmup"]:
                raise ValueError("Complete adaptive warmup before drawing posterior samples")
            return self._draw_block(
                n,
                phase=0,
                coords=coords,
                dims=dims,
                draws_path=draws_path,
                trace_limit=_limit(max_events),
            )

    def _layout(self):
        columns = (
            STATIC_COLUMNS if self._metadata_value["settings"]["algorithm"] == 9 else NUTS_COLUMNS
        )
        return _Layout.from_metadata(self._bound.metadata, columns)[0]

    def _draw_block(
        self, n, *, phase, coords, dims, draws_path, raw_warmup=False, trace_limit=None
    ):
        from ._evaluation_trace import EvaluationTrace

        if trace_limit is not None and not self._native.supports_trace(True):
            raise RuntimeError("Model binary lacks explicit sampler tracing; rebuild it")
        before = self._iteration()
        layout = self._layout()
        raw, marker = allocate_draws((n, 1, len(layout.columns)), draws_path)
        try:
            trace = None
            if trace_limit is None:
                self._native.draw_into(raw, 0, phase)
            else:
                values, seen = self._native.draw_into_trace(raw, 0, phase, trace_limit)
                trace = EvaluationTrace(
                    self._metadata_value["settings"]["chain"],
                    "warmup" if phase else "posterior",
                    values,
                    seen,
                    trace_limit,
                )
            fit = self._make_fit(raw, before, phase, coords, dims, (self.state,))
            result = (
                _warmup_tree(fit, before, self._metadata_value["settings"]["warmup"])
                if phase and not raw_warmup
                else fit
            )
            complete_draws(raw, marker)
            return result if trace is None else (result, trace)
        except BaseException:
            self._failed = True
            raise

    def _make_fit(self, raw, before, phase, coords, dims, states):
        n = raw.shape[0]
        meta = self._metadata_value
        settings = meta["settings"]
        name = next(k for k, v in METRICS.items() if v == settings["metric"])
        static = settings["algorithm"] == 9
        layout = self._layout()
        chain_ids = tuple(state.chain_id for state in states)
        parameters, _ = _Layout.from_metadata(self._bound.metadata, (), parameters_only=True)
        fit = StanMCMC(
            raw,
            layout,
            seed=meta["seed"],
            chain_ids=chain_ids,
            data=deepcopy(meta["data"]),
            model_code=self._model.model_code,
            model_name=self._model.model_name,
        )._attach_library(self._library)
        fit._parameter_names = tuple(parameters.variables)
        if phase == 0:
            fit._tuning = SamplingTuning(
                name,
                np.stack([state.inverse_metric for state in states]),
                [state.step_size for state in states],
                chain_ids,
                self._names,
                self._model.fingerprint,
                _build._hash(json.dumps(fit.data, sort_keys=True, allow_nan=False)),
            )
        fit._inference_settings = {
            "algorithm": "static" if static else "nuts",
            "metric": name,
            "adapt": 0,
            "iter_warmup": 0,
            "iter_sampling": n,
            "thin": 1,
            "save_warmup": False,
            "stepsize": states[0].step_size
            if len(states) == 1
            else [state.step_size for state in states],
            "jitter": settings["jitter"],
            **(
                {"int_time": settings["int_time"]}
                if static
                else {"max_depth": settings["max_depth"]}
            ),
            "threads_per_chain": settings.get("threads_per_chain", 1),
            "save_generated": True,
            "save_transformed": True,
            "stateful": True,
            "stateful_warmup": settings["warmup"],
            "stateful_phase": "warmup" if phase else "posterior",
            "transition_start": before,
            "transition_stop": before + n,
        }
        return self._model._record_result_provenance(fit.set_labels(coords=coords, dims=dims))
