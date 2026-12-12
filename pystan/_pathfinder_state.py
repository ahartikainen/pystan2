"""Explicit Pathfinder search and checkpointable independent path collections."""

import os
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock

import numpy as np

from . import _checkpoint
from ._optimizer_state import (
    _CODES,
    _check_model,
    _ExplicitSession,
    _settings_keys,
    _thread_settings,
)
from ._sampler_collection import _pack, _TaskPool, _unpack
from ._stream import allocate_draws, complete_draws
from .fit import PATHFINDER_COLUMNS, _Layout
from .model import _int, _optimizer_options, _real, _seed


def _settings(
    path_id,
    history_size,
    num_elbo_draws,
    init_alpha,
    tol_obj,
    tol_rel_obj,
    tol_grad,
    tol_rel_grad,
    tol_param,
    threads=1,
):
    return {
        **_thread_settings(threads),
        **_optimizer_options(
            history_size, init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param
        ),
        "init_alpha": _real(init_alpha, "init_alpha", strict=True),
        "algorithm": 8,
        "chain": _int(path_id, "path_id", 1, 2**32 - 1),
        "elbo_samples": _int(num_elbo_draws, "num_elbo_draws", 1),
    }


@dataclass(frozen=True, eq=False)
class PathfinderState:
    """Detached search position and best successful Gaussian approximation."""

    path_id: int
    iteration: int
    evaluations: int
    termination_code: int
    lp: float
    position: np.ndarray
    gradient: np.ndarray
    parameter_names: tuple[str, ...]
    best_iteration: int | None
    best_elbo: float | None
    last_elbo: float | None
    elbo_evaluations: int
    best_center: np.ndarray | None
    best_alpha: np.ndarray | None
    best_factor: np.ndarray | None
    best_q: np.ndarray | None
    full: bool
    evaluation_attempts: int = 0
    evaluation_phase: str | None = None
    proposals_evaluated: int = 0
    supports_evaluations: bool = False

    @property
    def update_in_flight(self):
        return self.evaluation_attempts > 0

    @property
    def status(self):
        return _CODES.get(self.termination_code, "unknown")

    @property
    def has_approximation(self):
        return self.best_iteration is not None

    def covariance(self):
        """Reconstruct the best proposal covariance, not a posterior covariance."""
        if not self.has_approximation:
            raise ValueError("No successful Pathfinder approximation yet")
        L = self.best_factor
        if self.full:
            return L.T @ L
        Q = self.best_q
        transform = np.eye(len(self.parameter_names)) + Q @ (L - np.eye(L.shape[0])) @ Q.T
        transform = np.sqrt(self.best_alpha)[:, None] * transform
        return transform @ transform.T

    def to_xarray(self):
        """Labeled unconstrained search state and optional best Gaussian factors."""
        import xarray as xr

        p = "unconstrained_parameter"
        ds = xr.Dataset(
            {
                "position": (p, self.position),
                "gradient": (p, self.gradient),
                "lp": self.lp,
                "iteration": self.iteration,
                "evaluations": self.evaluations,
                "elbo_evaluations": self.elbo_evaluations,
                "best_iteration": -1 if self.best_iteration is None else self.best_iteration,
                "best_elbo": np.nan if self.best_elbo is None else self.best_elbo,
                "last_elbo": np.nan if self.last_elbo is None else self.last_elbo,
            },
            coords={p: list(self.parameter_names)},
            attrs={
                "path_id": self.path_id,
                "status": self.status,
                "termination_code": self.termination_code,
                "full": int(self.full),
                "evaluation_attempts": self.evaluation_attempts,
                "evaluation_phase": self.evaluation_phase or "idle",
                "proposals_evaluated": self.proposals_evaluated,
            },
        )
        if self.has_approximation:
            ds["best_center"] = (p, self.best_center)
            ds["best_alpha"] = (p, self.best_alpha)
            ds["best_factor"] = (("factor_row", "factor_col"), self.best_factor)
            if not self.full:
                ds["best_q"] = ((p, "factor_col"), self.best_q)
        return ds


class PathfinderSession(_ExplicitSession):
    """Persistent L-BFGS search with native Pathfinder approximation routines.

    Each step completes a line search and its ELBO evaluation. Checkpoints
    retain all curvature and search RNG state. This is a separate explicit
    driver, not a promise of bitwise identity with the batch pathfinder service.
    Snapshot draws use fresh, independently seeded proposal and GQ draws.
    """

    def __init__(
        self,
        model,
        data=None,
        *,
        initial=None,
        seed=None,
        path_id=1,
        history_size=5,
        num_elbo_draws=25,
        init_alpha=0.001,
        tol_obj=1e-12,
        tol_rel_obj=1e4,
        tol_grad=1e-8,
        tol_rel_grad=1e7,
        tol_param=1e-8,
        threads=1,
    ):
        _check_model(model)
        settings = _settings(
            path_id,
            history_size,
            num_elbo_draws,
            init_alpha,
            tol_obj,
            tol_rel_obj,
            tol_grad,
            tol_rel_grad,
            tol_param,
            threads=threads,
        )
        library, bound, encoded, initial, metadata = self._initial_context(
            "pathfinder", "pathfinder", model, data, seed, settings, initial
        )
        native = library.algorithm_state(encoded, metadata["seed"], settings, initial, None)
        self._initialize(model, library, metadata, native, bound)

    @classmethod
    def restore(cls, model, path):
        return cls._restore(model, *_checkpoint.read_checkpoint(path))

    @classmethod
    def _restore(cls, model, metadata, raw):
        library, bound, encoded = cls._restore_context(model, metadata, "pathfinder", "pathfinder")
        s = metadata["settings"]
        keys = {
            "algorithm",
            "chain",
            "history_size",
            "elbo_samples",
            "init_alpha",
            "tol_obj",
            "tol_rel_obj",
            "tol_grad",
            "tol_rel_grad",
            "tol_param",
        }
        if not _settings_keys(s, keys) or s["algorithm"] != 8:
            raise ValueError("Invalid Pathfinder checkpoint settings")
        settings = _settings(
            s["chain"],
            s["history_size"],
            s["elbo_samples"],
            s["init_alpha"],
            s["tol_obj"],
            s["tol_rel_obj"],
            s["tol_grad"],
            s["tol_rel_grad"],
            s["tol_param"],
            threads=s.get("threads_per_chain", 1),
        )
        if settings != s:
            raise ValueError("Invalid Pathfinder checkpoint settings")
        native = library.algorithm_state(encoded, metadata["seed"], settings, None, raw)
        obj = cls.__new__(cls)
        obj._initialize(model, library, metadata, native, bound)
        return obj

    @property
    def state(self):
        with self._lock:
            self._require_open()
            iteration, evaluations, code, lp, x, grad = self._native.inspect()
            details = self._native.details()
            n = len(self._names)
            if len(details) < 6:
                raise RuntimeError("Wrong native Pathfinder details shape")
            best, best_elbo, last, calls, full, rank = details[:6]
            best, calls, rank = int(best), int(calls), int(rank)
            if not 0 <= best <= iteration or not 0 <= rank <= n or full not in (0, 1):
                raise RuntimeError("Invalid native Pathfinder factors")
            expected = 6 + (2 * n + rank * rank + (0 if full else n * rank) if best else 0)
            supported = (
                len(details) == expected + 3
                and getattr(self._native, "supports_evaluations", lambda: False)()
            )
            attempts, phase, cursor = (0, 0, 0)
            if supported:
                attempts, phase, cursor = map(int, details[-3:])
                details = details[:-3]
                if (
                    phase not in (0, 1, 2)
                    or (attempts > 0) != (phase > 0)
                    or not 0 <= cursor < self._metadata_value["settings"]["elbo_samples"]
                    or (phase != 2 and cursor)
                ):
                    raise RuntimeError("Invalid native Pathfinder evaluation cursor")
            center = alpha = L = Q = None
            if best:
                expected = 6 + 2 * n + rank * rank + (0 if full else n * rank)
                if len(details) != expected or not rank or (full and rank != n):
                    raise RuntimeError("Wrong native Pathfinder factor shape")
                center = details[6 : 6 + n]
                alpha = details[6 + n : 6 + 2 * n]
                stop = 6 + 2 * n + rank * rank
                L = details[6 + 2 * n : stop].reshape(rank, rank, order="F")
                if not full:
                    Q = details[stop:].reshape(n, rank, order="F")
            elif len(details) != 6 or rank:
                raise RuntimeError("Unexpected native Pathfinder factor")
            for a in (details, x, grad, center, alpha, L, Q):
                if a is not None:
                    a.setflags(write=False)
            return PathfinderState(
                self._metadata_value["settings"]["chain"],
                iteration,
                evaluations,
                code,
                lp,
                x,
                grad,
                self._names,
                best or None,
                float(best_elbo) if best else None,
                None if np.isnan(last) else float(last),
                calls,
                center,
                alpha,
                L,
                Q,
                bool(full),
                attempts,
                {0: None, 1: "line_search", 2: "proposal"}[phase],
                cursor,
                supported,
            )

    def advance(self, n=1):
        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            self._native.step(n)
            return self.state

    def _evaluation_state(self):
        state = self.state
        if not state.supports_evaluations:
            raise RuntimeError(
                "Model binary or Python bridge lacks Pathfinder continuation; rebuild both"
            )
        if state.termination_code:
            raise ValueError("Pathfinder has terminated")
        return state

    def advance_evaluations(self, n=1):
        """Advance at most n Wolfe trials or proposal density evaluations, within one step."""
        return self._advance_evaluations(n, None)

    def advance_evaluations_traced(self, n=1, *, max_events=10000):
        from ._evaluation_trace import _limit

        return self._advance_evaluations(n, _limit(max_events))

    def _advance_evaluations(self, n, limit):
        from ._evaluation_trace import EvaluationTrace

        n = _int(n, "n", 1)
        with self._lock:
            before = self._evaluation_state()
            rows = self._native.evaluate_steps(n, 0 if limit is None else limit)
            state = self.state
            if limit is None:
                return state
            values, seen = rows
            return state, EvaluationTrace(before.path_id, "advance", values, seen, limit)

    def iter_states(self, n, *, block_size=1):
        n = _int(n, "n", 1)
        size = _int(block_size, "block_size", 1)
        while n:
            count = min(n, size)
            state = self.advance(count)
            yield state
            if state.termination_code:
                break
            n -= count

    def result(self, draws=1000, *, seed=None, coords=None, dims=None, draws_path=None):
        """Independent draws from the best proposal found so far."""
        draws = _int(draws, "draws", 1)
        with self._lock:
            state = self.state
            if not state.has_approximation:
                raise ValueError("No successful Pathfinder approximation yet")
            seed = _seed(seed)
            layout, _ = _Layout.from_metadata(self._bound.metadata, PATHFINDER_COLUMNS)
            raw, marker = allocate_draws((draws, 1, len(layout.columns)), draws_path)
            self._native.draw_into(raw, 0, seed)
            return _fit(self, raw, marker, layout, seed, [state], draws, coords, dims)


def _fit(
    session,
    raw,
    marker,
    layout,
    seed,
    states,
    draws,
    coords,
    dims,
    *,
    resample_seed=None,
    messages="",
):
    meta = session._metadata_value
    fit = session._model._service_fit(
        (
            raw,
            layout,
            session._bound.metadata,
            deepcopy(meta["data"]),
            seed,
            messages,
            None,
            marker,
            None,
            None,
        ),
        "pathfinder",
    )
    fit._inference_settings = {
        "num_paths": len(states),
        "num_draws": draws,
        "psis_resample": resample_seed is not None,
        "num_multi_draws": raw.shape[0] if resample_seed is not None else 0,
        "resample_seed": resample_seed,
        "num_elbo_draws": meta["settings"]["elbo_samples"],
        "calculate_lp": True,
        "max_lbfgs_iters": max(s.iteration for s in states),
        "stateful": True,
        "search_seed": meta["seed"],
        "threads": meta["settings"].get("threads_per_chain", 1),
        "path_ids": [s.path_id for s in states],
        "best_iterations": [s.best_iteration for s in states],
        "best_elbos": [s.best_elbo for s in states],
    }
    return session._model._record_result_provenance(fit.set_labels(coords=coords, dims=dims))


class PathfinderCollection:
    """Independent explicit paths, atomic checkpoints and proposal snapshots.

    All paths share data and search settings, but have independent path-ID RNG
    streams. Paths can terminate at different iterations. A failed operation
    poisons the collection; restore an earlier checkpoint to continue. Raw
    proposals are the default; optional native PSIS resampling is explicit.
    """

    def __init__(
        self,
        model,
        data=None,
        *,
        num_paths=4,
        path_ids=None,
        parallel_paths=None,
        initial=None,
        initials=None,
        seed=None,
        **options,
    ):
        count = _int(num_paths, "num_paths", 2, 1024)
        ids = (
            tuple(range(1, count + 1))
            if path_ids is None
            else tuple(_int(i, "path_id", 1, 2**32 - 1) for i in path_ids)
        )
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError("Expected distinct path IDs, one per path")
        threads = _int(options.get("threads", 1), "threads", 1)
        available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        workers = (
            min(count, max(1, available // threads))
            if parallel_paths is None
            else _int(parallel_paths, "parallel_paths", 1, count)
        )
        if initials is None:
            initials = [initial] * count
        elif initial is not None or len(initials) != count:
            raise ValueError("Supply initial or one of initials for each path")
        seed = _seed(seed)
        sessions = []
        try:
            for path_id, init in zip(ids, initials, strict=True):
                sessions.append(
                    PathfinderSession(
                        model, data, seed=seed, path_id=path_id, initial=init, **options
                    )
                )
            self._initialize(sessions, workers)
        except BaseException:
            for session in sessions:
                session.close()
            raise

    def _initialize(self, sessions, workers):
        self._lock = RLock()
        self._sessions = tuple(sessions)
        self._encoded_checkpoint_metadata = None
        self._parallel_paths = workers
        self._tasks = _TaskPool(workers)
        self._failed = self._closed = False

        def common(session):
            meta = session.metadata
            meta["settings"].pop("chain")
            return meta

        first = common(sessions[0])
        ids = [s.metadata["settings"]["chain"] for s in sessions]
        if len(set(ids)) != len(ids) or any(common(s) != first for s in sessions):
            raise ValueError("Inconsistent Pathfinder collection members")
        self._round_target(tuple(s.state for s in sessions))

    def _require_open(self):
        if self._closed:
            raise RuntimeError("Pathfinder collection is closed")
        if self._failed:
            raise RuntimeError("Pathfinder collection failed; restore an earlier checkpoint")

    @property
    def state(self):
        with self._lock:
            self._require_open()
            return tuple(s.state for s in self._sessions)

    @property
    def cursor(self):
        """Scalar continuation cursors in the original task order."""
        with self._lock:
            self._require_open()
            return tuple(session.cursor for session in self._sessions)

    @property
    def metadata(self):
        return {
            "kind": "pathfinder_collection",
            "parallel_paths": self._parallel_paths,
            "members": [s.metadata for s in self._sessions],
        }

    @classmethod
    def restore(cls, model, path):
        return cls._restore(model, *_checkpoint.read_checkpoint(path))

    @classmethod
    def _restore(cls, model, metadata, raw):
        if (
            not isinstance(metadata, dict)
            or set(metadata) != {"kind", "parallel_paths", "members"}
            or metadata["kind"] != "pathfinder_collection"
            or not isinstance(metadata["members"], list)
            or not 2 <= len(metadata["members"]) <= 1024
        ):
            raise ValueError("Invalid Pathfinder collection metadata")
        members = metadata["members"]
        workers = _int(metadata["parallel_paths"], "parallel_paths", 1, len(members))
        sessions = []
        try:
            for member, payload in zip(
                members, _unpack(raw, len(members), magic=b"PSPATHS1"), strict=True
            ):
                sessions.append(PathfinderSession._restore(model, member, payload))
            obj = cls.__new__(cls)
            obj._initialize(sessions, workers)
            return obj
        except BaseException:
            for session in sessions:
                session.close()
            raise

    def _run(self, fn):
        try:
            return self._tasks.map(fn, enumerate(self._sessions))
        except BaseException:
            self._failed = True
            raise

    @staticmethod
    def _round_target(states):
        """Infer the pending round from the native cursors (no separate RNG/state)."""
        targets = {s.iteration + 1 for s in states if s.update_in_flight}
        if not targets:
            if len({s.iteration for s in states if not s.termination_code}) > 1:
                raise ValueError("Inconsistent completed Pathfinder round")
            return None
        if len(targets) != 1:
            raise ValueError("Inconsistent in-flight Pathfinder round")
        target = targets.pop()
        if any(
            s.iteration > target
            or (not s.termination_code and not s.update_in_flight and s.iteration != target)
            or (s.termination_code and s.update_in_flight)
            for s in states
        ):
            raise ValueError("Inconsistent in-flight Pathfinder round")
        return target

    def _evaluation_state(self):
        states = self.state
        if not all(s.supports_evaluations for s in states):
            raise RuntimeError("Model binary lacks Pathfinder continuation; rebuild it")
        if all(s.termination_code for s in states):
            raise ValueError("All Pathfinder paths have terminated")
        self._round_target(states)
        return states

    def _advance_round(self, n, limit, *, evaluations):
        from ._evaluation_trace import EvaluationTrace

        with self._lock:
            self._require_open()
            states = self._evaluation_state() if evaluations else self.state
            target = self._round_target(states)
            if limit is not None and not all(
                s._native.supports_trace(False) for s in self._sessions
            ):
                raise RuntimeError("Model binary lacks explicit state tracing; rebuild it")

            def one(item):
                i, session = item
                state = states[i]
                ready = target is not None and state.iteration == target
                count = (0 if ready else n) if evaluations else n - int(ready)
                if state.termination_code or not count:
                    if limit is None:
                        return state
                    return state, EvaluationTrace(
                        state.path_id,
                        "advance",
                        np.empty((0, len(EvaluationTrace.columns))),
                        0,
                        limit,
                    )
                if evaluations:
                    return (
                        session.advance_evaluations(count)
                        if limit is None
                        else session.advance_evaluations_traced(count, max_events=limit)
                    )
                return (
                    session.advance(count)
                    if limit is None
                    else session.advance_traced(count, max_events=limit)
                )

            result = self._run(one)
            try:
                if limit is None:
                    self._round_target(result)
                    return result
                snapshots, traces = zip(*result, strict=True)
                self._round_target(snapshots)
                return snapshots, traces
            except BaseException:
                self._failed = True
                raise

    def advance(self, n=1):
        """Complete n rounds, including a pending partial round, if present."""
        return self._advance_round(_int(n, "n", 1), None, evaluations=False)

    def advance_traced(self, n=1, *, max_events=10000):
        """Advance every path; return (states, evaluation traces), in path order."""
        from ._evaluation_trace import _limit

        return self._advance_round(_int(n, "n", 1), _limit(max_events), evaluations=False)

    def advance_evaluations(self, n=1):
        """Perform up to n evaluations per unfinished path in the current round."""
        return self._advance_round(_int(n, "n", 1), None, evaluations=True)

    def advance_evaluations_traced(self, n=1, *, max_events=10000):
        """As advance_evaluations, with bounded traces in path order."""
        from ._evaluation_trace import _limit

        return self._advance_round(_int(n, "n", 1), _limit(max_events), evaluations=True)

    def step(self):
        return self.advance(1)

    def save(self, path, *, overwrite=False):
        with self._lock:
            self._require_open()
            _checkpoint._verify_libraries(self._sessions)
            if self._encoded_checkpoint_metadata is None:
                self._encoded_checkpoint_metadata = _checkpoint.canonical_json(
                    {
                        "kind": "pathfinder_collection",
                        "parallel_paths": self._parallel_paths,
                        "members": [s._metadata_value for s in self._sessions],
                    }
                )
            return _checkpoint._write_encoded_checkpoint(
                path,
                self._encoded_checkpoint_metadata,
                _pack(self._sessions, magic=b"PSPATHS1"),
                overwrite=overwrite,
            )

    checkpoint = save

    def result(
        self,
        draws=1000,
        *,
        seed=None,
        coords=None,
        dims=None,
        draws_path=None,
        psis_resample=False,
        num_multi_draws=None,
        resample_seed=None,
        proposal_path=None,
    ):
        """Raw proposals or optional native PSIS resampling of fresh proposals.

        ``draws`` is per path; ``num_multi_draws`` is the final resampled count.
        ``proposal_path`` optionally retains the pre-resampling disk allocation.
        Resampling uses a distinct seed and never advances the search RNG.
        """
        draws = _int(draws, "draws", 1)
        if not isinstance(psis_resample, (bool, np.bool_)):
            raise ValueError("psis_resample must be boolean")
        if not psis_resample and any(
            v is not None for v in (num_multi_draws, resample_seed, proposal_path)
        ):
            raise ValueError("Resampling options require psis_resample=True")
        with self._lock:
            states = self.state
            if not all(s.has_approximation for s in states):
                raise ValueError("Every path must have a successful approximation")
            first = self._sessions[0]
            seed = _seed(seed)
            layout, _ = _Layout.from_metadata(first._bound.metadata, PATHFINDER_COLUMNS)
            count = len(states)
            total = _int(draws * count, "total proposals", 1)
            if psis_resample:
                final_count = (
                    total
                    if num_multi_draws is None
                    else _int(num_multi_draws, "num_multi_draws", 1)
                )
                resample_seed = (
                    int(np.random.SeedSequence([seed, 0x50534953]).generate_state(1)[0])
                    if resample_seed is None
                    else _seed(resample_seed)
                )
            raw, marker = allocate_draws(
                (total, 1, len(layout.columns)), proposal_path if psis_resample else draws_path
            )
            shaped = raw.reshape(draws, count, len(layout.columns), order="F")
            self._run(lambda item: item[1]._native.draw_into(shaped, item[0], seed))
            if not psis_resample:
                return _fit(first, raw, marker, layout, seed, states, draws, coords, dims)
            complete_draws(raw, marker)
            ratios = raw[:, 0, 1] - raw[:, 0, 0]
            indices, messages = first._library.pathfinder_resample(
                ratios, resample_seed, final_count
            )
            if indices.shape != (final_count,) or np.any(indices >= total):
                raise RuntimeError("Invalid native PSIS indices")
            output, marker = allocate_draws((final_count, 1, len(layout.columns)), draws_path)
            # Bound temporary gather memory; never allocate a dense copy of
            # the entire proposal array just to gather the resampled rows.
            for start in range(0, final_count, 65536):
                stop = min(start + 65536, final_count)
                selected = indices[start:stop]
                for col in range(len(layout.columns)):
                    output[start:stop, 0, col] = raw[selected, 0, col]
            return _fit(
                first,
                output,
                marker,
                layout,
                seed,
                states,
                draws,
                coords,
                dims,
                resample_seed=resample_seed,
                messages=messages,
            )

    def close(self):
        with self._lock:
            self._tasks.close()
            for s in self._sessions:
                s.close()
            self._closed = True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()
