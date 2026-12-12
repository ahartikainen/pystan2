"""Independent explicit chains with atomic, synchronized checkpoints."""

import os
import struct
from concurrent.futures import ThreadPoolExecutor
from threading import RLock

import numpy as np

from . import _checkpoint
from ._sampler_state import SamplerSession, _SamplerBlocks, _warmup_tree
from ._stream import allocate_draws, complete_draws
from ._tuning import step_array
from .model import _int, _seed

_MAX_CHAINS = 1024
_MAGIC = b"PSCHAIN1"


def _pack(sessions, *, magic=_MAGIC):
    data = bytearray(magic + struct.pack("<Q", len(sessions)))
    for session in sessions:
        raw = session._native.checkpoint()
        if not raw or len(data) + 8 + len(raw) > _checkpoint._MAX_STATE:
            raise ValueError("Sampler collection checkpoint exceeds size limit")
        data.extend(struct.pack("<Q", len(raw)))
        data.extend(raw)
    return bytes(data)


def _unpack(raw, count, *, magic=_MAGIC):
    if len(raw) < 16 or raw[:8] != magic or struct.unpack_from("<Q", raw, 8)[0] != count:
        raise ValueError("Invalid sampler collection checkpoint header")
    start = 16
    for _ in range(count):
        if start + 8 > len(raw):
            raise ValueError("Truncated sampler collection checkpoint")
        size = struct.unpack_from("<Q", raw, start)[0]
        start += 8
        if not size or start + size > len(raw):
            raise ValueError("Invalid sampler collection checkpoint member size")
        yield raw[start : start + size]
        start += size
    if start != len(raw):
        raise ValueError("Trailing sampler collection checkpoint bytes")


class _TaskPool:
    """Reuse a bounded worker pool, with a join barrier on any failed call."""

    def __init__(self, workers):
        self.workers = workers
        self._pool = None

    def map(self, fn, items):
        if self.workers == 1:
            return tuple(map(fn, items))
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=self.workers, thread_name_prefix="pystan-task"
            )
        try:
            futures = [self._pool.submit(fn, item) for item in items]
            return tuple(f.result() for f in futures)
        except BaseException:
            # Do not let an unfinished chain mutate native state after a
            # failed round returns to the journal's recovery code.
            self.close()
            raise

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None


def _workers(value, count, threads=1):
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return (
        min(count, max(1, available // threads))
        if value is None
        else _int(value, "parallel_chains", 1, count)
    )


def _ids(chains, chain_ids):
    if chain_ids is not None:
        ids = tuple(_int(i, "chain_id", 1, 2**32 - 1) for i in chain_ids)
        count = len(ids) if chains is None else _int(chains, "chains", 1, _MAX_CHAINS)
        if not 1 <= count <= _MAX_CHAINS or len(ids) != count or len(set(ids)) != count:
            raise ValueError("Expected distinct chain IDs, one per chain")
        return ids
    count = 4 if chains is None else _int(chains, "chains", 1, _MAX_CHAINS)
    return tuple(range(1, count + 1))


def _metrics(metric, value, count):
    if value is None:
        return [None] * count
    values = np.asarray(value, dtype=np.float64)
    ndim = 2 if metric == "dense_e" else 1
    if values.ndim == ndim:
        return [values] * count
    if values.ndim == ndim + 1 and len(values) == count:
        return values
    raise ValueError("Expected one inverse metric or one per chain")


class SamplerCollection(_SamplerBlocks):
    """Own independent NUTS/static HMC chains with a synchronized step budget.

    One seed is shared using Stan's distinct chain-ID streams. Each chain can
    have its own initialization, step size and inverse metric. All chains use
    the same algorithm, data and warmup schedule. Complete blocks write directly
    into disjoint slices of one Fortran-order (draw, chain, column) buffer.
    No chain is exposed for separate mutation. If a native block fails, the
    collection cannot advance or save; recover from the last saved checkpoint.
    """

    def __init__(
        self,
        model,
        data=None,
        *,
        chains=None,
        chain_ids=None,
        parallel_chains=None,
        initial=None,
        initials=None,
        seed=None,
        metric="diag_e",
        inverse_metric=None,
        stepsize=0.1,
        **options,
    ):
        ids = _ids(chains, chain_ids)
        threads = _int(options.get("threads_per_chain", 1), "threads_per_chain", 1)
        workers = _workers(parallel_chains, len(ids), threads)
        if initials is not None:
            if initial is not None or len(initials) != len(ids):
                raise ValueError("Supply initial or one of initials for each chain")
        else:
            initials = [initial] * len(ids)
        steps = step_array(stepsize, len(ids))
        metrics = _metrics(metric, inverse_metric, len(ids))
        seed = _seed(seed)
        sessions = []
        try:
            for i, chain_id in enumerate(ids):
                sessions.append(
                    SamplerSession(
                        model,
                        data,
                        chain_id=chain_id,
                        seed=seed,
                        initial=initials[i],
                        metric=metric,
                        inverse_metric=metrics[i],
                        stepsize=steps[i],
                        **options,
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
        self._parallel_chains = workers
        self._tasks = _TaskPool(workers)
        self._failed = False
        self._closed = False
        # All stateful blocks must align exactly and share one model layout.
        first = sessions[0].metadata
        settings = first["settings"]
        common = {
            k: v for k, v in settings.items() if k not in {"chain", "stepsize", "inverse_metric"}
        }
        for session in sessions:
            meta = session.metadata
            if {k: v for k, v in meta.items() if k != "settings"} != {
                k: v for k, v in first.items() if k != "settings"
            }:
                raise ValueError(
                    "Sampler collection members have different model or data provenance"
                )
            if {
                k: v
                for k, v in meta["settings"].items()
                if k not in {"chain", "stepsize", "inverse_metric"}
            } != common:
                raise ValueError("Sampler collection members have different algorithm settings")
        states = self.state
        if len({s.iteration for s in states}) != 1 or len({s.chain_id for s in states}) != len(
            states
        ):
            raise ValueError(
                "Sampler collection members are not synchronized or have duplicate IDs"
            )

    def _require_open(self):
        if self._closed:
            raise RuntimeError("Sampler collection is closed")
        if self._failed:
            raise RuntimeError(
                "Sampler collection failed during a block; restore a prior checkpoint"
            )

    @property
    def state(self):
        """Detached state snapshots in the original chain order."""
        with self._lock:
            self._require_open()
            return tuple(session.state for session in self._sessions)

    @property
    def cursor(self):
        """Scalar continuation cursors in the original task order."""
        with self._lock:
            self._require_open()
            return tuple(session.cursor for session in self._sessions)

    @property
    def chain_ids(self):
        return tuple(session._metadata_value["settings"]["chain"] for session in self._sessions)

    @property
    def parallel_chains(self):
        return self._parallel_chains

    @property
    def metadata(self):
        """Detached provenance for every chain in the checkpoint collection."""
        return {
            "kind": "sampler_collection",
            "parallel_chains": self.parallel_chains,
            "members": [session.metadata for session in self._sessions],
        }

    @classmethod
    def restore(cls, model, path):
        return cls._restore(model, *_checkpoint.read_checkpoint(path))

    @classmethod
    def _restore(cls, model, metadata, raw):
        if (
            not isinstance(metadata, dict)
            or set(metadata) != {"kind", "parallel_chains", "members"}
            or metadata["kind"] != "sampler_collection"
            or not isinstance(metadata["members"], list)
            or not 1 <= len(metadata["members"]) <= _MAX_CHAINS
        ):
            raise ValueError("Invalid sampler collection metadata")
        members = metadata["members"]
        workers = _int(metadata["parallel_chains"], "parallel_chains", 1, len(members))
        sessions = []
        try:
            for member, payload in zip(members, _unpack(raw, len(members)), strict=True):
                sessions.append(SamplerSession._restore(model, member, payload))
            result = cls.__new__(cls)
            result._initialize(sessions, workers)
            return result
        except BaseException:
            for session in sessions:
                session.close()
            raise

    def save(self, path, *, overwrite=False):
        """Atomically publish all chain states in one checksummed ZIP."""
        with self._lock:
            self._require_open()
            # Only the iteration cursor is needed for synchronization; do not
            # materialize the full inverse metrics or detached state snapshots.
            if len({s._iteration() for s in self._sessions}) != 1:
                raise RuntimeError("Cannot checkpoint unsynchronized chains")
            _checkpoint._verify_libraries(self._sessions)
            if self._encoded_checkpoint_metadata is None:
                self._encoded_checkpoint_metadata = _checkpoint.canonical_json(
                    {
                        "kind": "sampler_collection",
                        "parallel_chains": self.parallel_chains,
                        "members": [s._metadata_value for s in self._sessions],
                    }
                )
            return _checkpoint._write_encoded_checkpoint(
                path, self._encoded_checkpoint_metadata, _pack(self._sessions), overwrite=overwrite
            )

    def checkpoint(self, path, *, overwrite=False):
        return self.save(path, overwrite=overwrite)

    def _leapfrog_state(self):
        with self._lock:
            self._require_open()
            return tuple(s._leapfrog_state() for s in self._sessions)

    def _stepsize_state(self):
        with self._lock:
            self._require_open()
            return tuple(s._stepsize_state() for s in self._sessions)

    def advance_stepsize_evaluations(self, n=1):
        """Advance up to n initial or metric-window probes per unfinished chain."""
        return self._advance_stepsize_evaluations(n, None)

    def advance_stepsize_evaluations_traced(self, n=1, *, max_events=10000):
        from ._evaluation_trace import _limit

        return self._advance_stepsize_evaluations(n, _limit(max_events))

    def _advance_stepsize_evaluations(self, n, limit):
        from ._evaluation_trace import EvaluationTrace

        n = _int(n, "n", 1)
        with self._lock:
            before = self._stepsize_state()
            initial = any(s.stepsize_search_phase == "initial" for s in before)
            if not all(s.adapting for s in before) or (
                initial
                and any(s.trajectory_in_flight for s in before)
                or not initial
                and not all(s.trajectory_ready or s.pending_warmup_draw for s in before)
            ):
                raise ValueError("Complete every warmup trajectory before metric-window search")

            def run(item):
                session, state = item
                if initial and not state.stepsize_search_active:
                    if limit is None:
                        return state
                    return state, EvaluationTrace(
                        state.chain_id,
                        "stepsize_search",
                        np.empty((0, len(EvaluationTrace.columns))),
                        0,
                        limit,
                    )
                if limit is None:
                    return session.advance_stepsize_evaluations(n)
                return session.advance_stepsize_evaluations_traced(n, max_events=limit)

            try:
                items = tuple(zip(self._sessions, before, strict=True))
                results = self._tasks.map(run, items)
                if limit is None:
                    return results
                return tuple(s for s, _ in results), tuple(t for _, t in results)
            except BaseException:
                self._failed = True
                raise

    def advance_leapfrogs(self, n=1):
        """Advance each unfinished chain by at most n leapfrogs of its next draw.

        Ready chains wait at their trajectory boundary. No draws are published
        until the collection's next synchronized warmup or sampling operation.
        """
        return self._advance_leapfrogs(n, None)

    def advance_leapfrogs_traced(self, n=1, *, max_events=10000):
        from ._evaluation_trace import _limit

        return self._advance_leapfrogs(n, _limit(max_events))

    def _advance_leapfrogs(self, n, limit):
        n = _int(n, "n", 1)
        with self._lock:
            before = self._leapfrog_state()  # Validate all members before mutation.
            if any(s.pending_warmup_draw and s.stepsize_search_active for s in before):
                raise ValueError("Continue the pending step-size search first")
            if limit is not None and not all(
                s._native.supports_trace(False) for s in self._sessions
            ):
                raise RuntimeError("Model binary lacks explicit sampler tracing; rebuild it")

            def run(session):
                if limit is None:
                    return session.advance_leapfrogs(n)
                return session.advance_leapfrogs_traced(n, max_events=limit)

            try:
                results = self._tasks.map(run, self._sessions)
                if limit is None:
                    states, traces = results, None
                else:
                    states, traces = tuple(s for s, _ in results), tuple(t for _, t in results)
                if any(
                    a.iteration != b.iteration or not a.trajectory_in_flight
                    for a, b in zip(states, before, strict=True)
                ):
                    raise RuntimeError("Incomplete collection leapfrog block")
                return states if traces is None else (states, traces)
            except BaseException:
                self._failed = True
                raise

    def _warmup_remaining(self):
        self._require_open()
        first = self._sessions[0]
        return max(0, first._metadata_value["settings"]["warmup"] - first._iteration())

    def warmup(self, n=None, *, coords=None, dims=None, draws_path=None):
        """Advance each chain by n warmup transitions (or all remaining)."""
        return self._warmup(n, coords=coords, dims=dims, draws_path=draws_path)

    def _warmup(
        self, n, *, coords=None, dims=None, draws_path=None, raw_fit=False, trace_limit=None
    ):
        """Internal journal access to all scalar warmup columns."""
        with self._lock:
            self._require_open()
            remaining = self._warmup_remaining()
            if not remaining:
                raise ValueError("No adaptive warmup remains")
            n = remaining if n is None else _int(n, "n", 1)
            if n > remaining:
                raise ValueError("Warmup block exceeds the configured warmup schedule")
            return self._block(
                n, 1, coords, dims, draws_path, raw_warmup=raw_fit, trace_limit=trace_limit
            )

    def advance(self, n=1, *, coords=None, dims=None, draws_path=None):
        """Return n more posterior draws per chain, in the original order."""
        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            if self._warmup_remaining():
                raise ValueError("Complete adaptive warmup before drawing posterior samples")
            return self._block(n, 0, coords, dims, draws_path)

    def warmup_traced(self, n=None, *, max_events=10000, coords=None, dims=None, draws_path=None):
        """Return (labeled warmup, per-chain native evaluation traces)."""
        from ._evaluation_trace import _limit

        return self._warmup(
            n, coords=coords, dims=dims, draws_path=draws_path, trace_limit=_limit(max_events)
        )

    def advance_traced(self, n=1, *, max_events=10000, coords=None, dims=None, draws_path=None):
        """Return (posterior fit, per-chain native evaluation traces)."""
        from ._evaluation_trace import _limit

        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            if self._warmup_remaining():
                raise ValueError("Complete adaptive warmup before drawing posterior samples")
            return self._block(n, 0, coords, dims, draws_path, trace_limit=_limit(max_events))

    def step(self):
        return self.advance(1)

    def _block(self, n, phase, coords, dims, draws_path, *, raw_warmup=False, trace_limit=None):
        from ._evaluation_trace import EvaluationTrace

        if trace_limit is not None and not all(
            s._native.supports_trace(True) for s in self._sessions
        ):
            raise RuntimeError("Model binary lacks explicit sampler tracing; rebuild it")
        first = self._sessions[0]
        before = first._iteration()
        layout = first._layout()
        raw, marker = allocate_draws((n, len(self._sessions), len(layout.columns)), draws_path)

        def run(index):
            session = self._sessions[index]
            with session._lock:
                if trace_limit is None:
                    session._native.draw_into(raw, index, phase)
                    return None
                values, seen = session._native.draw_into_trace(raw, index, phase, trace_limit)
                return EvaluationTrace(
                    session._metadata_value["settings"]["chain"],
                    "warmup" if phase else "posterior",
                    values,
                    seen,
                    trace_limit,
                )

        try:
            traces = self._tasks.map(run, range(len(self._sessions)))
            states = self.state
            if any(state.iteration != before + n for state in states):
                raise RuntimeError("Incomplete sampler collection block")
            fit = first._make_fit(raw, before, phase, coords, dims, states)
            fit._inference_settings["parallel_chains"] = self.parallel_chains
            result = (
                _warmup_tree(fit, before, states[0].num_warmup) if phase and not raw_warmup else fit
            )
            complete_draws(raw, marker)
            return result if trace_limit is None else (result, traces)
        except BaseException:
            # Some chains may already have advanced. Never publish a mixed
            # checkpoint or silently retry only part of the block.
            self._failed = True
            raise

    def close(self):
        with self._lock:
            self._tasks.close()
            for session in self._sessions:
                session.close()
            self._closed = True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()
