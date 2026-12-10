"""Scalar native cursors and bounded continuation groups for explicit sessions."""

from dataclasses import dataclass
from time import monotonic

import numpy as np

from ._evaluation_trace import EvaluationTrace

# Mirrors ps_cursor_flags in _cpp/abi.h
_SAMPLER = 1
_EVALUATION = 2
_READY = 4
_IN_FLIGHT = 8
_SEARCH = 16
_PENDING = 32
_ADAPTING = 64
_DEFERRED = 128
_MODES = {"leapfrog": 0, "evaluation": 1, "stepsize": 2}


@dataclass(frozen=True)
class ContinuationCursor:
    """Constant-size native progress, independent of model dimension.

    ``attempts`` counts completed leapfrogs for samplers or evaluation attempts
    within the current optimizer/ADVI/Pathfinder update. ``probes`` counts
    deferred step-size probes separately. ``limit`` is the current static HMC
    leapfrog count, zero otherwise. ``iteration`` describes the last completed
    update (ADVI eta adaptation does not increment posterior iterations).
    """

    task_id: int
    iteration: int
    attempts: int
    limit: int
    probes: int
    flags: int
    termination_code: int

    @property
    def sampler(self):
        return bool(self.flags & _SAMPLER)

    @property
    def evaluation(self):
        return bool(self.flags & _EVALUATION)

    @property
    def in_flight(self):
        return bool(self.flags & _IN_FLIGHT)

    @property
    def ready(self):
        """Sampler trajectory ready for acceptance/draw publication."""
        return bool(self.flags & _READY)

    @property
    def adapting(self):
        return bool(self.flags & _ADAPTING)

    @property
    def stepsize_search_active(self):
        return bool(self.flags & _SEARCH)

    @property
    def pending_warmup_draw(self):
        return bool(self.flags & _PENDING)

    @property
    def deferred_stepsize_search(self):
        return bool(self.flags & _DEFERRED)


def _members(session):
    return getattr(session, "_sessions", (session,))


def supports_batch(session):
    return all(getattr(s._native, "supports_batch", lambda: False)() for s in _members(session))


def cursor(session):
    with session._lock:
        session._require_open()
        if not getattr(session._native, "supports_cursor", lambda: False)():
            raise RuntimeError(
                "Native continuation cursors require rebuilt model and Python bridge"
            )
        task = session._metadata_value["settings"].get("chain", 1)
        return ContinuationCursor(task, *session._native.cursor())


def snapshot_cursor(snapshot, kind):
    """Use only the last committed scalars; never touch a live journal session."""
    if isinstance(snapshot, tuple):
        return tuple(snapshot_cursor(state, kind) for state in snapshot)
    state = snapshot
    if kind in {"sampler", "sampler_collection"}:
        flags = _SAMPLER
        for flag, value in (
            (_IN_FLIGHT, state.trajectory_in_flight),
            (_READY, state.trajectory_ready),
            (_ADAPTING, state.adapting),
            (_SEARCH, state.stepsize_search_active),
            (_PENDING, state.pending_warmup_draw),
            (_DEFERRED, state.supports_stepsize_search),
        ):
            if value:
                flags |= flag
        return ContinuationCursor(
            state.chain_id,
            state.iteration,
            state.leapfrogs_completed or 0,
            state.leapfrog_steps or 0,
            state.stepsize_probes,
            flags,
            0,
        )
    flags = _EVALUATION
    if getattr(state, "update_in_flight", False):
        flags |= _IN_FLIGHT
    if getattr(state, "adapting", False):
        flags |= _ADAPTING
    return ContinuationCursor(
        getattr(state, "path_id", 1),
        state.iteration,
        getattr(state, "evaluation_attempts", 0),
        0,
        0,
        flags,
        getattr(state, "termination_code", 0),
    )


def _empty(task, phase, limit):
    return EvaluationTrace(task, phase, np.empty((0, len(EvaluationTrace.columns))), 0, limit)


def batch_group(session, snapshot, mode, size, limit, interval, stop):
    """Execute a single journal group with one native call per active task.

    The previous committed snapshot supplies the round boundary. Native code
    checks readiness and stop/deadline without copying numerical arrays. Only
    one full state per task is inspected afterwards for the durable commit.
    Parallel tasks share a time target, but each active task executes at least
    one chunk; a queued task may exceed that target by one native operation.
    """
    with session._lock:
        session._require_open()
        collection = isinstance(snapshot, tuple)
        states = snapshot if collection else (snapshot,)
        members = _members(session)
        kind = members[0]._metadata_value["kind"]
        target = session._round_target(states) if collection and kind == "pathfinder" else None
        initial = mode == "stepsize" and any(
            s.stepsize_search_active and not s.pending_warmup_draw for s in states
        )
        deadline = monotonic() + interval

        def one(item):
            member, before = item
            task = member._metadata_value["settings"].get("chain", 1)
            if mode == "leapfrog":
                phase = "warmup_leapfrog" if before.adapting else "leapfrog"
                skip = before.trajectory_ready
            elif mode == "stepsize":
                phase = "stepsize_search"
                skip = not before.stepsize_search_active and (initial or before.pending_warmup_draw)
            else:
                phase = "adapt" if kind == "variational" and before.adapting else "advance"
                skip = bool(getattr(before, "termination_code", 0)) or (
                    target is not None and before.iteration == target
                )
            if skip:
                return before, None if limit is None else _empty(task, phase, limit)
            with member._lock:
                member._require_open()
                blocks, rows = member._native.batch(
                    _MODES[mode], size, max(0.0, deadline - monotonic()), limit or 0, stop
                )
                if not blocks:
                    raise RuntimeError("Native continuation batch made no progress")
                after = member.state
                if mode != "evaluation" and after.iteration != before.iteration:
                    raise RuntimeError("Native continuation batch published a draw")
                if limit is None:
                    return after, None
                values, seen = rows
                return after, EvaluationTrace(task, phase, values, seen, limit)

        try:
            items = tuple(zip(members, states, strict=True))
            results = session._tasks.map(one, items) if collection else (one(items[0]),)
            after, traces = zip(*results, strict=True)
            if collection and kind == "pathfinder":
                session._round_target(after)
            if collection and mode == "leapfrog" and not all(s.trajectory_in_flight for s in after):
                raise RuntimeError("Incomplete collection leapfrog batch")
            return (after if collection else after[0]), (() if limit is None else traces)
        except BaseException:
            if hasattr(session, "_failed"):
                session._failed = True
            raise
