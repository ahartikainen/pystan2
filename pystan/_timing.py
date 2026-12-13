"""Monotonic elapsed timing at API boundaries, not at every AD evaluation."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from time import perf_counter_ns, process_time_ns


class Measurement:
    """Explicit, single-use measurement scope for an arbitrary Python operation.

    CPU time is optional and process-wide, not a per-chain or subprocess measure.
    Wall time includes waiting, copying, compilation and callbacks in the scope.
    """

    def __init__(self, label, *, cpu=False):
        if type(cpu) is not bool:
            raise TypeError("cpu must be a bool")
        self.label = str(label)
        self._cpu = cpu
        self._start = None
        self.wall_seconds = None
        self.cpu_seconds = None
        self.status = "pending"

    def __enter__(self):
        if self.status != "pending":
            raise RuntimeError("A measurement is single-use")
        self._start = perf_counter_ns()
        self._cpu_start = process_time_ns() if self._cpu else None
        self.status = "running"
        return self

    def __exit__(self, kind, value, traceback):
        self.cpu_seconds = (process_time_ns() - self._cpu_start) / 1e9 if self._cpu else None
        self.wall_seconds = (perf_counter_ns() - self._start) / 1e9
        self.status = "completed" if kind is None else "failed"

    def to_dict(self):
        """A detached report in seconds; unavailable times are None."""
        return {
            "label": self.label,
            "wall_seconds": self.wall_seconds,
            "cpu_seconds": self.cpu_seconds,
            "status": self.status,
        }


def measure(label="operation", *, cpu=False):
    """Measure a complete call, materialized stream, export or other explicit scope."""
    return Measurement(label, cpu=cpu)


class _Timer:
    """Per-call coarse timer; detailed markers are optional and non-overlapping."""

    def __init__(self, operation, level):
        if level not in ("off", "basic", "detailed"):
            raise ValueError("timing must be 'off', 'basic' or 'detailed'")
        self.operation = operation
        self.level = level
        self.start = perf_counter_ns() if level != "off" else None
        self.previous = self.start
        self.phases = {}
        self.details = []
        self.commits = deque(maxlen=32) if level == "detailed" else None
        self.commits_seen = 0

    def mark(self, name):
        if self.level == "detailed":
            now = perf_counter_ns()
            self.phases[name] = (now - self.previous) / 1e9
            self.previous = now

    def observe_commit(self, event):
        """Record elapsed intervals at existing committed-event boundaries only."""
        if self.commits is None:
            return
        now = perf_counter_ns()
        self.commits.append(
            {
                "generation": event.generation,
                "phase": event.phase,
                "committed_budget": event.committed_budget,
                "interval_seconds": (now - self.previous) / 1e9,
                "elapsed_seconds": (now - self.start) / 1e9,
            }
        )
        self.previous = now
        self.commits_seen += 1

    def report(self, *, status="completed"):
        if self.start is None:
            return None
        result = {
            "operation": self.operation,
            "level": self.level,
            "wall_seconds": (perf_counter_ns() - self.start) / 1e9,
            "status": status,
            "clock": "monotonic",
        }
        if self.level == "detailed":
            result["phases"] = deepcopy(self.phases)
            if self.details:
                result["native_services"] = deepcopy(self.details)
            if self.commits_seen:
                result["commits_seen"] = self.commits_seen
                result["recent_commits"] = deepcopy(list(self.commits))
        return result


def _attach_timing(result, timer):
    # Fit metadata is preserved by both the ZIP and grouped archives. Do not
    # store per-draw arrays in the manifest (large campaigns can exceed its size).
    report = timer.report()
    if report is not None:
        native = result.native_fit
        native._provenance = dict(native.metadata, timing=report)
    return result


# The Python service boundary runs on the calling thread, even though its
# native computation may run in a worker. No context or timer is read in
# gradient/transition hot loops. Each ordinary modern call scopes this value,
# so concurrently executing fits do not share timing state.
_ACTIVE_SERVICE = ContextVar("pystan_service_timing", default=None)


@contextmanager
def _service_scope(timer):
    token = _ACTIVE_SERVICE.set(timer if timer.level == "detailed" else None)
    try:
        yield
    finally:
        _ACTIVE_SERVICE.reset(token)


def _service_timer(operation):
    return _Timer(operation, "detailed") if _ACTIVE_SERVICE.get() is not None else None


def _finish_service(timer):
    if timer is not None:
        _ACTIVE_SERVICE.get().details.append(timer.report())
