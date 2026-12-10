"""Suspend native services at cooperative boundaries, without restarting them."""

import operator
import time
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock, Thread

from ._cancel import CancellationToken, InferenceCancelled


@dataclass(frozen=True)
class SessionStatus:
    """Number of permitted boundaries crossed, and current lifecycle state."""

    boundaries: int
    state: str


class _GateGroup:
    """Independent native gates; advance every active chain by the same budget."""

    def __init__(self, gates):
        self.gates = tuple(gates)
        self._done = set()
        self._lock = Lock()

    def enable_pause(self):
        for gate in self.gates:
            gate.enable_pause()

    @property
    def interrupted(self):
        return any(gate.interrupted for gate in self.gates)

    def request(self):
        for gate in self.gates:
            gate.request()

    def complete(self, index):
        with self._lock:
            self._done.add(index)

    def pause_status(self):
        with self._lock:
            states = [gate.pause_status() for gate in self.gates]
            active = [waiting for i, (_, waiting) in enumerate(states) if i not in self._done]
            return min(passed for passed, _ in states), bool(active) and all(active)

    def grant(self, n):
        with self._lock:
            for i, gate in enumerate(self.gates):
                if i not in self._done:
                    gate.grant(n)

    def release_all(self):
        for gate in self.gates:
            gate.release_all()


class _SessionToken(CancellationToken):
    _per_chain_pause = True

    def __init__(self):
        super().__init__()
        self.gate = None

    @contextmanager
    def _bind(self, native):
        if self.gate is not None:
            raise RuntimeError("A session supports only one native service invocation")
        native.enable_pause()
        with super()._bind(native):
            self.gate = native
            yield


class InferenceSession:
    """Live native services, retaining each sampler/optimizer and RNG.

    Sampling uses one independently gated native service per chain. All chains
    must be able to run simultaneously. Boundaries are the minimum number
    crossed by any chain, and advance grants that budget to each active chain.

    Use a context manager; closing cancels an unfinished run and joins the
    worker. The original maximum iteration budget and adaptation schedule are
    fixed at entry. ADVI boundaries are *after* ELBO evaluations, not gradient
    iterations. Partial batches are not a completed fit or resumable checkpoint.
    Only cancel() may be called concurrently with advance()/finish().
    """

    def __init__(self, model, data=None, *, method="sample", batch_directory=None, **kwargs):
        if getattr(model, "_opencl", False):
            raise ValueError(
                "OpenCL cooperative sessions are not yet supported; use sample or optimize"
            )
        if method not in {"mcmc", "sample", "optimize", "vi", "variational"}:
            raise ValueError("Sessions support sample, mcmc, optimize and vi")
        if any(
            k in kwargs
            for k in ("cancel_token", "on_draws", "on_history", "on_trace", "progress", "profile")
        ):
            raise ValueError("A session owns cancellation, progress and batch callbacks")
        self._sampling = method in {"sample", "mcmc"}
        if self._sampling:
            if kwargs.get("initialization") is not None:
                raise ValueError("Sessions do not support approximate initialization")
            chains = operator.index(kwargs.get("chains", 1))
            if chains < 1:
                raise ValueError("chains must be positive")
            parallel = kwargs.get("parallel_chains")
            if parallel is not None and parallel != -1 and parallel < chains:
                raise ValueError("Sessions require all chains to run concurrently")
            kwargs["chains"] = chains
            kwargs["on_draws"] = self._record
        else:
            kwargs["save_history"] = True
            kwargs["on_history"] = self._record
            if method in {"vi", "variational"}:
                kwargs["on_draws"] = self._record
        self._run = getattr(model, method)
        self._data = data
        self._kwargs = kwargs
        self._token = _SessionToken()
        self._future = Future()
        self._thread = None
        self._batches = []
        self._journal = None
        if batch_directory is not None:
            from ._stream import BatchJournal

            self._journal = BatchJournal(batch_directory)
        self._lock = Lock()
        self.boundary_kind = (
            "iteration_start" if method in {"sample", "mcmc", "optimize"} else "elbo_evaluation"
        )

    def _record(self, batch):
        if self._journal is not None:
            self._journal(batch)
        else:
            with self._lock:
                self._batches.append(batch)

    @property
    def batches(self):
        """Immutable published batches (may lag the native boundary briefly)."""
        return tuple(self.iter_batches())

    def iter_batches(self):
        """Iterate over a snapshot of committed batches, lazily if disk-backed."""
        if self._journal is not None:
            yield from self._journal
        else:
            with self._lock:
                snapshot = tuple(self._batches)
            yield from snapshot

    def partial_result(self):
        """Return a labeled snapshot of published batches, possibly lagging a live pause.

        Use cancel_and_collect for a stopped snapshot after all callbacks finish.
        This is not a completed fit or a serializable native checkpoint.
        """
        from ._partial import PartialInference

        return PartialInference(self.iter_batches(), state=self.status.state)

    def cancel_and_collect(self):
        """Cancel, join the service worker and return its published partial result."""
        if self._thread is None:
            raise RuntimeError("Enter the session first")
        self.close()
        exc = self._future.exception()
        if exc is not None and not isinstance(exc, InferenceCancelled):
            self._future.result()
        return self.partial_result()

    def _worker(self):
        try:
            result = self._run(self._data, cancel_token=self._token, **self._kwargs)
        except BaseException as exc:
            self._future.set_exception(exc)
        else:
            self._future.set_result(result)

    @property
    def status(self):
        if self._thread is None:
            return SessionStatus(0, "created")
        gate = self._token.gate
        passed, waiting = gate.pause_status() if gate is not None else (0, False)
        if self._future.done():
            exc = self._future.exception()
            state = (
                "cancelled" if isinstance(exc, InferenceCancelled) else "failed" if exc else "done"
            )
        else:
            state = "paused" if waiting else "running"
        return SessionStatus(passed, state)

    def _wait(self):
        while True:
            status = self.status
            if status.state != "running":
                if status.state == "failed":
                    self._future.result()
                return status
            time.sleep(0.01)

    def __enter__(self):
        if self._thread is not None:
            raise RuntimeError("A session cannot be entered twice")
        self._thread = Thread(target=self._worker, name="pystan-session")
        self._thread.start()
        try:
            self._wait()
        except BaseException:
            self.close()
            raise
        return self

    def advance(self, n=1):
        """Permit n boundaries, then wait for the next pause or completion."""
        n = operator.index(n)
        if n < 1:
            raise ValueError("n must be positive")
        if self.status.state != "paused":
            raise RuntimeError("Session must be paused to advance")
        try:
            self._token.gate.grant(n)
            return self._wait()
        except BaseException:
            self.close()
            raise

    def finish(self):
        """Release all remaining boundaries and return the completed result."""
        if self._thread is None:
            raise RuntimeError("Enter the session first")
        if not self._future.done():
            if self._token.gate is None:
                raise RuntimeError("Session has not reached a native service")
            self._token.gate.release_all()
        try:
            return self._future.result()
        except BaseException:
            self.close()
            raise

    def cancel(self):
        """Request a cooperative stop, including while suspended."""
        self._token.request()

    def close(self):
        if self._thread is not None:
            if not self._future.done():
                self.cancel()
            self._thread.join()

    def __exit__(self, *exc):
        self.close()
