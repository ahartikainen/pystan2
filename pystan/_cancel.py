"""Cooperative cancellation shared by the native inference services."""

from contextlib import contextmanager
from threading import Lock


class InferenceCancelled(RuntimeError):
    """An inference run was stopped; no complete fit was produced."""


class CancellationToken:
    """Thread-safe, sticky stop request; never forcibly kills a thread.

    Native services observe the request at their next interrupt or supported
    output callback.
    Compilation and individual long-running native operations are not preempted.
    Use one token per inference call (including its internal preparation calls).
    """

    def __init__(self):
        self._lock = Lock()
        self._requested = False
        self._native = None

    @property
    def requested(self):
        """Whether cancellation has been requested."""
        with self._lock:
            return self._requested

    def request(self):
        """Request cancellation from another thread."""
        with self._lock:
            self._requested = True
            if self._native is not None:
                self._native.request()

    def check(self):
        """Raise if a request has already been made."""
        if self.requested:
            raise InferenceCancelled("Inference cancelled")

    @contextmanager
    def _bind(self, native):
        with self._lock:
            if self._requested:
                raise InferenceCancelled("Inference cancelled")
            if self._native is not None:
                raise RuntimeError("CancellationToken is already bound to another service")
            self._native = native
        try:
            yield
        except RuntimeError as exc:
            # Do not hide unrelated native failures just because Stop was clicked.
            if self.requested and (
                "Sampling cancelled" in str(exc) or getattr(native, "interrupted", False)
            ):
                raise InferenceCancelled("Inference cancelled") from exc
            raise
        finally:
            with self._lock:
                self._native = None


def check_cancel(token):
    if token is not None:
        if not isinstance(token, CancellationToken):
            raise TypeError("cancel_token must be a CancellationToken")
        token.check()


@contextmanager
def bind_cancel(token, native):
    if token is None:
        yield
    else:
        with token._bind(native):
            yield
