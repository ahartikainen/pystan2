"""Opt-in, process-local cache of successfully verified immutable file contents."""

from ._draw_segments import _signature


class Verification:
    """Reuse a content check only for an identical file signature and expectation.

    This is not a security guarantee: an adversary or a filesystem that can
    change bytes without changing observable stat fields defeats the cache.
    A full verification ignores all previous entries.
    """

    def __init__(self, previous):
        self.previous = previous
        self.checked = {}

    def check(self, path, expectation, operation, *args):
        before = _signature(path)
        value = (before, expectation)
        if self.previous.get(path) != value:
            operation(path, *args)
            if _signature(path) != before:
                raise ValueError(f"Checkpoint file changed during verification: {path}")
        self.checked[path] = value
