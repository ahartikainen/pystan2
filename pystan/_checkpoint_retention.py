"""Opt-in retention of native states without rewriting the draw journal."""

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from . import _checkpoint


@dataclass(frozen=True)
class CheckpointRetention:
    """Keep the newest states, optional periodic anchors, and optionally state zero.

    ``keep_last=None`` disables retirement. Periodic anchors are generation
    numbers (not transition counts). A retired state cannot be restored by
    later relaxing the policy. Draws and commit records are never retired.
    """

    keep_last: int | None = None
    keep_every: int | None = None
    keep_initial: bool = True

    def __post_init__(self):
        for name in ("keep_last", "keep_every"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if type(self.keep_initial) is not bool:
            raise ValueError("keep_initial must be a bool")

    def keeps(self, index, latest):
        return (
            self.keep_last is None
            or index > latest - self.keep_last
            or (index == 0 and self.keep_initial)
            or (index > 0 and self.keep_every is not None and index % self.keep_every == 0)
        )


@dataclass(frozen=True)
class CheckpointStorage:
    """Logical file sizes in bytes, excluding locks and abandoned staging files.

    ``draw_files`` counts both loose archives and referenced segment files,
    including redundant loose copies after interrupted cleanup. ``packed_blocks``
    counts the original sampling generations stored in segments.
    """

    generations: int
    retained_states: int
    retired_states: int
    state_bytes: int
    draw_bytes: int
    metadata_bytes: int
    diagnostic_bytes: int = 0
    shared_manifest_bytes: int = 0
    draw_files: int = 0
    draw_segments: int = 0
    packed_blocks: int = 0

    @property
    def total_bytes(self):
        return (
            self.state_bytes
            + self.draw_bytes
            + self.metadata_bytes
            + self.diagnostic_bytes
            + self.shared_manifest_bytes
        )


def _atomic_json(path, value):
    fd, name = tempfile.mkstemp(prefix=".retention-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_checkpoint.canonical_json(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _policy(value):
    if value is None:
        return CheckpointRetention()
    if not isinstance(value, CheckpointRetention):
        raise TypeError("retention must be a CheckpointRetention or None")
    return value


def _load_policy(root):
    path = root / "retention.json"
    if not path.exists():
        return CheckpointRetention()
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict) or set(value) != {"schema", "policy", "sha256"}:
        raise ValueError("Invalid checkpoint retention policy")
    checksum = value.pop("sha256")
    if value["schema"] != 1 or checksum != _checkpoint.digest(_checkpoint.canonical_json(value)):
        raise ValueError("Checkpoint retention policy checksum mismatch")
    policy = value["policy"]
    if not isinstance(policy, dict) or set(policy) != {"keep_last", "keep_every", "keep_initial"}:
        raise ValueError("Invalid checkpoint retention policy fields")
    return CheckpointRetention(**policy)


def _save_policy(root, policy):
    value = {"schema": 1, "policy": asdict(policy)}
    value["sha256"] = _checkpoint.digest(_checkpoint.canonical_json(value))
    _atomic_json(root / "retention.json", value)


def _retirement(record):
    return {"schema": 1, "commit_sha256": record["sha256"]}


def _is_retired(folder, record):
    marker = folder / "retired.json"
    if not marker.exists():
        return False
    if marker.read_bytes() != _checkpoint.canonical_json(_retirement(record)):
        raise ValueError(f"Invalid checkpoint retirement marker: {marker}")
    return True


def _mark_retired(folder, record):
    _atomic_json(folder / "retired.json", _retirement(record))
