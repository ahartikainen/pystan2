"""Immutable draw segments, published separately from the commit chain.

A segment is a concatenation of the original NPZ bytes. Its index is the
publication boundary; loose archives are removed only after publication and
verification. The original generation hashes remain authoritative.
"""

import hashlib
import io
import json
import os
import re
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from . import _checkpoint
from ._checkpoint_retention import _atomic_json

_INDEX = "draw-segments.json"
_DIRECTORY = "draw-segments"
_NAME = re.compile(r"pack-[0-9a-f]{32}\.bin\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_CHUNK = 1024**2


@dataclass(frozen=True)
class PackedDraw:
    path: Path
    offset: int
    size: int
    digest: str


def _signature(path):
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _index_signature(root):
    try:
        return _signature(root / _INDEX)
    except FileNotFoundError:
        return None


def _load_index(root):
    """Validate index structure and complete, nonoverlapping segment coverage."""
    try:
        value = json.loads((root / _INDEX).read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict) or set(value) != {"schema", "segments", "sha256"}:
        raise ValueError("Invalid draw segment index")
    checksum = value.pop("sha256")
    if (
        type(value["schema"]) is not int
        or value["schema"] != 1
        or checksum != _checkpoint.digest(_checkpoint.canonical_json(value))
        or not isinstance(value["segments"], list)
    ):
        raise ValueError("Invalid draw segment index checksum or schema")
    result = {}
    names = set()
    for segment in value["segments"]:
        if not isinstance(segment, dict) or set(segment) != {"file", "blocks"}:
            raise ValueError("Invalid draw segment fields")
        name, blocks = segment["file"], segment["blocks"]
        if (
            not isinstance(name, str)
            or not _NAME.fullmatch(name)
            or name in names
            or not isinstance(blocks, list)
            or len(blocks) < 2
        ):
            raise ValueError("Invalid draw segment name or block list")
        names.add(name)
        path = root / _DIRECTORY / name
        offset = 0
        previous = 0
        for block in blocks:
            if not isinstance(block, list) or len(block) != 4:
                raise ValueError("Invalid draw segment block")
            index, start, size, digest = block
            if (
                type(index) is not int
                or index <= previous
                or index in result
                or type(start) is not int
                or start != offset
                or type(size) is not int
                or size < 1
                or not isinstance(digest, str)
                or not _DIGEST.fullmatch(digest)
            ):
                raise ValueError("Invalid draw segment range or generation")
            result[index] = PackedDraw(path, start, size, digest)
            offset += size
            previous = index
        if not path.is_file() or path.stat().st_size != offset:
            raise ValueError(f"Missing or incorrectly sized draw segment: {path}")
    return result


def _by_segment(index):
    groups = defaultdict(list)
    for generation, block in index.items():
        groups[block.path].append((generation, block))
    return groups


def _publish_index(root, index):
    segments = []
    for path, group in _by_segment(index).items():
        blocks = [
            [generation, block.offset, block.size, block.digest]
            for generation, block in sorted(group, key=lambda pair: pair[1].offset)
        ]
        segments.append({"file": path.name, "blocks": blocks})
    value = {"schema": 1, "segments": segments}
    value["sha256"] = _checkpoint.digest(_checkpoint.canonical_json(value))
    _atomic_json(root / _INDEX, value)


def _loose_path(root, generation):
    return root / f"{generation:012d}" / "draws.npz"


def _digest_range(stream, size, output=None):
    digest = hashlib.sha256()
    while size:
        chunk = stream.read(min(_CHUNK, size))
        if not chunk:
            raise ValueError("Truncated draw segment or archive")
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
        size -= len(chunk)
    return digest.hexdigest()


def _check_digest(actual, expected, path):
    if actual != expected:
        raise ValueError(f"Checkpoint run checksum mismatch: {path}")


def _verify_segment(path, blocks):
    """Stream each original archive hash in physical order, without decoding it."""
    with path.open("rb") as stream:
        for _, block in sorted(blocks, key=lambda pair: pair[1].offset):
            if stream.tell() != block.offset:
                raise ValueError("Invalid draw segment coverage")
            _check_digest(_digest_range(stream, block.size), block.digest, path)
        if stream.read(1):
            raise ValueError("Unexpected trailing draw segment bytes")


class _DrawRange(io.RawIOBase):
    """Seekable bounded file view; ZIP readers cannot see adjacent archives."""

    def __init__(self, stream, offset, size):
        super().__init__()
        self._stream = stream
        self._offset = offset
        self._size = size
        self._position = 0
        stream.seek(offset)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_CUR:
            offset += self._position
        elif whence == os.SEEK_END:
            offset += self._size
        elif whence != os.SEEK_SET:
            raise ValueError("Invalid seek origin")
        if offset < 0:
            raise OSError("Negative draw archive seek")
        self._stream.seek(self._offset + offset)
        self._position = offset
        return offset

    def readinto(self, buffer):
        available = max(0, self._size - self._position)
        if not available:
            return 0
        view = memoryview(buffer).cast("B")
        count = self._stream.readinto(view[:available])
        self._position += count
        return count


@contextmanager
def _open_packed(block, expected):
    """Verify then expose one archive without copying a whole segment or block."""
    if block.digest != expected:
        raise ValueError("Draw segment does not match checkpoint run commit")
    with block.path.open("rb", buffering=0) as source:
        source.seek(block.offset)
        _check_digest(_digest_range(source, block.size), expected, block.path)
        with io.BufferedReader(_DrawRange(source, block.offset, block.size)) as stream:
            yield stream


def _pack(root, records):
    directory = root / _DIRECTORY
    directory.mkdir(exist_ok=True)
    destination = directory / f"pack-{uuid4().hex}.bin"
    fd, temporary = tempfile.mkstemp(prefix=".pending-pack-", dir=directory)
    blocks = {}
    try:
        with os.fdopen(fd, "wb") as output:
            for record in records:
                generation = record["index"]
                source = _loose_path(root, generation)
                start = output.tell()
                with source.open("rb") as stream:
                    size = os.fstat(stream.fileno()).st_size
                    if size < 1:
                        raise ValueError("Empty checkpoint draw archive")
                    digest = _digest_range(stream, size, output)
                    if stream.read(1):
                        raise ValueError("Draw archive changed during consolidation")
                _check_digest(digest, record["output_sha256"], source)
                blocks[generation] = PackedDraw(destination, start, size, digest)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        # Verify the actual published bytes before any references are installed.
        _verify_segment(destination, list(blocks.items()))
        return blocks
    finally:
        Path(temporary).unlink(missing_ok=True)


def _cleanup(root, index):
    """Finish interrupted deletion only after validating the authoritative copy."""
    for path, blocks in _by_segment(index).items():
        loose = [_loose_path(root, generation) for generation, _ in blocks]
        if any(source.exists() for source in loose):
            _verify_segment(path, blocks)
            for source in loose:
                source.unlink(missing_ok=True)
    # The caller owns the writer lock and has validated the entire commit chain.
    # No published segment is ever replaced or removed by consolidation.
    referenced = {block.path for block in index.values()}
    for path in (root / _DIRECTORY).glob("pack-*.bin"):
        if _NAME.fullmatch(path.name) and path not in referenced:
            path.unlink()
    for path in (root / _DIRECTORY).glob(".pending-pack-*"):
        if path.is_file():
            path.unlink()


def _groups(root, records, index, max_blocks, max_bytes):
    group = []
    total = 0
    for record in records:
        if not record["rows"] or record["index"] in index:
            continue
        size = _loose_path(root, record["index"]).stat().st_size
        if size > max_bytes or total + size > max_bytes or len(group) == max_blocks:
            if len(group) >= 2:
                yield group
            group, total = [], 0
        if size <= max_bytes:
            group.append(record)
            total += size
    if len(group) >= 2:
        yield group


def _consolidate(root, records, index, max_blocks, max_bytes):
    """Publish one immutable segment at a time; retries never rewrite commits."""
    _cleanup(root, index)
    for group in _groups(root, records, index, max_blocks, max_bytes):
        packed = _pack(root, group)
        new_index = {**index, **packed}
        _publish_index(root, new_index)
        index = new_index
        for generation in packed:
            _loose_path(root, generation).unlink()
    return index
