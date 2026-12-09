"""Bounded, checksummed checkpoint envelopes; no pickle or raw object dumps."""

import hashlib
import json
import os
import platform
import sys
import tempfile
import zipfile
from pathlib import Path

_FORMAT = "pystan.algorithm-state"
_SCHEMA = 1
_MAX_MANIFEST = 64 * 1024**2
_MAX_STATE = 1024**3


def canonical_json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def library_digest(library):
    with Path(library.path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def environment():
    from . import MATH_VERSION, STAN_VERSION, __version__

    return {
        "pystan": __version__,
        "stan": STAN_VERSION,
        "stan_math": MATH_VERSION,
        "system": platform.system(),
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
    }


def write_checkpoint(path, metadata, state, *, overwrite=False):
    """Publish a complete archive atomically; refuse an existing path by default."""
    path = Path(path)
    if not isinstance(state, bytes) or not 0 < len(state) <= _MAX_STATE:
        raise ValueError("Invalid native checkpoint size")
    envelope = {
        "format": _FORMAT,
        "schema": _SCHEMA,
        "metadata": metadata,
        "state_sha256": digest(state),
    }
    encoded = canonical_json(envelope)
    if len(encoded) > _MAX_MANIFEST:
        raise ValueError("Checkpoint manifest too large")
    # The checksum includes metadata and payload identity, not only the native
    # state. This detects accidental corruption, not malicious authorship.
    manifest = canonical_json({**envelope, "manifest_sha256": digest(encoded)})
    if len(manifest) > _MAX_MANIFEST:
        raise ValueError("Checkpoint manifest too large")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    fd, temporary = tempfile.mkstemp(prefix=".pystan-state-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w+b") as file:
            with zipfile.ZipFile(file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("manifest.json", manifest)
                archive.writestr("state.bin", state)
            file.flush()
            os.fsync(file.fileno())
        if overwrite:
            os.replace(temporary, path)
        elif os.name == "nt":
            # Windows rename fails rather than replacing an existing file.
            os.rename(temporary, path)
        else:
            # Hard link atomically fails if another writer created the path.
            # Never fall back to a racy check followed by destructive rename.
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def read_checkpoint(path):
    """Read only the two expected entries, without extracting anything."""
    with zipfile.ZipFile(path, "r") as archive:
        if sorted(archive.namelist()) != ["manifest.json", "state.bin"]:
            raise ValueError("Invalid checkpoint archive entries")
        for name, limit in (("manifest.json", _MAX_MANIFEST), ("state.bin", _MAX_STATE)):
            if not 0 < archive.getinfo(name).file_size <= limit:
                raise ValueError("Invalid checkpoint entry size")
        manifest = json.loads(archive.read("manifest.json"))
        if not isinstance(manifest, dict) or set(manifest) != {
            "format",
            "schema",
            "metadata",
            "manifest_sha256",
            "state_sha256",
        }:
            raise ValueError("Invalid checkpoint manifest")
        if manifest["format"] != _FORMAT or manifest["schema"] != _SCHEMA:
            raise ValueError("Unsupported checkpoint schema")
        checksum = manifest.pop("manifest_sha256")
        if checksum != digest(canonical_json(manifest)):
            raise ValueError("Checkpoint manifest checksum mismatch")
        if not isinstance(manifest["metadata"], dict):
            raise ValueError("Invalid checkpoint metadata")
        state = archive.read("state.bin")
        if digest(state) != manifest["state_sha256"]:
            raise ValueError("Native checkpoint checksum mismatch")
    return manifest["metadata"], state
