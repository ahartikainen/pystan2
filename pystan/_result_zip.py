"""Atomic, checksummed NumPy result bundles; no xarray or pickle dependency."""

import hashlib
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from ._result_io import _SCHEMA, _decode, _encode, _from_result_manifest, _result_manifest

_MAX_MANIFEST = 64 * 1024**2
_BLOCK = 1024**2


class _HashedStream:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.count = 0

    def write(self, data):
        count = self.stream.write(data)
        self.digest.update(data)
        self.count += count
        return count

    def read(self, size=-1):
        data = self.stream.read(size)
        self.digest.update(data)
        self.count += len(data)
        return data

    def readinto(self, dest):
        count = self.stream.readinto(dest)
        self.digest.update(dest[:count])
        self.count += count
        return count


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def save_zip(fit, path, *, overwrite=False):
    """Store the existing native result schema, including history and traces."""
    path = Path(path).expanduser()
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    manifest, raw = _result_manifest(fit)
    arrays = {"native.npy": raw}
    if fit.history_array is not None:
        arrays["history.npy"] = fit.history_array
    if fit.trace_array is not None:
        arrays["trace.npy"] = fit.trace_array
    payload = _json(_encode(manifest))
    if len(payload) > _MAX_MANIFEST:
        raise ValueError("Result metadata exceeds the 64 MiB limit")
    fd, filename = tempfile.mkstemp(prefix=".pystan-result-", suffix=".zip", dir=path.parent)
    os.close(fd)
    temp = Path(filename)
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            hashes = {}
            for name, array in arrays.items():
                with archive.open(name, "w", force_zip64=True) as member:
                    writer = _HashedStream(member)
                    np.lib.format.write_array(writer, array, version=(2, 0), allow_pickle=False)
                    hashes[name] = writer.digest.hexdigest()
            archive.writestr("result.json", payload)
            hashes["result.json"] = hashlib.sha256(payload).hexdigest()
            envelope = {"format": "pystan-result", "version": 1, "files": hashes}
            archive.writestr("manifest.json", _json(envelope))
        with temp.open("r+b") as stream:
            os.fsync(stream.fileno())
        if overwrite:
            temp.replace(path)
        elif os.name == "nt":
            # Windows rename fails if the destination already exists.
            temp.rename(path)
        else:
            # Atomic publication without replacing a concurrently created file.
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def _small_member(archive, name, limit):
    if archive.getinfo(name).file_size > limit:
        raise ValueError(f"Result archive member too large: {name}")
    return archive.read(name)


def _array(archive, name, checksum, ndim):
    """Validate the NPY header and byte count before allocating the array."""
    with archive.open(name) as member:
        reader = _HashedStream(member)
        if np.lib.format.read_magic(reader) != (2, 0):
            raise ValueError("Unsupported result array format")
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(reader)
        if (
            len(shape) != ndim
            or any(type(n) is not int or n < 0 for n in shape)
            or dtype.kind != "f"
            or dtype.itemsize != 8
            or reader.count + math.prod(shape) * dtype.itemsize != archive.getinfo(name).file_size
        ):
            raise ValueError(f"Invalid result array header: {name}")
        array = np.empty(shape, dtype=dtype, order="F" if fortran else "C")
        target = memoryview(array.ravel(order="K")).cast("B")
        offset = 0
        while offset < len(target):
            size = reader.readinto(target[offset : offset + _BLOCK])
            if not size:
                raise ValueError(f"Truncated result array: {name}")
            offset += size
        if reader.read(1) or reader.digest.hexdigest() != checksum:
            raise ValueError(f"Result array checksum mismatch: {name}")
    return array.astype(np.float64, copy=False)


def load_zip(path):
    """Read a detached result; never extract paths or load executable objects."""
    with zipfile.ZipFile(Path(path).expanduser()) as archive:
        names = archive.namelist()
        required = {"manifest.json", "result.json", "native.npy"}
        allowed = required | {"history.npy", "trace.npy"}
        if len(set(names)) != len(names) or not required <= set(names) <= allowed:
            raise ValueError("Invalid result ZIP members")
        envelope = json.loads(_small_member(archive, "manifest.json", _MAX_MANIFEST))
        if (
            not isinstance(envelope, dict)
            or set(envelope) != {"format", "version", "files"}
            or envelope["format"] != "pystan-result"
            or envelope["version"] != 1
        ):
            raise ValueError("Unsupported result ZIP schema")
        hashes = envelope["files"]
        if not isinstance(hashes, dict) or set(hashes) != set(names) - {"manifest.json"}:
            raise ValueError("Invalid result ZIP checksum table")
        payload = _small_member(archive, "result.json", _MAX_MANIFEST)
        if hashlib.sha256(payload).hexdigest() != hashes["result.json"]:
            raise ValueError("Result metadata checksum mismatch")
        manifest = _decode(json.loads(payload))
        if not isinstance(manifest, dict) or manifest.get("version") != _SCHEMA:
            raise ValueError("Unsupported native result schema")
        raw = _array(archive, "native.npy", hashes["native.npy"], 3)
        fit = _from_result_manifest(manifest, np.asfortranarray(raw))
        if "history.npy" in hashes:
            if not hasattr(fit, "_history_group"):
                raise ValueError("Unexpected result history")
            fit._set_history(_array(archive, "history.npy", hashes["history.npy"], 2))
        trace_fields = ("_trace_names", "_trace_seen", "_trace_algorithm", "_trace_rank")
        if "trace.npy" in hashes:
            fit._set_trace(
                _array(archive, "trace.npy", hashes["trace.npy"], 2),
                fit._trace_names,
                fit._trace_seen,
                fit._trace_algorithm,
                getattr(fit, "_trace_rank", 0),
            )
        elif any(hasattr(fit, field) for field in trace_fields):
            raise ValueError("Missing result trace")
        if hasattr(fit, "_eta_history"):
            if not hasattr(fit, "_set_eta_history"):
                raise ValueError("Unexpected ADVI eta history")
            fit._set_eta_history(fit._eta_history)
        return fit
