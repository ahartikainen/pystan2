"""Portable standalone source bundles; use the local content-addressed native cache."""

from __future__ import annotations

import json
import re
import zipfile

from . import _build, _bundle

_METHODS = frozenset({"gradient", "jacobian", "hessian", "hvp", "jvp", "vjp", "third_product"})
_MAX_VARIANTS = 65536


def _validate(files, metadata):
    if (
        not isinstance(metadata, dict)
        or metadata.get("format") != "pystan-functions"
        or type(metadata.get("format_version")) is not int
        or metadata.get("format_version") != 1
    ):
        raise ValueError("Unsupported standalone function bundle format")
    if (metadata.get("stan_version"), metadata.get("stan_math_version")) != (
        _build.STAN_VERSION,
        _build.MATH_VERSION,
    ):
        raise ValueError("Function bundle requires a different Stan/Stan Math release")
    _bundle._validate(files, None)
    if any(name.startswith("cpp_") for name in files):
        raise ValueError("Standalone function bundles do not support C++ headers")
    expected = metadata.get("files")
    if not isinstance(expected, dict) or set(expected) != set(files):
        raise ValueError("Function bundle manifest does not match its members")
    if any(_bundle._digest(data) != expected[name] for name, data in files.items()):
        raise ValueError("Function bundle source checksum mismatch")
    flags = metadata.get("stanc_options")
    if not isinstance(flags, list) or not all(isinstance(s, str) for s in flags):
        raise ValueError("Invalid standalone function bundle compiler options")
    _build._flags(flags, ())
    options = metadata.get("build_options")
    if not isinstance(options, dict) or set(options) != {"build_profile", "cpu_target", "lto"}:
        raise ValueError("Invalid standalone function bundle build options")
    if (
        not isinstance(options["build_profile"], str)
        or not isinstance(options["cpu_target"], str)
        or not isinstance(options["lto"], bool)
    ):
        raise ValueError("Invalid standalone function bundle build options")
    _build._build_settings(options["build_profile"], options["cpu_target"], "first")
    variants = metadata.get("derivatives")
    if not isinstance(variants, list) or len(variants) > _MAX_VARIANTS:
        raise ValueError("Invalid standalone function bundle derivative list")
    seen = set()
    for variant in variants:
        if not isinstance(variant, dict) or set(variant) != {"name", "types", "method", "wrt"}:
            raise ValueError("Invalid standalone function bundle derivative entry")
        name, types, method, wrt = (variant[k] for k in ("name", "types", "method", "wrt"))
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII)
            or not isinstance(types, list)
            or not all(isinstance(t, str) for t in types)
            or not isinstance(method, str)
            or method not in _METHODS
            or not isinstance(wrt, list)
            or not wrt
            or any(type(i) is not int or not 0 <= i < len(types) for i in wrt)
            or len(set(wrt)) != len(wrt)
        ):
            raise ValueError("Invalid standalone function bundle derivative entry")
        key = (name, tuple(types), method, tuple(wrt))
        if key in seen:
            raise ValueError("Duplicate standalone function bundle derivative entry")
        seen.add(key)


def write(path, files, options, build_options, derivatives):
    from . import __version__

    metadata = {
        "format": "pystan-functions",
        "format_version": 1,
        "pystan_version": __version__,
        "stan_version": _build.STAN_VERSION,
        "stan_math_version": _build.MATH_VERSION,
        "stanc_options": list(options),
        "build_options": dict(build_options),
        "derivatives": list(derivatives),
        "files": {name: _bundle._digest(data) for name, data in sorted(files.items())},
    }
    _validate(files, metadata)
    # Match the read-side total uncompressed archive size limit.
    if (
        sum(map(len, files.values())) + len(json.dumps(metadata, indent=2, sort_keys=True).encode())
        > _bundle._MAX_BYTES
    ):
        raise ValueError("Standalone function bundle exceeds the source size limit")
    return _bundle._write_archive(path, metadata, files)


def read(path):
    """Validate without extracting files or loading any native code."""
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [m.filename for m in members]
        if len(names) != len(set(names)) or sum(m.file_size for m in members) > _bundle._MAX_BYTES:
            raise ValueError("Duplicate members or oversized function bundle")
        if "manifest.json" not in names:
            raise ValueError("Missing standalone function bundle manifest")
        metadata = json.loads(archive.read("manifest.json"))
        if not isinstance(metadata, dict) or not isinstance(metadata.get("files"), dict):
            raise ValueError("Invalid standalone function bundle manifest")
        expected = metadata["files"]
        if any(not _bundle._NAME.fullmatch(name) or name.startswith("cpp_") for name in expected):
            raise ValueError("Unsafe or unsupported standalone function bundle member name")
        if set(names) != {"manifest.json", *("sources/" + name for name in expected)}:
            raise ValueError("Function bundle manifest does not match its members")
        files = {name: archive.read("sources/" + name) for name in expected}
    _validate(files, metadata)
    return metadata, files
