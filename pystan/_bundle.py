"""Portable, source-only model bundles and deterministic include snapshots.

Archives are not sandboxed: only compile code (including C++) that you trust.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import zipfile
from pathlib import Path

from . import _build

# Match complete static include directives, not commented-out text. Preserve line
# counts so stanc diagnostics still refer to the correct lines in each file.
_INCLUDE = re.compile(r'^([ \t]*#[ \t]*include[ \t]+)("[^"\n]+"|<[^>\n]+>|[^\s]+)', re.M)
_LEX = re.compile(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
_NAME = re.compile(r"(?:model\.stan|original\.stan|(?:stan|cpp)_[0-9]{5}_[A-Za-z0-9_.-]+)\Z")
_MAX_BYTES = 256 * 1024**2


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _without_comments(text):
    def mask(match):
        value = match.group()
        if value.startswith(("//", "/*")):
            return "".join("\n" if c == "\n" else " " for c in value)
        return value

    return _LEX.sub(mask, text)


def _snapshot(code, roots, *, user_header=None, cpp_include_paths=()):
    """Freeze static local includes; rewrite references to collision-free names.

    System/Stan/Boost angle-bracket includes are resolved by the native compiler.
    Macro-expanded C++ includes, external object libraries and generated headers
    are not supported as portable bundle inputs.
    """
    roots = tuple(Path(p).resolve() for p in roots)
    cpp_roots = tuple(Path(p).expanduser().resolve() for p in cpp_include_paths)
    files = {"original.stan": code.encode("utf-8")}
    seen = {}

    def add(path, language, search):
        key = (language, path)
        if key in seen:
            return seen[key]
        if len(seen) >= 99999:
            raise ValueError("Too many local include files")
        name = f"{language}_{len(seen):05d}_{re.sub(r'[^A-Za-z0-9_.-]', '_', path.name)}"
        seen[key] = name
        files[name] = rewrite(
            path.read_text(encoding="utf-8"), path.parent, language, search
        ).encode("utf-8")
        return name

    def rewrite(text, parent, language, search):
        masked = _without_comments(text)
        edits = []
        for match in _INCLUDE.finditer(masked):
            spec = text[match.start(2) : match.end(2)]
            if language == "cpp" and not spec.startswith(('"', "<")):
                raise ValueError(f"Macro-expanded C++ include is not portable: {spec}")
            name = spec.strip('"<>')
            if language == "cpp" and spec.startswith("<"):
                # Standard and pinned upstream headers are not vendored.
                candidates = search
            else:
                candidates = (() if parent is None else (parent,)) + search
            paths = [Path(name)] if Path(name).is_absolute() else [p / name for p in candidates]
            source = next((p.resolve() for p in paths if p.is_file()), None)
            if source is None:
                if language == "cpp" and spec.startswith("<"):
                    continue
                raise FileNotFoundError(f"Cannot resolve {language} include {name!r}")
            target = add(source, language, search)
            edits.append((match.start(2), match.end(2), f'"{target}"'))
        for start, end, value in reversed(edits):
            text = text[:start] + value + text[end:]
        return text

    files["model.stan"] = rewrite(code, None, "stan", roots).encode("utf-8")
    header = None
    if user_header is not None:
        path = Path(user_header).expanduser().resolve()
        header = add(path, "cpp", (path.parent, *cpp_roots))
    return files, header


def _validate(files, header):
    if not {"model.stan", "original.stan"} <= files.keys():
        raise ValueError("Model bundle has no Stan source")
    if any(not _NAME.fullmatch(name) for name in files):
        raise ValueError("Unsafe or unsupported model bundle member name")
    if header is not None and (header not in files or not header.startswith("cpp_")):
        raise ValueError("Model bundle has an invalid C++ header entry")
    if sum(map(len, files.values())) > _MAX_BYTES:
        raise ValueError("Model bundle exceeds the source size limit")
    for value in files.values():
        value.decode("utf-8")


def _metadata(files, header, options, name):
    from . import __version__

    _validate(files, header)
    return {
        "format": "pystan-model",
        "format_version": 1,
        "pystan_version": __version__,
        "stan_version": _build.STAN_VERSION,
        "stan_math_version": _build.MATH_VERSION,
        "model_name": name,
        "stanc_options": list(options),
        "user_header": header,
        "files": {name: _digest(data) for name, data in sorted(files.items())},
    }


def write_bundle(
    path,
    files,
    header,
    options,
    name,
    *,
    derivatives="first",
    external_names=(),
    build_options=None,
):
    """Write atomically; no native executables, user data or absolute paths."""
    path = Path(path).expanduser()
    metadata = _metadata(files, header, options, name)
    if derivatives not in {"first", "second", "third"}:
        raise ValueError("Invalid derivative build mode")
    metadata["derivatives"] = derivatives
    metadata["external_names"] = list(external_names)
    if build_options is not None:
        metadata["build_options"] = _validate_build_options(build_options)
    return _write_archive(path, metadata, files)


def _write_archive(path, metadata, files):
    path = Path(path).expanduser()
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(metadata, indent=2, sort_keys=True))
            for key, data in sorted(files.items()):
                archive.writestr("sources/" + key, data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def _validate_build_options(options):
    if not isinstance(options, dict) or set(options) - {
        "build_profile",
        "cpu_target",
        "services",
        "lto",
        "opencl",
        "opencl_device",
    }:
        raise ValueError("Invalid saved build options")
    if "build_profile" in options and options["build_profile"] not in {
        "default",
        "fast-build",
        "balanced",
        "fast-runtime",
    }:
        raise ValueError("Invalid saved build profile")
    if "cpu_target" in options and options["cpu_target"] not in {"portable", "native", "avx2"}:
        raise ValueError("Invalid saved CPU target")
    if "services" in options and options["services"] not in {
        "all",
        "lazy",
        "density",
        *_build._SERVICE_GROUPS,
    }:
        raise ValueError("Invalid saved service mode")
    if "lto" in options and not isinstance(options["lto"], bool):
        raise ValueError("Invalid saved LTO setting")
    from . import _opencl

    _opencl.settings(options.get("opencl", False), options.get("opencl_device"))
    return dict(options)


def read_bundle(path):
    """Read and validate a source bundle without extracting or executing files."""
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [m.filename for m in members]
        if len(names) != len(set(names)) or sum(m.file_size for m in members) > _MAX_BYTES:
            raise ValueError("Duplicate members or oversized model bundle")
        metadata = json.loads(archive.read("manifest.json"))
        if metadata.get("format") != "pystan-model" or metadata.get("format_version") != 1:
            raise ValueError("Unsupported model bundle format")
        if (metadata.get("stan_version"), metadata.get("stan_math_version")) != (
            _build.STAN_VERSION,
            _build.MATH_VERSION,
        ):
            raise ValueError("Bundle requires a different Stan/Stan Math release")
        expected = metadata["files"]
        if not isinstance(expected, dict) or set(names) != {
            "manifest.json",
            *("sources/" + name for name in expected),
        }:
            raise ValueError("Model bundle manifest does not match its members")
        files = {name: archive.read("sources/" + name) for name in expected}
        _validate(files, metadata.get("user_header"))
        if any(_digest(data) != expected[name] for name, data in files.items()):
            raise ValueError("Model bundle source checksum mismatch")
        options = metadata["stanc_options"]
        if not isinstance(options, list) or not all(isinstance(s, str) for s in options):
            raise ValueError("Invalid model bundle compiler options")
        if metadata.get("derivatives", "first") not in {"first", "second", "third"}:
            raise ValueError("Invalid derivative build mode")
        names = metadata.get("external_names", [])
        if (
            not isinstance(names, list)
            or not all(
                isinstance(n, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", n) for n in names
            )
            or names != sorted(set(names))
            or (names and not metadata.get("user_header"))
        ):
            raise ValueError("Invalid external function requirements")
        if not isinstance(metadata["model_name"], str):
            raise ValueError("Invalid model name")
        if "build_options" in metadata:
            _validate_build_options(metadata["build_options"])
        return metadata, files
