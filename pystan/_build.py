"""Manage a pinned Stan source tree, native objects and content-addressed models."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

from filelock import FileLock
from platformdirs import user_cache_dir

STAN_VERSION = "2.40.0"
MATH_VERSION = "5.4.0"
RAPIDJSON_VERSION = "1.1.0"
_SOURCE_NAME = f"stan-{STAN_VERSION}-math-{MATH_VERSION}"
_SOURCE_ARCHIVES = (
    ("stan", "stan-dev/stan", "stan", STAN_VERSION),
    ("math", "stan-dev/math", "math", MATH_VERSION),
    ("rapidjson", "Tencent/rapidjson", "rapidjson", RAPIDJSON_VERSION),
)
# Published SHA-256 values for the standalone stanc3 v2.40.0 release assets.
# Update together with STAN_VERSION, never choose a floating nightly build.
_STANC_ASSETS = {
    ("Linux", "x86_64"): (
        "linux-stanc",
        "29306a35092c7f6c1aa20df903ddb9dcd83af5995ba37630324a2e019d05e6f4",
    ),
    ("Linux", "aarch64"): (
        "linux-arm64-stanc",
        "695c7a109450dede5bf1201d75b33c046463cdc0d81a3aac511caa9e32aa17f5",
    ),
    ("Linux", "ppc64le"): (
        "linux-ppc64el-stanc",
        "34de498c4569fded118791d34bfc55854c632a599d7cf7169f669b9ad9d593d5",
    ),
    ("Linux", "s390x"): (
        "linux-s390x-stanc",
        "a864547e202e89c8d78d282673481698312b8528d52da1faf558f68110a27b3b",
    ),
    ("Darwin", "x86_64"): (
        "mac-x86-stanc",
        "697b68785ba5f4884ee1314c3f4a76208a96f273624abcdb1a3790dfd7500e21",
    ),
    ("Darwin", "aarch64"): (
        "mac-arm64-stanc",
        "20757f432d6190bab468f4b5cb71900ff4af2a472e119beb5dec7a59b8002a1d",
    ),
    ("Windows", "x86_64"): (
        "windows-stanc",
        "ae112bf8c8a2e3834decc0fc942c910b2976db46b8519596999ed0c97947719d",
    ),
}
_CPP = Path(__file__).with_name("_cpp")
_CACHE = "pystan-poc"
_EXE = ".exe" if os.name == "nt" else ""
_LIB = {"win32": "model.dll", "darwin": "model.dylib"}.get(sys.platform, "model.so")


# A model variant shares model.o and the lifecycle/density object with every
# other variant. Only the chosen Stan services are instantiated and linked.
_SERVICE_GROUPS = {
    "nuts": "sample_nuts",
    "fixed": "sample_fixed",
    "optimize": "optimize",
    "variational": "variational",
    "laplace": "laplace",
    "pathfinder": "pathfinder",
    "nuts_unit": "sample_nuts_unit",
    "nuts_dense": "sample_nuts_dense",
    "static_hmc": "sample_static",
    "pathfinder_multi": "pathfinder_multi",
}


def _service_mode(value=None):
    value = value if value is not None else os.environ.get("PYSTAN_SERVICES", "nuts")
    if value not in ("all", "lazy", "density", *_SERVICE_GROUPS):
        raise ValueError("services must be all, lazy, density or an inference service name")
    return value


def _service_variant(value):
    value = _service_mode(value)
    return "density" if value == "lazy" else value


def _service_objects(variant):
    if variant == "functions":
        return ()
    if variant == "all":
        return ("services", *_SERVICE_GROUPS.values())
    selected = (_SERVICE_GROUPS[variant],) if variant in _SERVICE_GROUPS else ()
    return ("services", *selected, "unavailable_" + variant)


def _service_sources():
    # Defines are in source AFTER the PCH; share the same PCH across variants.
    result = {}
    for variant in ("density", *_SERVICE_GROUPS):
        define = f"#define PS_HAVE_{variant.upper()} 1\n" if variant in _SERVICE_GROUPS else ""
        result[f"unavailable_{variant}.cpp"] = (define + '#include "unavailable.hpp"\n').encode()
    return result


def _ready_name(variant):
    return "ready" if variant == "all" else "ready-" + variant


def _library_name(variant):
    return _LIB if variant == "all" else _LIB.replace("model.", f"model-{variant}.")


class BuildError(RuntimeError):
    """A compiler or toolchain error (see the associated log)."""


def _hash(*parts):
    digest = hashlib.sha256()
    for part in parts:
        data = part if isinstance(part, bytes) else str(part).encode()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _available_memory():
    """Best-effort available RAM, including Linux cgroup memory limits."""
    try:
        if sys.platform.startswith("linux"):
            mem = Path("/proc/meminfo").read_text()
            available = int(re.search(r"(?m)^MemAvailable:\s+(\d+)", mem)[1]) * 1024
            limits = Path("/sys/fs/cgroup")
            if (limits / "memory.max").is_file():
                maximum = (limits / "memory.max").read_text().strip()
                if maximum != "max":
                    current = int((limits / "memory.current").read_text())
                    available = min(available, max(0, int(maximum) - current))
            return available
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                    (n, ctypes.c_uint64)
                    for n in (
                        "total",
                        "available",
                        "page_total",
                        "page_available",
                        "virtual_total",
                        "virtual_available",
                        "extended",
                    )
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.available
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


def _jobs(value):
    if value is None:
        value = os.environ.get("PYSTAN_BUILD_JOBS", "auto")
        if value.isdecimal():
            value = int(value)
    if value == "auto":
        cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        memory = _available_memory()
        # Large Stan C++ translation units can need several GiB each. This is
        # a conservative heuristic, not a hard memory cap; explicit jobs wins.
        memory_jobs = 2 if memory is None else max(1, (memory - 2 * 2**30) // (4 * 2**30))
        return min(8, cpus, memory_jobs)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("Build jobs must be a positive integer or 'auto'")
    return value


def _build_settings(profile=None, cpu_target=None, derivatives=None):
    profile = profile if profile is not None else os.environ.get("PYSTAN_BUILD_PROFILE", "default")
    cpu_target = (
        cpu_target if cpu_target is not None else os.environ.get("PYSTAN_CPU_TARGET", "portable")
    )
    derivatives = (
        derivatives if derivatives is not None else os.environ.get("PYSTAN_DERIVATIVES", "first")
    )
    if profile not in {"default", "fast-build", "balanced", "fast-runtime"}:
        raise ValueError("Unknown build_profile")
    if cpu_target not in {"portable", "native", "avx2"}:
        raise ValueError("cpu_target must be portable, native or avx2")
    if derivatives not in {"first", "second", "third"}:
        raise ValueError("derivatives must be first, second or third")
    return profile, cpu_target, derivatives


def _model_flags(root, compiler, profile, cpu_target, derivatives):
    """Flags affect all model/service/PCH objects, not upstream dependencies."""
    level = {"default": None, "fast-build": "1", "balanced": "2", "fast-runtime": "3"}[profile]
    flags = []
    windows = os.name == "nt"
    if level is not None:
        flags.append(("/O" + ("1" if level == "1" else "2")) if windows else "-O" + level)
    if cpu_target == "avx2" or (windows and cpu_target == "native"):
        # NumPy's runtime detection accounts for OS support for vector state.
        from numpy._core._multiarray_umath import __cpu_features__

        supported = __cpu_features__.get("AVX2", False) and __cpu_features__.get("FMA3", False)
        if cpu_target == "avx2" and not supported:
            raise BuildError("AVX2/FMA is not supported by this CPU/OS")
        if supported:
            flags.extend(["/arch:AVX2"] if windows else ["-mavx2", "-mfma"])
    elif cpu_target == "native":
        machine = platform.machine().lower()
        flags.append("-mcpu=native" if machine in {"arm64", "aarch64"} else "-march=native")
    if derivatives in {"second", "third"}:
        flags.append(("/D" if windows else "-D") + "STAN_MODEL_FVAR_VAR")
    if derivatives == "third":
        flags.append(("/D" if windows else "-D") + "PS_MODEL_THIRD")
    # Native builds can differ on two hosts with an otherwise identical cache.
    # Fingerprint compiler-resolved feature macros, not just '-march=native'.
    signature = ""
    if cpu_target == "native" and not windows:
        signature = _hash(_run([str(compiler), *flags, "-dM", "-E", "-x", "c++", os.devnull], root))
    return tuple(flags), signature


def _lto_setting(value=None):
    """Explicit opt-in; an invalid environment value must not silently enable LTO."""
    if value is None:
        raw = os.environ.get("PYSTAN_LTO", "0")
        if raw not in {"0", "1"}:
            raise ValueError("PYSTAN_LTO must be 0 or 1")
        return raw == "1"
    if not isinstance(value, bool):
        raise ValueError("lto must be a boolean")
    return value


def _lto_options(root, compiler, enabled):
    """Return compile flags, link flags, optional Windows linker and its identity.

    Limit LTO backend parallelism independently of the compile job pool. Large
    Stan instantiations can otherwise cause link-time memory exhaustion.
    """
    if not enabled:
        return (), (), None, ""
    if os.name == "nt":
        from . import _toolchain as tc

        if tc.family(tc.profile()) == "cl":
            return ("/GL",), ("/LTCG",), None, ""
        env = tc.toolchain_environment()
        sibling = Path(compiler).with_name("lld-link.exe")
        try:
            linker = str(sibling) if sibling.is_file() else tc.tool("lld-link", env)
        except RuntimeError as exc:
            raise BuildError("clang-cl LTO requires lld-link.exe in the LLVM toolchain") from exc
        signature = _hash(linker, _run([linker, "--version"], root, env=env))
        return ("-flto=thin",), ("/OPT:lldltojobs=1",), linker, signature
    if "clang" in Path(compiler).name:
        if sys.platform == "darwin":
            return ("-flto=thin",), ("-flto=thin", "-Wl,-mllvm,-threads=1"), None, ""
        sibling = Path(compiler).with_name("ld.lld")
        linker = str(sibling) if sibling.is_file() else shutil.which("ld.lld")
        if linker is None:
            raise BuildError("Clang LTO requires ld.lld; install LLD or disable lto")
        linker = str(Path(linker).absolute())
        _check_path(Path(linker))
        signature = _hash(linker, _run([linker, "--version"], root))
        return (
            ("-flto=thin",),
            ("-flto=thin", "--ld-path=" + linker, "-Wl,--thinlto-jobs=1"),
            None,
            signature,
        )
    return ("-flto=1",), ("-flto=1",), None, ""


def _root_path(root=None):
    return (
        Path(
            root
            or os.environ.get("PYSTAN_STAN_HOME")
            or Path(user_cache_dir("pystan2-poc")) / _SOURCE_NAME
        )
        .expanduser()
        .resolve()
    )


def _unsafe_make_path(path):
    return any(c.isspace() or c in "#$()'\";&|`\\" for c in Path(path).as_posix())


def _build_backend(root, compiler=None):
    """Use native argv builds on Windows and for spaced Linux paths."""
    requested = os.environ.get("PYSTAN_BUILD_BACKEND", "auto")
    if requested not in {"auto", "direct", "make"}:
        raise ValueError("PYSTAN_BUILD_BACKEND must be auto, direct or make")
    if os.name == "nt":
        if requested == "make":
            raise BuildError("The Windows model backend uses native MSVC-ABI tools, not Make")
        return "windows"
    make = shutil.which(os.environ.get("PYSTAN_MAKE", "make"))
    linker = None
    if compiler is not None and "clang" in compiler.name:
        sibling = compiler.with_name("ld.lld")
        linker = sibling if sibling.is_file() else shutil.which("ld.lld")
    unsafe = (
        _unsafe_make_path(root)
        or (compiler is not None and _unsafe_make_path(compiler))
        or (make is not None and _unsafe_make_path(make))
        or (linker is not None and _unsafe_make_path(linker))
    )
    if sys.platform.startswith("linux") and (
        requested == "direct" or (requested == "auto" and unsafe)
    ):
        return "direct"
    if requested == "direct":
        raise BuildError("The direct Unix backend currently supports Linux only")
    if unsafe:
        raise BuildError(
            "GNU Make requires a path without spaces or shell/make metacharacters; use the direct backend on Linux"
        )
    return "make"


def _check_path(root):
    _build_backend(root)


def _source_check(root):
    _check_path(root)
    required = (
        "stan/src/stan/version.hpp",
        "math/stan/math/version.hpp",
        "rapidjson/include/rapidjson/rapidjson.h",
        "rapidjson/include/rapidjson/document.h",
        "math/make/compiler_flags",
        "math/make/libraries",
        "stan/src/stan/model/model_header.hpp",
        "math/stan/math.hpp",
        "math/lib/boost_1.87.0/boost/version.hpp",
        "math/lib/eigen_5.0.1/Eigen/Core",
        "math/lib/tbb_2020.3/include/tbb/tbb.h",
        "math/lib/sundials_6.1.1/include/sundials/sundials_types.h",
    )
    missing = [p for p in required if not (root / p).is_file()]
    if missing:
        raise BuildError(
            f"Standalone Stan source tree is missing/incomplete at {root}: {missing[0]}. "
            "Run python -m pystan install with a new --stan-home. "
            "Old CmdStan-based trees are not reused."
        )
    for path, version, prefix in (
        (required[0], STAN_VERSION, "STAN"),
        (required[1], MATH_VERSION, "STAN_MATH"),
        (required[2], RAPIDJSON_VERSION, "RAPIDJSON"),
    ):
        header = (root / path).read_text(encoding="utf-8")
        for field, part in zip(("MAJOR", "MINOR", "PATCH"), version.split("."), strict=True):
            macro = f"{prefix}_{field}" + ("_VERSION" if prefix == "RAPIDJSON" else "")
            match = re.search(rf"\b{macro}\b\s+(\d+)", header)
            if not match or match.group(1) != part:
                raise BuildError(f"Version mismatch in {path}: expected {version}")
    return root


def _run(command, cwd, *, log=None, env=None):
    try:
        if log is not None:
            with Path(log).open("w", encoding="utf-8") as handle:
                handle.write(f"Command: {command!r}\n\n")
                handle.flush()
                proc = subprocess.run(
                    command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False
                )
            if proc.returncode:
                with Path(log).open("rb") as handle:
                    handle.seek(max(0, Path(log).stat().st_size - 12000))
                    tail = handle.read().decode(errors="replace")
                raise BuildError(f"Build failed ({proc.returncode}): {log}\n{tail}")
            return ""
        proc = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise BuildError(f"Cannot start {command[0]}: {exc}") from exc
    if proc.returncode:
        raise BuildError(
            f"Command failed ({proc.returncode}): {command!r}\n{proc.stdout}\n{proc.stderr}"
        )
    return proc.stdout + proc.stderr


def _write(path, content):
    if not path.exists() or path.read_bytes() != content:
        path.write_bytes(content)


def _compiler():
    if os.name == "nt":
        from . import _windows_build

        return _windows_build.compiler()
    # Separate from CXX used to build the Python wheel on Unix.
    name = os.environ.get("PYSTAN_CXX", "clang++" if sys.platform == "darwin" else "g++")
    resolved = shutil.which(name)
    if resolved is None:
        raise BuildError(f"Stan C++ compiler {name!r} is unavailable on PATH")
    if not any(x in Path(resolved).name for x in ("g++", "clang++")):
        # Some systems resolve g++ to a versioned target containing the same name.
        raise BuildError("Use GCC or Clang on Unix")
    return Path(resolved).absolute()


def _make():
    name = os.environ.get("PYSTAN_MAKE", "make")
    result = shutil.which(name)
    if not result:
        raise BuildError("GNU Make not found; configure PYSTAN_MAKE or PATH")
    return result


def _config(
    root, *, build_profile=None, cpu_target=None, derivatives=None, lto=None, opencl_device=None
):
    compiler = _compiler()
    profile, target, order = _build_settings(build_profile, cpu_target, derivatives)
    extra, signature = _model_flags(root, compiler, profile, target, order)
    optimization = os.environ.get("PYSTAN_OPT_LEVEL", "3")
    if optimization not in ("0", "1", "2", "3", "s"):
        raise ValueError("PYSTAN_OPT_LEVEL must be 0, 1, 2, 3 or s")
    lto = _lto_setting(lto)
    compile_lto, link_flags, linker, linker_signature = _lto_options(root, compiler, lto)
    if lto and os.name != "nt":
        # GCC and Clang need consistent optimization and target flags at link
        # time as well as when emitting their intermediate representation.
        opt_flags = tuple(flag for flag in extra if flag.startswith("-O")) or ("-O" + optimization,)
        link_flags = (*opt_flags, *[flag for flag in extra if flag.startswith("-m")], *link_flags)
    extra = (*extra, *compile_lto)
    if opencl_device is not None:
        from . import _opencl

        if order != "first":
            raise ValueError("OpenCL currently supports first-order autodiff only")
        extra = (*extra, *_opencl.compile_flags(root, opencl_device, windows=os.name == "nt"))
        if os.name == "nt":
            library = _opencl.windows_library()
            link_flags = (*link_flags, str(library))
            signature = _hash(signature, library, library.read_bytes())
    if linker_signature:
        signature = _hash(signature, linker_signature)
    if os.name == "nt":
        from . import _windows_build

        pch = os.environ.get("PYSTAN_PCH", "1")
        if pch not in ("0", "1"):
            raise ValueError("PYSTAN_PCH must be 0 or 1")
        return (
            compiler,
            optimization,
            _hash(
                STAN_VERSION, MATH_VERSION, _windows_build.fingerprint(root, compiler, optimization)
            ),
            pch == "1",
            extra,
            signature,
            order,
            link_flags,
            linker,
        )
    backend = _build_backend(root, compiler)
    version = _run([str(compiler), "--version"], root)
    # Do not mix our immutable standalone sources with local Make overrides.
    local = root / "math" / "make" / "local"
    if local.exists() and local.read_text(encoding="utf-8").strip():
        raise BuildError("Use a dedicated Stan tree with an empty math/make/local")
    environment = {
        name: os.environ.get(name, "")
        for name in (
            "CFLAGS",
            "CPPFLAGS",
            "CXXFLAGS",
            "LDFLAGS",
            "LDLIBS",
            "CC",
            "AR",
            "SDKROOT",
            "MACOSX_DEPLOYMENT_TARGET",
            "CPATH",
            "CPLUS_INCLUDE_PATH",
            "LIBRARY_PATH",
        )
    }
    fingerprint = _hash(
        str(compiler),
        version,
        platform.system(),
        platform.machine(),
        optimization,
        json.dumps(environment, sort_keys=True),
        STAN_VERSION,
        MATH_VERSION,
    )
    if backend == "direct":
        from . import _linux_build, _native_tasks

        fingerprint = _hash(
            fingerprint,
            backend,
            root,
            Path(_linux_build.__file__).read_bytes(),
            Path(_native_tasks.__file__).read_bytes(),
        )
    pch = os.environ.get("PYSTAN_PCH", "1")
    if pch not in ("0", "1"):
        raise ValueError("PYSTAN_PCH must be 0 or 1")
    return (
        compiler,
        optimization,
        fingerprint,
        pch == "1",
        extra,
        signature,
        order,
        link_flags,
        linker,
    )


def _make_args(root, common, config, jobs, variant="all"):
    compiler, opt, _, pch, extra, _, _, link_flags, _ = config
    opencl = "-DSTAN_OPENCL" in extra
    opencl_args = []
    if opencl:
        opencl_args = [
            "STAN_OPENCL=true",
            *(
                flag[2:]
                for flag in extra
                if flag.startswith(("-DOPENCL_PLATFORM_ID=", "-DOPENCL_DEVICE_ID="))
            ),
        ]
        if sys.platform.startswith("linux"):
            opencl_args.append("LDLIBS_OPENCL=-l:libOpenCL.so.1")
    elif "STAN_OPENCL" in os.environ:
        opencl_args = ["STAN_OPENCL="]
    return [
        _make(),
        "-f",
        f"{common}/stan.mk",
        "-f",
        f"{common}/bridge.mk",
        f"-j{jobs}",
        f"CXX={compiler.as_posix()}",
        f"O={opt}",
        "STAN_THREADS=true",
        *opencl_args,
        f"PS_COMMON={common}",
        f"PS_PCH={str(pch).lower()}",
        "PS_EXTRA_FLAGS=" + " ".join(extra),
        "PS_LINK_FLAGS=" + " ".join(link_flags),
        "PS_SERVICE_OBJECTS=" + " ".join(name + ".o" for name in _service_objects(variant)),
    ]


def _common_source_files(root=None):
    src = {
        **{p.name: p.read_bytes() for p in sorted(_CPP.glob("*")) if p.is_file()},
        **_service_sources(),
    }
    if root is not None and "trace_hooks.hpp" in src:
        from ._instrumentation import instrument_headers

        src.update(instrument_headers(root))
    return src


def _common_directory(config, src):
    key = _hash(config[2], config[3], config[4:], *(x for item in src.items() for x in item))[:32]
    return f"{_CACHE}/common-{key}"


def _common_sources(root, config):
    """Set up the content-addressed shared build directory under prepare.lock."""
    cache = root / _CACHE
    src = _common_source_files(root)
    common = _common_directory(config, src)
    folder = root / common
    if _build_backend(root, config[0]) != "make":
        # Native subprocess dependencies are private to each compiler/configuration cache.
        folder.mkdir(exist_ok=True)
        for name, data in src.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            _write(folder / name, data)
        return common
    marker = cache / "toolchain.json"
    if marker.exists():
        old = json.loads(marker.read_text(encoding="utf-8"))
        if old["fingerprint"] != config[2]:
            raise BuildError(
                "Stan tree was prepared with another toolchain/options; use a fresh tree"
            )
    else:
        # Rebuild dependencies that may have been produced for an executable without PIC.
        _run(
            [
                _make(),
                "-f",
                str(_CPP / "stan.mk"),
                f"CXX={config[0].as_posix()}",
                "clean-sundials",
                "clean-tbb",
            ],
            root,
            log=cache / "clean.log",
        )
        marker.write_text(json.dumps({"fingerprint": config[2]}, indent=2), encoding="utf-8")
    folder.mkdir(exist_ok=True)
    for name, data in src.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        _write(folder / name, data)
    return common


def _common_ready(root, common, config, variant="all"):
    folder = root / common
    if os.name == "nt":
        from . import _windows_build

        return _windows_build.ready(folder, config, variant)
    if _build_backend(root, config[0]) == "direct":
        from . import _linux_build

        return _linux_build.ready(folder, config, variant)
    required = [_ready_name(variant), *(name + ".o" for name in _service_objects(variant))]
    if config[3]:
        suffix = ".pch" if "clang" in config[0].name else ".gch"
        required.append("model_pch.hpp" + suffix)
    return all((folder / p).is_file() for p in required)


def _check_stanc(root):
    stanc = root / "bin" / f"stanc{_EXE}"
    version = _run([str(stanc), "--version"], root)
    if not re.search(rf"(?<![\w.])v?{re.escape(STAN_VERSION)}(?![\w.])", version):
        raise BuildError(f"Unexpected stanc version: {version}")
    return stanc


def _download(url, target):
    """Stream a download to disk and return its SHA-256 (without buffering it)."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
            handle.write(chunk)
    return digest.hexdigest()


def _stanc_asset(system=None, machine=None):
    system = platform.system() if system is None else system
    machine = platform.machine().lower() if machine is None else machine.lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    try:
        return _STANC_ASSETS[system, machine]
    except KeyError as exc:
        raise BuildError(f"No pinned stanc3 release binary for {system}/{machine}") from exc


def _ensure_stanc(root, jobs):
    """Fetch the standalone translator directly from stanc3, independently of Make."""
    cache = root / _CACHE
    cache.mkdir(exist_ok=True)
    with FileLock(str(cache / "prepare.lock")):
        target = root / "bin" / f"stanc{_EXE}"
        if not target.is_file():
            asset, expected = _stanc_asset()
            url = f"https://github.com/stan-dev/stanc3/releases/download/v{STAN_VERSION}/{asset}"
            target.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                binary = Path(temp) / target.name
                try:
                    actual = _download(url, binary)
                except OSError as exc:
                    raise BuildError(f"Cannot download stanc3 {STAN_VERSION}: {exc}") from exc
                if actual != expected:
                    raise BuildError(f"SHA-256 mismatch for {asset}")
                binary.chmod(0o755)
                binary.replace(target)
        return _check_stanc(root)


def prepare_stan(root=None, *, jobs=None, services=None, lto=None):
    """Precompile the common header, Stan libraries and selected service objects."""
    root = _source_check(_root_path(root))
    jobs = _jobs(jobs)
    _ensure_stanc(root, jobs)
    config = _config(root, lto=lto)
    variant = _service_variant(services)
    cache = root / _CACHE
    cache.mkdir(exist_ok=True)
    with FileLock(str(cache / "prepare.lock")):
        common = _common_sources(root, config)
        folder = root / common
        marker = folder / _ready_name(variant)
        if os.name == "nt":
            from . import _windows_build

            if not _common_ready(root, common, config, variant):
                marker.unlink(missing_ok=True)
                _windows_build.build(root, folder, config, jobs, variant=variant)
                marker.touch()
            _check_stanc(root)
            return root, common, config
        if _build_backend(root, config[0]) == "direct":
            from . import _linux_build

            if not _common_ready(root, common, config, variant):
                marker.unlink(missing_ok=True)
                _linux_build.build(root, folder, config, jobs, variant=variant)
                marker.touch()
            _check_stanc(root)
            return root, common, config
        # Run Make even on a prepared tree: it checks all dependency targets and
        # repairs deleted files, but does not recompile up-to-date objects.
        marker.unlink(missing_ok=True)
        _run(
            [*_make_args(root, common, config, jobs, variant), "ps_prepare"],
            root,
            log=folder / f"prepare-{variant}.log",
        )
        _check_stanc(root)
        marker.touch()
    return root, common, config


def install_stan(root=None, *, jobs=None, prepare=True, services=None, lto=None):
    """Fetch independent upstream source tags; never overwrite an existing tree."""
    root = _root_path(root)
    _check_path(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root.parent / (root.name + ".install.lock"))):
        if not root.exists():
            with tempfile.TemporaryDirectory(dir=root.parent) as temp:
                temp = Path(temp)
                source = temp / "source"
                source.mkdir()
                manifest = {}
                for name, repo, prefix, version in _SOURCE_ARCHIVES:
                    url = f"https://github.com/{repo}/archive/refs/tags/v{version}.tar.gz"
                    archive = temp / f"{name}.tar.gz"
                    extracted = temp / f"{name}-archive"
                    extracted.mkdir()
                    try:
                        digest = _download(url, archive)
                        with tarfile.open(archive, "r:gz") as tar:
                            tar.extractall(extracted, filter="data")
                        (extracted / f"{prefix}-{version}").rename(source / name)
                    except (OSError, tarfile.TarError) as exc:
                        raise BuildError(f"Cannot install {repo} v{version}: {exc}") from exc
                    finally:
                        archive.unlink(missing_ok=True)
                    manifest[name] = {"url": url, "version": version, "archive_sha256": digest}
                (source / "source-manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                _source_check(source)
                source.rename(root)
        _source_check(root)
    if prepare:
        prepare_stan(root, jobs=jobs, services=services, lto=lto)
    return root


def _program(file, model_code, charset):
    if (file is None) == (model_code is None):
        raise ValueError("Provide exactly one of file or model_code")
    if file is not None:
        if hasattr(file, "read"):
            code = file.read()
            return (code.decode(charset) if isinstance(code, bytes) else code), None
        path = Path(file).expanduser().resolve()
        return path.read_text(encoding=charset), path.parent
    if not isinstance(model_code, str) or not model_code.strip():
        raise ValueError("model_code must be nonempty Stan source")
    return model_code, None


def _flags(options, paths, *, user_header=False):
    options = tuple(options or ())
    if not any(flag.startswith("--O") for flag in options):
        options = ("--O1", *options)
    # The compiler output location and model factory must remain under our control.
    allowed = {"--O0", "--O1", "--Oexperimental", "--warn-pedantic", "--warn-uninitialized"}
    if user_header:
        allowed.add("--allow-undefined")
        if "--allow-undefined" not in options:
            options += ("--allow-undefined",)
    if any(flag not in allowed for flag in options):
        raise ValueError(f"Unsupported stanc option; supported: {sorted(allowed)}")
    if paths:
        if any("," in str(p) for p in paths):
            raise ValueError("Stan include paths must not contain commas")
        options += ("--include-paths=" + ",".join(str(p) for p in paths),)
    return options


def _translate(
    files,
    root,
    options=(),
    *,
    jobs=None,
    user_header=None,
    info=None,
    opencl=False,
    standalone=False,
):
    """Cache stanc output by frozen source and flags, independent of input paths."""
    root = _source_check(root)
    started = time.perf_counter()
    stanc_present = (root / "bin" / f"stanc{_EXE}").is_file()
    stanc = _ensure_stanc(root, _jobs(jobs))
    if info is not None:
        info.update(
            stanc_present_before=stanc_present, stanc_prepare_seconds=time.perf_counter() - started
        )
    flags = _flags(options, (".",), user_header=user_header is not None)
    if opencl:
        flags += ("--use-opencl",)
    if standalone:
        flags += ("--standalone-functions",)
    name = "pystan_functions" if standalone else "pystan_model"
    key = _hash(
        STAN_VERSION,
        stanc.read_bytes(),
        name,  # Invalidate translations produced with a shadowed model name.
        *flags,
        *(x for item in sorted(files.items()) for x in item),
    )[:40]
    folder = root / _CACHE / f"stanc-{key}"
    with FileLock(str(folder) + ".lock"):
        if all((folder / p).is_file() for p in ("ready", "model.hpp", "messages.txt")):
            if info is not None:
                info.update(translation_cache_hit=True, translation_command_seconds=0.0)
            return (
                (folder / "model.hpp").read_text(encoding="utf-8"),
                (folder / "messages.txt").read_text(encoding="utf-8"),
            )
        folder.mkdir(exist_ok=True)
        (folder / "ready").unlink(missing_ok=True)
        for source_name, data in files.items():
            if source_name == "model.stan" or source_name.startswith("stan_"):
                _write(folder / source_name, data)
        translate_started = time.perf_counter()
        messages = _run(
            [str(stanc), f"--name={name}", *flags, "--o=model.hpp", "model.stan"], folder
        )
        if info is not None:
            info.update(
                translation_cache_hit=False,
                translation_command_seconds=time.perf_counter() - translate_started,
            )
        (folder / "messages.txt").write_text(messages, encoding="utf-8")
        (folder / "ready").touch()
        return (folder / "model.hpp").read_text(encoding="utf-8"), messages


def _translated(files, header, options, name, root, jobs, paths=(), *, opencl=False):
    from ._bundle import _validate

    _validate(files, header)
    translation_info = {}
    cpp, messages = _translate(
        files, root, options, jobs=jobs, user_header=header, info=translation_info, opencl=opencl
    )
    if header:
        cpp = f'#include <stan/model/model_header.hpp>\n#include "{header}"\n' + cpp
    return {
        "status": 0,
        "model_code": files["original.stan"].decode("utf-8"),
        "model_name": name,
        "model_cppname": "pystan_model",
        "cppcode": cpp,
        "include_paths": [str(p) for p in paths],
        "messages": messages,
        "translation_info": translation_info,
        "stan_version": STAN_VERSION,
        "stan_home": str(root),
        "source_files": files,
        "user_header": header,
        "stanc_options": tuple(options),
        "opencl": opencl,
    }


def stanc(
    file=None,
    charset="utf-8",
    model_code=None,
    model_name="anon_model",
    *,
    include_paths=None,
    stanc_options=None,
    opencl=False,
    user_header=None,
    cpp_include_paths=None,
    stan_home=None,
    verbose=False,
    obfuscate_model_name=True,
    build_jobs=None,
):
    """Legacy-shaped result from the modern stanc3 compiler (errors raise BuildError)."""
    if not isinstance(opencl, bool):
        raise ValueError("opencl must be boolean")
    code, directory = _program(file, model_code, charset)
    paths = [Path(p).expanduser().resolve() for p in (include_paths or [])]
    if directory is not None:
        paths.insert(0, directory)
    if directory is None and not paths:
        paths.append(Path.cwd())
    root = _root_path(stan_home)
    from ._bundle import _snapshot

    files, header = _snapshot(
        code, paths, user_header=user_header, cpp_include_paths=cpp_include_paths or ()
    )
    result = _translated(
        files, header, stanc_options or (), model_name, root, build_jobs, paths, opencl=opencl
    )
    if verbose and result["messages"]:
        import logging

        logging.getLogger(__name__).info("%s", result["messages"].rstrip())
    return result


def _task_kind(target):
    """Group command timings by the artifact produced."""
    path = Path(target)
    if path.suffix in {".so", ".dll", ".dylib"}:
        return "link"
    if path.suffix in {".gch", ".pch"}:
        return "pch"
    if path.name in {"model.o", "model.obj"}:
        return "model"
    if path.name.startswith(("sundials_", "libsundials_")) or path.parent.name == "sundials-obj":
        return "sundials"
    return "service"


def _task_report(timings, phases=None, backend=None):
    """Summarize elapsed command times; parallel task durations are not additive wall time."""
    tasks = []
    totals = {}
    for target, seconds in sorted(timings.items()):
        kind = _task_kind(target)
        tasks.append({"target": str(target), "kind": kind, "seconds": seconds})
        totals[kind] = totals.get(kind, 0.0) + seconds
    return {
        "native_tasks": tasks,
        "native_task_seconds_by_kind": totals,
        "native_phases": phases or {},
        "native_task_timing_scope": (
            "Native compile/archive/link commands and preparation phases"
            if os.name == "nt" or backend == "direct"
            else "PyStan Make recipes only; upstream dependency recipes are not timed separately"
        ),
    }


def _timed_make(command, root, cache, log, timings):
    """Use isolated per-invocation timing records; never report stale cached tasks."""
    if timings is None:
        _run(command, root, log=log)
        return
    # Quote interpreter/script paths for the recipe shell and protect literal
    # dollar signs from Make expansion. The build tree itself is path-checked.
    timer = shlex.join([sys.executable, str(Path(__file__).with_name("_build_timer.py").resolve())])
    with tempfile.TemporaryDirectory(prefix="timing-", dir=cache) as directory:
        _run(
            [*command, "PS_TIMER=" + timer.replace("$", "$$"), "PS_TIMING_DIR=" + directory],
            root,
            log=log,
        )
        for path in Path(directory).glob("*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            timings[record["target"]] = record["seconds"]


def build_model(
    cppcode,
    root=None,
    *,
    jobs=None,
    headers=None,
    build_profile=None,
    cpu_target=None,
    derivatives=None,
    services=None,
    lto=None,
    opencl_device=None,
    expected_model_directory=None,
    info=None,
    _standalone_functions=False,
):
    """Build one model with a bounded job pool and reuse shared compiled parts."""
    started = time.perf_counter()
    root = _source_check(_root_path(root))
    jobs = _jobs(jobs)
    headers = headers or {}
    config = _config(
        root,
        build_profile=build_profile,
        cpu_target=cpu_target,
        derivatives=derivatives,
        lto=lto,
        opencl_device=opencl_device,
    )
    backend = _build_backend(root, config[0])
    configuration_seconds = time.perf_counter() - started
    variant = "functions" if _standalone_functions else _service_variant(services)
    if config[6] == "third" and not _standalone_functions:
        # stanc's model_base exposes virtual methods only through second order.
        # Instantiate the third-order entry point next to the concrete class.
        cppcode += '\n#include "model_third.hpp"\n'
    cache = root / _CACHE
    cache.mkdir(exist_ok=True)
    # One lock protects all shared upstream dependency files. A single Make DAG
    # handles both model-specific and common compilation on the cold path.
    lock_started = time.perf_counter()
    with FileLock(str(cache / "prepare.lock")):
        lock_wait_seconds = time.perf_counter() - lock_started
        setup_started = time.perf_counter()
        common = _common_sources(root, config)
        key = _hash(common, cppcode, *(x for item in sorted(headers.items()) for x in item))[:40]
        relative = f"{_CACHE}/model-{key}"
        folder = root / relative
        if expected_model_directory is not None and folder != Path(expected_model_directory):
            raise BuildError(
                "Stan build configuration changed since model construction; construct a new StanModel"
            )
        library = folder / _library_name(variant)
        marker = folder / _ready_name(variant)
        common_marker = root / common / _ready_name(variant)
        common_hit = _common_ready(root, common, config, variant)
        suffix = ".obj" if os.name == "nt" else ".o"
        model_object = folder / ("model" + suffix)
        artifacts = [root / common / (name + suffix) for name in _service_objects(variant)]
        if config[3]:
            pch_suffix = ".pch" if os.name == "nt" or "clang" in config[0].name else ".gch"
            artifacts.append(root / common / ("model_pch.hpp" + pch_suffix))
            if os.name == "nt":
                artifacts.append(root / common / "model_pch.obj")

        def snapshot(paths):
            return {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.is_file()}

        before = snapshot(artifacts)
        model_before = snapshot([model_object])
        if info is not None:
            info.update(
                compiler=str(config[0]),
                build_backend=backend,
                jobs=jobs,
                common_cache_hit=common_hit,
                compiler_flags=list(config[4]),
                link_flags=list(config[7]),
                lto=_lto_setting(lto),
                opencl_device=opencl_device,
                linker=config[8],
                derivative_order=config[6],
                common_directory=str(root / common),
                library_path=str(library),
                service_variant=variant,
                model_object_present=bool(model_before),
                common_artifacts_present=sorted(before),
                configuration_seconds=configuration_seconds,
                lock_wait_seconds=lock_wait_seconds,
                cache_setup_seconds=time.perf_counter() - setup_started,
            )
        if (
            library.is_file()
            and marker.is_file()
            and (os.name != "nt" or (folder / "tbb.dll").is_file())
            and (backend != "direct" or (root / common / "libtbb.so.2").is_file())
        ):
            if info is not None:
                info.update(
                    model_cache_hit=True,
                    model_object_reused=None,
                    common_artifacts_rebuilt=[],
                    common_artifacts_reused=None,
                    native_command_seconds=0.0,
                    **_task_report({}, backend=backend),
                    native_build_seconds=time.perf_counter() - started,
                )
            return library
        folder.mkdir(exist_ok=True)
        _write(folder / "model.cpp", cppcode.encode("utf-8"))
        for name, data in headers.items():
            _write(folder / name, data)
        marker.unlink(missing_ok=True)
        common_marker.unlink(missing_ok=True)
        library.unlink(missing_ok=True)
        command_started = time.perf_counter()
        timings = {} if info is not None else None
        phases = {} if info is not None else None
        if os.name == "nt":
            from . import _windows_build

            _windows_build.build(
                root,
                root / common,
                config,
                jobs,
                model=folder,
                variant=variant,
                timings=timings,
                phases=phases,
            )
        elif backend == "direct":
            from . import _linux_build

            _linux_build.build(
                root,
                root / common,
                config,
                jobs,
                model=folder,
                variant=variant,
                timings=timings,
                phases=phases,
            )
        else:
            _timed_make(
                [
                    *_make_args(root, common, config, jobs, variant),
                    f"PS_MODEL={relative}",
                    f"PS_LIB={library.name}",
                    "ps_model",
                ],
                root,
                cache,
                folder / ("build.log" if variant == "all" else f"build-{variant}.log"),
                timings,
            )
        if not library.is_file():
            raise BuildError(f"Build did not create {library}")
        common_marker.touch()
        marker.touch()
        if info is not None:
            after = snapshot(artifacts)
            info.update(
                model_cache_hit=False,
                model_object_reused=bool(model_before) and snapshot([model_object]) == model_before,
                common_artifacts_rebuilt=sorted(k for k, v in after.items() if before.get(k) != v),
                common_artifacts_reused=sorted(k for k, v in after.items() if before.get(k) == v),
                native_command_seconds=time.perf_counter() - command_started,
                **_task_report(timings, phases, backend=backend),
                native_build_seconds=time.perf_counter() - started,
            )
    return library


def load_library(path, root):
    from . import _native

    # LoadLibraryExW uses the directory of the model DLL for its TBB dependency.
    # No compiler activation or global PATH/DLL-directory modification is needed.
    return _native.Library(str(Path(path).resolve()))
