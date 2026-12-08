"""Windows x64 native Stan build, using the MSVC ABI and cached httpstan-style parts."""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import _toolchain as tc
from ._build import (
    STAN_VERSION,
    BuildError,
    _hash,
    _library_name,
    _ready_name,
    _run,
    _service_objects,
    _write,
)

SUNDIALS_LIBS = ("cvodes", "idas", "kinsol", "nvecserial")
MACROS = (
    "PS_BUILD_PLUGIN",
    "BOOST_DISABLE_ASSERTS",
    "BOOST_PHOENIX_NO_VARIADIC_EXPRESSION",
    "BOOST_ALL_NO_LIB",
    "__TBB_NO_IMPLICIT_LINKAGE=1",
    "STAN_THREADS",
    "NOMINMAX",
    "WIN32_LEAN_AND_MEAN",
    "_USE_MATH_DEFINES",
    "_BOOST_LGAMMA=1",
    "SUNDIALS_STATIC_DEFINE",
    "NO_FPRINTF_OUTPUT",
    "_ITERATOR_DEBUG_LEVEL=0",
    "NDEBUG",
)


def compiler():
    env = tc.toolchain_environment()
    return Path(tc.tool(tc.family(tc.profile()), env))


def fingerprint(root, compiler_path, optimization):
    env = tc.toolchain_environment()
    family = tc.family(tc.profile())
    command = (
        [str(compiler_path), "--version"]
        if family == "clang-cl"
        else [str(compiler_path), "/Bv", "/?"]
    )
    # cl /Bv without a source may exit nonzero; its diagnostic is still identifying.
    proc = subprocess.run(command, cwd=root, env=env, capture_output=True, check=False)
    if not proc.stdout and not proc.stderr:
        raise BuildError(f"Cannot determine Windows compiler version: {compiler_path}")
    tools = [Path(tc.tool(name, env)) for name in ("link", "lib")]
    return _hash(
        tc.profile(),
        str(root),
        str(compiler_path),
        proc.stdout,
        proc.stderr,
        optimization,
        *(
            f"{name}={env.get(name, '')}"
            for name in ("INCLUDE", "LIB", "LIBPATH", "VCTOOLSVERSION", "WINDOWSSDKVERSION")
        ),
        *(f"{p}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in tools),
        Path(__file__).read_bytes(),
        Path(tc.__file__).read_bytes(),
    )


def flags(opt, family):
    optimize = {"0": "/Od", "1": "/O1", "2": "/O2", "3": "/O2", "s": "/O1"}[opt]
    result = [
        "/nologo",
        "/std:c++17",
        "/EHsc",
        "/MD",
        "/bigobj",
        "/Zc:__cplusplus",
        optimize,
        "/fp:precise",
    ]
    if family == "cl":
        result += ["/permissive-", "/utf-8"]
    return result + ["/D" + name for name in MACROS]


def _one(directory, pattern):
    matches = sorted(p for p in directory.glob(pattern) if p.is_dir())
    if len(matches) != 1:
        raise BuildError(f"Expected exactly one {pattern} directory in {directory}; got {matches}")
    return matches[0]


def dependency_paths(root):
    stan = root / "stan"
    math = stan / "lib/stan_math"
    libs = math / "lib"
    rapid = _one(stan / "lib", "rapidjson*")
    rapid = rapid / "include" if (rapid / "include/rapidjson/document.h").is_file() else rapid
    if not (rapid / "rapidjson/document.h").is_file():
        raise BuildError(f"RapidJSON headers missing in {rapid}")
    return (
        stan / "src",
        math,
        _one(libs, "boost_*"),
        _one(libs, "eigen_*"),
        _one(libs, "tbb_*") / "include",
        rapid,
        _one(libs, "sundials_*"),
    )


def _download(url, target):
    part = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def ensure_stanc(root):
    target = root / "bin/stanc.exe"
    if not target.is_file():
        target.parent.mkdir(exist_ok=True)
        _download(
            f"https://github.com/stan-dev/stanc3/releases/download/v{STAN_VERSION}/windows-stanc",
            target,
        )


def _prepare_tbb(tbb_include, common):
    target = common / "tbb.lib"
    dll = common / "tbb.dll"
    if target.is_file() and dll.is_file():
        return
    version = tbb_include.parent.name.removeprefix("tbb_")
    archive = common / "tbb-win.zip"
    if not archive.is_file():
        _download(
            f"https://github.com/uxlfoundation/oneTBB/releases/download/v{version}/tbb-{version}-win.zip",
            archive,
        )
    with zipfile.ZipFile(archive) as z:
        for path in (target, dll):
            members = [
                p
                for p in z.namelist()
                if p.lower().endswith("/" + path.name)
                and "/intel64/" in p.lower()
                and any(x.startswith("vc14") for x in p.lower().split("/"))
            ]
            if not members:
                raise BuildError(f"TBB {version} release has no x64 VC14-family {path.name}")
            chosen = sorted(members, key=lambda p: ("/vc14/" not in p.lower(), p))[0]
            _write(path, z.read(chosen))
    archive.unlink(missing_ok=True)


def _patch_stan_math(math, common):
    """Private include overlay for the Stan Math 5.4.0 MSVC STL issue."""
    relative = Path("stan/math/prim/core/init_threadpool_tbb.hpp")
    source = math / relative
    text = source.read_text(encoding="utf-8")
    old = "std::from_chars(value.begin(), value.end(), num_threads)"
    new = "std::from_chars(value.data(), value.data() + value.size(), num_threads)"
    if old in text:
        if "end != value.end()" not in text:
            raise BuildError("Unexpected Stan Math from_chars header; cannot safely patch")
        text = text.replace(old, new).replace(
            "end != value.end()", "end != value.data() + value.size()"
        )
    elif new not in text:
        raise BuildError("Unexpected Stan Math threadpool implementation")
    overlay = common / "stan-math-overlay"
    target = overlay / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    _write(target, text.encode("utf-8"))
    return overlay


def _patch_fvar_numeric_limits(math, overlay):
    """Make Stan Math's forward-mode traits MSVC constant expressions."""
    relative = Path("stan/math/fwd/core/std_numeric_limits.hpp")
    text = (math / relative).read_text(encoding="utf-8")
    # Eigen 5 instantiates GenericNumTraits<fvar<var>> in the nested-AD PCH.
    # MSVC rejects the old out-of-class initializers in enum constant
    # expressions. Move the original integral/enum initializers into their
    # declarations (inline constexpr in C++17). Do not alter their values,
    # fvar arithmetic, or the already-constexpr members/functions.
    declarations = re.compile(
        r"\bstatic const (bool|int|float_denorm_style|float_round_style) (\w+);"
    )
    for match in list(declarations.finditer(text)):
        kind, name = match.groups()
        definition = re.compile(
            r"template\s*<\s*typename\s+T\s*>\s*const\s+"
            + kind
            + r"\s+numeric_limits\s*<\s*stan::math::fvar\s*<\s*T\s*>\s*>"
            + r"\s*::\s*"
            + name
            + r"\s*=\s*([^;]+);"
        )
        matches = list(definition.finditer(text))
        if len(matches) != 1 or text.count(match[0]) != 1:
            raise BuildError(f"Unexpected Stan Math fvar numeric_limits definition: {name}")
        value = matches[0][1].strip()
        text = definition.sub("", text, count=1)
        text = text.replace(match[0], f"static constexpr {kind} {name} = {value};", 1)
    for name in ("is_integer", "is_signed", "is_specialized"):
        if not re.search(r"\bstatic constexpr bool " + name + r"\b\s*[={]", text):
            raise BuildError(f"Missing constexpr Stan Math fvar numeric_limits trait: {name}")
    target = overlay / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    _write(target, text.encode("utf-8"))


def _patch_glm_isfinite(math, overlay):
    """Avoid the Windows CRT/Stan AD overload collision in normal_id_glm."""
    relative = Path("stan/math/prim/prob/normal_id_glm_lpdf.hpp")
    text = (math / relative).read_text(encoding="utf-8")
    old = "if (!isfinite(y_scaled_sq_sum))"
    new = "if (!std::isfinite(stan::math::value_of_rec(y_scaled_sq_sum)))"
    # Stan's isfinite recursively checks the primal value. Explicitly extract
    # it for the predicate only; leave the AD expression and partials intact.
    if text.count(old) == 1 and new not in text:
        text = text.replace(old, new, 1)
    elif old in text or text.count(new) != 1:
        raise BuildError("Unexpected Stan Math normal_id_glm isfinite check")
    include = "#include <stan/math/prim/fun/value_of_rec.hpp>"
    if include not in text:
        anchor = "#include <stan/math/prim/fun/value_of.hpp>"
        if text.count(anchor) != 1:
            raise BuildError("Unexpected Stan Math normal_id_glm value_of include")
        text = text.replace(anchor, anchor + "\n" + include, 1)
    target = overlay / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    _write(target, text.encode("utf-8"))


def _patch_sundials(source, common):
    include = common / "sundials-include"
    if not (include / "ready").is_file():
        shutil.copytree(source / "include", include, dirs_exist_ok=True)
        for name in ("sundials_config.h", "sundials_export.h"):
            path = include / "sundials" / name
            text = path.read_text(encoding="utf-8")
            changed = text.replace(
                "__attribute__ ((__deprecated__(msg)))", "__declspec(deprecated(msg))"
            )
            changed = changed.replace("__attribute__ ((__deprecated__))", "__declspec(deprecated)")
            changed = changed.replace(
                "\n#define SUNDIALS_HAVE_POSIX_TIMERS\n", "\n#undef SUNDIALS_HAVE_POSIX_TIMERS\n"
            )
            _write(path, changed.encode())
        (include / "ready").touch()
    return include


def _sundials_sources(source):
    src = source / "src"
    common = [p for p in (src / "sundials").glob("*.c") if p.name != "sundials_profiler.c"]
    for folder in (
        "sunmatrix/band",
        "sunmatrix/dense",
        "sunlinsol/band",
        "sunlinsol/dense",
        "sunnonlinsol/newton",
        "sunnonlinsol/fixedpoint",
    ):
        common.extend(p for p in (src / folder).glob("*.c") if not p.name.startswith("f"))
    groups = {
        name: sorted(set(common + list((src / name).glob("*.c"))))
        for name in SUNDIALS_LIBS
        if name != "nvecserial"
    }
    groups["nvecserial"] = [
        src / "nvector/serial/nvector_serial.c",
        src / "sundials/sundials_math.c",
    ]
    for name, sources in groups.items():
        if not sources or not all(p.is_file() for p in sources):
            raise BuildError(f"Missing SUNDIALS sources for {name}")
    return groups


def _execute(tasks, jobs):
    """One bounded pool for independent C/C++ compile tasks, not multiple models."""
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(task) for task in tasks]
        for future in futures:
            future.result()


def _target(command, target, env, *, outputs=(), timings=None):
    paths = (target, *outputs)
    if all(p.is_file() for p in paths):
        return
    for p in paths:
        p.unlink(missing_ok=True)
    try:
        started = time.perf_counter()
        _run(command, target.parent, log=target.with_suffix(target.suffix + ".log"), env=env)
        if not all(p.is_file() for p in paths):
            raise BuildError(f"Compiler did not produce {paths}")
        if timings is not None:
            timings[str(target)] = time.perf_counter() - started
    except BaseException:
        for p in paths:
            p.unlink(missing_ok=True)
        raise


def _pch_command(cxx, args, common):
    pch = common / "model_pch.hpp.pch"
    obj = common / "model_pch.obj"
    header = common / "model_pch.hpp"
    source = common / "model_pch.cpp"
    _write(source, b'#include "model_pch.hpp"\n')
    command = [
        cxx,
        *args,
        "/Ycmodel_pch.hpp",
        "/Fp" + str(pch),
        "/c",
        str(source),
        "/Fo" + str(obj),
    ]
    use = ["/Yumodel_pch.hpp", "/Fp" + str(pch)]
    assert header.is_file()
    return command, pch, obj, use


def ready(common, config, variant="all"):
    required = [
        _ready_name(variant),
        "tbb.lib",
        "tbb.dll",
        *(name + ".obj" for name in _service_objects(variant)),
        *("sundials_" + name + ".lib" for name in SUNDIALS_LIBS),
    ]
    if config[3]:
        required += ["model_pch.hpp.pch", "model_pch.obj"]
    return all((common / name).is_file() for name in required)


def build(root, common, config, jobs, model=None, *, variant="all", timings=None, phases=None):
    """Prepare/reuse native libraries and compile one generated model if supplied."""
    from functools import partial

    target_task = partial(_target, timings=timings)
    phase_started = time.perf_counter()
    cxx, opt, _, use_pch, extra, _, _, link_flags, linker = config
    cxx = str(cxx)
    env = tc.toolchain_environment()
    family = tc.family(tc.profile())
    *includes, sundials = dependency_paths(root)
    _prepare_tbb(includes[4], common)
    if phases is not None:
        phases["toolchain_and_tbb_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    include = _patch_sundials(sundials, common)
    overlay = _patch_stan_math(includes[1], common)
    if "/DSTAN_MODEL_FVAR_VAR" in extra:
        _patch_glm_isfinite(includes[1], overlay)
        if family == "cl":
            _patch_fvar_numeric_limits(includes[1], overlay)
    args = [
        *flags(opt, family),
        *extra,
        *["/I" + str(p) for p in (overlay, *includes, include, sundials / "src/sundials", common)],
    ]
    # SUNDIALS C sources and the large C++ PCH are independent.
    groups = _sundials_sources(sundials)
    src = sundials / "src"
    objdir = common / "sundials-obj"
    objdir.mkdir(exist_ok=True)
    if phases is not None:
        phases["header_setup_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    tasks = []
    objects = {}
    for source in sorted({p for values in groups.values() for p in values}):
        obj = objdir / ("_".join(source.relative_to(src).parts) + ".obj")
        objects[source] = obj
        cargs = [
            cxx,
            "/nologo",
            "/TC",
            "/c",
            "/MD",
            "/O2",
            "/DNDEBUG",
            "/DSUNDIALS_STATIC_DEFINE",
            "/DNO_FPRINTF_OUTPUT",
            "/D_USE_MATH_DEFINES",
            "/I" + str(include),
            "/I" + str(src / "sundials"),
            "/FI" + str(include / "stan_sundials_printf_override.hpp"),
            str(source),
            "/Fo" + str(obj),
        ]
        if family == "cl":
            cargs.insert(3, "/std:c11")
        tasks.append(partial(target_task, cargs, obj, env))
    pch_objects = []
    pch_flags = []
    if use_pch:
        command, pch, pch_obj, pch_flags = _pch_command(cxx, args, common)
        tasks.insert(0, partial(target_task, command, pch, env, outputs=(pch_obj,)))
        pch_objects.append(pch_obj)
    _execute(tasks, jobs)
    if phases is not None:
        phases["pch_and_sundials_wall_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    tasks = []
    libraries = []
    for name, sources in groups.items():
        lib = common / f"sundials_{name}.lib"
        libraries.append(lib)
        tasks.append(
            partial(
                target_task,
                [
                    tc.tool("lib", env),
                    "/NOLOGO",
                    "/OUT:" + str(lib),
                    *(str(objects[p]) for p in sources),
                ],
                lib,
                env,
            )
        )
    service_objects = []
    sources = [common / (name + ".cpp") for name in _service_objects(variant)]
    if model is not None:
        sources.append(model / "model.cpp")
    for source in sources:
        obj = source.with_suffix(".obj")
        service_objects.append(obj)
        # clang-cl requires the /Yu header to appear explicitly in the source.
        # A tiny wrapper preserves stanc output and original include locations.
        compile_source = source
        if use_pch:
            compile_source = source.with_name(source.stem + "_pch.cpp")
            _write(compile_source, f'#include "model_pch.hpp"\n#include "{source.name}"\n'.encode())
        command = [cxx, *args, *pch_flags, "/c", str(compile_source), "/Fo" + str(obj)]
        tasks.append(partial(target_task, command, obj, env))
    _execute(tasks, jobs)
    if phases is not None:
        phases["service_and_model_wall_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    if model is None:
        return
    target = model / _library_name(variant)
    # Keep the dependent DLL beside the model (LoadLibraryExW searches this directory).
    _write(model / "tbb.dll", (common / "tbb.dll").read_bytes())
    clang_args = []
    if family == "clang-cl":
        resource = (
            Path(_run([cxx, "--print-resource-dir"], common, env=env).strip()) / "lib/windows"
        )
        if resource.is_dir():
            clang_args.append("/LIBPATH:" + str(resource))
            builtins = resource / "clang_rt.builtins-x86_64.lib"
            if builtins.is_file():
                clang_args.append(str(builtins))
    target_task(
        [
            linker or tc.tool("link", env),
            "/NOLOGO",
            "/DLL",
            "/MACHINE:X64",
            "/INCREMENTAL:NO",
            *link_flags,
            "/OUT:" + str(target),
            *(str(p) for p in (*service_objects, *pch_objects, *libraries)),
            str(common / "tbb.lib"),
            "Ws2_32.lib",
            *clang_args,
        ],
        target,
        env,
    )
    if phases is not None:
        phases["link_and_dll_setup_seconds"] = time.perf_counter() - phase_started
