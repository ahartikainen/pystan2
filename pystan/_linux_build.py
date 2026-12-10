"""Path-safe Linux native build, using the same subprocess pattern as Windows.

The pinned TBB 2020.3 source still requires its upstream Make build. Only that
small dependency is staged in a private, space-free temporary directory. The
large Stan tree, PCH, services and model objects remain in the requested cache.
"""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import tempfile
import time
from functools import partial
from pathlib import Path

from . import _build as b

# These helpers operate on argument lists and immutable, content-addressed
# targets; they are independent of the Windows toolchain or object format.
from ._native_tasks import _execute, _sundials_sources, _target


def _paths(root):
    libs = root / "math/lib"
    tbb = libs / "tbb_2020.3"
    sundials = libs / "sundials_6.1.1"
    includes = [
        root / "stan/src",
        root / "rapidjson/include",
        root / "math",
        libs / "eigen_5.0.1",
        libs / "boost_1.87.0",
        tbb / "include",
        sundials / "include",
        sundials / "src/sundials",
    ]
    return includes, tbb, sundials


def _launcher(path, executable):
    # The upstream TBB makefiles interpolate CXX/CC into shell recipes.
    # Give them safe names, even if the actual compiler is installed in a
    # directory containing whitespace or shell metacharacters.
    path.write_text(f'#!/bin/sh\nexec {shlex.quote(str(executable))} "$@"\n', encoding="utf-8")
    path.chmod(0o700)
    return path


def _prepare_tbb(root, common, compiler, jobs):
    target = common / "libtbb.so.2"
    if target.is_file():
        return target
    _, source, _ = _paths(root)
    clang = "clang" in compiler.name
    cc_name = (
        compiler.name.replace("clang++", "clang") if clang else compiler.name.replace("g++", "gcc")
    )
    cc = compiler.with_name(cc_name)
    if not cc.is_file():
        cc = shutil.which(cc_name) or shutil.which("clang" if clang else "gcc")
    if not cc:
        raise b.BuildError("The matching C compiler is required to build TBB")
    # A real directory, not a symlink alias: upstream make uses abspath/pwd.
    # /tmp is independent of TMPDIR and the user's potentially spaced cache.
    with tempfile.TemporaryDirectory(prefix="pystan-tbb-", dir="/tmp") as work:
        work = Path(work)
        math = work / "math"
        (math / "lib").mkdir(parents=True)
        shutil.copytree(source, math / "lib" / source.name, symlinks=True)
        shutil.copytree(root / "math/make", math / "make")
        shutil.copyfile(b._CPP / "stan.mk", work / "stan.mk")
        cxx = _launcher(work / ("clang++" if clang else "g++"), compiler)
        cc = _launcher(work / ("clang" if clang else "gcc"), cc)
        make = _launcher(work / "make", b._make())
        relative = "math/lib/tbb/libtbb.so.2"
        b._run(
            [
                str(make),
                "-f",
                "stan.mk",
                f"-j{jobs}",
                f"MAKE={make}",
                f"CXX={cxx}",
                f"TBB_CC={cc}",
                "STAN_THREADS=true",
                relative,
            ],
            work,
            log=common / "tbb-build.log",
        )
        # Never publish a partial library. Copy only the final dependency,
        # not the scratch tree or any path-dependent intermediate files.
        temporary = target.with_suffix(".part")
        try:
            shutil.copyfile(work / relative, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def _env_flags(name):
    return shlex.split(os.environ.get(name, ""))


def _arch_flags():
    flags = ["-pthread", "-D_REENTRANT"]
    if platform.machine().lower() in {"aarch64", "arm64"}:
        flags.append("-ffp-contract=off")
    return flags


def _model_flags(common, config, includes):
    compiler, opt, _, _, extra, *_ = config
    clang = "clang" in compiler.name
    return [
        *_env_flags("CXXFLAGS"),
        *_env_flags("CPPFLAGS"),
        "-std=c++17",
        "-O" + opt,
        *_arch_flags(),
        "-DBOOST_DISABLE_ASSERTS",
        "-DSTAN_THREADS",
        "-DPS_BUILD_PLUGIN",
        "-fPIC",
        "-fvisibility=hidden",
        "-fvisibility-inlines-hidden",
        "-Wno-ignored-attributes",
        "-Wno-sign-compare",
        *([] if clang else ["-fno-gnu-unique", "-Wno-class-memaccess"]),
        *extra,
        *[
            flag
            for p in (common / "trace-overlay", common, *includes[:3])
            for flag in ("-I", str(p))
        ],
        *[flag for p in includes[3:] for flag in ("-isystem", str(p))],
    ]


def ready(common, config, variant="all"):
    required = [
        b._ready_name(variant),
        "libtbb.so.2",
        *(name + ".o" for name in b._service_objects(variant)),
        *("libsundials_" + name + ".a" for name in ("nvecserial", "cvodes", "idas", "kinsol")),
    ]
    if config[3]:
        required.append("model_pch.hpp" + (".pch" if "clang" in config[0].name else ".gch"))
    return all((common / name).is_file() for name in required)


def build(root, common, config, jobs, model=None, *, variant="all", timings=None, phases=None):
    compiler, opt, _, use_pch, _, _, _, link_flags, _ = config
    cxx = str(compiler)
    env = os.environ.copy()
    run = partial(_target, env=env, timings=timings)
    started = time.perf_counter()
    includes, _, sundials = _paths(root)
    tbb = _prepare_tbb(root, common, compiler, jobs)
    if phases is not None:
        phases["tbb_prepare_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    args = _model_flags(common, config, includes)
    clang = "clang" in compiler.name
    groups = _sundials_sources(sundials)
    objdir = common / "sundials-obj"
    objdir.mkdir(exist_ok=True)
    objects = {}
    tasks = []
    for source in sorted({p for values in groups.values() for p in values}):
        obj = objdir / ("_".join(source.relative_to(sundials / "src").parts) + ".o")
        objects[source] = obj
        command = [
            cxx,
            "-x",
            "c",
            "-pipe",
            "-O" + opt,
            *_arch_flags(),
            "-fPIC",
            "-DNO_FPRINTF_OUTPUT",
            "-I",
            str(sundials / "include"),
            "-I",
            str(sundials / "src/sundials"),
            "-include",
            str(sundials / "include/stan_sundials_printf_override.hpp"),
            "-c",
            str(source),
            "-o",
            str(obj),
        ]
        tasks.append(partial(run, command, obj))
    pch_flags = []
    if use_pch:
        header = common / "model_pch.hpp"
        pch = header.with_suffix(".hpp.pch" if clang else ".hpp.gch")
        if clang:
            pch_flags = ["-include-pch", str(pch)]
        else:
            args.append("-Werror=invalid-pch")
            pch_flags = ["-include", str(header)]
        command = [
            cxx,
            *args,
            *(["-fpch-instantiate-templates"] if clang else []),
            "-x",
            "c++-header",
            str(header),
            "-o",
            str(pch),
        ]
        tasks.insert(0, partial(run, command, pch))
    _execute(tasks, jobs)
    if phases is not None:
        phases["pch_and_sundials_wall_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    tasks = []
    libraries = []
    # Match the order of the upstream Stan Math link list.
    ar = os.environ.get("AR", "ar")
    ar = [ar] if Path(ar).is_file() else shlex.split(ar)
    for name in ("nvecserial", "cvodes", "idas", "kinsol"):
        library = common / f"libsundials_{name}.a"
        libraries.append(library)
        tasks.append(
            partial(
                run, [*ar, "-rs", str(library), *(str(objects[p]) for p in groups[name])], library
            )
        )
    sources = [common / (name + ".cpp") for name in b._service_objects(variant)]
    if model is not None:
        sources.append(model / "model.cpp")
    compiled = []
    for source in sources:
        obj = source.with_suffix(".o")
        compiled.append(obj)
        tasks.append(partial(run, [cxx, *args, *pch_flags, "-c", str(source), "-o", str(obj)], obj))
    _execute(tasks, jobs)
    if phases is not None:
        phases["service_and_model_wall_seconds"] = time.perf_counter() - started
    if model is not None:
        started = time.perf_counter()
        target = model / b._library_name(variant)
        # RPATH is relative to the model library, not the temporary TBB tree.
        rpath = "$ORIGIN/../" + common.name
        run(
            [
                cxx,
                "-shared",
                "-pthread",
                "-Wl,-z,defs",
                *_env_flags("LDFLAGS"),
                *link_flags,
                "-o",
                str(target),
                *(str(p) for p in (*compiled, *libraries, tbb)),
                "-Xlinker",
                "-rpath",
                "-Xlinker",
                rpath,
                *(["-l:libOpenCL.so.1"] if "-DSTAN_OPENCL" in config[4] else []),
                *_env_flags("LDLIBS"),
            ],
            target,
        )
        if phases is not None:
            phases["link_seconds"] = time.perf_counter() - started
