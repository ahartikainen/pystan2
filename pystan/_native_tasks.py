"""Shared, argument-list native compiler tasks and SUNDIALS source groups."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from ._build import BuildError, _run

SUNDIALS_LIBS = ("cvodes", "idas", "kinsol", "nvecserial")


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
