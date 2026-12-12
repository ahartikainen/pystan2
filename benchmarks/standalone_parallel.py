"""Paired warm-call measurements of Jacobian products and native batch chunks."""

import argparse
import gc
import json
import os
import platform
import subprocess
import tracemalloc
from pathlib import Path

import numpy as np

from pystan import _build
from pystan.compatibility import compile_functions

from .standalone import _compare, _paired

SOURCE = """
functions {
  vector curve(vector x) { return exp(x) + x .* x; }
  real work(vector x, data int steps) {
    vector[num_elements(x)] z = x;
    for (i in 1:steps) z = sin(z) + 0.1*x;
    return dot_self(z);
  }
  real sum_values(vector x) { return sum(x); }
}
"""


def _products(f, n, repeats):
    x = np.linspace(-1, 1, n)
    direction = np.linspace(2, -2, n)
    cotangent = np.cos(x)
    diag = np.exp(x) + 2 * x

    def dense_jvp():
        value, jac = f.jacobian(x)
        return value, jac @ direction

    def dense_vjp():
        value, jac = f.jacobian(x)
        return value, jac.T @ cotangent

    def jvp():
        return f.jvp(x, direction=direction)

    def vjp():
        return f.vjp(x, cotangent=cotangent)

    value = np.exp(x) + x * x
    for a, b in ((dense_jvp, jvp), (dense_vjp, vjp)):
        _compare(a(), b())
    _compare(jvp(), (value, diag * direction))
    _compare(vjp(), (value, diag * cotangent))
    result = _paired(
        {"dense_jvp": dense_jvp, "jvp": jvp, "dense_vjp": dense_vjp, "vjp": vjp}, repeats
    )
    med = result["median_seconds"]
    return {
        "dimension": n,
        "dense_derivative_bytes": 8 * n * n,
        "product_derivative_bytes": 8 * n,
        "jvp_speedup": med["dense_jvp"] / med["jvp"],
        "vjp_speedup": med["dense_vjp"] / med["vjp"],
        "equivalence_passed": True,
        **result,
    }


def _parallel(f, b, n, steps, workers, repeats):
    x = np.sin(np.arange(b * n, dtype=float).reshape(b, n) * 0.001)
    variants = {
        str(w): (
            lambda w=w: f.batch(x, steps, broadcast=1, wrt=0, method="gradient", batch_workers=w)
        )
        for w in workers
    }
    reference = variants["1"]()
    for run in variants.values():
        _compare(run(), reference)
    result = _paired(variants, repeats)
    med = result["median_seconds"]
    return {
        "batch_size": b,
        "dimension": n,
        "steps": steps,
        "workers": workers,
        "speedup": {w: med["1"] / t for w, t in med.items()},
        "equivalence_passed": True,
        **result,
    }


def _python_peak(function):
    gc.collect()
    tracemalloc.start()
    try:
        result = function()
        _, peak = tracemalloc.get_traced_memory()
        return {"python_peak_traced_bytes": peak, "result_bytes": result.nbytes}
    finally:
        tracemalloc.stop()


def _chunk(f, b, n, repeats):
    x = np.arange(b * n, dtype=float).reshape(b, n) / n
    budgets = {"large": 64 * 1024**2, "small": 512 * 1024}
    variants = {
        name: (lambda budget=budget: f.batch(x, chunk_bytes=budget))
        for name, budget in budgets.items()
    }
    expected = x.sum(axis=1)
    for run in variants.values():
        _compare(run(), expected)
    memory = {name: _python_peak(run) for name, run in variants.items()}
    timing = _paired(variants, repeats)
    return {
        "batch_size": b,
        "dimension": n,
        "chunk_budgets_bytes": budgets,
        "memory": memory,
        "equivalence_passed": True,
        **timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[16, 128, 512, 1024])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 256])
    parser.add_argument("--work-dimension", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--chunk-batch-size", type=int, default=512)
    parser.add_argument("--chunk-dimension", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--build-jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("standalone-parallel-benchmark.json"))
    args = parser.parse_args()
    if (
        min(
            *args.dimensions,
            *args.workers,
            *args.batch_sizes,
            args.work_dimension,
            args.steps,
            args.chunk_batch_size,
            args.chunk_dimension,
            args.repeats,
            args.build_jobs,
        )
        < 1
    ):
        parser.error("All dimensions, repetitions and worker counts must be positive")
    if (
        1 not in args.workers
        or max(args.workers) > 256
        or len(set(args.workers)) != len(args.workers)
    ):
        parser.error("Unique worker counts in [1,256], including 1, are required")
    if any(n * n * 8 + n * 8 + 32 > 2**30 for n in args.dimensions):
        parser.error("A dense Jacobian would exceed the 1 GiB ABI limit")
    compiler = _build._compiler()
    version = subprocess.run(
        [str(compiler), "--version"], capture_output=True, text=True, check=False
    )
    report = {
        "schema": 1,
        "status": "running",
        "repeats": args.repeats,
        "timing_scope": "wall clock, warmed builds, alternating variant order, correctness checks excluded",
        "memory_scope": "Python tracemalloc peak during public batch calls; excludes native AD/RSS and preallocated input",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "stan": _build.STAN_VERSION,
            "math": _build.MATH_VERSION,
            "compiler": version.stdout.splitlines()[0] if version.stdout else version.stderr,
            "opt_level": os.getenv("PYSTAN_OPT_LEVEL", "3"),
            "cpu_count": os.cpu_count(),
            "cpu_affinity_count": len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        },
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def record(group, case):
        report["cases"].append({"group": group, **case})
        publish()
        print(group, case.get("batch_size", case.get("dimension")), flush=True)

    try:
        f = compile_functions(SOURCE, stan_home=args.stan_home, build_jobs=args.build_jobs)
        for n in args.dimensions:
            record("products", _products(f.curve, n, args.repeats))
        for b in args.batch_sizes:
            record(
                "parallel_gradient",
                _parallel(f.work, b, args.work_dimension, args.steps, args.workers, args.repeats),
            )
        record(
            "chunk_memory",
            _chunk(f.sum_values, args.chunk_batch_size, args.chunk_dimension, args.repeats),
        )
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        raise
    finally:
        publish()


if __name__ == "__main__":
    main()
