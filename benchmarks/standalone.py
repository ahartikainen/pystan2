"""Paired warm-call benchmarks for standalone Stan functions and batch transport."""

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from pystan import _build
from pystan._functions import _batch_payload, _stack_batch
from pystan.compatibility import compile_functions

SOURCE = """
functions {
  real quadratic(real x, real y) { return x*x + 3*x*y + 2*y*y; }
  vector transform(vector x) { return [square(x[1]), x[1]*x[2], x[1]+x[2]]'; }
  real weighted(vector x, data real scale) { return scale * dot_self(x); }
  real shared_dot(real x, data vector y) { return x * sum(y); }
  complex c_square(complex z) { return z*z; }
  tuple(real,complex) combo(real x) { return (square(x), to_complex(x,x*x*x)); }
}
"""


def _compare(actual, expected):
    if isinstance(expected, tuple):
        if not isinstance(actual, tuple) or len(actual) != len(expected):
            raise AssertionError("Benchmark result structures differ")
        for a, b in zip(actual, expected, strict=True):
            _compare(a, b)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def _stack(values):
    if isinstance(values[0], tuple):
        return tuple(_stack(list(items)) for items in zip(*values, strict=True))
    return np.stack(values)


def _paired(variants, repeats, *, warmup=2):
    # Compile/warm all variants before measuring. Alternate order within each
    # repetition so cache/thermal drift is not systematically assigned to one.
    for _ in range(warmup):
        for function in variants.values():
            function()
    runs = {name: [] for name in variants}
    for i in range(repeats):
        items = list(variants.items())
        if i % 2:
            items.reverse()
        for name, function in items:
            start = perf_counter()
            result = function()
            elapsed = perf_counter() - start
            del result
            runs[name].append(elapsed)
    return {
        "runs_seconds": runs,
        "median_seconds": {name: median(samples) for name, samples in runs.items()},
        "min_seconds": {name: min(samples) for name, samples in runs.items()},
        "max_seconds": {name: max(samples) for name, samples in runs.items()},
    }


def _peak_pack(function):
    # Python allocator peak during packing, not process RSS or native memory.
    gc.collect()
    tracemalloc.start()
    try:
        value = function()
        _, peak = tracemalloc.get_traced_memory()
        return {"payload_bytes": len(value), "python_peak_pack_bytes": peak}
    finally:
        tracemalloc.stop()


def _scalar_vs_batch(f, x, method, repeats, *, shared=(), direction=None):
    kwargs = {} if direction is None else {"direction": direction}
    varying = next(i for i in range(len(x)) if i not in shared)
    count = len(x[varying])
    scalar = f if method == "value" else getattr(f, method)

    def loop():
        return _stack(
            [
                scalar(*(a if i in shared else a[row] for i, a in enumerate(x)), **kwargs)
                for row in range(count)
            ]
        )

    def batch():
        return f.batch(*x, method=method, broadcast=shared, **kwargs)

    # Validation before timing; the loop is the reference for each batch mode.
    _compare(batch(), loop())
    result = _paired({"loop": loop, "batch": batch}, repeats)
    med = result["median_seconds"]
    return {
        "batch_size": count,
        "method": method,
        "speedup": med["loop"] / med["batch"],
        "equivalence_passed": True,
        **result,
    }


def _curvature(f, n, repeats):
    x = np.linspace(-1.0, 1.0, n)
    direction = np.linspace(2.0, -2.0, n)

    def dense():
        return f.hessian(x, 2.0, wrt=0)

    def hvp():
        return f.hvp(x, 2.0, direction=direction, wrt=0)

    value, grad, hess = dense()
    _compare(hvp(), (value, grad, hess @ direction))
    del hess
    result = _paired({"dense_hessian": dense, "hvp": hvp}, repeats)
    med = result["median_seconds"]
    return {
        "dimension": n,
        "speedup": med["dense_hessian"] / med["hvp"],
        "dense_derivative_bytes": n * n * 8,
        "hvp_derivative_bytes": n * 8,
        "equivalence_passed": True,
        **result,
    }


def _transport(f, count, n, repeats):
    x = np.linspace(-1.0, 1.0, count)
    y = np.linspace(-0.5, 1.0, n)
    sig, rows = f._batch_rows((x, y), broadcast=1)
    library = f._library
    if library.shared_batch_call is None:
        raise RuntimeError("Compact standalone batch symbol missing")

    def legacy_pack():
        return _batch_payload(sig, rows, compact=False)

    def compact_pack():
        return _batch_payload(sig, rows, compact=True)

    def transport(call, pack):
        reader = library._invoke(call, sig, pack(), 0, 1, 1)
        if reader.count() != count:
            raise RuntimeError("Invalid benchmark result count")
        results = [library._read_row(reader, sig, None) for _ in rows]
        library._finish(reader)
        return _stack_batch(results, sig.result)

    def legacy():
        return transport(library.batch_call, legacy_pack)

    def compact():
        return transport(library.shared_batch_call, compact_pack)

    _compare(legacy(), compact())
    _compare(compact(), x * np.sum(y))
    memory = {"legacy": _peak_pack(legacy_pack), "compact": _peak_pack(compact_pack)}
    packing = _paired({"legacy": legacy_pack, "compact": compact_pack}, repeats)
    end_to_end = _paired({"legacy": legacy, "compact": compact}, repeats)
    med = end_to_end["median_seconds"]
    return {
        "batch_size": count,
        "shared_vector_dimension": n,
        "payload_reduction": memory["legacy"]["payload_bytes"] / memory["compact"]["payload_bytes"],
        "transport_speedup": med["legacy"] / med["compact"],
        "memory": memory,
        "packing": packing,
        "transport": end_to_end,
        "equivalence_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16, 128, 1024])
    parser.add_argument("--dimensions", type=int, nargs="+", default=[16, 64, 256, 512, 1024])
    parser.add_argument("--shared-dimensions", type=int, nargs="+", default=[256, 8192])
    parser.add_argument("--shared-batch-sizes", type=int, nargs="+", default=[32, 256, 1024])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--build-jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("standalone-benchmark.json"))
    args = parser.parse_args()
    if (
        min(
            *args.batch_sizes,
            *args.dimensions,
            *args.shared_dimensions,
            *args.shared_batch_sizes,
            args.repeats,
            args.build_jobs,
        )
        < 1
    ):
        parser.error("Positive dimensions, repeats and build jobs required")
    if any((1 + n + n * n) * 8 + 16 > 2**30 for n in args.dimensions):
        parser.error("A dense Hessian would exceed the 1 GiB ABI limit")
    if any(
        8 + b * (24 + 8 * n) > 2**30
        for b in args.shared_batch_sizes
        for n in args.shared_dimensions
    ):
        parser.error("A legacy batch would exceed the 1 GiB ABI limit")
    compiler = _build._compiler()
    compiler_version = subprocess.run(
        [str(compiler), "--version"], capture_output=True, text=True, check=False
    )
    report = {
        "schema": 1,
        "status": "running",
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "stan": _build.STAN_VERSION,
            "math": _build.MATH_VERSION,
            "compiler": str(compiler),
            "compiler_version": compiler_version.stdout.splitlines()[0]
            if compiler_version.stdout
            else compiler_version.stderr,
            "cpu_count": os.cpu_count(),
            "cpu_affinity_count": len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "optimization": os.getenv("PYSTAN_OPT_LEVEL", "3"),
            "build_profile": os.getenv("PYSTAN_BUILD_PROFILE", "default"),
            "cpu_target": os.getenv("PYSTAN_CPU_TARGET", "default"),
            "github_sha": os.getenv("GITHUB_SHA"),
            "source_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(),
        },
        "repeats": args.repeats,
        "warmup_calls_per_variant": 2,
        "timing_scope": "wall clock, warmed native libraries, sequential rows, threads=1, excludes lazy compile and correctness checks",
        "transport_scope": "same native library and lazy rows; compare repeated vs compact shared-argument framing, not a separate old checkout; pack memory via tracemalloc (not RSS)",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    def record(group, label, case):
        report["cases"].append({"group": group, "function": label, **case})
        publish()
        print(
            group,
            label,
            case.get("method", ""),
            case.get("batch_size", case.get("dimension")),
            flush=True,
        )

    try:
        start = perf_counter()
        f = compile_functions(SOURCE, stan_home=args.stan_home, build_jobs=args.build_jobs)
        report["value_library_setup_seconds"] = perf_counter() - start
        report["value_library_cache_hit"] = f.build_info.get("model_cache_hit")
        for b in args.batch_sizes:
            x = np.linspace(-1.0, 1.0, b)
            for method in ("value", "gradient", "hessian", "hvp"):
                case = _scalar_vs_batch(
                    f.quadratic,
                    (x, 2.0),
                    method,
                    args.repeats,
                    shared=(1,),
                    direction=[1.0, 2.0] if method == "hvp" else None,
                )
                record("scalar_batch", "quadratic", case)
            for name, function, inputs in (
                ("transform", f.transform, (np.stack([x, x + 1.0], axis=1),)),
                ("c_square", f.c_square, (x + 1j * (x + 1.0),)),
                ("combo", f.combo, (x,)),
            ):
                record(
                    "structured_batch",
                    name,
                    _scalar_vs_batch(function, inputs, "jacobian", args.repeats),
                )
        for n in args.dimensions:
            record("curvature", "weighted", _curvature(f.weighted, n, args.repeats))
        for n in args.shared_dimensions:
            for b in args.shared_batch_sizes:
                record(
                    "shared_transport", "shared_dot", _transport(f.shared_dot, b, n, args.repeats)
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
