"""Warm paired measurements of borrowed buffers and streamed function batches."""

import argparse
import gc
import json
import platform
import tracemalloc
from pathlib import Path

import numpy as np

from pystan.compatibility import compile_functions

from .standalone import _compare, _paired

SOURCE = """
functions {
  vector echo(vector x) { return x; }
  real score(vector x, data real scale) { return scale * dot_self(x); }
  real scaled_sum(real scale, data vector x) { return scale * sum(x); }
}
"""


def _peak(run):
    gc.collect()
    tracemalloc.start()
    try:
        result = run()
        _, peak = tracemalloc.get_traced_memory()
        del result
        return peak
    finally:
        tracemalloc.stop()


def _case(variants, reference, repeats, **info):
    # All builds and numerical checks happen before the timed measurements.
    for run in variants.values():
        _compare(run(), reference)
    timings = _paired(variants, repeats)
    memory = {name: _peak(run) for name, run in variants.items()}
    return {
        **info,
        "equivalence_passed": True,
        "python_peak_traced_bytes": memory,
        **timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--vector-size", type=int, default=2**20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dimension", type=int, default=8192)
    parser.add_argument("--stream-rows", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("standalone-streaming-benchmark.json"))
    args = parser.parse_args()
    if min(args.vector_size, args.batch_size, args.dimension, args.stream_rows, args.repeats) < 1:
        parser.error("Dimensions, chunk rows and repetitions must be positive")
    if max(args.vector_size * 8 + 16, args.batch_size * (args.dimension + 2) * 8 + 16) > 2**30:
        parser.error("The materialized reference would exceed the 1 GiB ABI limit")
    if args.stream_rows > 65536:
        parser.error("stream-rows must be at most 65536")
    f = compile_functions(SOURCE, stan_home=args.stan_home, build_jobs=1)
    x = np.linspace(-1, 1, args.vector_size)
    report = {
        "schema": 1,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "compiler": f.build_info.get("compiler"),
        "compiler_flags": f.build_info.get("compiler_flags"),
        "repeats": args.repeats,
        "memory_scope": "tracemalloc, excludes preallocated inputs and native allocations",
        "cases": {},
    }
    report["cases"]["single_vector"] = _case(
        {"copy": lambda: f.echo(x), "borrow": lambda: f.echo(x, copy=False)},
        x,
        args.repeats,
        vector_size=len(x),
        output_bytes=x.nbytes,
    )
    values = np.linspace(0, 1, args.batch_size * args.dimension).reshape(
        args.batch_size, args.dimension
    )
    report["cases"]["gradient_batch"] = _case(
        {
            "copy": lambda: f.score.batch(values, 2.0, broadcast=1, wrt=0, method="gradient"),
            "borrow": lambda: f.score.batch(
                values, 2.0, broadcast=1, wrt=0, method="gradient", copy=False
            ),
        },
        (2 * np.sum(values**2, axis=1), 4 * values),
        args.repeats,
        batch_size=len(values),
        dimension=values.shape[1],
        output_bytes=values.nbytes + 8 * len(values),
    )
    scales = np.linspace(0, 1, args.batch_size)
    shared = np.linspace(0, 1, args.dimension)
    report["cases"]["shared_input"] = _case(
        {
            "copy": lambda: f.scaled_sum.batch(scales, shared, broadcast=1),
            "borrow": lambda: f.scaled_sum.batch(scales, shared, broadcast=1, copy=False),
        },
        scales * shared.sum(),
        args.repeats,
        batch_size=len(scales),
        shared_bytes=shared.nbytes,
    )

    def materialized():
        return f.echo.batch(values, chunk_rows=args.stream_rows).sum(axis=1)

    def streaming(copy):
        sums = np.empty(len(values))
        for chunk in f.echo.iter_batch(values, chunk_rows=args.stream_rows, copy=copy):
            sums[chunk.start : chunk.stop] = chunk.result.sum(axis=1)
        return sums

    report["cases"]["stream_output"] = _case(
        {
            "materialized": materialized,
            "stream_copy": lambda: streaming(True),
            "stream_borrow": lambda: streaming(False),
        },
        values.sum(axis=1),
        args.repeats,
        batch_size=len(values),
        dimension=values.shape[1],
        logical_output_bytes=values.nbytes,
        stream_rows=args.stream_rows,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, case in report["cases"].items():
        print(name, case["median_seconds"], case["python_peak_traced_bytes"])


if __name__ == "__main__":
    main()
