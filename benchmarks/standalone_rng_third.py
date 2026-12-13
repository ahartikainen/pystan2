"""Warm native seeded RNG batches and contracted third derivatives."""

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np

from pystan import MATH_VERSION, STAN_VERSION
from pystan.compatibility import compile_functions

from .standalone import _compare, _paired

SOURCE = """
functions {
  real sample_rng(real mu, real sigma) { return normal_rng(mu, sigma); }
  vector sample_vector_rng(int n, real mu) {
    vector[n] y;
    for (i in 1:n) y[i] = normal_rng(mu, 1);
    return y;
  }
  real exponentials(vector x) { return sum(exp(x)); }
}
"""


def _rng_case(f, n, repeats, workers, *, vector=False):
    mu = np.linspace(-1, 1, n)
    seed = 42
    chain = 31
    if vector:
        f = f.sample_vector_rng
        args = (64, mu)
        broadcast = 0

        def individual():
            return np.stack([f(64, x, seed=seed, chain=chain + i) for i, x in enumerate(mu)])
    else:
        f = f.sample_rng
        args = (mu, 1.0)
        broadcast = 1

        def individual():
            return np.array([f(x, 1.0, seed=seed, chain=chain + i) for i, x in enumerate(mu)])

    reference = individual()
    variants = {
        "individual": individual,
        "serial": lambda: f.batch(*args, broadcast=broadcast, seed=seed, chain=chain),
        "parallel": lambda: f.batch(
            *args, broadcast=broadcast, seed=seed, chain=chain, batch_workers=workers
        ),
        "parallel_borrowed": lambda: f.batch(
            *args, broadcast=broadcast, seed=seed, chain=chain, batch_workers=workers, copy=False
        ),
    }
    for run in variants.values():
        np.testing.assert_array_equal(run(), reference)
    report = _paired(variants, repeats)
    med = report["median_seconds"]
    return {
        "batch_size": n,
        "draws_per_row": 64 if vector else 1,
        "workers": workers,
        "exact_rng_equivalence": True,
        "speedup_vs_individual": {name: med["individual"] / t for name, t in med.items()},
        **report,
    }


def _third_case(f, n, repeats):
    x = np.linspace(-1, 1, n)
    u = np.sin(x)
    v = np.cos(x)
    y = np.exp(x)
    variants = {
        "hvp": lambda: f.hvp(x, direction=u),
        "third_product": lambda: f.third_product(x, direction=u, second_direction=v),
    }
    _compare(variants["hvp"](), (y.sum(), y, y * u))
    _compare(variants["third_product"](), (y.sum(), y, y * u * v))
    report = _paired(variants, repeats)
    med = report["median_seconds"]
    return {
        "dimension": n,
        "third_product_bytes": n * 8,
        "hypothetical_dense_third_bytes": n**3 * 8,
        "equivalence_passed": True,
        "third_to_hvp_time_ratio": med["third_product"] / med["hvp"],
        **report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--vector-rows", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[128, 1024, 12000])
    parser.add_argument("--output", type=Path, default=Path("standalone-rng-third-benchmark.json"))
    args = parser.parse_args()
    if min(args.repeats, args.batch_size, args.vector_rows, *args.dimensions) < 1:
        parser.error("Batch sizes, dimensions and repetitions must be positive")
    if not 1 <= args.workers <= 256:
        parser.error("workers must be between 1 and 256")
    if (
        max(
            args.batch_size * 8 + 16,
            args.vector_rows * (64 + 1) * 8 + 16,
            (1 + 2 * max(args.dimensions)) * 8 + 16,
        )
        > 2**30
    ):
        parser.error("A requested output exceeds the materialized ABI limit")
    f = compile_functions(SOURCE, stan_home=args.stan_home, build_jobs=1)
    report = {
        "schema": 1,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "stan": STAN_VERSION,
        "stan_math": MATH_VERSION,
        "compiler": f.build_info.get("compiler"),
        "compiler_flags": f.build_info.get("compiler_flags"),
        "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        "repeats": args.repeats,
        "timing_scope": "wall clock, warmed builds, alternating variants; correctness checks excluded",
        "rng_scalar": _rng_case(f, args.batch_size, args.repeats, args.workers),
        "rng_vector": _rng_case(f, args.vector_rows, args.repeats, args.workers, vector=True),
        "third_product": [_third_case(f.exponentials, n, args.repeats) for n in args.dimensions],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("RNG scalar", report["rng_scalar"]["median_seconds"])
    print("RNG vector", report["rng_vector"]["median_seconds"])
    for result in report["third_product"]:
        print("Third product", result["dimension"], result["median_seconds"])


if __name__ == "__main__":
    main()
