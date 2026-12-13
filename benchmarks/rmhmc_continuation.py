"""Small same-host RMHMC worker/continuation benchmark (not calibration)."""

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from pystan import __version__
from pystan.compatibility import StanModel

CODE = """parameters { real x; real<lower=0> s; vector[0] empty; }
    model { target += -0.5*square(x) - 0.1*square(square(x)); s ~ exponential(1); }"""


def measure(functions, validate, repeats):
    timings = {name: [] for name in functions}
    for fn in functions.values():
        validate(fn())
    for i in range(repeats):
        order = list(functions)
        if i % 2:
            order.reverse()
        for name in order:
            start = time.perf_counter()
            result = functions[name]()
            timings[name].append(time.perf_counter() - start)
            validate(result)
    return {
        name: {"median_seconds": statistics.median(values), "seconds": values}
        for name, values in timings.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--calls", type=int, default=128)
    parser.add_argument("--draws", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.repeats, args.calls, args.draws) < 1:
        parser.error("repeats, calls, and draws must be positive")
    model = StanModel(
        model_code=CODE,
        derivatives="third",
        services="lazy",
        build_profile="fast-build",
        build_jobs=1,
    )
    bound = model.bind({}, seed=21, batch_workers=2)
    q = np.array([0.2, 0.1])
    directions = np.eye(2)
    expected = bound.third_product_batch(q, directions)

    def derivative_calls(recreate):
        result = []
        for _ in range(args.calls):
            result.append(bound.third_product_batch(q, directions))
            if recreate:
                bound.close()
        return result

    def validate_derivatives(results):
        for result in results:
            for got, ref in zip(result, expected, strict=True):
                np.testing.assert_array_equal(got, ref)

    try:
        workers = measure(
            {
                "persistent": lambda: derivative_calls(False),
                "recreated": lambda: derivative_calls(True),
            },
            validate_derivatives,
            args.repeats,
        )
    finally:
        bound.close()

    settings = dict(
        chains=4,
        iter_warmup=4,
        iter_sampling=args.draws,
        n_steps=(1, 2),
        step_size="auto",
        max_step_size=0.3,
        seed=42,
        batch_workers=1,
        constrain=False,
        save_warmup=True,
    )
    reference = model.sample_rmhmc({}, **settings)

    def validate_fit(fit):
        np.testing.assert_array_equal(fit.unconstrained, reference.unconstrained)
        np.testing.assert_array_equal(fit.warmup_unconstrained, reference.warmup_unconstrained)
        np.testing.assert_array_equal(fit.final_step_size, reference.final_step_size)
        for key in fit.sample_stats:
            np.testing.assert_array_equal(fit.sample_stats[key], reference.sample_stats[key])

    chains = measure(
        {
            "serial": lambda: model.sample_rmhmc({}, **settings),
            "parallel_4": lambda: model.sample_rmhmc({}, parallel_chains=4, **settings),
        },
        validate_fit,
        args.repeats,
    )
    output = dict(
        pystan=__version__,
        numpy=np.__version__,
        platform=platform.platform(),
        cpu_count=getattr(os, "process_cpu_count", os.cpu_count)(),
        repeats=args.repeats,
        derivative_calls=args.calls,
        settings=settings,
        native_worker_timing=workers,
        chain_timing=chains,
        equivalence="passed",
        scope="Synthetic two-parameter model, warmed build; chain timing includes binding, initialization and sampling, not compilation of a new model.",
    )
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
