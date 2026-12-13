"""Paired same-model benchmark of ordinary sampling observation overhead.

Run from the checkout; compile/load once, randomize repeated run order, and
exclude compilation from reported durations. No performance threshold is used.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

import pystan


def benchmark(posterior, *, repetitions, chains, warmup, draws, seed):
    modes = ("synchronous", "background_basic", "background_detailed")
    order_rng = np.random.default_rng(seed)
    rows = []
    for repeat in range(repetitions):
        expected = None
        settings = dict(
            chains=chains,
            warmup=warmup,
            draws=draws,
            seed=seed + repeat,
            progress=False,
            timing="off",
            parallel_chains=chains,
        )
        for mode in order_rng.permutation(modes):
            with pystan.measure(mode) as clock:
                if mode == "synchronous":
                    fit = posterior.sample(**settings)
                    retained_bytes = 0
                else:
                    with posterior.sample(
                        background=True,
                        telemetry="detailed" if mode == "background_detailed" else "basic",
                        **settings,
                    ) as run:
                        fit = run.result()
                        retained_bytes = run.telemetry.retained_bytes
            if expected is None:
                expected = fit
            else:
                for name in expected:
                    np.testing.assert_array_equal(fit[name], expected[name])
                np.testing.assert_array_equal(fit.native_fit.draws(), expected.native_fit.draws())
            rows.append(
                {
                    "repeat": repeat,
                    "mode": str(mode),
                    "wall_seconds": clock.wall_seconds,
                    "retained_bytes": retained_bytes,
                }
            )
    ratios = {}
    for mode in modes[1:]:
        ratios[mode] = median(
            next(
                row["wall_seconds"]
                for row in rows
                if row["repeat"] == repeat and row["mode"] == mode
            )
            / next(
                row["wall_seconds"]
                for row in rows
                if row["repeat"] == repeat and row["mode"] == "synchronous"
            )
            for repeat in range(repetitions)
        )
    return {
        "settings": {
            "repetitions": repetitions,
            "chains": chains,
            "warmup": warmup,
            "draws": draws,
            "seed": seed,
        },
        "runs": rows,
        "median_paired_wall_ratio_vs_synchronous": ratios,
        "numerical_equivalence": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Stan source file")
    parser.add_argument("data", type=Path, help="Stan JSON data")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    model = pystan.compile_model(file=args.model, timing="off")
    with model.bind(args.data, timing="off") as posterior:
        # Force lazy service loading before measuring any mode.
        posterior.sample(chains=1, warmup=10, draws=10, seed=args.seed, timing="off")
        report = benchmark(
            posterior,
            repetitions=args.repetitions,
            chains=args.chains,
            warmup=args.warmup,
            draws=args.draws,
            seed=args.seed,
        )
    report["model_fingerprint"] = model.fingerprint
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
