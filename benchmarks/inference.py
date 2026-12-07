"""Benchmark real Stan compilation, density operations, sampling and draw access.

Run against a prepared pinned Stan distribution. The report records whether
common and model artifacts already existed; it never deletes the cache.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pystan import StanModel

MODEL = """
data { int<lower=1> N; int<lower=1> K; matrix[N,K] X; vector[N] y; }
parameters { vector[K] beta; }
model { beta ~ normal(0, 2); y ~ normal(X * beta, 1); }
generated quantities { vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | X[i] * beta, 1);
}
"""


def measure(function, repeats=1):
    start = time.perf_counter()
    result = None
    for _ in range(repeats):
        result = function()
    return result, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument(
        "--profile",
        choices=("default", "fast-build", "balanced", "fast-runtime"),
        default="default",
    )
    parser.add_argument("--cpu-target", choices=("portable", "native", "avx2"), default="portable")
    parser.add_argument("--derivatives", choices=("first", "second"), default="first")
    parser.add_argument("--jobs", default="auto")
    parser.add_argument("--observations", type=int, default=1000)
    parser.add_argument("--dimension", type=int, default=10)
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--threads-per-chain", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("inference-benchmark.json"))
    args = parser.parse_args()
    for key in ("observations", "dimension", "points", "chains", "threads_per_chain", "draws"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    jobs = args.jobs if args.jobs == "auto" else int(args.jobs)
    settings = dict(
        stan_home=args.stan_home,
        build_jobs=jobs,
        build_profile=args.profile,
        cpu_target=args.cpu_target,
        derivatives=args.derivatives,
    )
    model = StanModel(model_code=MODEL, **settings)
    repeated = StanModel(model_code=MODEL, **settings)
    # A different model using the same build configuration measures reuse of
    # common services/PCH without assuming a cold toolchain or empty disk cache.
    other = StanModel(model_code=MODEL.replace("normal(0, 2)", "normal(0, 3)"), **settings)
    report = {
        "config": vars(args),
        "builds": {
            "first": model.build_info,
            "repeat": repeated.build_info,
            "different_model": other.build_info,
        },
        "seconds": {},
    }
    times = report["seconds"]
    rng = np.random.default_rng(42)
    X = rng.normal(size=(args.observations, args.dimension))
    y = X @ rng.normal(size=args.dimension) + rng.normal(size=args.observations)
    bound = model.bind({"N": args.observations, "K": args.dimension, "X": X, "y": y}, seed=42)
    theta = rng.normal(size=(args.points, args.dimension))
    buf = np.empty(args.dimension)
    # Identical unconstrained positions and flags for all profile comparisons.
    full, times["log_prob_full_scalar"] = measure(
        lambda: [bound.log_prob(q, propto=False) for q in theta]
    )
    proportional, times["log_prob_proportional_scalar"] = measure(
        lambda: [bound.log_prob(q) for q in theta]
    )
    grads, times["density_gradient_scalar"] = measure(
        lambda: [bound.log_density_gradient(q) for q in theta]
    )
    into, times["density_gradient_into"] = measure(
        lambda: [bound.log_density_gradient(q, out=buf) for q in theta]
    )
    batched, times["log_prob_batch"] = measure(lambda: bound.log_prob_batch(theta, propto=False))
    (lp, g), times["density_gradient_batch"] = measure(
        lambda: bound.log_density_gradient_batch(theta)
    )
    np.testing.assert_allclose(full, batched, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(proportional, lp, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(into, lp, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(g, np.stack([r[1] for r in grads]), rtol=1e-10, atol=1e-9)
    direction = np.ones(args.dimension)
    _, times["hvp"] = measure(lambda: bound.hessian_vector_product(theta[0], direction))
    report["hessian_method"] = bound.hessian_method
    data = {"N": args.observations, "K": args.dimension, "X": X, "y": y}
    sample_kw = dict(
        chains=args.chains,
        threads_per_chain=args.threads_per_chain,
        iter_warmup=args.warmup,
        iter_sampling=args.draws,
        seed=42,
    )
    fit, times["sampling_all_columns"] = measure(lambda: model.sample(data, **sample_kw))
    filtered, times["sampling_filtered_columns"] = measure(
        lambda: model.sample(data, output_vars=["beta"], **sample_kw)
    )
    report["draw_storage_bytes"] = {"full": fit.draws().nbytes, "filtered": filtered.draws().nbytes}
    report["sampling_diagnostics"] = {
        "divergences": int(fit.method_variables()["divergent__"].sum()),
        "retained_leapfrog_steps": int(fit.method_variables()["n_leapfrog__"].sum()),
    }
    _, times["variable_view_1000_calls"] = measure(lambda: fit.variable("beta"), 1000)
    _, times["legacy_permuted_100_calls"] = measure(lambda: fit.extract("beta", permuted=True), 100)
    _, times["generate_quantities"] = measure(
        lambda: model.generate_quantities(previous_fit=filtered, seed=42)
    )
    report["evaluations_per_second"] = {
        key: args.points / times[key]
        for key in (
            "log_prob_full_scalar",
            "log_prob_proportional_scalar",
            "density_gradient_scalar",
            "density_gradient_into",
            "log_prob_batch",
            "density_gradient_batch",
        )
    }
    text = json.dumps(report, indent=2, default=str)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
