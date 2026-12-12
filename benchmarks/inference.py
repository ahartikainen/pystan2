"""Benchmark real Stan compilation, density operations, sampling and draw access.

Run against a pinned Stan source distribution (optionally install it first).
The report records whether common and model artifacts already existed; it
never deletes the cache.
"""

import argparse
import copy
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from pystan import _build
from pystan.compatibility import StanModel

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


def cold_reasons(info):
    """Reject prior translation, model, or selected common build artifacts."""
    reasons = []
    if info["translation"].get("translation_cache_hit") is not False:
        reasons.append("translation cache was reused or unknown")
    if info["model_cache_hit"] or info["model_object_present"]:
        reasons.append("model library/object already existed")
    if info["common_cache_hit"] or info["common_artifacts_present"]:
        reasons.append("selected common service/PCH artifacts already existed")
    return reasons


def repeated_measure(function, repeats):
    """Warm the operation once, then return its result and all timed repetitions."""
    function()
    result = None
    timings = []
    for _ in range(repeats):
        result, seconds = measure(function)
        timings.append(seconds)
    return result, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument(
        "--profile",
        choices=("default", "fast-build", "balanced", "fast-runtime"),
        default="default",
    )
    parser.add_argument("--cpu-target", choices=("portable", "native", "avx2"), default="portable")
    parser.add_argument("--derivatives", choices=("first", "second", "third"), default="first")
    parser.add_argument("--jobs", default="auto")
    parser.add_argument("--services", choices=("all", "lazy", "density", "nuts"), default="all")
    parser.add_argument("--lto", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--require-cold",
        action="store_true",
        help="Require uncached translation, model and selected common objects (upstream dependencies may be warm)",
    )
    parser.add_argument(
        "--install-source",
        action="store_true",
        help="Install source only, without precompiling services",
    )
    parser.add_argument(
        "--skip-sampling", action="store_true", help="Measure build and density only"
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="Timed repetitions per density operation"
    )
    parser.add_argument("--observations", type=int, default=1000)
    parser.add_argument("--dimension", type=int, default=10)
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--threads-per-chain", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("inference-benchmark.json"))
    args = parser.parse_args()
    for key in (
        "observations",
        "dimension",
        "points",
        "chains",
        "threads_per_chain",
        "draws",
        "repeats",
    ):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    jobs = args.jobs if args.jobs == "auto" else int(args.jobs)
    root = _build._root_path(args.stan_home)
    source_install_seconds = None
    if args.install_source:
        _, source_install_seconds = measure(lambda: _build.install_stan(root, prepare=False))
    cache_preexisting = (root / _build._CACHE).exists()
    settings = dict(
        stan_home=root,
        build_jobs=jobs,
        build_profile=args.profile,
        cpu_target=args.cpu_target,
        derivatives=args.derivatives,
        services=args.services,
        lto=args.lto,
    )
    model = StanModel(model_code=MODEL, **settings)
    first_info = copy.deepcopy(model.build_info)
    reasons = cold_reasons(first_info)
    if args.require_cold and reasons:
        parser.error(
            "Not an uncached build: " + "; ".join(reasons) + ". Use a fresh dedicated Stan tree."
        )
    repeated = StanModel(model_code=MODEL, **settings)
    # A different model using the same build configuration measures reuse of
    # common services/PCH without assuming a cold toolchain or empty disk cache.
    other = StanModel(model_code=MODEL.replace("normal(0, 2)", "normal(0, 3)"), **settings)
    report = {
        "config": {**vars(args), "stan_home": str(root)},
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
            "stan_version": _build.STAN_VERSION,
            "math_version": _build.MATH_VERSION,
            "stan_cache_preexisting": cache_preexisting,
            "source_install_seconds": source_install_seconds,
        },
        "uncached_selected_build": not reasons,
        "cached_build_reasons": reasons,
        "builds": {
            "first": first_info,
            "repeat": repeated.build_info,
            "different_model": other.build_info,
        },
        "seconds": {},
        "density_repeat_seconds": {},
    }
    times = report["seconds"]
    rng = np.random.default_rng(42)
    X = rng.normal(size=(args.observations, args.dimension))
    y = X @ rng.normal(size=args.dimension) + rng.normal(size=args.observations)
    bound = model.bind({"N": args.observations, "K": args.dimension, "X": X, "y": y}, seed=42)
    theta = rng.normal(size=(args.points, args.dimension))
    buf = np.empty(args.dimension)

    # Identical unconstrained positions and flags for all profile comparisons.
    def density_measure(name, function):
        result, samples = repeated_measure(function, args.repeats)
        report["density_repeat_seconds"][name] = samples
        times[name] = statistics.median(samples)
        return result

    full = density_measure(
        "log_prob_full_scalar", lambda: [bound.log_prob(q, propto=False) for q in theta]
    )
    proportional = density_measure(
        "log_prob_proportional_scalar", lambda: [bound.log_prob(q) for q in theta]
    )
    grads = density_measure(
        "density_gradient_scalar", lambda: [bound.log_density_gradient(q) for q in theta]
    )
    into = density_measure(
        "density_gradient_into", lambda: [bound.log_density_gradient(q, out=buf) for q in theta]
    )
    batched = density_measure("log_prob_batch", lambda: bound.log_prob_batch(theta, propto=False))
    lp, g = density_measure(
        "density_gradient_batch", lambda: bound.log_density_gradient_batch(theta)
    )
    np.testing.assert_allclose(full, batched, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(proportional, lp, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(into, lp, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(g, np.stack([r[1] for r in grads]), rtol=1e-10, atol=1e-9)
    direction = np.ones(args.dimension)
    _, hvp = density_measure("hvp", lambda: bound.hessian_vector_product(theta[0], direction))
    # Independent analytical checks on a few deterministic points, outside
    # the timed region. The model is an ordinary Gaussian linear regression.
    for j in range(min(3, len(theta))):
        q = theta[j]
        residual = y - X @ q
        expected_lp = -0.5 * (residual @ residual + q @ q / 4)
        expected_lp -= 0.5 * (args.observations + args.dimension) * np.log(2 * np.pi)
        expected_lp -= args.dimension * np.log(2)
        np.testing.assert_allclose(full[j], expected_lp, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(g[j], X.T @ residual - q / 4, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(hvp, -(X.T @ (X @ direction) + direction / 4), rtol=1e-6, atol=1e-5)
    report["analytical_checks_passed"] = True
    report["hessian_method"] = bound.hessian_method
    data = {"N": args.observations, "K": args.dimension, "X": X, "y": y}
    sample_kw = dict(
        chains=args.chains,
        threads_per_chain=args.threads_per_chain,
        iter_warmup=args.warmup,
        iter_sampling=args.draws,
        seed=42,
    )
    if not args.skip_sampling:
        _, times["first_sampling_including_service_build"] = measure(
            lambda: model.sample(data, **sample_kw)
        )
        report["service_builds"] = copy.deepcopy(model.build_info["service_builds"])
        fit, times["sampling_all_columns"] = measure(lambda: model.sample(data, **sample_kw))
        filtered, times["sampling_filtered_columns"] = measure(
            lambda: model.sample(data, output_vars=["beta"], **sample_kw)
        )
        report["draw_storage_bytes"] = {
            "full": fit.draws().nbytes,
            "filtered": filtered.draws().nbytes,
        }
        report["sampling_diagnostics"] = {
            "divergences": int(fit.method_variables()["divergent__"].sum()),
            "retained_leapfrog_steps": int(fit.method_variables()["n_leapfrog__"].sum()),
        }
        _, times["variable_view_1000_calls"] = measure(lambda: fit.variable("beta"), 1000)
        _, times["legacy_permuted_100_calls"] = measure(
            lambda: fit.extract("beta", permuted=True), 100
        )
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
