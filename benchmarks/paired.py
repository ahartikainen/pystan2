"""Compare Stan build and inference configurations sequentially on one host.

Every build profile gets a fresh source copy. Timed density repetitions are
interleaved across profiles using identical inputs. No cache is deleted.
"""

import argparse
import copy
import json
import math
import os
import platform
import random
import shutil
import statistics
import time
from pathlib import Path

import numpy as np

from pystan import _build
from pystan.compatibility import StanModel

from .inference import cold_reasons, measure

SIZES = {"small": (1000, 10), "medium": (10000, 50), "large": (100000, 200)}
BASE = dict(
    services="nuts", cpu_target="portable", build_profile="default", lto=False, derivatives="first"
)
PROFILES = {
    "services": {"nuts": {}, "eager": {"services": "all"}, "lazy": {"services": "lazy"}},
    "simd": {"portable": {}, "native": {"cpu_target": "native"}},
    "lto": {
        "native": {"cpu_target": "native"},
        "native-lto": {"cpu_target": "native", "lto": True},
    },
    "profile": {
        "native": {"cpu_target": "native"},
        "fast-runtime": {"cpu_target": "native", "build_profile": "fast-runtime"},
    },
    "derivatives": {
        "first": {"cpu_target": "native"},
        "second": {"cpu_target": "native", "derivatives": "second"},
    },
    "jobs": {"jobs-2": {"build_jobs": 2}, "jobs-auto": {"build_jobs": "auto"}},
    "threading": {"threaded": {"cpu_target": "native"}},
    "batch": {"native": {"cpu_target": "native"}},
    "curvature": {
        "original": {"cpu_target": "native", "derivatives": "second"},
        "compressed": {"cpu_target": "native", "derivatives": "second"},
        "analytic": {"cpu_target": "native", "derivatives": "second"},
    },
}
WORKLOADS = {
    "scalar": "for (n in 1:N) y[n] ~ normal(dot_product(X[n], beta), 1);",
    "vector": "vector[N] mu; for (n in 1:N) mu[n] = dot_product(X[n], beta); y ~ normal(mu, 1);",
    "matrix": "y ~ normal(X * beta, 1);",
    "nonlinear": "y ~ normal(X * beta, 1);",
    "threaded": "target += reduce_sum(partial_sum, y, grainsize, X, beta);",
}


def model_code(workload, *, compressed=False, analytic=False):
    """Use the same target with different Stan operations and data reductions.

    Compression is an explicit model-level rewrite for fixed-scale Gaussian
    regression, not an automatic transformation of arbitrary Stan models.
    """
    if compressed and analytic:
        raise ValueError("Select one likelihood implementation")
    if analytic:
        if workload not in {"matrix", "nonlinear"}:
            raise ValueError("Analytic kernel requires the matrix or nonlinear workload")
        penalty = (
            "target += -0.05 * sum(beta .* beta .* beta .* beta);"
            if workload == "nonlinear"
            else ""
        )
        return f"""
functions {{ real gaussian_unit_loglik(vector beta, data matrix X, data vector y); }}
data {{ int<lower=1> N; int<lower=1> K; matrix[N,K] X; vector[N] y; }}
parameters {{ vector[K] beta; }}
model {{
  target += gaussian_unit_loglik(beta, X, y);
  beta ~ normal(0, 2);
  {penalty}
}}
"""
    if compressed:
        if workload not in {"matrix", "nonlinear"}:
            raise ValueError("QR compression requires the matrix or nonlinear workload")
        penalty = (
            "target += -0.05 * sum(beta .* beta .* beta .* beta);"
            if workload == "nonlinear"
            else ""
        )
        return f"""
data {{ int<lower=1> N; int<lower=1, upper=N> K; matrix[N,K] X; vector[N] y; }}
transformed data {{
  matrix[K,K] R;
  vector[K] z;
  real residual_ss;
  {{
    matrix[N,K] Q;
    (Q, R) = qr_thin(X);
    z = Q' * y;
    residual_ss = dot_self(y - Q * z);
  }}
}}
parameters {{ vector[K] beta; }}
model {{
  target += normal_lpdf(z | R * beta, 1);
  target += -0.5 * (residual_ss + (N - K) * log(2 * pi()));
  beta ~ normal(0, 2);
  {penalty}
}}
"""
    header = ""
    y_type = "vector[N] y;"
    if workload == "threaded":
        y_type = "array[N] real y; int<lower=1> grainsize;"
        header = """
functions {
  real partial_sum(array[] real ys, int start, int end, matrix X, vector beta) {
    return normal_lpdf(to_vector(ys) | block(X, start, 1, size(ys), cols(X)) * beta, 1);
  }
}
"""
    penalty = (
        "  target += -0.05 * sum(beta .* beta .* beta .* beta);\n"
        if workload == "nonlinear"
        else ""
    )
    return (
        header
        + f"""
data {{ int<lower=1> N; int<lower=1> K; matrix[N,K] X; {y_type} }}
parameters {{ vector[K] beta; }}
model {{
  {WORKLOADS[workload]}
  beta ~ normal(0, 2);
{penalty}}}
"""
    )


def curvature_model_options(workload, variant):
    """Explicit alternative Stan source and optional native analytic kernel."""
    if variant not in {"original", "compressed", "analytic"}:
        raise ValueError("Unknown curvature model variant")
    options = {
        "model_code": model_code(
            workload, compressed=variant == "compressed", analytic=variant == "analytic"
        )
    }
    if variant == "analytic":
        options["user_header"] = Path(__file__).with_name("gaussian_curvature.hpp")
    return options


def make_data(observations, dimension, points, workload):
    """Generate identical data and parameter vectors for every configuration."""
    rng = np.random.default_rng(42)
    # Scale curvature with N to make larger cases computationally demanding
    # without confounding the comparison with a different posterior scale.
    X = rng.normal(size=(observations, dimension)) / math.sqrt(observations)
    y = X @ rng.normal(size=dimension) + rng.normal(size=observations)
    data = dict(N=observations, K=dimension, X=X, y=y)
    if workload == "threaded":
        data["grainsize"] = max(1, observations // 32)
    return data, rng.normal(size=(points, dimension)), rng.normal(size=dimension)


def check_density(bound, data, theta, direction, *, curvature, nonlinear=False):
    """Compare against analytic density, gradient and optionally curvature."""
    X, y = data["X"], data["y"]
    q = theta[: min(3, len(theta))]
    residual = y[:, None] - X @ q.T
    lp = -0.5 * (np.sum(residual**2, axis=0) + np.sum(q**2, axis=1) / 4)
    lp -= 0.5 * (len(y) + X.shape[1]) * np.log(2 * np.pi) + X.shape[1] * np.log(2)
    grad = (X.T @ residual).T - q / 4
    if nonlinear:
        lp -= 0.05 * np.sum(q**4, axis=1)
        grad -= 0.2 * q**3
    full = bound.log_prob_batch(q, propto=False)
    batch_lp, batch_grad = bound.log_density_gradient_batch(q, propto=False)
    np.testing.assert_allclose(full, lp, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(batch_lp, lp, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(batch_grad, grad, rtol=1e-10, atol=1e-8)
    prop = np.array([bound.log_prob(p) for p in q])
    # Explicit density calls in user functions (e.g. reduce_sum) can retain
    # constants even in proportional mode. Compare differences, not offsets.
    np.testing.assert_allclose(prop - prop[0], lp - lp[0], rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(
        [bound.log_prob(p, propto=False) for p in q], lp, rtol=1e-10, atol=1e-8
    )
    buf = np.empty(X.shape[1])
    for i, p in enumerate(q):
        scalar_lp, scalar_grad = bound.log_density_gradient(p, propto=False)
        np.testing.assert_allclose(scalar_lp, lp[i], rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(scalar_grad, grad[i], rtol=1e-10, atol=1e-8)
        into_lp = bound.log_density_gradient(p, propto=False, out=buf)
        np.testing.assert_allclose(into_lp, lp[i], rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(buf, grad[i], rtol=1e-10, atol=1e-8)
    if curvature:
        hess = expected_hessian(data, q[0], nonlinear=nonlinear)
        methods = ["numerical"] + (["autodiff"] if bound.hessian_method == "autodiff" else [])
        for method in methods:
            _, hv = bound.hessian_vector_product(q[0], direction, method=method)
            np.testing.assert_allclose(hv, hess @ direction, rtol=1e-6, atol=1e-5)
            if X.shape[1] <= 50:
                _, _, hh = bound.log_density_hessian(q[0], method=method)
                np.testing.assert_allclose(hh, hess, rtol=1e-6, atol=1e-5)


def expected_hessian(data, theta, *, nonlinear=False):
    """Analytic curvature for the Gaussian model with optional quartic penalty."""
    X = data["X"]
    result = -(X.T @ X + np.eye(X.shape[1]) / 4)
    if nonlinear:
        result -= np.diag(0.6 * theta**2)
    return result


def check_curvature(bound, data, theta, directions, *, nonlinear=False):
    """Check all new curvature APIs at several positions; record observed errors.

    These comparisons use analytical Hessians, not agreement between two
    implementations of the same AD method. Error indicators are empirical,
    not formal bounds or guarantees for other models.
    """
    indices = list(range(min(4, theta.shape[1])))[::-1]
    report = {}
    for method in ("numerical", "autodiff"):
        atol = 1e-8 if method == "autodiff" else 1e-5
        errors = {"hvp": 0.0, "full_hessian": 0.0, "diagonal": 0.0, "block": 0.0, "columns": 0.0}

        def check(name, observed, expected, *, atol=atol, errors=errors):
            np.testing.assert_allclose(observed, expected, rtol=atol, atol=atol)
            errors[name] = max(errors[name], float(np.max(np.abs(observed - expected))))

        for q in theta[:2]:
            H = expected_hessian(data, q, nonlinear=nonlinear)
            lp, hv = bound.hessian_vector_products(q, directions, method=method, propto=False)
            np.testing.assert_allclose(lp, bound.log_prob(q, propto=False), rtol=1e-10, atol=1e-8)
            check("hvp", hv, directions @ H.T)
            check("diagonal", bound.hessian_diagonal(q, method=method), np.diag(H))
            check(
                "block", bound.hessian_block(q, indices, method=method), H[np.ix_(indices, indices)]
            )
            check("columns", bound.hessian_columns(q, indices, method=method), H[:, indices])
            if theta.shape[1] <= 50:
                value, grad, dense = bound.log_density_hessian(q, method=method, propto=False)
                lp0, grad0 = bound.log_density_gradient(q, propto=False)
                np.testing.assert_allclose(value, lp0, rtol=1e-10, atol=1e-8)
                np.testing.assert_allclose(grad, grad0, rtol=1e-10, atol=1e-8)
                check("full_hessian", dense, H)
            else:
                errors["full_hessian"] = None
        report[method] = errors
    return report


def curvature_directions(theta, direction):
    """Fixed directions, including zeros and different magnitudes."""
    return np.vstack([direction, np.zeros_like(direction), -direction, direction * 1e-3, theta[:4]])


def curvature_operations(bounds, theta, direction):
    """Compare exact, numerical, batched and parallel derivative paths."""
    groups = {
        name: {}
        for name in (
            "log_prob",
            "gradient",
            "hvp",
            "hvp_batch",
            "full_hessian",
            "diagonal",
            "block",
            "columns",
        )
    }
    q = theta[0]
    directions = curvature_directions(theta, direction)
    indices = list(range(min(8, len(q))))
    for name, bound in bounds.items():
        if bound.batch_workers == 1:
            groups["log_prob"][name] = (lambda b=bound: b.log_prob(q, propto=False), 1)
            groups["gradient"][name] = (lambda b=bound: b.log_density_gradient(q), 1)
        for method in ("autodiff", "numerical"):
            label = f"{name}/{method}"
            if bound.batch_workers == 1:
                groups["hvp"][label] = (
                    lambda b=bound, m=method: b.hessian_vector_product(q, direction, method=m),
                    1,
                )
                groups["hvp_batch"][f"{label}/scalar-loop"] = (
                    lambda b=bound, m=method: [
                        b.hessian_vector_product(q, v, method=m) for v in directions
                    ],
                    len(directions),
                )
            groups["hvp_batch"][label] = (
                lambda b=bound, m=method: b.hessian_vector_products(q, directions, method=m),
                len(directions),
            )
            if len(q) <= 50 and (method == "autodiff" or bound.batch_workers == 1):
                groups["full_hessian"][label] = (
                    lambda b=bound, m=method: b.log_density_hessian(q, method=m),
                    1,
                )
            groups["diagonal"][label] = (
                lambda b=bound, m=method: b.hessian_diagonal(q, method=m),
                1,
            )
            groups["block"][label] = (
                lambda b=bound, m=method: b.hessian_block(q, indices, method=m),
                1,
            )
            groups["columns"][label] = (
                lambda b=bound, m=method: b.hessian_columns(q, indices, method=m),
                1,
            )
    return {name: operations for name, operations in groups.items() if operations}


def timed_operation(function, units, minimum):
    """Repeat in blocks until the measured interval reaches the time floor."""
    start = time.perf_counter()
    count, block = 0, 1
    while True:
        for _ in range(block):
            function()
        count += block
        elapsed = time.perf_counter() - start
        if elapsed >= minimum:
            return dict(
                seconds=elapsed,
                calls=count,
                evaluations=count * units,
                per_second=count * units / elapsed,
            )
        block = max(1, min(10000, math.ceil((minimum - elapsed) * count / max(elapsed, 1e-9))))


def paired_timing(operations, repeats, minimum, rng):
    """Warm all variants, then interleave their timed repetitions."""
    names = list(operations)
    result = {name: [] for name in names}
    for fn, _ in operations.values():
        fn()
    order = []
    for _ in range(repeats):
        rng.shuffle(names)
        order.append(names.copy())
        for name in names:
            fn, units = operations[name]
            result[name].append(timed_operation(fn, units, minimum))
    baseline = next(iter(operations))
    return {
        "reference": baseline,
        "order": order,
        "measurements": result,
        "median_per_second": {
            name: statistics.median(x["per_second"] for x in rows) for name, rows in result.items()
        },
        "median_paired_speedup": {
            name: statistics.median(
                x["per_second"] / y["per_second"]
                for x, y in zip(rows, result[baseline], strict=True)
            )
            for name, rows in result.items()
        },
    }


def density_operations(bounds, theta, direction, curvature):
    """Construct groups of equivalent operations, using the same fixed inputs."""
    groups = {
        name: {}
        for name in (
            "log_prob_full_scalar",
            "log_prob_proportional_scalar",
            "gradient_scalar",
            "gradient_into",
            "log_prob_batch",
            "gradient_batch",
        )
    }
    for name, bound in bounds.items():
        buf = np.empty(theta.shape[1])
        functions = (
            lambda b=bound: [b.log_prob(q, propto=False) for q in theta],
            lambda b=bound: [b.log_prob(q) for q in theta],
            lambda b=bound: [b.log_density_gradient(q) for q in theta],
            lambda b=bound, out=buf: [b.log_density_gradient(q, out=out) for q in theta],
            lambda b=bound: b.log_prob_batch(theta, propto=False),
            lambda b=bound: b.log_density_gradient_batch(theta),
        )
        for group, fn in zip(groups.values(), functions, strict=True):
            group[name] = (fn, len(theta))
    if curvature:
        hvps, hessians = {}, {}
        for name, bound in bounds.items():
            for method in ("numerical", "autodiff"):
                if method == "autodiff" and bound.hessian_method != "autodiff":
                    continue
                label = f"{name}/{method}"
                hvps[label] = (
                    lambda b=bound, m=method: b.hessian_vector_product(
                        theta[0], direction, method=m
                    ),
                    1,
                )
                if theta.shape[1] <= 50:
                    hessians[label] = (
                        lambda b=bound, m=method: b.log_density_hessian(theta[0], method=m),
                        1,
                    )
        groups["hvp"] = hvps
        if hessians:
            groups["full_hessian"] = hessians
    return groups


def sample_pair(models, data, args, rng):
    """Interleave complete runs at fixed seeds; report diagnostics separately."""
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    chains = (
        args.chains if args.chains is not None else (1 if args.comparison == "threading" else 2)
    )
    parallel = min(chains, cpus)
    if args.comparison == "threading":
        model = next(iter(models.values()))
        variants = {f"threads-{t}": (model, t) for t in args.thread_counts if t * parallel <= cpus}
        if not variants:
            raise ValueError("No requested thread count fits the available CPU budget")
    else:
        variants = {name: (model, 1) for name, model in models.items()}
    result = {name: [] for name in variants}
    first = {}

    def run(name, seed):
        model, threads = variants[name]
        return measure(
            lambda: model.sample(
                data,
                chains=chains,
                parallel_chains=parallel,
                threads_per_chain=threads,
                iter_warmup=args.warmup,
                iter_sampling=args.draws,
                seed=seed,
                progress=False,
            )
        )

    names = list(variants)
    for name in names:
        _, elapsed = run(name, 42)
        first[name] = {
            "seconds": elapsed,
            "service_builds": copy.deepcopy(variants[name][0].build_info["service_builds"]),
        }
    order = []
    for i in range(args.sampling_repeats):
        rng.shuffle(names)
        order.append(names.copy())
        for name in names:
            fit, elapsed = run(name, 100 + i)
            diagnostics = fit.method_variables()
            if not np.isfinite(fit.draws()).all():
                raise AssertionError(f"Non-finite sampling output: {name}")
            result[name].append(
                {
                    "seconds": elapsed,
                    "seed": 100 + i,
                    "divergences": int(diagnostics["divergent__"].sum()),
                    "retained_leapfrog_steps": int(diagnostics["n_leapfrog__"].sum()),
                }
            )
    baseline = next(iter(variants))
    return {
        "reference": baseline,
        "chains": chains,
        "parallel_chains": parallel,
        "threads_per_chain": {name: item[1] for name, item in variants.items()},
        "first_including_service_build": first,
        "order": order,
        "measurements": result,
        "median_seconds": {
            name: statistics.median(x["seconds"] for x in rows) for name, rows in result.items()
        },
        "median_paired_speedup": {
            name: statistics.median(
                y["seconds"] / x["seconds"] for x, y in zip(rows, result[baseline], strict=True)
            )
            for name, rows in result.items()
        },
    }


def run(args):
    """Build independent configurations and checkpoint each completed case."""
    workspace = args.workspace.resolve()
    _build._check_path(workspace)
    workspace.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "config": vars(args),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "processor_identifier": os.environ.get("PROCESSOR_IDENTIFIER"),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "process_cpu_count": getattr(os, "process_cpu_count", os.cpu_count)(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "stan": _build.STAN_VERSION,
            "math": _build.MATH_VERSION,
            "optimization_environment": os.environ.get("PYSTAN_OPT_LEVEL", "3"),
            "compiler": os.environ.get("PYSTAN_CXX"),
            "windows_profile": os.environ.get("PYSTAN_WINDOWS_PROFILE"),
        },
        "builds": {},
        "cases": {},
    }

    def checkpoint():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    checkpoint()
    rng = random.Random(args.seed)
    try:
        if args.stan_source is not None:
            source = _build._source_check(args.stan_source.resolve())
            if source == workspace or source in workspace.parents:
                raise ValueError("Benchmark workspace must be outside the supplied source tree")
            if (source / _build._CACHE).exists():
                raise ValueError("--stan-source must be a pristine source-only Stan tree")
            report["source_install_seconds"] = None
            report["source_origin"] = "supplied; upstream artifact state not independently verified"
        else:
            source, elapsed = measure(
                lambda: _build.install_stan(workspace / "source", prepare=False)
            )
            report["source_install_seconds"] = elapsed
            report["source_origin"] = "fresh pinned upstream source archives"
        settings = {
            name: {**BASE, "build_jobs": args.jobs, **override, "stan_home": workspace / name}
            for name, override in PROFILES[args.comparison].items()
        }
        for name, options in settings.items():
            _, seconds = measure(lambda path=options["stan_home"]: shutil.copytree(source, path))
            report.setdefault("source_copy_seconds", {})[name] = seconds
        report["profiles"] = settings
        for workload in args.workloads:
            report["builds"][workload] = builds = {}
            models = {}
            build_order = list(settings)
            rng.shuffle(build_order)
            report.setdefault("build_order", {})[workload] = build_order
            for name in build_order:
                source_options = (
                    curvature_model_options(workload, name)
                    if args.comparison == "curvature"
                    else {"model_code": model_code(workload)}
                )
                model = StanModel(**source_options, **settings[name])
                first = copy.deepcopy(model.build_info)
                reasons = cold_reasons(first)
                if workload == args.workloads[0] and reasons:
                    raise RuntimeError(f"Not a cold selected build ({name}): {reasons}")
                again = StanModel(**source_options, **settings[name])
                if not again.build_info["model_cache_hit"]:
                    raise AssertionError("Identical model did not use its cache")
                builds[name] = {
                    "first": first,
                    "repeat": again.build_info,
                    "uncached_selected_build": not reasons,
                    "cached_build_reasons": reasons,
                }
                models[name] = model
                checkpoint()
            models = {name: models[name] for name in settings}  # fixed baseline order
            for size in args.sizes:
                n, d = SIZES[size]
                data, theta, direction = make_data(n, d, args.points, workload)
                bounds, binding = {}, {}
                curvature = args.comparison in {"derivatives", "curvature"}
                curvature_errors = {}
                if args.comparison == "curvature":
                    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
                    bind_settings = {
                        f"{name}/workers-{t}": (model, t)
                        for name, model in models.items()
                        for t in sorted(args.thread_counts)
                        if t <= cpus
                    }
                elif args.comparison == "batch":
                    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
                    shared = next(iter(models.values()))
                    bind_settings = {
                        f"workers-{t}": (shared, t) for t in args.thread_counts if t <= cpus
                    }
                    if not bind_settings:
                        raise ValueError(
                            "No requested batch worker count fits the available CPU budget"
                        )
                else:
                    bind_settings = {name: (model, 1) for name, model in models.items()}
                for name, (model, workers) in bind_settings.items():
                    kwargs = (
                        {"batch_workers": workers}
                        if args.comparison in {"batch", "curvature"}
                        else {}
                    )
                    bounds[name], binding[name] = measure(
                        lambda m=model, dataset=data, kw=kwargs: m.bind(dataset, seed=42, **kw)
                    )
                    check_density(
                        bounds[name],
                        data,
                        theta,
                        direction,
                        curvature=curvature,
                        nonlinear=workload == "nonlinear",
                    )
                    if args.comparison == "curvature":
                        curvature_errors[name] = check_curvature(
                            bounds[name],
                            data,
                            theta,
                            curvature_directions(theta, direction),
                            nonlinear=workload == "nonlinear",
                        )
                case = {
                    "observations": n,
                    "dimension": d,
                    "points": args.points,
                    "batch_workers": {
                        name: workers for name, (_, workers) in bind_settings.items()
                    },
                    "binding_seconds": binding,
                    "analytical_checks_passed": True,
                    "density": {},
                }
                if args.comparison == "curvature":
                    case["curvature_max_abs_error"] = curvature_errors
                report["cases"][f"{workload}/{size}"] = case
                checkpoint()
                if args.comparison != "threading":
                    groups = (
                        curvature_operations(bounds, theta, direction)
                        if args.comparison == "curvature"
                        else density_operations(bounds, theta, direction, curvature)
                    )
                    for metric, operations in groups.items():
                        if args.comparison == "batch" and metric not in {
                            "log_prob_batch",
                            "gradient_batch",
                        }:
                            continue
                        case["density"][metric] = paired_timing(
                            operations, args.repeats, args.min_seconds, rng
                        )
                        checkpoint()
                    del operations, groups
                # Drop large data-bound native models before sampling recreates them.
                del bounds
                if not args.skip_sampling and args.comparison != "batch":
                    case["sampling"] = sample_pair(models, data, args, rng)
                checkpoint()
                del data, theta, direction
        report["status"] = "complete"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        checkpoint()
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=os.environ.get("PYSTAN_BENCH_HOME"))
    parser.add_argument(
        "--stan-source", type=Path, help="Optional pristine source-only tree; never modified"
    )
    parser.add_argument("--comparison", choices=PROFILES, required=True)
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS)
    parser.add_argument("--sizes", nargs="+", choices=SIZES)
    parser.add_argument("--jobs", default="auto")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--min-seconds", type=float, default=1.0)
    parser.add_argument(
        "--points", type=int, help="Points per batch (default: 32, or 256 for batch comparison)"
    )
    parser.add_argument("--chains", type=int)
    parser.add_argument("--thread-counts", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--draws", type=int, default=150)
    parser.add_argument("--sampling-repeats", type=int, default=3)
    parser.add_argument("--skip-sampling", action="store_true")
    parser.add_argument(
        "--seed", type=int, default=42, help="Controls benchmark ordering, not model data"
    )
    parser.add_argument("--output", type=Path, default=Path("paired-benchmark.json"))
    args = parser.parse_args(argv)
    if args.workspace is None:
        parser.error("--workspace (or PYSTAN_BENCH_HOME) must name a new directory")
    if args.workloads is None:
        args.workloads = (
            ["threaded"]
            if args.comparison == "threading"
            else ["matrix", "nonlinear"]
            if args.comparison == "curvature"
            else ["matrix"]
            if args.comparison in {"services", "jobs", "derivatives", "batch"}
            else ["scalar", "vector", "matrix"]
        )
    if args.sizes is None:
        args.sizes = ["small"] if args.comparison in {"services", "jobs"} else ["small", "medium"]
    if args.points is None:
        args.points = 256 if args.comparison == "batch" else 32
    if args.jobs != "auto":
        try:
            args.jobs = int(args.jobs)
        except ValueError:
            parser.error("--jobs must be auto or a positive integer")
    if (
        (args.jobs != "auto" and args.jobs < 1)
        or any(
            getattr(args, name) < 1 for name in ("points", "repeats", "draws", "sampling_repeats")
        )
        or args.warmup < 0
        or not math.isfinite(args.min_seconds)
        or args.min_seconds <= 0
        or (args.chains is not None and args.chains < 1)
        or any(t < 1 for t in args.thread_counts)
    ):
        parser.error("Invalid benchmark sizes, duration or job/thread counts")
    for values in (args.workloads, args.sizes, args.thread_counts):
        if len(set(values)) != len(values):
            parser.error("Duplicate workloads, sizes or thread counts")
    if args.comparison == "curvature" and (
        not set(args.workloads) <= {"matrix", "nonlinear"} or 1 not in args.thread_counts
    ):
        parser.error(
            "Curvature comparison requires matrix/nonlinear workloads and a one-worker baseline"
        )
    if args.comparison in {"batch", "derivatives"} and "threaded" in args.workloads:
        parser.error("The batch and derivative comparison uses non-threaded models")
    if args.comparison == "threading" and (args.workloads != ["threaded"] or args.skip_sampling):
        parser.error("Threading comparison requires the threaded workload and sampling")
    return args


def main():
    args = parse_args()
    run(args)
    print(f"Completed {args.comparison}: {args.output}")


if __name__ == "__main__":
    main()
