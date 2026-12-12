"""Same-host bound-density, curvature and optional CmdStan/PyStan 3 benchmarks.

Use a separate interpreter for PyStan 3 (the distribution names conflict).
Timed external calls include their actual process/HTTP and data-marshalling
costs; they are not comparisons of pure C++ AD kernels. No sampler comparison.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

CODE = """data { int<lower=1> N; int<lower=1> D; matrix[N,D] X; vector[N] y; }
parameters { vector[D] beta; }
model {
  vector[N] residual = y-X*beta;
  target += -0.5*dot_self(residual) - 0.125*dot_self(beta) - 0.05*sum(square(square(beta)));
}
"""
SIZES = {"smoke": [(128, 8, 64)], "standard": [(128, 8, 64), (1024, 32, 64)]}


def make_case(n, d, rows, seed):
    rng = np.random.default_rng(seed)
    data = {"N": n, "D": d, "X": rng.normal(size=(n, d)) / np.sqrt(n), "y": rng.normal(size=n)}
    theta = rng.normal(scale=0.5, size=(rows, d))
    u = rng.normal(size=(rows, d))
    v = rng.normal(size=d)
    return data, theta, u, v


def references(data, theta, u, v):
    """Independent analytical derivatives (no Stan or numerical differentiation)."""
    x, y = np.asarray(data["X"]), np.asarray(data["y"])
    r = y - theta @ x.T
    lp = (
        -0.5 * np.sum(r * r, axis=1)
        - 0.125 * np.sum(theta * theta, axis=1)
        - 0.05 * np.sum(theta**4, axis=1)
    )
    g = r @ x - 0.25 * theta - 0.2 * theta**3
    gram = x.T @ x
    diagonal = 0.25 + 0.6 * theta * theta
    h = -gram[None, :, :] - diagonal[:, :, None] * np.eye(theta.shape[1])[None, :, :]
    hv = -u @ gram - diagonal * u
    third = -1.2 * theta * u * v
    return lp, g, h, hv, third


def check(result, expected):
    if not isinstance(expected, tuple):
        expected = (expected,)
        result = (result,)
    for got, ref in zip(result, expected, strict=True):
        if np.asarray(got).shape != np.asarray(ref).shape:
            raise AssertionError(f"Shape mismatch: {np.shape(got)} != {np.shape(ref)}")
        np.testing.assert_allclose(got, ref, rtol=2e-8, atol=2e-8)


def measure(calls, repeats, seed):
    """Validate warmups and every timed result, interleave case order."""
    samples = {name: [] for name in calls}
    for call, ref in calls.values():
        check(call(), ref)
    rng = random.Random(seed)
    for _ in range(repeats):
        names = list(calls)
        rng.shuffle(names)
        for name in names:
            call, ref = calls[name]
            start = time.perf_counter()
            result = call()
            elapsed = time.perf_counter() - start
            check(result, ref)
            samples[name].append(elapsed)
    return {
        name: {"median_seconds": statistics.median(s), "seconds": s, "equivalence": "passed"}
        for name, s in samples.items()
    }


def json_data(data):
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in data.items()}


def cmdstan_calls(exe, folder, data, theta):
    """CmdStan CLI accepts multiple unconstrained rows via params_r JSON."""
    data_path = folder / "data.json"
    points = folder / "positions.json"
    output = folder / "gradient.csv"
    data_path.write_text(json.dumps(json_data(data)), encoding="utf-8")
    points.write_text(json.dumps({"params_r": theta.tolist()}), encoding="utf-8")

    def evaluate():
        subprocess.run(
            [
                str(exe),
                "log_prob",
                f"unconstrained_params={points}",
                "jacobian=1",
                "data",
                f"file={data_path}",
                "random",
                "seed=42",
                "output",
                f"file={output}",
                "sig_figs=18",
                "num_threads=1",
            ],
            capture_output=True,
            check=True,
            text=True,
            cwd=folder,
        )
        with output.open(encoding="utf-8", newline="") as handle:
            rows = csv.reader(line for line in handle if not line.startswith("#") and line.strip())
            header = next(rows)
            if header != ["lp__", *[f"g_beta.{i + 1}" for i in range(theta.shape[1])]]:
                raise RuntimeError(f"Unexpected CmdStan gradient columns: {header}")
            result = np.array(list(rows), dtype=float)
        return result[:, 0], result[:, 1:]

    return evaluate


def _upstream_calls(model, positions):
    def gradients():
        return np.array([model.grad_log_prob(p) for p in positions], dtype=float)

    def both():
        return np.array([model.log_prob(p, adjust_transform=True) for p in positions]), gradients()

    return gradients, both


def _run_pystan3_worker(python, request, response):
    # A venv's Python executable can be a symlink to the base interpreter.
    # Make the path absolute without resolving that symlink, so Python finds
    # the venv's pyvenv.cfg. Isolated mode excludes inherited Python paths.
    subprocess.run(
        [
            os.path.abspath(python),
            "-I",
            str(Path(__file__).resolve()),
            "--worker-input",
            str(request),
            "--worker-output",
            str(response),
        ],
        cwd=request.parent,
        check=True,
    )


def _pystan3_worker(request, response):
    """Run only in the external PyStan 3 environment; never import local pystan."""
    import httpstan
    import stan

    config = json.loads(Path(request).read_text(encoding="utf-8"))
    code = config["code"]
    repeats = config["repeats"]
    report = {
        "pystan": importlib.metadata.version("pystan"),
        "httpstan": httpstan.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cases": [],
    }
    if not report["pystan"].startswith("3."):
        raise RuntimeError("Expected upstream PyStan 3 in a separate interpreter")
    for case in config["cases"]:
        data = case["data"]
        theta = np.asarray(case["theta"])
        u = np.asarray(case["u"])
        v = np.asarray(case["v"])
        lp, g, *_ = references(data, theta, u, v)
        start = time.perf_counter()
        model = stan.build(code, data=data, random_seed=42)
        build = time.perf_counter() - start
        positions = theta.tolist()

        gradients, both = _upstream_calls(model, positions)

        timings = measure(
            {"gradient_individual": (gradients, g), "density_gradient_individual": (both, (lp, g))},
            repeats,
            config["seed"],
        )
        report["cases"].append(
            {
                "N": data["N"],
                "D": data["D"],
                "rows": len(theta),
                "build_seconds": build,
                "timings": timings,
            }
        )
    Path(response).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def _local_calls(serial, parallel, curv, curv_parallel, theta, u, v, expected):
    lp, g, h, hv, t = expected

    def individual():
        return tuple(
            np.stack(a) for a in zip(*(serial.log_density_gradient(p) for p in theta), strict=True)
        )

    def first_gradients():
        return serial.log_density_gradient_batch(theta)[1]

    def individual_gradient_only():
        return np.array([serial.log_density_gradient(p)[1] for p in theta])

    calls = {
        "density_individual": (lambda: np.array([serial.log_prob(p) for p in theta]), lp),
        "density_batch": (lambda: serial.log_prob_batch(theta), lp),
        "gradient_individual": (individual_gradient_only, g),
        "gradient_batch": (first_gradients, g),
        "density_gradient_individual": (individual, (lp, g)),
        "density_gradient_batch": (lambda: serial.log_density_gradient_batch(theta), (lp, g)),
        "density_gradient_parallel": (
            lambda: parallel.log_density_gradient_batch(theta),
            (lp, g),
        ),
        "third_build_density_gradient": (
            lambda: curv.log_density_gradient_batch(theta),
            (lp, g),
        ),
        "hessian_batch": (lambda: curv.log_density_hessian_batch(theta), (lp, g, h)),
        "hvp_batch": (lambda: curv.hessian_vector_product_batch(theta, u), (lp, hv)),
        "hvp_parallel": (
            lambda: curv_parallel.hessian_vector_product_batch(theta, u),
            (lp, hv),
        ),
        "third_batch": (lambda: curv.third_product_batch(theta, u, v), (lp, g, t)),
        "third_parallel": (lambda: curv_parallel.third_product_batch(theta, u, v), (lp, g, t)),
    }
    return calls


def run(
    workspace,
    *,
    profile="standard",
    repeats=5,
    workers=4,
    seed=42,
    cmdstan_home=None,
    cmdstan_exe=None,
    pystan3_python=None,
):
    import pystan.compatibility as pystan

    if min(repeats, workers) < 1:
        raise ValueError("repeats and workers must be positive")
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    # Use the same source, optimization level and pinned Stan version for local
    # first/third-order builds. The external engines report their own versions.
    start = time.perf_counter()
    model = pystan.StanModel(
        model_code=CODE,
        derivatives="first",
        services="lazy",
        build_profile="fast-build",
        build_jobs=1,
    )
    first_build = time.perf_counter() - start
    start = time.perf_counter()
    third = pystan.StanModel(
        model_code=CODE,
        derivatives="third",
        services="lazy",
        build_profile="fast-build",
        build_jobs=1,
    )
    third_build = time.perf_counter() - start
    report = {
        "schema": 1,
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "pystan": pystan.__version__,
        "stan": pystan.STAN_VERSION,
        "stan_math": pystan.MATH_VERSION,
        "code_sha256": hashlib.sha256(CODE.encode()).hexdigest(),
        "profile": profile,
        "repeats": repeats,
        "workers": workers,
        "seed": seed,
        "cpu_count": os.cpu_count(),
        "builds": {
            "first_seconds": first_build,
            "third_seconds": third_build,
            "first_info": model.build_info,
            "third_info": third.build_info,
        },
        "cases": [],
        "external": {
            "cmdstan": {"status": "not requested"},
            "pystan3": {"status": "not requested"},
        },
    }
    if cmdstan_home and cmdstan_exe:
        raise ValueError("Choose cmdstan_home or cmdstan_exe, not both")
    if cmdstan_home:
        import cmdstanpy

        cmdstanpy.set_cmdstan_path(str(Path(cmdstan_home).resolve()))
        path = workspace / "model.stan"
        path.write_text(CODE, encoding="utf-8")
        start = time.perf_counter()
        compiled = cmdstanpy.CmdStanModel(
            stan_file=str(path), cpp_options={"STAN_THREADS": "true", "O": "1"}
        )
        cmdstan_exe = compiled.exe_file
        report["external"]["cmdstan"]["build_seconds"] = time.perf_counter() - start
    if cmdstan_exe:
        exe = Path(cmdstan_exe).resolve()
        info = subprocess.run([str(exe), "info"], capture_output=True, text=True, check=True).stdout
        report["external"]["cmdstan"].update(status="executed", version_info=info, exe=str(exe))
    cases = []
    for i, (n, d, rows) in enumerate(SIZES[profile]):
        data, theta, u, v = make_case(n, d, rows, seed + i)
        lp, g, h, hv, t = references(data, theta, u, v)
        serial = model.bind(data, seed=seed)
        parallel = model.bind(data, seed=seed, batch_workers=workers)
        curv = third.bind(data, seed=seed)
        curv_parallel = third.bind(data, seed=seed, batch_workers=workers)

        calls = _local_calls(serial, parallel, curv, curv_parallel, theta, u, v, (lp, g, h, hv, t))
        if cmdstan_exe:
            folder = workspace / f"cmdstan-{i}"
            folder.mkdir(exist_ok=True)
            calls["cmdstan_density_gradient_cli"] = (
                cmdstan_calls(exe, folder, data, theta),
                (lp, g),
            )
        timings = measure(calls, repeats, seed + i)
        report["cases"].append({"N": n, "D": d, "rows": rows, "timings": timings})
        cases.append(
            {"data": json_data(data), "theta": theta.tolist(), "u": u.tolist(), "v": v.tolist()}
        )
    if pystan3_python:
        # No local package path or inherited PYTHONPATH may shadow the external wheel.
        with tempfile.TemporaryDirectory(prefix="pystan3-", dir=workspace) as temp:
            folder = Path(temp)
            request = folder / "request.json"
            response = folder / "response.json"
            request.write_text(
                json.dumps({"code": CODE, "cases": cases, "seed": seed, "repeats": repeats}),
                encoding="utf-8",
            )
            _run_pystan3_worker(pystan3_python, request, response)
            report["external"]["pystan3"] = {
                "status": "executed",
                **json.loads(response.read_text(encoding="utf-8")),
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=SIZES, default="standard")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workspace", type=Path, default=Path("bound-benchmark"))
    parser.add_argument("--output", type=Path, default=Path("bound-density.json"))
    parser.add_argument("--cmdstan-home", type=Path)
    parser.add_argument("--cmdstan-exe", type=Path)
    parser.add_argument("--pystan3-python", type=Path)
    parser.add_argument("--worker-input", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_input:
        _pystan3_worker(args.worker_input, args.worker_output)
        return
    report = run(
        args.workspace,
        profile=args.profile,
        repeats=args.repeats,
        workers=args.workers,
        seed=args.seed,
        cmdstan_home=args.cmdstan_home,
        cmdstan_exe=args.cmdstan_exe,
        pystan3_python=args.pystan3_python,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
