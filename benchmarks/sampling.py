"""Paired same-host sampling comparisons using unchanged Stan model code."""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from pystan import _build
from pystan.compatibility import StanModel

MODEL = """
data { int<lower=2> K; int<lower=1> N; cholesky_factor_cov[K] L; }
parameters { vector[K] beta; }
model { beta ~ multi_normal_cholesky(rep_vector(0.0, K), L); }
generated quantities {
  vector[N] prediction;
  for (n in 1:N) {
    real x = beta[1] + n * 0.0001;
    for (k in 1:K) x += sin(beta[k] * n * 0.001);
    prediction[n] = x;
  }
}
"""


def diagnostics(fit, elapsed):
    """Record sampling quality and cost; ESS requires optional analysis extras."""
    columns = fit.column_names
    result = {
        "wall_seconds": elapsed,
        "native_profile": fit.sampling_profile,
        "initialization": fit.initialization_info,
        "divergences": int(fit.draws()[:, :, columns.index("divergent__")].sum()),
        "leapfrog_steps": int(fit.draws()[:, :, columns.index("n_leapfrog__")].sum()),
        "draw_bytes": fit.draws().nbytes,
    }
    try:
        import arviz as az
    except ImportError:
        result["diagnostic_status"] = "Install optional analysis extra for ESS and R-hat"
        return result
    tree = fit.to_datatree()
    for key, calculate in {
        "bulk_ess": lambda: az.ess(tree, var_names=["beta"], method="bulk"),
        "tail_ess": lambda: az.ess(tree, var_names=["beta"], method="tail"),
        "rhat": lambda: az.rhat(tree, var_names=["beta"]),
    }.items():
        values = np.asarray(calculate()["beta"].values)
        result[key] = float(np.max(values) if key == "rhat" else np.min(values))
        if key != "rhat":
            result[key + "_per_second"] = result[key] / elapsed
    return result


def run(args):
    """Measure repeated inference, recording deferred compile costs separately."""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running",
        "settings": vars(args),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "processor_identifier": os.getenv("PROCESSOR_IDENTIFIER"),
            "github_sha": os.getenv("GITHUB_SHA"),
            "stan": _build.STAN_VERSION,
        },
        "runs": [],
    }

    def checkpoint():
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    checkpoint()
    try:
        home = args.stan_home
        if home is None:
            base = Path(os.environ.get("PYSTAN_BENCH_HOME", ".sampling-bench"))
            home = _build.install_stan(base / "sampling", prepare=False)
        model = StanModel(model_code=MODEL, stan_home=home)
        report["build"] = model.build_info
        matrix = 0.95 ** np.abs(np.arange(args.dimension)[:, None] - np.arange(args.dimension))
        data = {"K": args.dimension, "N": args.generated, "L": np.linalg.cholesky(matrix)}
        common = dict(chains=args.chains, iter_warmup=args.warmup, iter_sampling=args.draws)
        # Prepare every service once. First-run results include deferred builds;
        # repeated, randomly ordered runs use the same prepared model libraries.
        short_warmup = max(20, args.warmup // 4)
        options = {
            "baseline": {},
            "skip-output": {"save_generated": False},
            "unit": {"metric": "unit_e", "save_generated": False},
            "dense": {"metric": "dense_e", "save_generated": False},
            "dense-short": {
                "metric": "dense_e",
                "save_generated": False,
                "iter_warmup": short_warmup,
            },
            "hessian": {
                "metric": "dense_e",
                "save_generated": False,
                "initialization": "hessian",
                "iter_warmup": short_warmup,
            },
            "pathfinder": {
                "metric": "dense_e",
                "save_generated": False,
                "initialization": "pathfinder",
                "iter_warmup": short_warmup,
            },
        }
        start = time.perf_counter()
        pilot = model.sample(data, **common, seed=args.seed, metric="dense_e", save_generated=False)
        report["tuning_pilot_seconds"] = time.perf_counter() - start
        options["reuse-tuning"] = {
            "tuning": pilot.tuning,
            "iter_warmup": short_warmup,
            "save_generated": False,
        }
        rng = np.random.default_rng(args.seed)
        for repetition in range(args.repeats + 2):
            order = list(options) if repetition == 0 else list(rng.permutation(list(options)))
            for name in order:
                settings = {**common, **options[name]}
                seed = args.seed + 1 + repetition
                start = time.perf_counter()
                profiled = repetition <= 1
                fit = model.sample(data, **settings, seed=seed, profile=profiled)
                elapsed = time.perf_counter() - start
                result = diagnostics(fit, elapsed)
                result.update(
                    variant=name,
                    repetition=repetition,
                    seed=seed,
                    warmup=settings["iter_warmup"],
                    profiled=profiled,
                    phase="prepare"
                    if repetition == 0
                    else "profile"
                    if repetition == 1
                    else "timed",
                )
                report["runs"].append(result)
                checkpoint()
        report["status"] = "ok"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        checkpoint()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sampling.json"))
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--dimension", type=int, default=10)
    parser.add_argument("--generated", type=int, default=2000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1325)
    args = parser.parse_args()
    if args.dimension < 2 or args.chains < 2 or min(args.warmup, args.draws) < 20:
        parser.error("Require >=2 parameters/chains and >=20 warmup/sampling iterations")
    if args.generated < 1 or args.repeats < 1:
        parser.error("Generated quantities count and repetitions must be positive")
    run(args)


if __name__ == "__main__":
    main()
