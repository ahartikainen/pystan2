"""Reproducible simulation-based calibration with conjugate reference posteriors.

Rank histograms are exploratory for correlated MCMC draws. Do not treat the
rank counts as independent multinomial observations or require a uniformity
p-value threshold. Exact independent posterior draws provide a reference.
"""

import argparse
import json
from pathlib import Path

import numpy as np

MODELS = {
    "normal": """data { int<lower=1> N; vector[N] y; }
parameters { real theta; }
model { theta ~ normal(0, 1); y ~ normal(theta, 1); }""",
    "beta_binomial": """data { int<lower=1> N; int<lower=0,upper=N> y; }
parameters { real<lower=0,upper=1> theta; }
model { theta ~ beta(2, 3); y ~ binomial(N, theta); }""",
}


def simulate(kind, rng, n, draws):
    """Return prior truth, data, exact posterior draws, mean and variance."""
    if kind == "normal":
        truth = rng.normal()
        y = rng.normal(truth, 1, n)
        mean, var = float(y.sum() / (n + 1)), 1 / (n + 1)
        exact = rng.normal(mean, np.sqrt(var), draws)
        return truth, {"N": n, "y": y.tolist()}, exact, mean, var
    if kind == "beta_binomial":
        truth = rng.beta(2, 3)
        y = int(rng.binomial(n, truth))
        a, b = 2 + y, 3 + n - y
        mean = a / (a + b)
        var = a * b / ((a + b) ** 2 * (a + b + 1))
        return truth, {"N": n, "y": y}, rng.beta(a, b, draws), mean, var
    raise ValueError(f"Unknown model {kind}")


def rank_record(truth, values, mean, var, rng):
    values = np.asarray(values, dtype=float).ravel()
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Calibration requires at least two finite draws")
    rank = int(np.sum(values < truth) + rng.integers(np.sum(values == truth) + 1))
    lo, hi = np.quantile(values, [0.05, 0.95])
    return {
        "rank": rank,
        "draws": len(values),
        "covered90": bool(lo <= truth <= hi),
        "mean_error_sd": float((values.mean() - mean) / np.sqrt(var)),
        "variance_ratio": float(values.var(ddof=1) / var),
    }


def summarize(records, bins=10):
    if not records or bins < 2:
        raise ValueError("Need records and at least two bins")
    # Use the same normalized mid-rank convention for exact and MCMC draws.
    ranks = [(r["rank"] + 0.5) / (r["draws"] + 1) for r in records]
    counts, _ = np.histogram(ranks, bins=bins, range=(0, 1))
    return {
        "replications": len(records),
        "rank_counts": counts.tolist(),
        "coverage90": float(np.mean([r["covered90"] for r in records])),
        "mean_error_rmse_sd": float(np.sqrt(np.mean([r["mean_error_sd"] ** 2 for r in records]))),
        "mean_variance_ratio": float(np.mean([r["variance_ratio"] for r in records])),
    }


def run(*, replications=100, draws=100, warmup=200, thin=5, seed=42, reference_only=False):
    if min(replications, warmup, thin) < 1 or draws < 2:
        raise ValueError("Invalid run sizes")
    import pystan.compatibility as pystan

    results = {}
    for kind, code in MODELS.items():
        model = None if reference_only else pystan.StanModel(model_code=code, build_jobs=2)
        reference, sampled = [], []
        for sequence in np.random.SeedSequence(seed).spawn(replications):
            rng_data, rng_exact, rng_fit, rng_stan = [
                np.random.default_rng(s) for s in sequence.spawn(4)
            ]
            truth, data, exact, mean, var = simulate(kind, rng_data, 10, draws)
            reference.append(rank_record(truth, exact, mean, var, rng_exact))
            if model is not None:
                fit = model.sample(
                    data,
                    chains=1,
                    iter_warmup=warmup,
                    iter_sampling=draws * thin,
                    thin=thin,
                    seed=int(rng_stan.integers(1, 2**31)),
                )
                record = rank_record(truth, fit.stan_variable("theta"), mean, var, rng_fit)
                record["divergences"] = int(np.sum(fit.method_variables()["divergent__"]))
                sampled.append(record)
        results[kind] = {"exact": summarize(reference), "exact_records": reference}
        if sampled:
            results[kind].update(mcmc=summarize(sampled), mcmc_records=sampled)
    return {
        "settings": {
            "seed": seed,
            "replications": replications,
            "draws": draws,
            "warmup": warmup,
            "thin": thin,
            "reference_only": reference_only,
        },
        "models": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=100)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--thin", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("calibration.json"))
    args = parser.parse_args()
    settings = vars(args)
    output = settings.pop("output")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(run(**settings), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
