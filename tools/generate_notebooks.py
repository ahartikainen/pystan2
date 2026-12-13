"""Generate standalone, output-free tutorial notebooks from checked-in model source."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notebook(name, title, explanation, cells):
    code = (ROOT / "examples" / "models" / f"{name}.stan").read_text(encoding="utf-8")
    source = [
        (
            "markdown",
            f"# {title}\n\n{explanation}\n\nInstall this repository with `.[docs,notebook]` and prepare Stan before running the cells. All inference is computed locally; no results are embedded.",
        ),
        (
            "code",
            "import numpy as np\nimport pystan.compatibility as pystan\nimport arviz as az\nimport matplotlib.pyplot as plt",
        ),
        ("code", f"model_code = {code!r}\nmodel = pystan.StanModel(model_code=model_code)"),
        *cells,
    ]
    result = []
    for i, (kind, text) in enumerate(source):
        cell = {
            "cell_type": kind,
            "id": f"{name.replace('_', '-')}-{i:02d}",
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        result.append(cell)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": result,
    }


def generate():
    yield (
        "normal",
        notebook(
            "normal",
            "Normal mean",
            "Compare numerical inference methods with an exact Normal(0.75, 0.5) posterior.",
            [
                (
                    "code",
                    'data = {"N": 3, "y": [1.0, 1.0, 1.0]}\nfit = model.sample(data, chains=4, iter_warmup=500, iter_sampling=1000, seed=42)\nprint(az.summary(fit.to_arviz(), var_names=["mu"]))',
                ),
                (
                    "code",
                    "opt = model.optimize(data, jacobian=True, save_history=True, seed=42)\nvi = model.vi(data, draws=1000, seed=42)\npf = model.pathfinder(data, num_paths=4, num_draws=500, seed=42)\nlaplace = model.laplace_sample(data, mode=opt, draws=1000, seed=42)",
                ),
                (
                    "code",
                    'x = np.linspace(-1.5, 3, 300)\nplt.plot(x, np.exp(-0.5*((x-0.75)/0.5)**2)/(0.5*np.sqrt(2*np.pi)), label="Exact")\nfor name, result in [("NUTS", fit), ("ADVI", vi), ("Pathfinder", pf), ("Laplace", laplace)]:\n    plt.hist(result.stan_variable("mu"), bins=35, density=True, histtype="step", label=name)\nplt.legend()\nplt.show()',
                ),
                (
                    "code",
                    "opt.evaluate_history_gradients(model).gradient_norm.plot()\nplt.show()\nvi.history.elbo.plot()\nplt.show()",
                ),
                ("code", "fit.to_datatree()"),
            ],
        ),
    )
    yield (
        "eight_schools",
        notebook(
            "eight_schools",
            "Eight Schools",
            "Non-centered hierarchical inference and partial pooling.",
            [
                (
                    "code",
                    'data = {"J": 8, "y": [28, 8, -3, 7, -1, 1, 18, 12], "sigma": [15, 10, 16, 11, 9, 11, 10, 18]}\nschools = list("ABCDEFGH")\nfit = model.sample(data, chains=4, iter_warmup=500, iter_sampling=1000, seed=42, control={"adapt_delta": 0.95}, coords={"school": schools}, dims={n: "school" for n in ("y", "sigma", "theta", "eta", "y_rep", "log_lik")}).set_groups(observed_data="y", constant_data="sigma", log_likelihood={"y": "log_lik"}, posterior_predictive="y_rep")\nprint(az.summary(fit.to_arviz(), var_names=["mu", "tau", "theta"]))',
                ),
                (
                    "code",
                    'theta = fit.to_datatree().posterior.theta\nq = theta.quantile([0.05, 0.5, 0.95], dim=("chain", "draw")).values\nplt.errorbar(q[1], schools, xerr=[q[1]-q[0], q[2]-q[1]], fmt="o")\nplt.xlabel("Treatment effect (90% interval)")\nplt.show()',
                ),
                ("code", "pystan.check_hmc_diagnostics(fit)\nfit.to_datatree()"),
            ],
        ),
    )
    yield (
        "regression",
        notebook(
            "regression",
            "Bayesian linear regression",
            "Prediction at new covariates, mean and predictive intervals, and observation-wise PSIS-LOO.",
            [
                (
                    "code",
                    'rng = np.random.default_rng(42)\nx = np.linspace(-2, 2, 40)\ny = 0.5 + 1.2*x + rng.normal(0, 0.5, len(x))\nx_new = np.linspace(-2.5, 2.5, 51)\ndata = {"N": len(x), "x": x.tolist(), "y": y.tolist(), "N_new": len(x_new), "x_new": x_new.tolist()}',
                ),
                (
                    "code",
                    'fit = model.sample(data, chains=4, iter_warmup=500, iter_sampling=1000, seed=42, coords={"obs": np.arange(len(x)), "new_obs": x_new}, dims={"x": "obs", "y": "obs", "log_lik": "obs", "y_rep": "obs", "x_new": "new_obs", "mean_pred": "new_obs", "y_pred": "new_obs"}).set_groups(log_likelihood={"y": "log_lik"}, observed_data="y", constant_data="x", posterior_predictive="y_rep", predictions=["y_pred", "mean_pred"], predictions_constant_data="x_new")\nprint(az.summary(fit.to_arviz(), var_names=["alpha", "beta", "sigma"]))\nprint(az.loo(fit.to_arviz(), pointwise=True))',
                ),
                (
                    "code",
                    'tree = fit.to_datatree()\nfor name, label in [("y_pred", "Future observation"), ("mean_pred", "Conditional mean")]:\n    q = tree.predictions[name].quantile([0.05, 0.5, 0.95], dim=("chain", "draw")).values\n    plt.fill_between(x_new, q[0], q[2], alpha=0.25, label=label)\nplt.plot(x_new, q[1])\nplt.scatter(x, y, s=12)\nplt.legend()\nplt.show()',
                ),
            ],
        ),
    )


if __name__ == "__main__":
    directory = ROOT / "examples" / "notebooks"
    directory.mkdir(exist_ok=True)
    for name, result in generate():
        (directory / f"{name}.ipynb").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
