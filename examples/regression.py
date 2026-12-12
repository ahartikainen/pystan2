"""Linear regression: prediction, predictive checks and observation-wise PSIS-LOO."""

import numpy as np

from ._common import arguments, compile_model, sampling_options, summary


def make_data():
    rng = np.random.default_rng(42)
    x = np.linspace(-2, 2, 40)
    y = 0.5 + 1.2 * x + rng.normal(0, 0.5, len(x))
    x_new = np.linspace(-2.5, 2.5, 51)
    return {
        "N": len(x),
        "x": x.tolist(),
        "y": y.tolist(),
        "N_new": len(x_new),
        "x_new": x_new.tolist(),
    }


def run(directory, *, quick=False, storage=True):
    import arviz as az
    import matplotlib.pyplot as plt
    import pandas as pd

    data = make_data()
    model = compile_model("regression")
    fit = model.sample(
        data,
        **sampling_options(quick),
        seed=45,
        coords={"obs": np.arange(data["N"]), "new_obs": data["x_new"]},
        dims={
            "x": "obs",
            "y": "obs",
            "log_lik": "obs",
            "y_rep": "obs",
            "x_new": "new_obs",
            "mean_pred": "new_obs",
            "y_pred": "new_obs",
        },
    ).set_groups(
        log_likelihood={"y": "log_lik"},
        observed_data="y",
        constant_data="x",
        posterior_predictive="y_rep",
        predictions=["y_pred", "mean_pred"],
        predictions_constant_data="x_new",
    )
    table = summary(fit, ["alpha", "beta", "sigma"])
    print(table)
    table.to_csv(directory / "summary.csv")
    tree = fit.to_datatree()
    assert tree.predictions.y_pred.dims == ("chain", "draw", "new_obs")
    assert tree.log_likelihood.y.shape[-1] == data["N"]
    assert tree.posterior_predictive.y_rep.shape[-1] == data["N"]
    loo = az.loo(fit.to_arviz(), pointwise=True)
    print(loo)
    (directory / "loo.txt").write_text(str(loo) + "\n", encoding="utf-8")
    pareto_k = np.asarray(loo.pareto_k)
    assert pareto_k.shape == (data["N"],)
    pd.DataFrame({"obs": tree.log_likelihood.obs.values, "pareto_k": pareto_k}).to_csv(
        directory / "pareto-k.csv", index=False
    )

    # Future observations include residual noise; the conditional mean does not.
    def band(variable):
        q = variable.quantile([0.05, 0.5, 0.95], dim=("chain", "draw")).values
        return q

    predictive = band(tree.predictions.y_pred)
    mean = band(tree.predictions.mean_pred)
    x_new = tree.predictions.new_obs.values
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(x_new, predictive[0], predictive[2], alpha=0.2, label="90% predictive interval")
    ax.fill_between(x_new, mean[0], mean[2], alpha=0.4, label="90% mean interval")
    ax.plot(x_new, mean[1], label="Median conditional mean")
    ax.scatter(data["x"], data["y"], s=15, color="black", label="Observed")
    ax.set(xlabel="x", ylabel="y", title="Bayesian regression: new observation prediction")
    ax.legend()
    fig.savefig(directory / "predictions.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    replicated_means = tree.posterior_predictive.y_rep.mean("obs").values.ravel()
    fig, ax = plt.subplots()
    ax.hist(replicated_means, bins=25, density=True, label="Replicated mean")
    ax.axvline(np.mean(data["y"]), color="black", label="Observed mean")
    ax.set(
        xlabel="Mean of observed/replicated y", ylabel="Density", title="Posterior predictive check"
    )
    ax.legend()
    fig.savefig(directory / "predictive-check.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    if storage:
        fit.save(directory / "fit.nc")
    return fit


if __name__ == "__main__":
    options = arguments(__doc__)
    run(options.output_dir, quick=options.quick, storage=not options.no_storage)
