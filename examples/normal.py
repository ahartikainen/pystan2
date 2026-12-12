"""Conjugate normal mean: compare every implemented inference method."""

import numpy as np

from ._common import arguments, compile_model, sampling_options, save_roundtrip, summary

DATA = {"N": 3, "y": [1.0, 1.0, 1.0]}
EXACT_MEAN = sum(DATA["y"]) / (DATA["N"] + 1)
EXACT_SD = 1 / np.sqrt(DATA["N"] + 1)


def run(directory, *, quick=False, storage=True):
    import matplotlib.pyplot as plt
    import pandas as pd

    import pystan.compatibility as pystan

    model = compile_model("normal")
    labels = dict(
        coords={"obs": ["a", "b", "c"]}, dims={"y": "obs", "y_rep": "obs", "log_lik": "obs"}
    )
    groups = dict(posterior_predictive="y_rep", log_likelihood={"y": "log_lik"}, observed_data="y")
    fit = model.sample(DATA, **sampling_options(quick), seed=42, **labels).set_groups(**groups)
    table = summary(fit, ["mu"])
    table.to_csv(directory / "mcmc-summary.csv")
    print(table)
    tree = fit.to_datatree()
    assert tree.posterior.mu.dims == ("chain", "draw")
    assert tree.log_likelihood.y.dims == ("chain", "draw", "obs")
    assert abs(float(tree.posterior.mu.mean()) - EXACT_MEAN) < 0.35

    mode = model.optimize(DATA, seed=43, jacobian=True, save_history=True, **labels)
    print("Optimization:", mode.to_dict(), "converged:", mode.converged)
    np.testing.assert_allclose(mode["mu"], EXACT_MEAN, atol=1e-4)
    assert mode.to_xarray().mu.ndim == 0
    mode.to_pandas().to_csv(directory / "optimum.csv", index=False)
    mode.history.to_dataframe().to_csv(directory / "optimizer-history.csv")

    n = 200 if quick else 2000
    vi_options = dict(
        draws=n, iter=1000 if quick else 10000, eval_elbo=10 if quick else 100, **labels
    )
    meanfield = model.vi(DATA, algorithm="meanfield", seed=11, **vi_options).set_groups(**groups)
    fullrank = model.vi(DATA, algorithm="fullrank", seed=12, **vi_options).set_groups(**groups)
    pf = model.pathfinder(
        DATA,
        num_draws=n,
        num_elbo_draws=10 if quick else 25,
        inits={"mu": -1.5},
        seed=31,
        save_history=True,
        **labels,
    ).set_groups(**groups)
    lap = model.laplace_sample(
        DATA,
        mode=mode,
        jacobian=True,
        draws=n,
        seed=13,
        save_history=True,
        **labels,
    ).set_groups(**groups)
    approximate = {"meanfield": meanfield, "fullrank": fullrank, "pathfinder": pf, "laplace": lap}
    comparisons = {"mcmc": table}
    for name, result in approximate.items():
        assert result.to_xarray().mu.dims == ("sample",)
        assert np.isfinite(result.variable("mu")).all()
        comparisons[name] = summary(result, ["mu"], independent=True)
        comparisons[name].to_csv(directory / f"{name}-summary.csv")
    print(pd.concat(comparisons, names=["method", "variable"]))
    pd.concat(comparisons, names=["method", "variable"]).to_csv(directory / "comparison.csv")
    meanfield.history.to_dataframe().to_csv(directory / "meanfield-elbo.csv")
    fullrank.history.to_dataframe().to_csv(directory / "fullrank-elbo.csv")
    pf.history.to_dataframe().to_csv(directory / "pathfinder-history.csv")
    lap.history.to_dataframe().to_csv(directory / "laplace-curvature.csv")
    # The Laplace Hessian is of log density, not the covariance.
    np.testing.assert_allclose(lap.history.hessian.values, [[-4.0]], atol=1e-4)

    # A separate, parameter-free model generates fresh prior draws on every iteration.
    prior_model = compile_model("normal_prior")
    prior = prior_model.sample(
        {"N": DATA["N"]},
        fixed_param=True,
        chains=1,
        iter_warmup=0,
        iter_sampling=n,
        seed=44,
        **labels,
    )
    combined = pystan.inference_tree(fit, prior=prior, prior_predictive="y_rep")
    assert combined.prior.mu.shape == (1, n)
    assert combined.prior_predictive.y_rep.shape == (1, n, DATA["N"])
    # Standalone GQ generates a new replicate per retained posterior draw.
    gq = model.generate_quantities(previous_fit=fit, seed=45)
    np.testing.assert_allclose(gq.variable("mu"), fit.variable("mu"), rtol=0, atol=1e-12)
    assert gq.generated_quantities.y_rep.shape == tree.posterior_predictive.y_rep.shape

    x = np.linspace(EXACT_MEAN - 4 * EXACT_SD, EXACT_MEAN + 4 * EXACT_SD, 300)
    exact = np.exp(-0.5 * ((x - EXACT_MEAN) / EXACT_SD) ** 2) / (EXACT_SD * np.sqrt(2 * np.pi))
    fig, ax = plt.subplots()
    for name, result in {"mcmc": fit, **approximate}.items():
        ax.hist(result.variable("mu").ravel(), bins=25, density=True, histtype="step", label=name)
    ax.plot(x, exact, color="black", label="exact posterior")
    ax.set(
        xlabel="mu",
        ylabel="Density",
        title="Normal mean: numerical inference vs analytic posterior",
    )
    ax.legend()
    fig.savefig(directory / "posterior-comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    mode.history.lp__.plot(ax=axes[0])
    meanfield.history.elbo.plot(ax=axes[1], label="meanfield")
    fullrank.history.elbo.plot(ax=axes[1], label="fullrank")
    axes[0].set_title("Optimizer objective")
    axes[1].set_title("ADVI ELBO estimates")
    axes[1].legend()
    fig.savefig(directory / "histories.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # A native density call uses unconstrained coordinates; for this model mu is unconstrained.
    bound = model.bind(DATA, seed=42)
    theta = bound.unconstrain_params({"mu": EXACT_MEAN})
    lp, gradient = bound.log_density_gradient(theta)
    assert np.isfinite(lp)
    np.testing.assert_allclose(gradient, [0.0], atol=1e-8)
    if storage:
        model.save(directory / "model.zip")
        save_roundtrip(fit, directory)
        for name, result in {"optimum": mode, **approximate, "prior": prior, "gq": gq}.items():
            path = directory / f"{name}.nc"
            result.save(path)
            restored = pystan.load_fit(path)
            assert type(restored) is type(result)
            np.testing.assert_array_equal(restored.to_numpy(), result.to_numpy())
    return {"mcmc": fit, "optimum": mode, **approximate, "prior": prior, "gq": gq}


if __name__ == "__main__":
    options = arguments(__doc__)
    run(options.output_dir, quick=options.quick, storage=not options.no_storage)
