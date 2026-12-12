"""Eight Schools: non-centered hierarchical effects and labeled diagnostics."""

import numpy as np

from ._common import arguments, compile_model, sampling_options, summary

# Rubin's canonical eight-school treatment effect estimates and standard errors.
DATA = {"J": 8, "y": [28, 8, -3, 7, -1, 1, 18, 12], "sigma": [15, 10, 16, 11, 9, 11, 10, 18]}
SCHOOLS = list("ABCDEFGH")


def run(directory, *, quick=False, storage=True):
    import matplotlib.pyplot as plt

    import pystan.compatibility as pystan

    model = compile_model("eight_schools")
    fit = model.sample(
        DATA,
        **sampling_options(quick),
        seed=2026,
        control={"adapt_delta": 0.95},
        coords={"school": SCHOOLS},
        dims={name: "school" for name in ("y", "sigma", "theta", "eta", "y_rep", "log_lik")},
    ).set_groups(
        posterior_predictive="y_rep",
        observed_data="y",
        constant_data="sigma",
        log_likelihood={"y": "log_lik"},
    )
    table = summary(fit, ["mu", "tau", "theta"])
    print(table)
    table.to_csv(directory / "summary.csv")
    print(pystan.check_hmc_diagnostics(fit, pars=["mu", "tau", "theta"], verbose=False))
    tree = fit.to_datatree()
    assert tree.posterior.theta.dims == ("chain", "draw", "school")
    assert tree.posterior.theta.sel(school="A").shape == tree.posterior.mu.shape
    print("Divergences:", int(tree.sample_stats.diverging.sum()))
    print("Tuning:\n", tree.tuning)
    # Compare uncertain observations with pooled estimates of the latent effects.
    effects = tree.posterior.theta
    mean = effects.mean(dim=("chain", "draw")).values
    interval = effects.quantile([0.05, 0.95], dim=("chain", "draw")).values
    position = np.arange(DATA["J"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(DATA["y"], position - 0.12, xerr=DATA["sigma"], fmt="o", label="Observed ± 1 SE")
    ax.hlines(position + 0.12, interval[0], interval[1], color="C1")
    ax.plot(mean, position + 0.12, "o", color="C1", label="Posterior mean and 90% interval")
    ax.axvline(0, color="grey", lw=1)
    ax.set(yticks=position, yticklabels=SCHOOLS, xlabel="Treatment effect", ylabel="School")
    ax.legend()
    fig.savefig(directory / "partial-pooling.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    if storage:
        fit.save(directory / "fit.nc")
    return fit


if __name__ == "__main__":
    options = arguments(__doc__)
    run(options.output_dir, quick=options.quick, storage=not options.no_storage)
