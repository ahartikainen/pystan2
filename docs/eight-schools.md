# Eight Schools: hierarchical modeling

[User guide](index.md) · [Runnable script](../examples/eight_schools.py) · [Stan model](../examples/models/eight_schools.stan)

The classic Eight Schools dataset consists of treatment-effect estimates and
reported standard errors (D. B. Rubin, *Estimation in Parallel Randomized
Experiments*, 1981). We model them as observations of latent school
specific effects with a common population mean and scale:

- `y[j] ~ normal(theta[j], sigma[j])`;
- `theta[j] = mu + tau * eta[j]`, with independent standard Normal `eta`;
- Normal(0, 5) prior on `mu` and half-Normal(0, 5) prior on `tau`.

This non-centered parameterization is useful when the population scale may be
small. It is not a guarantee of good sampling for every dataset.

```python
import arviz as az
import pystan.compatibility as pystan
from examples.eight_schools import DATA, SCHOOLS

print(DATA)
# J = 8; y = [28, 8, -3, 7, -1, 1, 18, 12]
# sigma = [15, 10, 16, 11, 9, 11, 10, 18]
model = pystan.StanModel(file="examples/models/eight_schools.stan")
fit = model.sample(
    DATA,
    chains=4,
    iter_warmup=1000,
    iter_sampling=1000,
    seed=2026,
    control={"adapt_delta": 0.95},
    save_warmup=True,
    coords={"school": SCHOOLS},
    dims={name: "school" for name in ("y", "sigma", "theta", "eta", "y_rep", "log_lik")},
).set_groups(
    posterior_predictive="y_rep",
    observed_data="y",
    constant_data="sigma",
    log_likelihood={"y": "log_lik"},
)
```

## Named dimensions

```python
print(fit.variable("theta").shape)  # (1000, 4, 8)
tree = fit.to_datatree()
print(tree.posterior.theta.dims)  # ('chain', 'draw', 'school')
print(tree.posterior.theta.sel(school="A"))
print(tree.posterior.theta.mean(dim=("chain", "draw")))
print(tree.posterior.theta.quantile([0.05, 0.95], dim=("chain", "draw")))
```

Compare the posterior school effects with the observed estimates; the plot
from the script shows their partially pooled estimates and uncertainty.
The uncertainty of a latent effect is not the standard error of its observed
estimate. Neither the prior hyperparameters nor observed estimates are assumed
known treatment effects.

## Sampler diagnostics

```python
print(az.summary(fit.to_arviz(), var_names=["mu", "tau", "theta"]))
print(pystan.check_hmc_diagnostics(fit, pars=["mu", "tau", "theta"], verbose=False))
print(tree.sample_stats.diverging.sum().item())
print(tree.sample_stats.tree_depth.max().item())
print(tree.tuning)
fit.plot(pars=["mu", "tau"])
```

Investigate divergences, tree-depth saturation, poor effective sample size or
R-hat substantially above 1 before interpreting the posterior. Try appropriate
reparameterization and prior/scale choices; increasing warmup or `adapt_delta`
may help but does not automatically repair the target geometry. Warmup is
stored separately, and posterior summaries exclude it by default. The `tuning`
group records the unconstrained inverse metric and nominal step size, not
uncertainty estimates of the model's parameters.

```sh
python -m examples.eight_schools --output-dir example-output/eight-schools
```

Outputs: `summary.csv`, `partial-pooling.png` and, with storage enabled,
`fit.nc`. The quick CI run is a structural smoke test, not a claim that the
chain diagnostics pass for the short budget.
