# Normal mean: comparing inference methods

[User guide](index.md) · [Runnable script](../examples/normal.py) · [Stan model](../examples/models/normal.stan)

This deliberately simple model has an exact answer, so it is a useful first
check of both inference and the output API. The prior is `mu ~ Normal(0, 1)`,
with independent observations `y[i] ~ Normal(mu, 1)`. For the three observations
`[1, 1, 1]`, the posterior is Normal with mean 0.75 and standard deviation 0.5.
The mode is 0.75. Here Normal's second argument is a standard deviation.
These are analytic values, not reported runtime results.

```python
import numpy as np
import pystan.compatibility as pystan

model = pystan.StanModel(file="examples/models/normal.stan", model_name="normal")
data = {"N": 3, "y": [1.0, 1.0, 1.0]}
labels = {
    "coords": {"obs": ["a", "b", "c"]},
    "dims": {"y": "obs", "log_lik": "obs", "y_rep": "obs"},
}
```

## MCMC posterior

```python
fit = model.sample(
    data,
    chains=4,
    iter_warmup=1000,
    iter_sampling=1000,
    seed=42,
    save_warmup=True,
    **labels,
)
fit.set_groups(
    observed_data="y",
    posterior_predictive="y_rep",
    log_likelihood={"y": "log_lik"},
)
mu = fit.variable("mu")  # (1000, 4), draw then chain
print(mu.mean(), mu.std())  # compare with 0.75 and 0.5
print(fit.to_pandas().head())  # scalar columns, chains concatenated
print(fit.to_datatree())  # posterior, warmup, sample_stats, tuning, ...
```

ArviZ is optional, but can summarize posterior uncertainty and sampler quality:

```python
import arviz as az

print(az.summary(fit.to_arviz(), var_names=["mu"]))
print(pystan.check_hmc_diagnostics(fit, pars=["mu"], verbose=False))
fit.plot(pars=["mu"])  # optional ArviZ trace plot
```

`az.summary` reports the estimated posterior mean, uncertainty and MCMC
statistics. The exact mean is a reference, not a threshold that every
finite-length run must equal. See [result formats](results.md) for axes.

## Optimization

```python
opt = model.optimize(data, algorithm="LBFGS", jacobian=True, save_history=True, seed=43, **labels)
print(opt["mu"], opt.lp, opt.converged, opt.termination_code)
print(opt.to_xarray())  # scalar mu; no artificial draws
opt.history.lp__.plot()  # objective over recorded optimizer states
print(opt.history_array.shape, opt.history_columns)
```

With constrained parameters, the mode depends on the Jacobian setting. Here
`mu` is unconstrained, so the Jacobian adjustment is zero. For general models,
use `jacobian=True` for a mode intended for Laplace sampling. The optimizer
history includes the initial and final states and intermediate outputs;
`save_history=True` costs extra output work and RNG draws for generated
quantities. It is not a trace of posterior samples or every line-search trial.

## Variational inference, Pathfinder and Laplace

```python
vi = model.vi(data, algorithm="meanfield", iter=10000, draws=2000, eval_elbo=100, seed=11, **labels)
fullrank = model.vi(
    data, algorithm="fullrank", iter=10000, draws=2000, eval_elbo=100, seed=12, **labels
)
pf = model.pathfinder(
    data,
    num_draws=2000,
    num_elbo_draws=25,
    seed=31,
    inits={"mu": -1.5},
    save_history=True,
    **labels,
)
lap = model.laplace_sample(
    data, mode=opt, jacobian=True, draws=2000, seed=13, save_history=True, **labels
)

vi.history.elbo.plot()  # ELBO evaluations; noisy objective
print(vi.variational_mean)  # transformed center, not necessarily E[mu]
print(pf.history)  # native Pathfinder records; no ELBO trajectory
print(lap.laplace_diagnostics)  # mode, gradient, log-density Hessian
print(lap.history.hessian.values)  # analytic value [[-4]] for this model
```

These methods return distinct approximate draw results. Their modern
`to_xarray()` datasets have a `sample` dimension. `variable("mu")` retains
native draw/chain buffer axes for compatibility. A singleton storage axis
is not an MCMC chain. Summarize approximate draws descriptively:

```python
for result in (vi, fullrank, pf, lap):
    print(result.to_xarray().mu.dims)  # ('sample',)
    opts = {"var_names": ["mu"], "kind": "stats"}
    if int(az.__version__.split(".")[0]) >= 1:
        opts["sample_dims"] = ["sample"]
    print(az.summary(result.to_arviz(), **opts))
```

Do not use R-hat or MCMC ESS to evaluate the approximation. A smooth ELBO
trajectory is not proof of posterior accuracy. Pathfinder is currently single
path, without multipath PSIS resampling. The Laplace Hessian is of the
unconstrained log density, not the covariance; this example is exactly
Gaussian on that scale, but that need not hold for other models.

## Prior predictive simulation

Fixed-parameter mode is useful for simulating from a **separate model with no
parameters** that generates new prior parameters and observations on every
iteration. Sampling a model with parameters in fixed-parameter mode merely
holds those parameters fixed; it does not draw from their prior.

```python
prior_model = pystan.StanModel(file="examples/models/normal_prior.stan")
prior = prior_model.sample(
    {"N": 3}, fixed_param=True, chains=1, iter_warmup=0, iter_sampling=2000, seed=44, **labels
)
print(prior.simulations)
combined = pystan.inference_tree(fit, prior=prior, prior_predictive="y_rep")
print(combined.prior.mu.shape)  # (1, 2000)
print(combined.prior_predictive.y_rep.shape)  # (1, 2000, 3)
```

`pystan.to_arviz(fit, prior=prior, prior_predictive="y_rep")` creates the
corresponding version-specific ArviZ object. Prior draws keep their own
chain/draw coordinates, independent of the posterior.

## Standalone generated quantities and density evaluation

```python
gq = model.generate_quantities(previous_fit=fit, seed=45)
print(gq.generated_quantities.y_rep.shape)  # (4, 1000, 3)
np.testing.assert_allclose(gq.variable("mu"), fit.variable("mu"))

bound = model.bind(data, seed=42)
theta = bound.unconstrain_params({"mu": 0.75})
lp, grad = bound.log_density_gradient(theta)
print(lp, grad)  # gradient near zero at the mode
```

Standalone GQ evaluates at each retained parameter draw without rerunning
MCMC; the generated quantities can use a new RNG seed. All needed constrained
parameters must have been retained. Density gradients use unconstrained
coordinates and the requested Jacobian/proportional-density settings.

## Run the full example

```sh
python -m examples.normal --output-dir example-output/normal
```

Outputs: MCMC and approximation summary tables, `comparison.csv`, the optimizer
and variational histories, Pathfinder diagnostics, Laplace curvature, a density
comparison with the exact posterior, and history plots. With storage enabled,
there are model and fit archives, including NetCDF and both Zarr versions for
MCMC, and a chain CSV round trip. All computed quantities come from the run.
