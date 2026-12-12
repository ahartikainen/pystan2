# Choosing and running inference

Start with the model and posterior from [Start here](quickstart.md). All methods accept `seed`, `threads`, `progress`, `background` and `timing`; initialization applies where a method needs initial parameters. `background=True` returns a run handle instead of a fit. The modern [API contract](modern-api.md) specifies common arguments, and the [generated signatures](api-index.md) and [technical reference](reference.md) describe backend-specific options.

| Method | Use | Output |
| --- | --- | --- |
| `sample` (NUTS, default) | General posterior inference | MCMC draws by chain |
| `sample` (static HMC) | Fixed trajectory integration | MCMC draws by chain |
| `sample(algorithm="fixed_param")` | RNG/generated quantities, no transitions | Simulation draws |
| `optimize` | Find a local mode | Point estimate |
| `variational` | ADVI approximation | Approximate samples |
| `pathfinder` | Local Gaussian approximations with optional PSIS resampling | Approximate samples or raw proposals |
| `laplace` | Gaussian approximation about a mode | Approximate samples |
| `generate_quantities` | Re-evaluate outputs for existing constrained draws | Source sample axes |

## NUTS and controls

```python
fit = posterior.sample(
    chains=4,
    warmup=1000,
    draws=1000,
    seed=42,
    parallel_chains=2,
    threads=1,
    save_warmup=True,
    control={"adapt_delta": 0.9, "max_treedepth": 12},
)
```

`draws` is retained draws per chain, `warmup` is transitions, and `thin` increases the transition budget to `draws * thin`. `parallel_chains` bounds simultaneous chains; `threads` is a within-chain thread budget. Set these together to avoid oversubscription. Supply a seed and explicit initial values when testing reproducibility. `init="random"` is default, `init=0` sets zero unconstrained coordinates; a mapping uses constrained coordinates. Stateful engines have a separate initializer; identical seeds need not imply the same start across engines. Assess divergences, R-hat, bulk/tail ESS and model geometry, not only acceptance or sample count. Thinning is usually unnecessary unless storage is the limiting factor.

## Optimization and approximations

```python
mode = posterior.optimize(algorithm="lbfgs", max_iterations=2000, jacobian_adjustment=True, seed=42)
vi = posterior.variational(
    algorithm="fullrank", draws=1000, max_iterations=10000, seed=42, save_history=True
)
pf = posterior.pathfinder(paths=4, proposals_per_path=500, draws=1000, seed=42)
raw = posterior.pathfinder(
    paths=4, draws=None, proposals_per_path=500, psis_resample=False, seed=42
)
la = posterior.laplace(mode=mode, jacobian_adjustment=True, draws=1000, seed=42)
```

Optimization reports a point, not uncertainty. Its default Jacobian adjustment is false; Laplace defaults to true. A constrained-scale mode is generally not an unconstrained density mode. Always match these conventions. With `mode=None`, Laplace also runs optimization, so its full-call time includes that search. Pathfinder raw proposals have a `proposal` axis and must not be interpreted as posterior draws. ADVI and Laplace can miss posterior dependence, heavy tails or multiple modes. Assess approximations against a sufficiently validated sampler where possible. See [normal mean](normal.md) for the analytical comparison.

## Prediction and prior simulation

```python
predictive = posterior.generate_quantities(fit, seed=12)
```

For predictions at new covariates, compile a compatible Stan program with the same parameter declarations and new prediction data; bind it and call `generate_quantities` on the existing result. Check parameter names and dimensions; the function does not refit. For a prior-predictive simulation, write a Stan program with RNG calls in generated quantities and no unknown parameters, then call `sample(algorithm="fixed_param", chains=2, draws=500, seed=42)`. Fixed-parameter mode is not prior sampling for arbitrary Stan model statements. Label predictions and log likelihood explicitly in [Results and ArviZ](analysis.md).
