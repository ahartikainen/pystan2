# Bayesian linear regression: predictive output and PSIS-LOO

[User guide](index.md) · [Runnable script](../examples/regression.py) · [Stan model](../examples/models/regression.stan)

The example uses 40 deterministically generated observations with intercept
0.5, slope 1.2 and residual standard deviation 0.5. We fit a Gaussian
regression with Normal(0, 2) priors on intercept and slope, and a half-Normal(0, 1)
prior on residual standard deviation. The data also include 51 new covariates.
Generated quantities produce four vectors:

| Variable | Meaning | Index |
| --- | --- | --- |
| `log_lik` | Pointwise log likelihood at the observed responses | `obs` |
| `y_rep` | Replicated response at observed covariates | `obs` |
| `mean_pred` | Conditional mean at new covariates | `new_obs` |
| `y_pred` | Future response, including residual noise | `new_obs` |

```python
import arviz as az
import numpy as np
import pystan.compatibility as pystan
from examples.regression import make_data

data = make_data()
model = pystan.StanModel(file="examples/models/regression.stan")
fit = model.sample(
    data,
    chains=4,
    iter_warmup=1000,
    iter_sampling=1000,
    seed=45,
    save_warmup=True,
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
tree = fit.to_datatree()
print(tree)
```

The mapping `{"y": "log_lik"}` names the observed response `y` in the
log-likelihood group. Grouping removes these quantities from the posterior
parameter group without discarding them from the raw fit. Different observed
and prediction dimensions avoid aligning unrelated observations. For models
using the same dimension *name* but different coordinates, use `pred_coords`
and `pred_dims` at conversion time; for this example the explicit distinct
names can be retained using `set_labels`/`set_groups`.

## Predictive intervals versus posterior intervals

```python
print(az.summary(fit.to_arviz(), var_names=["alpha", "beta", "sigma"]))
mean_interval = tree.predictions.mean_pred.quantile([0.05, 0.5, 0.95], dim=("chain", "draw"))
response_interval = tree.predictions.y_pred.quantile([0.05, 0.5, 0.95], dim=("chain", "draw"))
print(mean_interval)
print(response_interval)
```

The response interval includes residual noise; the conditional-mean interval
reflects uncertainty about the regression line. In general they are not
interchangeable. The plotted intervals are pointwise equal-tailed 90% credible
or predictive intervals, not a simultaneous confidence band.

## Posterior predictive check

```python
replicated_means = tree.posterior_predictive.y_rep.mean("obs")
observed_mean = tree.observed_data.y.mean()
print(float((replicated_means >= observed_mean).mean()))
```

Compare replicated summaries and distributions with the observed data. This
simple check illustrates usage, not a complete assessment of model adequacy.
Check residual behavior, tail behavior and other summaries relevant to the
scientific question. The script saves a histogram of the replicated means.

## Pointwise leave-one-out cross-validation

```python
idata = fit.to_arviz()
loo = az.loo(idata, pointwise=True)
print(loo)
print(loo.pareto_k)
```

PSIS-LOO requires the pointwise log likelihood for the intended independent
observation units. Do not pass the sum of all log likelihoods per draw.
For dependent/grouped observations, decide which prediction unit is appropriate.
Inspect Pareto-k diagnostics; problematic observations may require refits or
another evaluation approach. For model comparison, fit competing models to
the same observed response and predictive target; LOO is not an absolute
model correctness test. ArviZ 0.x and 1.x have different result attributes;
the example uses the common `pareto_k` output and prints the LOO object.

```sh
python -m examples.regression --output-dir example-output/regression
```

Outputs: `summary.csv`, `loo.txt`, `pareto-k.csv`, `predictions.png`,
`predictive-check.png` and optional `fit.nc`.
