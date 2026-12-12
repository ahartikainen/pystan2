# Start here

This guide uses the modern `pystan` API from this repository, not upstream PyStan 3. See [installation](index.md#installation-and-first-run) for compilers, pinned Stan dependencies and Windows setup. Install the optional `arviz`, `xarray`, `pandas`, `dask` and `storage` extras only when needed (`.[all]` in a checkout). The native core uses NumPy.

## A complete first analysis

```python
import pystan

code = """
data { int<lower=0> N; vector[N] y; }
parameters { real mu; }
model { mu ~ normal(0, 1); y ~ normal(mu, 1); }
generated quantities {
  vector[N] log_lik;
  vector[N] y_rep;
  for (n in 1:N) {
    log_lik[n] = normal_lpdf(y[n] | mu, 1);
    y_rep[n] = normal_rng(mu, 1);
  }
}
"""
model = pystan.compile_model(code, services="lazy")
posterior = model.bind(
    {"N": 3, "y": [1.0, 2.0, 3.0]},
    dims={"y": ["observation"], "y_rep": ["observation"], "log_lik": ["observation"]},
    coords={"observation": ["A", "B", "C"]},
)
fit = posterior.sample(chains=4, warmup=500, draws=1000, seed=42)
print(fit["mu"].shape)  # (4, 1000)
print(fit.summary())
fit.set_groups(log_likelihood={"y": "log_lik"}, posterior_predictive=["y_rep"], observed_data=["y"])
fit.save("normal.zip")
```

The model is reusable across datasets. Binding freezes data and creates a native numerical context. An inference result is a snapshot, not an engine. A checkpoint is a separate, resumable execution state.

| What you want to do | Object or entry point | Read next |
| --- | --- | --- |
| Supply observations and labels | `CompiledModel.bind` | [Data and compilation](inputs.md) |
| Fit a model | `BoundModel` | [Inference](inference.md) |
| Analyze and store estimates | `InferenceResult` | [Results and ArviZ](analysis.md) |
| Pause, resume or inspect a run | `InferenceRun`, `ResumableRun` | [Execution](execution.md) |
| Evaluate log density, AD or user functions | `LogDensity`, `CompiledFunction` | [Numerical interfaces](numerical.md) |
| Connect native extensions or another sampler | `ExternalFunction`, sampler callable | [Extensions](extensions.md), [External samplers](external-samplers.md) |
| Compare across Stan ecosystems | JSON, CSV and ArviZ | [Interoperability](interoperability.md) |
| Benchmark against reference draws | PosteriorDB | [PosteriorDB](posteriordb.md) |
| Measure the work | `timing`, `measure` | [Timing](timing.md) |

Use the [generated API index](api-index.md) to discover all public methods, including less frequently used compatibility classes. The [modern API contract](modern-api.md) specifies shapes, defaults and numerical semantics. Examples use small budgets for demonstration; successful completion alone is not proof of convergence.
