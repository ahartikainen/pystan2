# Compatibility interfaces and migration

The modern package root is intentionally small. Historical calls remain under `pystan.compatibility`; they do not have the same default axes, method names or derivative return values as the modern facade.

## Original ordered compatibility interface

```python
from pystan.compatibility import StanModel

old_model = StanModel(model_code=model.code)
old_fit = old_model.sampling(data=posterior.data, chains=4, iter=1500, warmup=500, seed=42)
ordered = old_fit.extract(permuted=False)
```

`iter` in `sampling` counts warmup plus sampling iterations, not retained draws per chain. The unpermuted legacy array order is draw, chain, flattened variable (including historical diagnostic columns as applicable). Use the result's methods and [compatibility contract](../API_COMPATIBILITY.md) rather than assuming modern shapes.

## Historical PyStan 2 extraction defaults

```python
from pystan.compatibility import pystan2api as legacy

legacy_model = legacy.StanModel(model_code=model.code)
legacy_fit = legacy_model.sampling(data=posterior.data, chains=4, iter=1500, warmup=500, seed=42)
pooled = legacy_fit.extract(permuted=True)["mu"]
```

`legacy` also provides `stan`, `load_fit`, `load_model`, `load_csv`, diagnostics and R dump helpers. The adapter opts in to the historical permuted extraction defaults; the plain compatibility interface preserves the pre-redesign ordered conventions. Do not assume a permuted draw index is an MCMC trajectory.

## PyStan 3-style local adapter

```python
from pystan.compatibility import pystan3api as stan

p3 = stan.build(model.code, data=posterior.data, random_seed=42)
f3 = p3.sample(num_chains=4, num_warmup=500, num_samples=1000)
print(f3["mu"].shape)
```

The local adapter binds data and seed at build time and uses the same native PyStan runtime. It exposes `build_async`, `sample_async`, `optimize`, `variational`, `pathfinder`, `laplace_sample` and additional extensions documented by its generated signatures. The PyStan 3 extraction convention puts parameter axes before pooled draws; it is not the modern chain-first representation. The local adapter is not an HTTP server or a promise to support every httpstan endpoint.

## Actual upstream PyStan 3

In a separate environment with the official PyStan 3 distribution installed:

```python
import json
from pathlib import Path
import stan

code = Path("exchange.stan").read_text(encoding="utf-8")
data = json.loads(Path("exchange.json").read_text(encoding="utf-8"))
p3 = stan.build(code, data=data, random_seed=42)
f3 = p3.sample(num_chains=4, num_warmup=500, num_samples=1000)
```

In contrast to the local adapter, upstream uses httpstan. Check its installed version's asyncio behavior and supported Stan services. Use its compatible ArviZ adapter (e.g. ArviZ 0.x `az.from_pystan` when supported); do not expect to pass an upstream Fit to our native methods. See [upstream PyStan documentation](https://pystan.readthedocs.io/) and [interoperability](interoperability.md).

## Advanced compatibility and experimental surfaces

The explicit escape hatches `model.native_model`, `posterior.native_bound` and `fit.native_fit` expose backend operations that are intentionally not mirrored in the modern facade. Use the [technical reference](reference.md), [interactive workflows](workflows.md), [standalone derivative reference](function-gradients.md) and [generated index](api-index.md). Experimental SoftAbs RMHMC is available in `pystan.experimental`; it is not a production alternative to native NUTS, and its continuation and timing interfaces differ. See the [benchmark record](posteriordb-benchmark.md).
