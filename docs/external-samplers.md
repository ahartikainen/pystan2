# External sampling and numerical algorithms

A compiled Stan target can be evaluated independently of Stan's inference services. The simplest integration uses the modern `posterior.log_density` callable. Keep sampling in unconstrained coordinates with the Jacobian adjustment enabled. Map retained positions back to constrained variables for analysis.

## A small, independent sampler adapter

The [runnable random-walk Metropolis example](../examples/external_sampler.py) implements a symmetric Gaussian proposal and the log acceptance ratio. It is intentionally a small demonstration, not a replacement for a tuned adaptive MCMC implementation.

```python
import numpy as np
from examples.external_sampler import random_walk

f = posterior.log_density
q0 = np.zeros(posterior.num_unconstrained_parameters)
positions, accepted = random_walk(f, q0, draws=1000, warmup=200, scale=0.5, seed=42)
constrained = [posterior.constrain(q) for q in positions]
print(accepted.mean())
```

Repeated positions after rejection must remain in the chain. For a real comparison, run independent chains, validate initialization, diagnose mixing and keep warmup separate. A sampler expecting a log-density/gradient pair can call `f.value_and_gradient(q)`. A minimizer instead expects a loss and its gradient; negate both.

```python
from scipy.optimize import minimize


def objective(q):
    lp, grad = f.value_and_gradient(q)
    return -lp, -grad


opt = minimize(objective, q0, jac=True, method="L-BFGS-B")
```

The minimized target here includes the transformation Jacobian by default. Change it explicitly if that is not your intended mode. For Hessian-based methods, use the matching build and derivative convention. Avoid repeated calls for value and gradient when a combined method exists. Construct labeled output with xarray or ArviZ using real chain/draw axes, for example:

```python
import xarray as xr

# One chain of scalar mu from the normal model; not enough chains for R-hat.
ds = xr.Dataset({"mu": (("chain", "draw"), [[row["mu"] for row in constrained]])})
```

## Other engines and adapters

The compatibility `model.native_model.sample_external(adapter, data, seed=...)` invokes an adapter with the original native `BoundModel` protocol. That protocol uses combined derivative returns and different option names; see [technical reference](reference.md). It is not the modern callable interface. The optional `model.native_model.sample_nutpie(data, ...)` uses nutpie's own BridgeStan compiler for self-contained default Stan source; it is a separate build, not a shared PyStan binary. Install a supported nutpie version separately. This route is optional and is not part of the core sampler validation guarantee. No external sampler is required to use our numerical APIs.

Use [timing](timing.md) for identical workload, initialization, time windows and hardware when benchmarking an adapter against native services.
