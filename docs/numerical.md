# Numerical evaluation and differentiation

## A differentiable log density

```python
import numpy as np

f = posterior.log_density
q = np.zeros(posterior.num_unconstrained_parameters)
v = np.ones_like(q)
print(posterior.unconstrained_parameter_names)
print(f(q), f.gradient(q))
value, gradient = f.value_and_gradient(q)
```

The input is a real vector in Stan's unconstrained coordinate system, not a dictionary of constrained parameters. Use `posterior.unconstrain(parameters)` to convert constrained values, and `posterior.constrain(q)` for the inverse. The default density includes the change-of-variables Jacobian and drops parameter-independent terms where allowed. Use `f.with_options(drop_constants=False, jacobian_adjustment=True)` to request all available terms. This is not a normalized posterior density and does not restore constants omitted by the Stan program.

## Derivative contract

| Quantity | Derivative only | Combined computation |
| --- | --- | --- |
| Gradient | `gradient(q)` | `value_and_gradient(q)` |
| Jacobian | `jacobian(q)` | `value_and_jacobian(q)` |
| Hessian | `hessian(q)` | `value_gradient_hessian(q)` |
| Hessian-vector product | `hvp(q, direction=v)` | `value_gradient_hvp(q, direction=v)` |
| JVP | `jvp(q, direction=v)` | `value_and_jvp(q, direction=v)` |
| VJP | `vjp(q, cotangent=w)` | `value_and_vjp(q, cotangent=w)` |
| Contracted third derivative | `third_derivative_product(q, direction=v)` | `value_gradient_third_derivative_product(q, direction=v)` |

For a scalar target and N real inputs, gradient and HVP have shape `(N,)`, Hessian `(N, N)`, and Jacobian `(1, N)`. A vector-valued function with M real outputs has Jacobian `(M, N)`. The third product contracts the first two tensor axes with fixed directions; it is not a dense rank-three tensor. Compile with `derivatives="second"` or `"third"` for the corresponding exact bound-model derivatives. Bound models also allow explicitly approximate `derivative_method="numerical"` for Hessian/HVP. Do not mix numerical and exact derivatives silently in an external sampler.

## Batches and streaming

```python
positions = np.tile(q, (1000, 1))
values, gradients = f.batch(positions, method="value_and_gradient", batch_workers=2)
for chunk in f.iter_batch(positions, method="gradient", chunk_rows=128, copy=False):
    print(chunk.start, chunk.stop, chunk.result.shape)
```

Batches add a leading row axis; no implicit flattening of the model vector. `chunk_bytes` estimates temporary buffer size (default 64 MiB), not total resident memory. `copy=False` can borrow suitable aligned C-contiguous float64 buffers; do not mutate them while native code reads them. Zero-row materialized batches retain the known shape, empty streams yield no chunks. Reusing the bound context amortizes initialization and persistent worker setup. Standalone function methods use the same names, with `wrt` and overload selection for individual differentiable inputs. See [standalone functions and extensions](extensions.md), [complete derivative reference](function-gradients.md), and [timing](timing.md).
