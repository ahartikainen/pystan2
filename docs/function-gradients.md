# Standalone function derivatives (experimental)

Standalone deterministic real-valued functions can be differentiated without
binding model data or running a sampler. Scalar `real` results support gradients,
Jacobians, Hessians and Hessian-vector products (HVPs); real-valued container
results support Jacobians. All deterministic numerical calls can be batched.

```python
import numpy as np
import pystan

functions = pystan.compile_functions("""
functions {
  real quadratic(vector x, data real scale) {
    return scale * dot_self(x);
  }
  vector transform(vector x) {
    return [square(x[1]), x[1] * x[2]]';
  }
}
""")
x = np.array([1.0, 2.0, 3.0])
value, gradient = functions.quadratic.gradient(x, 2.0, wrt=0)
# value == 28.0; gradient == [4.0, 8.0, 12.0]
value, gradient, hessian = functions.quadratic.hessian(x, 2.0, wrt=0)
# hessian == 4 * np.eye(3)
value, gradient, hv = functions.quadratic.hvp(x, 2.0, wrt=0, direction=[1.0, 0.0, -1.0])
# hv == [4., 0., -4.]
y, jacobian = functions.transform.jacobian([2.0, 3.0])
# y == [4.0, 6.0]; jacobian == [[4.0, 0.0], [3.0, 2.0]]
```

Gradient, Jacobian and Hessian accept `(*args, wrt=None, threads=1)`;
`hvp` additionally requires the keyword `direction`. Let `N` be the
number of selected input scalars and `M` the number of real output elements
(one for a scalar).

| Method | Result | Supported return types | AD mode |
| --- | --- | --- | --- |
| `gradient` | `(float, ndarray[N])` | `real` | reverse |
| `jacobian` | `(value, ndarray[M, N])` | real, vector, row_vector, matrix, real-valued arrays | reverse |
| `hessian` | `(float, ndarray[N], ndarray[N, N])` | `real` | forward over reverse |
| `hvp` | `(float, ndarray[N], ndarray[N])` | `real` | forward over reverse |

- Jacobian rows are output coordinates, columns are input coordinates:
  `J[i, j] = d y_flat[i] / d x_flat[j]`. The value itself retains its
  original scalar or container shape, including empty dimensions that
  are representable by Stan. For a matrix result the derivative has shape
  `(rows * cols, N)`, not `(rows, cols, N)`.
- Hessian entries are `H[i, j] = d² f / (d x_flat[i] d x_flat[j])`.
  Hessians use Stan Math's mixed-mode `hessian` functor with one seeded
  evaluation per active scalar. Values and both derivative orders are
  computed together. No finite differences or post-hoc symmetrization are
  used. These are derivatives of the implemented floating-point expression,
  not exact real arithmetic. Higher-order AD is not supported by every
  Stan operation, particularly some solvers or parallel operations.
- `hvp` computes `H @ direction` using one evaluation on a mixed-mode tape
  and two reverse sweeps (one for the gradient and one for the directional
  derivative). The input direction is a rank-one vector of length `N`
  in selected argument/C order. No dense Hessian is constructed, and both
  derivative outputs contain `N` entries. Tape storage depends on the
  Stan expression; the transport and derivative output scale linearly in `N`.
  Empty active containers return empty gradient and HVP arrays.
- `wrt` is one zero-based positional argument index or a sequence of unique
  indices. If omitted, every non-integer argument is selected. Keep Stan
  `data` arguments passive by specifying `wrt`; some data-only or otherwise
  nondifferentiable functions cannot be compiled with AD types. No numerical
  fallback is attempted. Integer-valued arguments are always passive.
- Active scalars, vectors, row vectors, matrices and homogeneous nested
  arrays are flattened in NumPy C order, in the order specified by `wrt`.
  For example, `wrt=(2, 0)` concatenates argument 2's flattened gradient
  before argument 0's; the Jacobian columns and both Hessian axes follow
  the same order. Overload resolution is identical to ordinary calls;
  use `.overload(...)` when necessary.
- Jacobians use one reverse sweep per output coordinate on a shared tape,
  resetting adjoints between sweeps. Empty input or output coordinates
  produce appropriately shaped empty derivative arrays. For Hessians,
  Stan evaluates the primal even when there are no active input elements.
  Stan `print` messages are returned once per successful call, including
  a Hessian call involving multiple directional evaluations.
- Each overload/active-index/method combination is compiled lazily and cached.
  The value-only function library is unchanged. The derivative variants
  reuse the standalone C ABI, native thread arena and nested AD scope.
  Hessians and HVPs select the second-order build configuration; gradients and
  Jacobians use the first-order configuration. Model plugins and their ABI
  are unaffected. Functions exposed from a model use the same frozen source
  snapshot.
- RNG, void and integer results are rejected by all derivative methods. Non-scalar
  outputs require `jacobian`; vector-output Hessian tensors are not exposed. Complex and tuple
  overloads are not yet exposed. As with ordinary standalone calls, the native
  transport copies values, and the 1 GiB payload limit is not a memory-use
  guarantee. Dense Jacobians store `M * N` entries, and dense Hessians store
  `N * N` entries. Prefer smaller selected argument sets when possible.

## Native batches

`function.batch(*args, method="value", wrt=None, direction=None,
broadcast=(), threads=1)` evaluates a homogeneous batch in a single native
call. Every non-broadcast positional argument has a leading batch dimension
`B` followed by its usual Stan shape. Use `broadcast=(...)` to share arguments
across rows; this does not change whether they are differentiated. One integer
is also accepted for `broadcast`. For example:

```python
X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
values = functions.quadratic.batch(X, 2.0, broadcast=1)
values, gradients = functions.quadratic.batch(
    X,
    2.0,
    broadcast=1,
    method="gradient",
    wrt=0,
)
values, gradients, hv = functions.quadratic.batch(
    X,
    2.0,
    broadcast=1,
    method="hvp",
    wrt=0,
    direction=[1.0, 0.0, -1.0],
)
# values.shape == (2,), gradients.shape == hv.shape == (2, 3)
```

| Method | Batched result shapes |
| --- | --- |
| `value` | `(B, *value_shape)` |
| `gradient` | `(B,)`, `(B, N)` |
| `jacobian` | `(B, *value_shape)`, `(B, M, N)` |
| `hessian` | `(B,)`, `(B, N)`, `(B, N, N)` |
| `hvp` | `(B,)`, `(B, N)`, `(B, N)` |

HVP directions can be shared `(N,)` or individual `(B, N)`. Overload
resolution happens once; all rows must share the same argument shapes/dtypes
and have the same output shape. Scalar results are NumPy arrays of the usual
Stan `real`/`int` dtype. Empty batches, all-shared/no-argument calls, RNG and
void functions are not supported by this initial batch API. Empty *coordinate*
dimensions are supported. For RNG functions use ordinary seeded calls.

The native loop uses one lock and TBB arena for the whole batch and a fresh
nested reverse-AD scope for each evaluation. Rows execute sequentially;
`threads` controls internal Stan parallelism, not parallel execution of rows.
Messages are returned in row order after successful native execution. A Stan
exception reports its zero-based row index and returns no partial result or
buffered messages. Python rejects unequal result shapes instead of producing
an object array. Both input and output payloads must fit the existing 1 GiB
limit; chunk very large batches explicitly. Shared inputs are transmitted in
each row and output is copied into NumPy arrays, not zero-copy. This is an
additive standalone ABI-1 symbol; existing scalar calls remain compatible.

## Validation

The native tests require the pinned Stan 2.40.0 / Math 5.4.0 tree.

```sh
python -m pytest -q tests/test_function_gradient.py tests/test_function_jacobian_hessian.py tests/test_function_hvp_batch.py -m 'not native'
PYSTAN_RUN_NATIVE=1 python -m pytest -v tests/test_function_gradient.py tests/test_function_jacobian_hessian.py tests/test_function_hvp_batch.py -m native
```

The native tests compare analytical scalar and container derivatives, selected
argument order, overloads, normalized probability functions, empty arrays,
repeated output variables, nonlinear mixed partials and recovery after a
rejected evaluation. A method-specific build error is raised when a requested
AD instantiation is unsupported by the native compiler.
