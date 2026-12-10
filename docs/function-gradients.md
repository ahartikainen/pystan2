# Standalone function derivatives (experimental)

Standalone deterministic real-valued functions can be differentiated without
binding model data or running a sampler. Scalar `real` results support gradients,
Jacobians and Hessians; real-valued container results support Jacobians.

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
y, jacobian = functions.transform.jacobian([2.0, 3.0])
# y == [4.0, 6.0]; jacobian == [[4.0, 0.0], [3.0, 2.0]]
```

All three methods accept `(*args, wrt=None, threads=1)`. Let `N` be the
number of selected input scalars and `M` the number of real output elements
(one for a scalar).

| Method | Result | Supported return types | AD mode |
| --- | --- | --- | --- |
| `gradient` | `(float, ndarray[N])` | `real` | reverse |
| `jacobian` | `(value, ndarray[M, N])` | real, vector, row_vector, matrix, real-valued arrays | reverse |
| `hessian` | `(float, ndarray[N], ndarray[N, N])` | `real` | forward over reverse |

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
  Hessians select the second-order build configuration; gradients and
  Jacobians use the first-order configuration. Model plugins and their ABI
  are unaffected. Functions exposed from a model use the same frozen source
  snapshot.
- RNG, void and integer results are rejected by all three methods. Non-scalar
  outputs require `jacobian`; vector-output Hessian tensors, Hessian-vector
  products and native batching are planned separately. Complex and tuple
  overloads are not yet exposed. As with ordinary standalone calls, the native
  transport copies values, and the 1 GiB payload limit is not a memory-use
  guarantee. Dense Jacobians store `M * N` entries, and dense Hessians store
  `N * N` entries. Prefer smaller selected argument sets when possible.

## Validation

The native tests require the pinned Stan 2.40.0 / Math 5.4.0 tree.

```sh
python -m pytest -q tests/test_function_gradient.py tests/test_function_jacobian_hessian.py -m 'not native'
PYSTAN_RUN_NATIVE=1 python -m pytest -v tests/test_function_gradient.py tests/test_function_jacobian_hessian.py -m native
```

The native tests compare analytical scalar and container derivatives, selected
argument order, overloads, normalized probability functions, empty arrays,
repeated output variables, nonlinear mixed partials and recovery after a
rejected evaluation. A method-specific build error is raised when a requested
AD instantiation is unsupported by the native compiler.
