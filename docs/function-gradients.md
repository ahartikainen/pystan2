# Standalone reverse-mode gradients (experimental)

Standalone functions with deterministic scalar `real` results can be
differentiated without binding model data or running a sampler.

```python
import numpy as np
import pystan

functions = pystan.compile_functions("""
functions {
  real quadratic(vector x, data real scale) {
    return scale * dot_self(x);
  }
}
""")
x = np.array([1.0, 2.0, 3.0])
value, gradient = functions.quadratic.gradient(x, 2.0, wrt=0)
# value == 28.0; gradient == [4.0, 8.0, 12.0]
```

- `gradient(*args, wrt=None, threads=1)` returns a Python float and a
  one-dimensional float64 NumPy array. It uses Stan reverse-mode AD, not
  finite differences. This differentiates the implemented floating-point
  expression; it is not exact real arithmetic.
- `wrt` is one zero-based positional argument index or a sequence of unique
  indices. If omitted, every non-integer argument is selected. Keep Stan
  `data` arguments passive by specifying `wrt`; some data-only or otherwise
  nondifferentiable functions cannot be compiled with AD types. No numerical
  fallback is attempted. Integer-valued arguments are always passive.
- Active scalars, vectors, row vectors, matrices and homogeneous nested
  arrays are flattened in NumPy C order, in the order specified by `wrt`.
  For example, `wrt=(2, 0)` concatenates argument 2's flattened gradient
  before argument 0's. Overload resolution is identical to ordinary calls;
  use `.overload(...)` when necessary.
- Each overload/active-index combination is compiled lazily and cached.
  The value-only function library is unchanged. The derivative variant
  reuses the standalone C ABI, native thread arena and nested AD scope.
  Model plugins and their ABI are unaffected. Functions exposed from a
  model use the same frozen source snapshot.
- RNG, void, integer and non-scalar results are rejected by `gradient`
  in this stage. Jacobians, Hessians, HVPs and native batching are planned
  separately. As with ordinary standalone calls, the native transport
  copies values, and the 1 GiB payload limit is not a memory-use guarantee.

## Validation

The new native tests require the pinned Stan 2.40.0 / Math 5.4.0 tree.

```sh
python -m pytest -q tests/test_function_gradient.py -m 'not native'
PYSTAN_RUN_NATIVE=1 python -m pytest -v tests/test_function_gradient.py -m native
```

The native tests cover analytical scalar, vector, matrix and nested-array
derivatives, selected argument order, overloads, normalized probability
functions, empty arrays and recovery after a rejected evaluation.
