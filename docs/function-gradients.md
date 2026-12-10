# Standalone function derivatives (experimental)

Standalone deterministic functions can be differentiated without binding model
data or running a sampler. Scalar `real` results support gradients, Jacobians,
Hessians and Hessian-vector products (HVPs); real, complex and tuple results
with differentiable coordinates support Jacobians. All these methods support
real, complex and tuple arguments when the selected Stan operations support
the necessary AD instantiations. Deterministic non-void calls can be batched.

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
number of selected real input coordinates and `M` the number of differentiable
real output coordinates (one for a real scalar; two for a complex scalar).

| Method | Result | Supported return types | AD mode |
| --- | --- | --- | --- |
| `gradient` | `(float, ndarray[N])` | `real` | reverse |
| `jacobian` | `(value, ndarray[M, N])` | real, complex, numeric containers, tuples with differentiable fields | reverse |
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
  indices. If omitted, every argument containing real or complex coordinates is selected. Keep Stan
  `data` arguments passive by specifying `wrt`; some data-only or otherwise
  nondifferentiable functions cannot be compiled with AD types. No numerical
  fallback is attempted. Integer-valued arguments and integer tuple fields
  are always passive. `wrt` selects whole positional arguments, not individual
  tuple fields.
- Active scalars, vectors, row vectors, matrices and homogeneous nested
  arrays are flattened in NumPy C order, in the order specified by `wrt`.
  Complex elements contribute two adjacent coordinates (real, imaginary),
  and tuples are visited in field order, recursively, skipping integer leaves.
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
- RNG, void, integer and all-integer tuple results are rejected by derivative
  methods. Complex or tuple results require `jacobian`, even when the ordinary
  result is scalar; integer fields of a mixed tuple remain in the returned
  primal but do not contribute Jacobian rows. Non-scalar Hessian tensors are not
  exposed. As with ordinary standalone calls, the native
  transport copies values, and the 1 GiB payload limit is not a memory-use
  guarantee. Dense Jacobians store `M * N` entries, and dense Hessians store
  `N * N` entries. Prefer smaller selected argument sets when possible.

## Complex and tuple coordinates

Complex AD is performed over the real coordinates of the function, not over a
complex analytic derivative. It works for non-holomorphic operations such as
conjugation when Stan supports the operation's AD types. For a complex function
`f(z)` the returned Jacobian is that of `(Re f, Im f)` with respect to
`(Re z, Im z)`, with `float64` derivative arrays:

```python
f = pystan.compile_functions("""
functions {
  complex squared(complex z) { return z*z; }
  real energy(complex z) { return square(get_real(z)) + square(get_imag(z)); }
  real score(tuple(real, int, vector) x) {
    return square(x.1) + x.2 * dot_self(x.3);
  }
  tuple(real, complex) combined(real x) {
    return (square(x), to_complex(x, x*x*x));
  }
}
""")
y, j = f.squared.jacobian(2 + 3j)
# y == -5+12j; j == [[4., -6.], [6., 4.]]
value, g, h = f.energy.hessian(2 + 3j)
# value == 13.; g == [4., 6.]; h == 2 * np.eye(2)
value, g, h = f.score.hessian((2.0, 3, [1.0, 2.0]))
# value == 19.; g == [4., 6., 12.]; h == np.diag([2., 6., 6.])
y, j = f.combined.jacobian(2.0)
# y == (4., 2+8j); j[:, 0] == [4., 1., 12.]
```

For complex matrices the coordinates of the first row precede those of the
second row, and the real coordinate of each element precedes its imaginary
coordinate. For nested tuples and arrays of tuples, fields are visited recursively
in the existing array/field order. An integer field is returned as an integer
but is omitted from both derivative axes. HVP directions must be real vectors
in exactly this coordinate order. Neither complex-valued Hessians nor
Wirtinger derivatives are exposed. These capabilities are only for standalone
functions, not a change to model draw extraction or parameter constraints.

## Native batches

`function.batch(*args, method="value", wrt=None, direction=None,
broadcast=(), threads=1, result_shape=None)` evaluates a homogeneous batch in a single native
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
resolution happens once; all rows must share the same argument structure and
shapes. Numeric columns infer dtype from the whole column. Tuple columns are
lists/tuples of rows, e.g. `f.score.batch([(2., 3, [1., 2.]), (1., 4, [2., 3.])])`.
A tuple result is stacked recursively fieldwise; an array-of-tuples result
is a list of rows of nested lists/tuples, with matching structural shapes
required across rows. Scalar numeric results are NumPy arrays of the usual
Stan `real`/`int`/`complex` dtype. All-shared/no-argument calls, RNG and void
functions remain unsupported. For RNG functions use ordinary seeded calls.

### Empty inputs and zero-row batches

An empty Python sequence has no element dtype. In a selected Stan signature,
empty numeric values are normalized to the declared type (`int32`, `float64`,
`complex128`), including NumPy's default-float empty arrays supplied to integer
arrays. Nonempty floating-point values are never truncated to integers. If
multiple overloads have equal cost for an untyped empty list, select an exact
signature with `overload(...)`; a typed NumPy array retains its dtype preference.
Missing trailing dimensions after an empty axis are completed with zeros. An
explicit matrix shape such as `(0, 5)` or `(5, 0)` is retained, but an empty
outer Stan array cannot retain the shapes of nonexistent children.

Distinguish a nonempty batch with zero coordinates from a batch with zero rows:

```python
# Three evaluations of a vector-valued input with zero coordinates.
x = np.empty((3, 0))
v, g, h = functions.quadratic.batch(x, 2.0, broadcast=1, wrt=0, method="hessian")
# v.shape == (3,), g.shape == (3, 0), h.shape == (3, 0, 0)

# Zero evaluations, each with a three-coordinate input shape.
x = np.empty((0, 3))
v, g, h = functions.quadratic.batch(x, 2.0, broadcast=1, wrt=0, method="hessian")
# v.shape == (0,), g.shape == (0, 3), h.shape == (0, 3, 3)
y, j = functions.transform.batch(x, method="jacobian", result_shape=(2,))
# y.shape == (0, 2), j.shape == (0, 2, 3)
```

A zero-row batch does not evaluate a dummy input or compile a derivative
variant. Scalar result shapes are known from the signature; for dynamic numeric
containers, `result_shape` specifies the per-row shape, without the batch axis.
For tuple results, provide a tuple/list of field shapes (scalar fields use `()`
or `None`); for arrays of tuples, provide a nested sequence of element shape
specifications, with `[]` for an empty array. All-scalar tuples can infer their
shapes without `result_shape`. An array-of-tuples result remains an empty list
for zero rows. The supplied result shape is a declaration by the caller, not
an evaluated or validated function output. `result_shape` is accepted only for
zero-row batches.

The derivative input size is inferred from explicit numeric column dimensions
and broadcast values, or from fixed scalar tuple fields. For a varying tuple
with differentiable dynamically sized fields and no rows, there is no way to
infer their dimensions. Broadcast that argument or exclude it using `wrt` if
another active argument is present. For an empty array-of-tuples column, use an
explicit shaped ndarray when nonzero per-row array extents are needed. All
argument, method and HVP-direction validation still applies. Zero-row batches
cannot establish whether a function's operations compile for a requested AD
type; the first nonempty batch performs that compilation and evaluation.

The native loop uses one lock and TBB arena for the whole batch and a fresh
nested reverse-AD scope for each evaluation. Rows execute sequentially;
`threads` controls internal Stan parallelism, not parallel execution of rows.
Messages are returned in row order after successful native execution. A Stan
exception reports its zero-based row index and returns no partial result or
buffered messages. Python rejects unequal result shapes instead of producing
an object array. Both input and output payloads must fit the existing 1 GiB
limit; chunk very large batches explicitly. Batch row views are produced lazily,
and shared arguments (including a shared HVP direction) are encoded once per
batch. Native code reconstructs each row in a reused scratch buffer and still
decodes and evaluates the shared value for each row. Output is copied into
NumPy arrays, not zero-copy. The compact shared-argument entry point is an additive standalone ABI-1 symbol;
existing scalar and legacy framed batch calls remain compatible.

## Validation

The native tests require the pinned Stan 2.40.0 / Math 5.4.0 tree.

```sh
python -m pytest -q tests/test_functions.py tests/test_function_gradient.py tests/test_function_jacobian_hessian.py tests/test_function_hvp_batch.py tests/test_function_structured.py tests/test_function_empty.py -m 'not native'
PYSTAN_RUN_NATIVE=1 python -m pytest -v tests/test_functions.py tests/test_function_gradient.py tests/test_function_jacobian_hessian.py tests/test_function_hvp_batch.py tests/test_function_structured.py tests/test_function_empty.py -m native
```

The native tests compare analytical scalar and container derivatives, selected
argument order, overloads, normalized probability functions, empty arrays,
repeated output variables, nonlinear mixed partials and recovery after a
rejected evaluation. A method-specific build error is raised when a requested
AD instantiation is unsupported by the native compiler.


## Reproducible performance benchmark

```sh
python -m benchmarks.standalone --repeats 5 --output standalone-benchmark.json
```

Set `PYSTAN_STAN_HOME` to an installed pinned Stan source tree (or pass
`--stan-home`). The benchmark compares scalar calls to batched calls for all
five methods, real/complex/tuple Jacobians, dense Hessians to HVPs at multiple
dimensions, and legacy repeated to compact shared-argument wire layouts in
the same library. Correctness is checked before timing; libraries are warmed,
and paired timing order alternates. The JSON includes every timed repetition,
median/min/max times, compiler and platform information, and exact payload
sizes. Python packing peak is measured separately with `tracemalloc`, not
process RSS or native AD allocation. Cold value-library setup time is reported
separately. Do not interpret a synthetic quadratic or shared-dot result as a
speed guarantee for expensive user functions. Run without other builds or
benchmarks for a meaningful comparison.
