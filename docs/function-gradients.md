# Standalone function derivatives (compatibility API)

This page documents the historical combined-return API under
`pystan.compatibility`. For the modern derivative-only and combined methods,
see [Modern Python API](modern-api.md#numerical-functions). The native types,
AD kernels, buffer rules and bundle formats described here also apply to the
modern facade.

Standalone deterministic functions can be differentiated without binding model
data or running a sampler. Scalar `real` results support gradients, Jacobians,
Hessians, Hessian-vector products (HVPs) and contracted third derivatives;
real, complex and tuple results with differentiable coordinates support
Jacobians, Jacobian-vector products
(JVPs) and vector-Jacobian products (VJPs). All these methods support
real, complex and tuple arguments when the selected Stan operations support
the necessary AD instantiations. Non-void calls can be batched, including
seeded RNG functions (value-only).

```python
import numpy as np
import pystan.compatibility as pystan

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
y, jv = functions.transform.jvp([2.0, 3.0], direction=[1.0, 2.0])
# jv == [4.0, 7.0]
y, vj = functions.transform.vjp([2.0, 3.0], cotangent=[1.0, 2.0])
# vj == [10.0, 4.0]
```

Gradient, Jacobian and Hessian accept `(*args, wrt=None, threads=1)`;
`hvp`, `jvp` and `third_product` additionally require the keyword `direction`;
`third_product` accepts optional `second_direction` (defaults to `direction`);
`vjp` requires `cotangent`. All accept the optional `copy=False` described below. Let `N` be the
number of selected real input coordinates and `M` the number of differentiable
real output coordinates (one for a real scalar; two for a complex scalar).

| Method | Result | Supported return types | AD mode |
| --- | --- | --- | --- |
| `gradient` | `(float, ndarray[N])` | `real` | reverse |
| `jacobian` | `(value, ndarray[M, N])` | real, complex, numeric containers, tuples with differentiable fields | reverse |
| `hessian` | `(float, ndarray[N], ndarray[N, N])` | `real` | forward over reverse |
| `hvp` | `(float, ndarray[N], ndarray[N])` | `real` | forward over reverse |
| `third_product` | `(float, ndarray[N], ndarray[N])` | `real` | forward over forward over reverse |
| `jvp` | `(value, ndarray[M])` | same as `jacobian` | forward |
| `vjp` | `(value, ndarray[N])` | same as `jacobian` | reverse |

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
- `third_product` computes the vector `T = grad_x(u.T @ H(x) @ v)` for
  fixed real directions `u` and `v`, each of length `N`. Equivalently,
  `T[i] = sum_jk d³f/(dx_i dx_j dx_k) * u[j] * v[k]`. It evaluates one
  `fvar<fvar<var>>` tape and makes two reverse sweeps, for the gradient and
  the mixed forward coefficient. No dense Hessian or third-order tensor
  is constructed. Both returned derivative vectors have length `N`, including
  zero for empty active inputs. AD tape memory depends on the expression.
  A scalar third directional derivative along `u` is `T @ u` when `v = u`;
  more generally `T @ w` contracts with a third fixed direction `w`.
  This is the derivative with the directions held constant, not a derivative
  of position-dependent direction vectors or a complete RMHMC metric API.
  Some Stan functions lack this nested AD instantiation: unsupported operations
  cause a native compilation error, not a finite-difference fallback.
- `jvp` computes `J @ direction` in one forward-mode evaluation with
  `fvar<double>` inputs. `vjp` computes `J.T @ cotangent` by adding the seed
  to each output variable's adjoint and sweeping the nested tape once.
  Repeated or dependent output variables accumulate seeds, rather than
  replacing them. Neither product allocates a dense Jacobian. `direction`
  has shape `(N,)`, `cotangent` has shape `(M,)`; both are real-valued even
  for complex or mixed tuple inputs/results. The primal retains its original
  shape, including integer fields, while the products are flat float64
  arrays in real coordinate order. An empty output produces an empty JVP
  and a zero VJP of length N; an empty input produces an empty VJP and a
  JVP of length M. A cotangent for a dynamically sized result is checked
  against the actual output length in C++. Unsupported forward-mode or
  reverse-mode operations produce a compile error, not numerical fallback.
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
  Hessians, HVPs, third products and JVPs select the mixed-mode build configuration (JVPs
  use only forward dual numbers); gradients, Jacobians and VJPs use the
  first-order configuration. Model plugins and their ABI
  are unaffected. Functions exposed from a model use the same frozen source
  snapshot.
- RNG, void, integer and all-integer tuple results are rejected by derivative
  methods. Complex or tuple results require `jacobian`, `jvp` or `vjp`, even when the ordinary
  result is scalar; integer fields of a mixed tuple remain in the returned
  primal but do not contribute Jacobian rows. Non-scalar Hessian tensors are not
  exposed. The default transport returns owned NumPy copies; `copy=False`
  opts into borrowed buffers and read-only views when possible. The 1 GiB
  per-call payload limit is not a memory-use guarantee. Dense Jacobians store `M * N` entries, and dense Hessians store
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

`function.batch(*args, method="value", wrt=None, direction=None, cotangent=None,
broadcast=(), threads=1, batch_workers=1, chunk_bytes=64*1024**2,
chunk_rows=4096, result_shape=None)` evaluates a homogeneous batch in bounded
native chunks. Every non-broadcast positional argument has a leading batch dimension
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
| `third_product` | `(B,)`, `(B, N)`, `(B, N)` |
| `jvp` | `(B, *value_shape)`, `(B, M)` |
| `vjp` | `(B, *value_shape)`, `(B, N)` |

HVP, JVP and both third-product directions can be shared `(N,)` or individual
`(B, N)`. Each direction is independently broadcast; omitted second direction
uses the first.
VJP cotangents can be shared `(M,)` or individual `(B, M)`. Overload
resolution happens once; all rows must share the same argument structure and
shapes. Numeric columns infer dtype from the whole column. Tuple columns are
lists/tuples of rows, e.g. `f.score.batch([(2., 3, [1., 2.]), (1., 4, [2., 3.])])`.
A tuple result is stacked recursively fieldwise; an array-of-tuples result
is a list of rows of nested lists/tuples, with matching structural shapes
required across rows. Scalar numeric results are NumPy arrays of the usual
Stan `real`/`int`/`complex` dtype. All-shared or no-argument calls require
explicit `batch_size` (an integer from 0 to 2³²−1); if varying columns also
exist, the declared size must match their common length. Void functions are
not batched. All-shared inputs currently use repeated packed framing when
`copy=True`; borrowed segmented transport can reuse their buffers directly.

### Seeded RNG batches

An `_rng` function requires `seed` and supports optional `chain` (default 1)
in both `batch` and `iter_batch`. RNG methods support `method="value"` only.
Each zero-based row `i` constructs the same pinned Stan RNG as a scalar call
with `seed=seed, chain=chain+i`. Chunk offsets are applied before native
execution, including the first actual row of a dynamically sized result.
This deliberately uses separate streams per row rather than a single
continuously advanced RNG state. The same seed/chain range and input values
provide the same per-row RNG streams on the same compatible build regardless
of worker count, chunk size, transport or materialization. Values also match
when non-RNG arithmetic is deterministic under the chosen thread settings.
No bitwise portability across
Stan/Boost versions, compiler platforms or floating-point configurations is
promised. To resume with a sliced input, use `chain=original_chain+start`;
using the same seed and overlapping chain ranges repeats those streams.
The entire nonempty chain range must fit unsigned 32-bit IDs (1 through
2³²−1); zero rows consume no stream. Seeds are unsigned 32-bit (including 0).

```python
rng = pystan.compile_functions("""
functions {
  real sample_rng(real mu, real sigma) { return normal_rng(mu, sigma); }
  real unit_rng() { return normal_rng(0, 1); }
}
""")
x = np.arange(10.0)
y = rng.sample_rng.batch(x, 1.0, broadcast=1, seed=42, chain=10, batch_workers=4, chunk_rows=3)
np.testing.assert_array_equal(
    y, [rng.sample_rng(a, 1.0, seed=42, chain=10 + i) for i, a in enumerate(x)]
)
z = rng.unit_rng.batch(batch_size=1000, seed=42, chain=100)
```

### Contracted third derivatives

```python
f = pystan.compile_functions("""
functions {
  real cubic(vector x) { return sum(x .* x .* x); }
}
""")
x = np.array([2.0, 3.0])
u = np.array([1.0, 2.0])
v = np.array([3.0, 4.0])
value, gradient, t = f.cubic.third_product(x, direction=u, second_direction=v)
# value == 35, gradient == [12, 27], t == [18, 48]
scalar_third = t @ u  # 114 = D^3 f[u,v,u]
values, gradients, products = f.cubic.batch(
    np.stack([x, x + 1]),
    method="third_product",
    direction=u,
    second_direction=v,
    batch_workers=2,
)
f.cubic.prepare("third_product")
f.save("third-functions.zip")
```

The same `wrt`, streaming, chunk, worker, borrowed-buffer, empty-coordinate
and bundle semantics apply as for HVPs.

For paired warm-call measurements of seeded RNG batching and contracted
third derivatives, run `python -m benchmarks.standalone_rng_third --repeats 5`.
The benchmark checks exact RNG equivalence and analytical derivative
references before reporting median timings.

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
argument, method, direction and cotangent validation still applies. Zero-row batches
cannot establish whether a function's operations compile for a requested AD
type; the first nonempty batch performs that compilation and evaluation.

### Parallel execution and chunk sizing

```python
values, gradients = functions.quadratic.batch(
    X,
    2.0,
    broadcast=1,
    wrt=0,
    method="gradient",
    batch_workers=4,
    chunk_bytes=32 * 1024**2,
    chunk_rows=512,
)
y, jv = functions.transform.batch(
    np.array([[2.0, 3.0], [3.0, 4.0]]),
    method="jvp",
    direction=[1.0, 2.0],
    batch_workers=2,
)
y, vj = functions.transform.batch(
    np.array([[2.0, 3.0], [3.0, 4.0]]),
    method="vjp",
    cotangent=[[1.0, 2.0], [3.0, 4.0]],
    batch_workers=2,
)
```

- Serial rows remain the default (`batch_workers=1`). `threads` then controls
  Stan's internal TBB arena, as before. Set `batch_workers=2` through `256` to
  opt into parallel native rows. This requires `threads=1`: the worker count
  is the total arena budget, not a second multiplicative thread count.
  Nested Stan TBB work shares that arena; row tasks isolate nested work so
  another row cannot interleave its reverse tape on the same thread.
- Every row has a fresh nested reverse-AD scope and independent result/message
  buffers. The C ABI still serializes separate calls into a library (ctypes
  releases the GIL). Parallel workers join before ordered merge. Functions
  must be suitable for concurrent evaluation; seeded RNG batches initialize
  an independent row stream (void batching is unsupported). Independent calls to different libraries may
  run concurrently, so the arena budget is not a process-wide thread limit.
- Successful values, derivatives and buffered Stan `print` messages retain
  input row order. A failure reports the global zero-based row index, even
  across chunks. Parallel rows already scheduled may finish after a failure;
  the lowest recorded failing row is reported. No partial result or buffered
  messages are published if any chunk fails (including shape validation)
  for materialized `batch`. Streaming publishes each successful chunk.
- `chunk_bytes` defaults to 64 MiB and estimates combined encoded input and
  output bytes per native call, excluding message text. `chunk_rows` defaults
  to 4,096 (valid range 1 to 65,536). The actual row count is also bounded by
  the 1 GiB per-call input/output ABI limits. A single row larger than the
  requested target is allowed if it fits the ABI. A dynamically shaped result
  uses the first actual row once to determine its wire size and shape; no
  extra/dummy evaluation occurs. Remaining chunks use that estimate and must
  have equal result shapes, or the batch raises an error.
- With mixed varying/shared arguments, shared arguments and shared derivative
  seeds are encoded once per chunk;
  numerical columns are sliced as views. Native code reconstructs shared
  input per row, with scratch storage per worker on the parallel path.
  Numeric outputs are stacked once per chunk and copied into the final
  preallocated arrays; tuple fields are handled recursively. The materialized
  output retains the previous 1 GiB wire-size limit. Use `iter_batch` for
  larger aggregate outputs. The chunk target is **not**
  a bound on process RSS, message buffers, autodiff arenas, the input columns,
  or final result arrays. More workers may use more AD/scratch memory.
- Parallel execution is opt-in because it can be slower for small/cheap
  rows. All native calls continue to use additive standalone ABI-1 symbols;
  older cached libraries without parallel entry points must be recompiled.
  Model and inference ABIs remain unchanged.

## Persistent function collections

`StanFunctions.save(path)` writes an atomic portable source ZIP with the
frozen Stan source/include snapshot, pinned Stan/Math version, stanc options,
build profile, CPU target, LTO setting, source checksums and a manifest of
successfully prepared derivative variants. No Python pickle, model data,
absolute build-cache paths or native binary files are stored. Use only bundles
from trusted sources: checksums detect accidental corruption, not authenticity.

```python
functions.quadratic.prepare("gradient", wrt=0)
functions.quadratic.prepare("hvp", wrt=0)
functions.save("functions.zip")
restored = pystan.load_functions("functions.zip", warm=True)
assert restored.prepared_derivatives == functions.prepared_derivatives
```

`prepare(method, wrt=...)` builds an AD variant without calling a function or
requiring an example input. For overloaded functions call `.overload(*types)`
first. The `prepared_derivatives` property reports successful builds/loads in
this collection. `pystan.load_functions(...)` and `StanFunctions.load(...)`
accept a local `stan_home`, `build_jobs`, `build_profile`, `cpu_target`, and
`lto` overrides. The default `warm=False` keeps saved derivatives lazy;
`warm=True` prepares each saved derivative using the current toolchain and
cache. Saving a lazily restored collection preserves its saved variants.
The native libraries are **not embedded**: a compatible local cache reuses
compiled artifacts, while a different toolchain or missing cache rebuilds
from the frozen sources. A prepared pinned Stan installation and compiler are
still required. Custom C++ headers and external callbacks are unsupported.

## Borrowed numerical buffers

Every single-call and batch method accepts `copy=False`. With the pinned
standalone native library, a segmented ABI path borrows C-contiguous inputs
with canonical little-endian wire dtypes (float64, complex128, int64). It
passes dimension headers and array buffers separately, keeps all owners alive
for the synchronous call, and does not assemble a complete copied numerical
wire payload. Shared argument segments are reused directly. Noncontiguous
inputs, incompatible dtype/byte order and nested shape headers can require
copies; highly fragmented inputs or older libraries fall back to packed
transport. **Do not mutate, resize or invalidate borrowed inputs during a call
or while their batch iterator is active.** The default `copy=True` retains
snapshot packing semantics and writable outputs.

The borrowed native call transfers its encoded output allocation to Python.
Compatible scalar/vector/matrix leaves and derivative arrays can be NumPy
views with a native allocation owner; these are read-only and remain valid
until the last derived view is released. Compatible homogeneous batch rows
can use strided views skipping per-row headers. Integer narrowing to int32,
nested-array stacking and materializing across multiple chunks still allocate
arrays. `copy=False` is a best-effort transport optimization, not a guarantee
of C-contiguous output or of zero copies throughout Stan: Eigen objects,
autodiff tapes, native result encoding, and parallel ordered merging still
require allocations. Use `array.copy()` for an independent writable array.
Small functions may be slower because of segment descriptor overhead.

```python
value, g, h = functions.quadratic.hessian(x, 2.0, wrt=0, copy=False)
assert not g.flags.writeable
writable = g.copy()
```

## Streaming batch results

`iter_batch(*args, **kwargs)` accepts the same options as `batch`, including
all eight methods, broadcast, derivative directions, seed/chain and thread/chunk options,
empty-result shape declarations and `copy=False`. It lazily yields
`FunctionBatchChunk(start, stop, result)` in original order. `start` and `stop`
are half-open global row indices, and `result` has the same structure as
`batch`, with leading size `stop - start`. For dynamic result shapes, the
first real row is a one-row chunk; it is not evaluated twice. A zero-row
stream yields no chunks after normal type/shape validation. `batch(...,
stream=True)` also returns a chunk iterator, but performs validation and any
required compilation immediately. Prefer `iter_batch` for full laziness.

```python
X = np.arange(10000.0).reshape(1000, 10)
out = np.lib.format.open_memmap("gradients.npy", mode="w+", dtype="float64", shape=X.shape)
for chunk in functions.quadratic.iter_batch(
    X,
    2.0,
    broadcast=1,
    wrt=0,
    method="gradient",
    chunk_rows=128,
    copy=False,
):
    values, gradients = chunk.result
    out[chunk.start : chunk.stop] = gradients
out.flush()
```

Each chunk is subject to the 1 GiB native wire limit, but the aggregate stream
is not. No full-size result array is allocated. Earlier successful chunks
and their Stan messages remain published if a later row fails; the failure
uses its global row index. Result shapes must remain homogeneous across
chunks. Stop early or call the iterator's `close()` to avoid future native
calls. The iterator retains normalized input columns, not a stream of input
rows; keep their storage valid and unmodified for the whole iteration. The
caller controls how many yielded chunks to retain. Chunk budgets estimate
encoded sizes and are not hard process-memory limits. RNG streams and
third-product directions retain their global row semantics across chunks.


## Validation

The native tests require the pinned Stan 2.40.0 / Math 5.4.0 tree.

```sh
python -m pytest -q tests/test_functions.py tests/test_function_gradient.py tests/test_function_jacobian_hessian.py tests/test_function_hvp_batch.py tests/test_function_structured.py tests/test_function_empty.py tests/test_function_products_parallel.py tests/test_function_streaming.py tests/test_function_rng_third.py -m 'not native'
PYSTAN_RUN_NATIVE=1 python -m pytest -v tests/test_functions.py tests/test_function_gradient.py tests/test_function_jacobian_hessian.py tests/test_function_hvp_batch.py tests/test_function_structured.py tests/test_function_empty.py tests/test_function_products_parallel.py tests/test_function_streaming.py tests/test_function_rng_third.py -m native
```

The native tests compare analytical scalar and container derivatives, selected
argument order, overloads, normalized probability functions, empty arrays,
repeated output variables, nonlinear mixed partials and recovery after a
rejected evaluation, parallel/chunked equivalence and matrix-free products. A method-specific build error is raised when a requested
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


For the matrix-free and parallel extensions, run:

```sh
python -m benchmarks.standalone_parallel --repeats 5 --output standalone-parallel-benchmark.json
```

This compares dense Jacobian multiplication against JVP and VJP for several
input/output dimensions, serial and parallel batches of a nonlinear gradient,
and two chunk budgets for a large numeric input. It validates the results
before timing, warms the libraries, alternates the order of variants and records
all timings. The chunk memory measurement uses Python `tracemalloc`, excluding
preallocated inputs and native AD memory; it is not process RSS. For comparable
results use a fixed BLAS thread count (for example `OPENBLAS_NUM_THREADS=1`),
worker count and native build profile, and avoid concurrent compilation.


For borrowed numerical transport and streamed output, run:

```sh
python -m benchmarks.standalone_streaming --repeats 5 --output standalone-streaming-benchmark.json
```

The benchmark checks copied/borrowed results before paired timing, comparing
large vectors, gradients, shared input and a chunk-wise reduction without a
full output allocation. Python `tracemalloc` excludes native allocation
ownership, so it measures the Python-side effect only, not process RSS.
