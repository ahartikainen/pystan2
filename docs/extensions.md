# User-defined functions and native extensions

## Stan functions outside inference

```python
import pystan

functions = pystan.compile_functions("""
functions {
  real quadratic(real x) { return 2 * x * x; }
  vector pair(real x) { vector[2] z; z[1] = x; z[2] = x*x; return z; }
}
""")
f = functions.quadratic
print(f(3.0), f.gradient(3.0), f.value_gradient_hessian(3.0))
print(functions.pair.jacobian(3.0))
f.prepare("gradient")  # separate first derivative build from timing
print(f.signatures, functions.build_info, functions.timing)
functions.save("functions.zip")
restored = pystan.load_functions("functions.zip")
```

`compile_functions(file=...)` accepts a functions block or full Stan program. `model.expose_functions()` extracts supported functions from a compiled model. The registry exposes `unsupported`, overload selection through `f.overload(...)`, prepared derivative kernels and native library information. Use `wrt` for differentiating chosen arguments. RNG functions require an explicit seed when reproducibility matters and are not differentiable. Batch argument layout, tuple/complex coordinates, overloads, RNG, shape edge cases, higher derivatives and streaming are documented in the [function reference](function-gradients.md) and [technical reference](reference.md). The modern derivative-only/combined distinction applies even when the older examples return tuples from `gradient()`.

## External C++ implementation

Ordinary Stan functions should be the first choice. If you need a native implementation not expressed in Stan, declare its signature in the program:

```stan
functions { real scaled_square(real x); }
parameters { real x; }
model { target += -scaled_square(x); }
```

Save the implementation as `functions.hpp`:

```cpp
#pragma once
namespace pystan_model_namespace {
template <typename T>
auto scaled_square(const T& x, std::ostream*) { return 2.0 * x * x; }
}
```

```python
model = pystan.compile_model(file="model.stan", user_header="functions.hpp", derivatives="second")
p = model.bind({})
print(p.log_density.value_gradient_hessian([1.0]))
```

Preserve Stan Math autodiff types; do not cast active values to double. Static local include files are frozen; use `include_paths` for Stan includes and `cpp_include_paths` for C++ headers. Editing source or headers changes the compiled model and requires a new build. This executes trusted native code inside Python, not sandboxed code.

## Native callbacks (experimental)

```python
from numba import cfunc, types
import pystan


@cfunc(types.float64(types.float64))
def value(x):
    return 2.0 * x * x


@cfunc(types.float64(types.float64))
def gradient(x):
    return 4.0 * x


@cfunc(types.float64(types.float64))
def hessian(x):
    return 4.0


code = "functions { real sq(real x); } parameters { real x; } model { target += -sq(x); }"
model = pystan.compile_model(
    code,
    derivatives="second",
    external_functions={
        "sq": pystan.ExternalFunction(value, gradient, hessian),
    },
)
p = model.bind({})
print(p.log_density.value_gradient_hessian([1.0]))
```

Numba is an optional additional dependency. Typed native ctypes exports with signature `double(double)` are another supported route. Supply mathematically consistent derivatives and pure thread-safe callbacks. No Python callback is invoked inside the native AD loop. Third-order AD is not supported for these callback entries. Callback pointers cannot be serialized as portable executable functions; register native implementations again where needed. See [technical reference](reference.md#user-defined-functions) and the [generated API index](api-index.md).
