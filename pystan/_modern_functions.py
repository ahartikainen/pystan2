"""Uniform derivative-only and combined evaluations over the existing kernels."""

from collections.abc import Mapping
from copy import deepcopy

from . import _functions
from ._timing import _Timer
from .model import _int

# Public methods select from the same native combined evaluations. Keep wire
# method identifiers private; existing bundles and compatibility never change.
_METHODS = {
    "value": ("value", None),
    "gradient": ("gradient", 1),
    "value_and_gradient": ("gradient", None),
    "jacobian": ("jacobian", 1),
    "value_and_jacobian": ("jacobian", None),
    "hessian": ("hessian", 2),
    "value_gradient_hessian": ("hessian", None),
    "hvp": ("hvp", 2),
    "value_gradient_hvp": ("hvp", None),
    "jvp": ("jvp", 1),
    "value_and_jvp": ("jvp", None),
    "vjp": ("vjp", 1),
    "value_and_vjp": ("vjp", None),
    "third_derivative_product": ("third_product", 2),
    "value_gradient_third_derivative_product": ("third_product", None),
}


def _method(name):
    if name not in _METHODS:
        raise ValueError(f"Unknown numerical method: {name!r}")
    return _METHODS[name]


def _project(result, index):
    return result if index is None else result[index]


def _project_chunks(chunks, index):
    for chunk in chunks:
        yield _functions.FunctionBatchChunk(chunk.start, chunk.stop, _project(chunk.result, index))


def _derivative_method(value, *, numerical=False):
    if value not in ({"autodiff", "numerical"} if numerical else {"autodiff"}):
        raise ValueError(
            "derivative_method must be autodiff" + (" or numerical" if numerical else "")
        )


class _NumericalFunction:
    """Shared mathematical vocabulary; derivatives alone unless explicitly combined."""

    def value_and_gradient(self, *args, wrt=None, threads=1, copy=True):
        """Return (value, gradient) for a differentiable scalar function."""
        return self._evaluate("gradient", args, wrt=wrt, threads=threads, copy=copy)

    def gradient(self, *args, wrt=None, threads=1, copy=True):
        """Return only the gradient (N,)."""
        return self.value_and_gradient(*args, wrt=wrt, threads=threads, copy=copy)[1]

    def value_and_jacobian(self, *args, wrt=None, threads=1, copy=True):
        """Return (value, Jacobian) in real output/input coordinate order."""
        return self._evaluate("jacobian", args, wrt=wrt, threads=threads, copy=copy)

    def jacobian(self, *args, wrt=None, threads=1, copy=True):
        """Return only the Jacobian (M, N)."""
        return self.value_and_jacobian(*args, wrt=wrt, threads=threads, copy=copy)[1]

    def value_gradient_hessian(
        self, *args, wrt=None, threads=1, derivative_method="autodiff", copy=True
    ):
        """Return (value, gradient, Hessian)."""
        return self._evaluate(
            "hessian",
            args,
            wrt=wrt,
            threads=threads,
            copy=copy,
            derivative_method=derivative_method,
        )

    def hessian(self, *args, wrt=None, threads=1, derivative_method="autodiff", copy=True):
        """Return only the Hessian (N, N)."""
        return self.value_gradient_hessian(
            *args, wrt=wrt, threads=threads, derivative_method=derivative_method, copy=copy
        )[2]

    def value_gradient_hvp(
        self, *args, direction, wrt=None, threads=1, derivative_method="autodiff", copy=True
    ):
        """Return (value, gradient, Hessian @ direction)."""
        return self._evaluate(
            "hvp",
            args,
            direction=direction,
            wrt=wrt,
            threads=threads,
            copy=copy,
            derivative_method=derivative_method,
        )

    def hvp(self, *args, direction, wrt=None, threads=1, derivative_method="autodiff", copy=True):
        """Return only the Hessian-vector product H @ direction."""
        return self.value_gradient_hvp(
            *args,
            direction=direction,
            wrt=wrt,
            threads=threads,
            derivative_method=derivative_method,
            copy=copy,
        )[2]

    def value_and_jvp(self, *args, direction, wrt=None, threads=1, copy=True):
        """Return (value, Jacobian @ direction)."""
        return self._evaluate("jvp", args, direction=direction, wrt=wrt, threads=threads, copy=copy)

    def jvp(self, *args, direction, wrt=None, threads=1, copy=True):
        """Return only the Jacobian-vector product."""
        return self.value_and_jvp(*args, direction=direction, wrt=wrt, threads=threads, copy=copy)[
            1
        ]

    def value_and_vjp(self, *args, cotangent, wrt=None, threads=1, copy=True):
        """Return (value, Jacobian.T @ cotangent)."""
        return self._evaluate("vjp", args, cotangent=cotangent, wrt=wrt, threads=threads, copy=copy)

    def vjp(self, *args, cotangent, wrt=None, threads=1, copy=True):
        """Return only the vector-Jacobian product."""
        return self.value_and_vjp(*args, cotangent=cotangent, wrt=wrt, threads=threads, copy=copy)[
            1
        ]

    def value_gradient_third_derivative_product(
        self, *args, direction, second_direction=None, wrt=None, threads=1, copy=True
    ):
        """Return (value, gradient, contracted third derivative)."""
        return self._evaluate(
            "third_product",
            args,
            direction=direction,
            second_direction=second_direction,
            wrt=wrt,
            threads=threads,
            copy=copy,
        )

    def third_derivative_product(
        self, *args, direction, second_direction=None, wrt=None, threads=1, copy=True
    ):
        """Return the contracted third derivative D^3 f[direction, second_direction, :]."""
        return self.value_gradient_third_derivative_product(
            *args,
            direction=direction,
            second_direction=second_direction,
            wrt=wrt,
            threads=threads,
            copy=copy,
        )[2]


class CompiledFunction(_NumericalFunction):
    """A named standalone Stan function, possibly with overloaded signatures."""

    def __init__(self, native_function):
        self._function = native_function
        self.__name__ = native_function.__name__
        self.__doc__ = native_function.__doc__

    @property
    def signatures(self):
        return self._function.signatures

    def overload(self, *types):
        return CompiledFunction(self._function.overload(*types))

    def prepare(self, method="gradient", *, wrt=None):
        return self._function.prepare(_method(method)[0], wrt=wrt)

    def __call__(self, *args, seed=None, chain=1, threads=1, copy=True):
        return self._function(*args, seed=seed, chain=chain, threads=threads, copy=copy)

    def _evaluate(self, method, args, *, derivative_method="autodiff", **options):
        _derivative_method(derivative_method)
        return getattr(self._function, method)(*args, **options)

    def batch(
        self,
        *args,
        method="value",
        wrt=None,
        direction=None,
        second_direction=None,
        cotangent=None,
        broadcast=(),
        threads=1,
        batch_workers=1,
        derivative_method="autodiff",
        chunk_bytes=64 * 1024**2,
        chunk_rows=4096,
        result_shape=None,
        copy=True,
        stream=False,
        seed=None,
        chain=1,
        batch_size=None,
    ):
        """Batch evaluation using the same operation names as single evaluations."""
        native_method, index = _method(method)
        _derivative_method(derivative_method)
        result = self._function.batch(
            *args,
            method=native_method,
            wrt=wrt,
            direction=direction,
            second_direction=second_direction,
            cotangent=cotangent,
            broadcast=broadcast,
            threads=threads,
            batch_workers=batch_workers,
            chunk_bytes=chunk_bytes,
            chunk_rows=chunk_rows,
            result_shape=result_shape,
            copy=copy,
            stream=stream,
            seed=seed,
            chain=chain,
            batch_size=batch_size,
        )
        return _project_chunks(result, index) if stream else _project(result, index)

    def iter_batch(
        self,
        *args,
        method="value",
        wrt=None,
        direction=None,
        second_direction=None,
        cotangent=None,
        broadcast=(),
        threads=1,
        batch_workers=1,
        derivative_method="autodiff",
        chunk_bytes=64 * 1024**2,
        chunk_rows=4096,
        result_shape=None,
        copy=True,
        seed=None,
        chain=1,
        batch_size=None,
    ):
        """Lazily yield contiguous chunks with the same result contract as batch()."""
        yield from self.batch(
            *args,
            method=method,
            wrt=wrt,
            direction=direction,
            second_direction=second_direction,
            cotangent=cotangent,
            broadcast=broadcast,
            threads=threads,
            batch_workers=batch_workers,
            derivative_method=derivative_method,
            chunk_bytes=chunk_bytes,
            chunk_rows=chunk_rows,
            result_shape=result_shape,
            copy=copy,
            stream=True,
            seed=seed,
            chain=chain,
            batch_size=batch_size,
        )


class CompiledFunctions(Mapping):
    """Read-only name-to-modern-function mapping; save uses the existing bundle format."""

    def __init__(self, native_functions):
        self._collection = native_functions
        self._timing = None
        self._functions = {
            name: CompiledFunction(native_functions[name]) for name in native_functions
        }

    def __iter__(self):
        return iter(self._functions)

    def __len__(self):
        return len(self._functions)

    def __getitem__(self, name):
        return self._functions[name]

    def __getattr__(self, name):
        try:
            return object.__getattribute__(self, "_functions")[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def unsupported(self):
        return deepcopy(self._collection.unsupported)

    @property
    def timing(self):
        """Elapsed compile/load call; build_info contains compiler details."""
        return deepcopy(self._timing)

    @property
    def build_info(self):
        return deepcopy(self._collection.build_info)

    @property
    def library_path(self):
        return self._collection.library_path

    @property
    def prepared_derivatives(self):
        return tuple(
            dict(
                item,
                method="third_derivative_product"
                if item["method"] == "third_product"
                else item["method"],
            )
            for item in self._collection.prepared_derivatives
        )

    def save(self, path):
        return self._collection.save(path)


def compile_functions(
    code=None,
    *,
    file=None,
    charset="utf-8",
    include_paths=None,
    stan_home=None,
    stanc_options=None,
    build_jobs=None,
    build_profile=None,
    cpu_target=None,
    lto=None,
    timing="basic",
):
    """Compile trusted standalone Stan functions, without changing their native ABI."""
    timer = _Timer("compile_functions", timing)
    native = _functions.compile_functions(
        code,
        file=file,
        charset=charset,
        include_paths=include_paths,
        stan_home=stan_home,
        stanc_options=stanc_options,
        build_jobs=build_jobs,
        build_profile=build_profile,
        cpu_target=cpu_target,
        lto=lto,
    )
    timer.mark("build_and_load_seconds")
    result = CompiledFunctions(native)
    timer.mark("wrapper_seconds")
    result._timing = timer.report()
    return result


def load_functions(
    path,
    *,
    stan_home=None,
    build_jobs=None,
    build_profile=None,
    cpu_target=None,
    lto=None,
    timing="basic",
    warm=False,
):
    timer = _Timer("load_functions", timing)
    native = _functions.load_functions(
        path,
        stan_home=stan_home,
        build_jobs=build_jobs,
        build_profile=build_profile,
        cpu_target=cpu_target,
        lto=lto,
        warm=warm,
    )
    timer.mark("build_and_load_seconds")
    result = CompiledFunctions(native)
    timer.mark("wrapper_seconds")
    result._timing = timer.report()
    return result


class LogDensity(_NumericalFunction):
    """Scalar log density over unconstrained model coordinates."""

    def __init__(self, native, *, drop_constants=True, jacobian_adjustment=True):
        from ._modern import _DensityKernel

        if type(drop_constants) is not bool or type(jacobian_adjustment) is not bool:
            raise TypeError("drop_constants and jacobian_adjustment must be bools")
        self._bound = native
        self._drop_constants = drop_constants
        self._jacobian_adjustment = jacobian_adjustment
        self._kernel = _DensityKernel(native, propto=drop_constants, jacobian=jacobian_adjustment)

    @property
    def derivative_order(self):
        return self._bound.derivative_order

    @property
    def drop_constants(self):
        return self._drop_constants

    @property
    def jacobian_adjustment(self):
        return self._jacobian_adjustment

    def with_options(self, *, drop_constants=None, jacobian_adjustment=None):
        """Return an independent configuration of the same bound numerical target."""
        return LogDensity(
            self._bound,
            drop_constants=self.drop_constants if drop_constants is None else drop_constants,
            jacobian_adjustment=self.jacobian_adjustment
            if jacobian_adjustment is None
            else jacobian_adjustment,
        )

    def __call__(self, theta, *, copy=True):
        return self._kernel(theta, copy=copy)

    def _evaluate(self, method, args, *, wrt, threads, derivative_method="autodiff", **options):
        if len(args) != 1 or wrt is not None or threads != 1:
            raise ValueError(
                "Log density uses one full unconstrained vector; wrt and threads are standalone options"
            )
        _derivative_method(derivative_method, numerical=True)
        if method in {"hessian", "hvp"}:
            options["method"] = derivative_method
        return getattr(self._kernel, method)(*args, **options)

    def batch(
        self,
        theta,
        *,
        method="value",
        direction=None,
        second_direction=None,
        cotangent=None,
        batch_workers=None,
        derivative_method="autodiff",
        chunk_rows=4096,
        chunk_bytes=64 * 1024**2,
        copy=True,
        stream=False,
    ):
        """Evaluate a batch, optionally using a different number of native contexts."""
        native_method, index = _method(method)
        _derivative_method(derivative_method, numerical=True)
        if derivative_method != "autodiff" and native_method not in {"hessian", "hvp"}:
            raise ValueError("Numerical derivatives are supported only for Hessian and HVP")
        if type(stream) is not bool:
            raise TypeError("stream must be a bool")
        workers = (
            self._bound.batch_workers
            if batch_workers is None
            else _int(batch_workers, "batch_workers", 1)
        )
        options = dict(
            method=native_method,
            direction=direction,
            second_direction=second_direction,
            cotangent=cotangent,
            curvature=derivative_method,
            chunk_rows=chunk_rows,
            chunk_bytes=chunk_bytes,
            copy=copy,
        )

        def kernel():
            if workers == self._bound.batch_workers:
                return self._kernel, None
            owner = self._bound._owner
            if owner is None or self._bound._binding is None:
                raise ValueError("Changing batch_workers requires a model binding")
            if getattr(owner, "_opencl", False) and workers != 1:
                raise ValueError("OpenCL requires batch_workers=1")
            encoded, seed = self._bound._binding
            bound = owner._bind_encoded(encoded, seed, workers)
            return LogDensity(
                bound,
                drop_constants=self.drop_constants,
                jacobian_adjustment=self.jacobian_adjustment,
            )._kernel, bound

        def chunks():
            engine, temporary = kernel()
            try:
                yield from _project_chunks(engine.iter_batch(theta, **options), index)
            finally:
                if temporary is not None:
                    temporary.close()

        if stream:
            return chunks()
        engine, temporary = kernel()
        try:
            return _project(engine.batch(theta, **options), index)
        finally:
            if temporary is not None:
                temporary.close()

    def iter_batch(
        self,
        theta,
        *,
        method="value",
        direction=None,
        second_direction=None,
        cotangent=None,
        batch_workers=None,
        derivative_method="autodiff",
        chunk_rows=4096,
        chunk_bytes=64 * 1024**2,
        copy=True,
    ):
        """Stream ordered native blocks; never allocate the full result."""
        yield from self.batch(
            theta,
            method=method,
            direction=direction,
            second_direction=second_direction,
            cotangent=cotangent,
            batch_workers=batch_workers,
            derivative_method=derivative_method,
            chunk_rows=chunk_rows,
            chunk_bytes=chunk_bytes,
            copy=copy,
            stream=True,
        )
