"""Modern compile/bind/infer API over the existing native backend."""

from collections.abc import Mapping
from copy import deepcopy

import numpy as np

from ._modern_results import InferenceResult, OptimizeResult, _wrap_result
from .model import StanModel as _StanModel
from .model import _int, _json_mapping

_RESERVED_DIMS = {"chain", "draw", "sample", "proposal", "pred_id"}


def _xarray_kind(value, name):
    # Do not import xarray just to accept plain Python or NumPy inputs.
    return any(
        cls.__module__.startswith("xarray.") and cls.__name__ == name for cls in type(value).__mro__
    )


def _coordinates(values):
    result = np.array(values, copy=True)
    if result.ndim != 1:
        raise ValueError("Coordinates must be one-dimensional")
    if result.dtype.kind == "O":
        if not all(isinstance(item, str) for item in result):
            raise TypeError("Object coordinates must contain only strings")
        result = result.astype(str)
    return result


def _axis_names(names):
    result = (names,) if isinstance(names, str) else tuple(names)
    if (
        any(not isinstance(n, str) or not n for n in result)
        or len(set(result)) != len(result)
        or set(result) & _RESERVED_DIMS
    ):
        raise ValueError(f"Invalid dimension names: {result}")
    return result


def _merge_coordinate(coords, name, values):
    if not isinstance(name, str) or not name or name in _RESERVED_DIMS:
        raise ValueError(f"Invalid coordinate name: {name!r}")
    values = _coordinates(values)
    if name in coords and not np.array_equal(coords[name], values):
        raise ValueError(f"Conflicting coordinate values for {name!r}; no alignment is performed")
    coords[name] = values


def _binding_data(data, dims, coords):
    """Snapshot inputs and their labels without xarray alignment or reordering."""
    labels = {}
    for name, value in (coords or {}).items():
        _merge_coordinate(labels, name, value)
    axes = {name: _axis_names(names) for name, names in (dims or {}).items()}
    if _xarray_kind(data, "Dataset"):
        # Only data_vars are Stan inputs. Coordinates are labels, not implicit data.
        data = {name: data[name] for name in data.data_vars}
    if not isinstance(data, Mapping):
        data = _json_mapping(data)
    values = {}
    shapes = {}
    for name, value in data.items():
        if not isinstance(name, str):
            raise TypeError("Stan data names must be strings")
        if _xarray_kind(value, "DataArray"):
            named = _axis_names(value.dims)
            if name in axes and axes[name] != named:
                raise ValueError(f"dims for {name!r} must match its DataArray dimension order")
            axes[name] = named
            for axis in named:
                if axis in value.coords and value.coords[axis].dims == (axis,):
                    _merge_coordinate(labels, axis, value.coords[axis].values)
            value = value.values
        arr = np.asarray(value)
        shape = arr.shape
        if name in axes and arr.size == 0 and len(axes[name]) > arr.ndim:
            named = axes[name]
            if all(axis in labels for axis in named):
                labeled_shape = tuple(len(labels[axis]) for axis in named)
                if labeled_shape[: arr.ndim] == arr.shape:
                    shape = labeled_shape
        shapes[name] = shape
        if name not in axes and arr.ndim:
            inferred = tuple(f"{name}_dim_{i}" for i in range(arr.ndim))
            # Unlabeled NumPy callers need not allocate coordinate arrays for
            # every observed-data axis. Preserve explicit labels and the shape
            # of empty containers whose trailing axes JSON would lose.
            if set(inferred) & labels.keys() or (arr.size == 0 and arr.ndim > 1):
                axes[name] = inferred
        values[name] = value
    # JSON-normalized data is a detached snapshot, matching the native data
    # fingerprint and all old inference services. The label shapes retain empty
    # trailing axes that JSON alone cannot encode.
    return _json_mapping(values), axes, labels, shapes


def _validate_labels(dims, coords, shapes):
    unknown = dims.keys() - shapes.keys()
    if unknown:
        raise ValueError(f"Unknown labeled variables: {sorted(unknown)}")
    lengths = {}
    for name, axes in dims.items():
        shape = shapes[name]
        if len(axes) != len(shape):
            raise ValueError(f"Dimensions for {name!r} must describe shape {shape}")
        for axis, length in zip(axes, shape, strict=True):
            if axis in lengths and lengths[axis] != length:
                raise ValueError(f"Conflicting dimension lengths for {axis!r}")
            lengths[axis] = length
            if axis in coords and len(coords[axis]) != length:
                raise ValueError(f"Coordinate {axis!r} must have length {length}")
    # Complete explicit labels, including zero-sized axes, for export.
    for axis, length in lengths.items():
        if axis not in coords:
            coords[axis] = np.arange(length)


class CompiledModel:
    """A reusable compiled model, independent of observed data."""

    def __init__(self, native_model):
        if not isinstance(native_model, _StanModel):
            raise TypeError("Use compile_model() or load_model()")
        self._model = native_model

    @property
    def name(self):
        return self._model.model_name

    @property
    def code(self):
        return self._model.model_code

    @property
    def fingerprint(self):
        return self._model.fingerprint

    @property
    def build_info(self):
        return deepcopy(self._model.build_info)

    @property
    def native_model(self):
        """Explicit access to the compatibility implementation."""
        return self._model

    def bind(self, data=None, *, dims=None, coords=None, seed=None, batch_workers=1):
        """Bind a snapshot of data and optional dimension labels to the model."""
        values, axes, labels, shapes = _binding_data(data, dims, coords)
        native = self._model.bind(values, seed=seed, batch_workers=batch_workers)
        try:
            shapes.update({name: var.dims for name, var in native._layout.variables.items()})
            _validate_labels(axes, labels, shapes)
        except BaseException:
            native.close()
            raise
        return BoundModel(self, native, values, axes, labels)

    def save(self, path):
        """Save a portable frozen-source model bundle."""
        return self._model.save(path)

    def expose_functions(self):
        """Return the model's frozen standalone Stan functions."""
        return self._model.expose_functions()

    def __repr__(self):
        return f"<CompiledModel {self.name!r}>"


def compile_model(code=None, *, file=None, name="anon_model", **build_options):
    """Compile exactly one Stan source string or source file."""
    if (code is None) == (file is None):
        raise TypeError("Specify exactly one of code or file")
    return CompiledModel(_StanModel(file=file, model_code=code, model_name=name, **build_options))


def load_model(path, **build_options):
    """Load a trusted portable source bundle, using the existing native cache."""
    return CompiledModel(_StanModel.load(path, **build_options))


class BoundModel:
    """Compiled model bound to one immutable input snapshot.

    Inference methods use consistent argument names and return modern result
    views. The native density context is reused for numerical evaluations.
    """

    def __init__(self, model, native, data, dims, coords):
        self._model = model
        self._bound = native
        self._data = data
        self._dims = dims
        self._coords = coords
        self.log_density = LogDensity(native)

    @property
    def model(self):
        return self._model

    @property
    def data(self):
        return deepcopy(self._data)

    @property
    def dims(self):
        return deepcopy(self._dims)

    @property
    def coords(self):
        return deepcopy(self._coords)

    @property
    def num_params(self):
        return self._bound.num_params

    @property
    def parameter_names(self):
        return self._bound.param_names

    @property
    def unconstrained_parameter_names(self):
        return self._bound.unconstrained_param_names

    @property
    def native_bound(self):
        """Explicit escape hatch for external samplers and legacy operations."""
        return self._bound

    def density(self, *, propto=True, jacobian=True):
        """Log-density function with explicit Stan normalization conventions."""
        return LogDensity(self._bound, propto=propto, jacobian=jacobian)

    def unconstrain(self, parameters):
        """Map constrained parameter values to the Stan coordinate vector."""
        return self._bound.unconstrain_params(parameters)

    def constrain(self, theta, *, transformed=False, generated=False, seed=None):
        """Map a Stan coordinate vector to named constrained values."""
        return self._bound.constrain_params(
            theta, include_transformed=transformed, include_generated=generated, seed=seed
        )

    def _infer(self, method, options):
        # Legacy argument spellings are not aliases here. Backend-specific
        # advanced options still pass through unchanged, except for duplicate
        # binding labels or positional data overrides.
        fit = getattr(self._model.native_model, method)(
            self.data, dims=self.dims, coords=self.coords, **options
        )
        return _wrap_result(fit)

    def sample(
        self,
        *,
        chains=4,
        warmup=None,
        draws=1000,
        thin=1,
        algorithm="nuts",
        seed=None,
        init="random",
        parallel_chains=None,
        threads=1,
        progress=False,
        **options,
    ):
        """Sample retained draws per chain; warmup counts actual transitions.

        With thin > 1, the native sampling transition budget is draws * thin.
        Fixed-parameter simulations default to zero warmup.
        """
        draws = _int(draws, "draws", 1)
        thin = _int(thin, "thin", 1)
        if warmup is None:
            warmup = 0 if str(algorithm).lower() == "fixed_param" else 1000
        return self._infer(
            "sample",
            dict(
                chains=chains,
                iter_warmup=warmup,
                iter_sampling=draws * thin,
                thin=thin,
                algorithm=algorithm,
                seed=seed,
                inits=init,
                parallel_chains=parallel_chains,
                threads_per_chain=threads,
                progress=progress,
                **options,
            ),
        )

    def optimize(
        self,
        *,
        algorithm="lbfgs",
        max_iterations=2000,
        seed=None,
        init="random",
        threads=1,
        progress=False,
        **options,
    ):
        """Return a point estimate, not a posterior draw."""
        return self._infer(
            "optimize",
            dict(
                algorithm=algorithm,
                iter=max_iterations,
                seed=seed,
                inits=init,
                threads=threads,
                progress=progress,
                **options,
            ),
        )

    def variational(
        self,
        *,
        algorithm="meanfield",
        max_iterations=10000,
        draws=1000,
        seed=None,
        init="random",
        threads=1,
        progress=False,
        **options,
    ):
        """Return independent approximate draws from ADVI."""
        return self._infer(
            "variational",
            dict(
                algorithm=algorithm,
                iter=max_iterations,
                output_samples=draws,
                seed=seed,
                inits=init,
                threads=threads,
                progress=progress,
                **options,
            ),
        )

    def pathfinder(
        self,
        *,
        paths=4,
        draws=1000,
        proposals_per_path=None,
        max_iterations=1000,
        psis_resample=True,
        seed=None,
        init="random",
        threads=1,
        progress=False,
        **options,
    ):
        """Return Pathfinder draws, with explicit per-path proposal budgets.

        Raw proposals are not posterior samples: use draws=None and supply
        proposals_per_path when psis_resample=False.
        """
        paths = _int(paths, "paths", 1)
        if not psis_resample:
            if paths < 2 or draws is not None or proposals_per_path is None:
                raise ValueError(
                    "Raw proposals require paths >= 2, draws=None and proposals_per_path"
                )
        elif draws is None:
            raise ValueError("Specify draws for the posterior approximation")
        elif paths == 1 and proposals_per_path is not None and proposals_per_path != draws:
            raise ValueError("Single-path Pathfinder returns its proposal count")
        proposals = draws if proposals_per_path is None else proposals_per_path
        return self._infer(
            "pathfinder",
            dict(
                num_paths=paths,
                num_draws=proposals,
                num_multi_draws=draws if paths > 1 and psis_resample else None,
                max_lbfgs_iters=max_iterations,
                psis_resample=psis_resample,
                seed=seed,
                inits=init,
                threads=threads,
                progress=progress,
                **options,
            ),
        )

    def laplace(
        self,
        *,
        mode=None,
        draws=1000,
        seed=None,
        threads=1,
        progress=False,
        init="random",
        **options,
    ):
        """Gaussian approximation around a compatible optimized mode."""
        if isinstance(mode, OptimizeResult):
            mode = mode.native_fit
        elif isinstance(mode, InferenceResult):
            raise TypeError("mode must be an optimization result or native mode")
        if mode is None:
            optimize_options = dict(options.pop("optimize_kwargs", {}) or {})
            if "inits" in optimize_options:
                raise TypeError("Use init rather than optimize_kwargs['inits']")
            optimize_options["inits"] = init
            options["optimize_kwargs"] = optimize_options
        elif not (isinstance(init, str) and init == "random"):
            raise ValueError("init is only used when finding a Laplace mode")
        return self._infer(
            "laplace_sample",
            dict(mode=mode, draws=draws, seed=seed, threads=threads, progress=progress, **options),
        )

    def generate_quantities(self, result, *, seed=None):
        """Evaluate transformed parameters and generated quantities on existing draws."""
        if not isinstance(result, InferenceResult):
            raise TypeError("Expected an inference result")
        fit = self._model.native_model.generate_quantities(
            self.data, previous_fit=result.native_fit, seed=seed
        )
        fit.set_labels(dims=self.dims, coords=self.coords)
        return _wrap_result(fit)

    def close(self):
        """Release persistent density worker threads (recreated on next use)."""
        self._bound.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LogDensity:
    """Callable scalar function of unconstrained coordinates, using native AD."""

    def __init__(self, native, *, propto=True, jacobian=True):
        self._bound = native
        self._options = {"propto": propto, "jacobian": jacobian}

    @property
    def derivative_order(self):
        return self._bound.derivative_order

    def __call__(self, theta):
        return self._bound.log_prob(theta, **self._options)

    def gradient(self, theta):
        return self._bound.log_density_gradient(theta, **self._options)

    def jacobian(self, theta):
        value, gradient = self.gradient(theta)
        return value, gradient[None, :]

    def hessian(self, theta, *, method="autodiff"):
        """Exact by default; numerical curvature requires explicit opt-in."""
        return self._bound.log_density_hessian(theta, method=method, **self._options)

    def hvp(self, theta, *, direction, method="autodiff"):
        """Value, gradient and matrix-free Hessian-vector product."""
        value, gradient = self.gradient(theta)
        _, product = self._bound.hessian_vector_product(
            theta, direction, method=method, **self._options
        )
        return value, gradient, product

    def jvp(self, theta, *, direction):
        direction = self._direction(direction)
        value, gradient = self.gradient(theta)
        return value, np.asarray([gradient @ direction])

    def vjp(self, theta, *, cotangent):
        cotangent = np.asarray(cotangent, dtype=float)
        if cotangent.shape != (1,):
            raise ValueError("Scalar density requires a cotangent of shape (1,)")
        value, gradient = self.gradient(theta)
        return value, gradient * cotangent[0]

    def third_product(self, theta, *, direction, second_direction=None):
        return self._bound.third_product(theta, direction, second_direction, **self._options)

    def _direction(self, direction):
        direction = np.asarray(direction, dtype=np.float64)
        if direction.shape != (self._bound.num_params,):
            raise ValueError("Direction must have the unconstrained parameter shape")
        return direction

    def batch(
        self,
        theta,
        *,
        method="value",
        direction=None,
        second_direction=None,
        cotangent=None,
        curvature="autodiff",
    ):
        """Native batch evaluation with the same result tuples as single calls.

        Batch worker count is chosen at model.bind(). Chunked streaming and
        borrowed transport for model densities are not yet part of this facade.
        """
        rows = np.asarray(theta, dtype=np.float64)
        n = self._bound.num_params
        if rows.ndim != 2 or rows.shape[1] != n:
            raise ValueError("Expected (batch, unconstrained_parameters)")
        if method not in {
            "value",
            "gradient",
            "jacobian",
            "hessian",
            "hvp",
            "jvp",
            "vjp",
            "third_product",
        }:
            raise ValueError(f"Unknown batch method: {method}")
        if (direction is not None) != (method in {"hvp", "jvp", "third_product"}):
            raise ValueError("direction is required only for hvp, jvp and third_product")
        if (cotangent is not None) != (method == "vjp"):
            raise ValueError("cotangent is required only for vjp")
        if second_direction is not None and method != "third_product":
            raise ValueError("second_direction is only valid for third_product")
        if direction is not None:
            direction = np.asarray(direction, dtype=np.float64)
            if direction.shape not in {(n,), rows.shape}:
                raise ValueError("Expected shared or per-row direction")
        if second_direction is not None:
            second_direction = np.asarray(second_direction, dtype=np.float64)
            if second_direction.shape not in {(n,), rows.shape}:
                raise ValueError("Expected shared or per-row second_direction")
        if method == "value":
            return self._bound.log_prob_batch(rows, **self._options)
        if method == "hessian":
            return self._bound.log_density_hessian_batch(rows, method=curvature, **self._options)
        if method == "third_product":
            return self._bound.third_product_batch(
                rows, direction, second_direction, **self._options
            )
        values, gradients = self._bound.log_density_gradient_batch(rows, **self._options)
        if method == "gradient":
            return values, gradients
        if method == "jacobian":
            return values, gradients[:, None, :]
        if method == "hvp":
            _, products = self._bound.hessian_vector_product_batch(
                rows, direction, method=curvature, **self._options
            )
            return values, gradients, products
        if method == "jvp":
            return values, np.sum(gradients * direction, axis=1, keepdims=True)
        weights = np.asarray(cotangent, dtype=float)
        if weights.shape not in {(1,), (len(rows), 1)}:
            raise ValueError("Expected shared (1,) or per-row (batch, 1) cotangent")
        return values, gradients * weights
