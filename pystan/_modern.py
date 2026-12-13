"""Modern compile/bind/infer API over the existing native backend."""

from collections.abc import Mapping
from copy import deepcopy

import numpy as np

from ._functions import FunctionBatchChunk
from ._modern_data import _kind, named_data, pandas_array
from ._modern_execution import InferenceRun, checkpoint_run, resume_run, start_service
from ._modern_functions import LogDensity
from ._modern_results import InferenceResult, OptimizeResult, _wrap_result
from ._telemetry import _config
from ._timing import _attach_timing, _service_scope, _Timer
from .model import StanModel as _StanModel
from .model import _int, _json_mapping

_RESERVED_DIMS = {"chain", "draw", "sample", "proposal", "pred_id"}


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


def _binding_data(data, dims, coords, *, compute=False):
    """Snapshot inputs and their labels without xarray alignment or reordering."""
    labels = {}
    if coords is not None and not isinstance(coords, Mapping):
        raise TypeError("coords must be a mapping")
    for name, value in named_data(coords or {}, compute=compute).items():
        _merge_coordinate(labels, name, value)
    axes = {name: _axis_names(names) for name, names in (dims or {}).items()}
    data = named_data(data, compute=compute)
    if not isinstance(data, Mapping):
        data = _json_mapping(data)
    values = {}
    shapes = {}
    for name, value in data.items():
        if not isinstance(name, str):
            raise TypeError("Stan data names must be strings")
        if _kind(value, "xarray", "DataArray"):
            named = _axis_names(value.dims)
            if name in axes and axes[name] != named:
                raise ValueError(f"dims for {name!r} must match its DataArray dimension order")
            axes[name] = named
            for axis in named:
                if axis in value.coords and value.coords[axis].dims == (axis,):
                    _merge_coordinate(labels, axis, value.coords[axis].values)
            value = value.values
        pandas = pandas_array(name, value, axes)
        if pandas is not None:
            value, named, axis_labels = pandas
            axes[name] = _axis_names(named)
            for axis, labels_for_axis in axis_labels.items():
                _merge_coordinate(labels, axis, labels_for_axis)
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
        self._timing = None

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
    def timing(self):
        """Elapsed compile or load call, separate from compiler task timings."""
        return deepcopy(self._timing)

    @property
    def native_model(self):
        """Explicit access to the compatibility implementation."""
        return self._model

    def bind(
        self,
        data=None,
        *,
        dims=None,
        coords=None,
        seed=None,
        batch_workers=1,
        compute=False,
        timing="basic",
    ):
        """Bind a snapshot of data and optional dimension labels to the model."""
        timer = _Timer("bind", timing)
        values, axes, labels, shapes = _binding_data(data, dims, coords, compute=compute)
        timer.mark("data_snapshot_seconds")
        native = self._model.bind(values, seed=seed, batch_workers=batch_workers)
        timer.mark("native_context_seconds")
        try:
            shapes.update({name: var.dims for name, var in native._layout.variables.items()})
            _validate_labels(axes, labels, shapes)
        except BaseException:
            native.close()
            raise
        result = BoundModel(self, native, values, axes, labels)
        timer.mark("labels_and_wrapper_seconds")
        result._timing = timer.report()
        return result

    def save(self, path):
        """Save a portable frozen-source model bundle."""
        return self._model.save(path)

    def expose_functions(self, *, timing="basic"):
        """Return the model's frozen standalone Stan functions."""
        from ._modern_functions import CompiledFunctions

        timer = _Timer("expose_functions", timing)
        native = self._model.expose_functions()
        timer.mark("build_and_load_seconds")
        result = CompiledFunctions(native)
        timer.mark("wrapper_seconds")
        result._timing = timer.report()
        return result

    def __repr__(self):
        return f"<CompiledModel {self.name!r}>"


def compile_model(code=None, *, file=None, name="anon_model", timing="basic", **build_options):
    """Compile exactly one Stan source string or source file."""
    if (code is None) == (file is None):
        raise TypeError("Specify exactly one of code or file")
    timer = _Timer("compile_model", timing)
    native = _StanModel(file=file, model_code=code, model_name=name, **build_options)
    timer.mark("build_and_load_seconds")
    result = CompiledModel(native)
    timer.mark("wrapper_seconds")
    result._timing = timer.report()
    return result


def load_model(path, *, timing="basic", **build_options):
    """Load a trusted portable source bundle, using the existing native cache."""
    timer = _Timer("load_model", timing)
    native = _StanModel.load(path, **build_options)
    timer.mark("bundle_and_build_seconds")
    result = CompiledModel(native)
    timer.mark("wrapper_seconds")
    result._timing = timer.report()
    return result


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
        self._timing = None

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
    def timing(self):
        """Elapsed data binding, including explicit lazy input materialization."""
        return deepcopy(self._timing)

    @property
    def num_unconstrained_parameters(self):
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

    def unconstrain(self, parameters):
        """Map constrained parameter values to the Stan coordinate vector."""
        return self._bound.unconstrain_params(parameters)

    def constrain(self, theta, *, transformed=False, generated=False, seed=None):
        """Map a Stan coordinate vector to named constrained values."""
        return self._bound.constrain_params(
            theta, include_transformed=transformed, include_generated=generated, seed=seed
        )

    def _infer(self, method, options, *, background=False, timing="basic", telemetry="basic"):
        # Legacy argument spellings are not aliases here. Backend-specific
        # advanced options still pass through unchanged, except for duplicate
        # binding labels or positional data overrides.
        if type(background) is not bool:
            raise TypeError("background must be a bool")
        config = _config(telemetry)
        if config.level != "basic" and not background:
            raise ValueError(
                "Detailed live telemetry requires background=True; use progress for synchronous runs"
            )
        timer = _Timer(method.removesuffix("_sample"), timing)
        data, dims, coords = self.data, self.dims, self.coords
        timer.mark("input_snapshot_seconds")
        if timing == "detailed" and method == "sample":
            options.setdefault("profile", True)
            options.setdefault("draw_timing", True)

        def call(opts):
            timer.mark("dispatch_seconds")
            with _service_scope(timer):
                native = getattr(self._model.native_model, method)(
                    data, dims=dims, coords=coords, **opts
                )
            timer.mark("service_seconds")
            result = _wrap_result(native)
            timer.mark("result_wrapper_seconds")
            return _attach_timing(result, timer)

        if background:
            # Snapshot mutable inputs (including initial values and controls),
            # but keep callback identities, cancellation tokens and live modes.
            shared = {"progress", "cancel_token", "on_draws", "on_history", "on_trace", "mode"}
            options = {k: v if k in shared else deepcopy(v) for k, v in options.items()}
            return start_service(method, call, options, timing=timing, telemetry=config)
        return call(options)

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
        background=False,
        timing="basic",
        telemetry="basic",
        save_history=False,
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
        if type(save_history) is not bool:
            raise TypeError("save_history must be a bool")
        # Sampling diagnostics are already retained in every completed fit.
        # Only live sampling history needs an explicit extra publication path.
        if background and save_history:
            options["_live_sample_history"] = True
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
            background=background,
            timing=timing,
            telemetry=telemetry,
        )

    def optimize(
        self,
        *,
        algorithm="lbfgs",
        jacobian_adjustment=False,
        max_iterations=2000,
        seed=None,
        init="random",
        threads=1,
        progress=False,
        background=False,
        timing="basic",
        telemetry="basic",
        **options,
    ):
        """Return a point estimate, not a posterior draw."""
        if type(jacobian_adjustment) is not bool:
            raise TypeError("jacobian_adjustment must be a bool")
        return self._infer(
            "optimize",
            dict(
                algorithm=algorithm,
                jacobian=jacobian_adjustment,
                iter=max_iterations,
                seed=seed,
                inits=init,
                threads=threads,
                progress=progress,
                **options,
            ),
            background=background,
            timing=timing,
            telemetry=telemetry,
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
        background=False,
        timing="basic",
        telemetry="basic",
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
            background=background,
            timing=timing,
            telemetry=telemetry,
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
        background=False,
        timing="basic",
        telemetry="basic",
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
            background=background,
            timing=timing,
            telemetry=telemetry,
        )

    def laplace(
        self,
        *,
        mode=None,
        optimize_options=None,
        jacobian_adjustment=True,
        draws=1000,
        seed=None,
        threads=1,
        progress=False,
        background=False,
        timing="basic",
        telemetry="basic",
        init="random",
        **options,
    ):
        """Gaussian approximation around a mode with a matching Jacobian convention."""
        if type(jacobian_adjustment) is not bool:
            raise TypeError("jacobian_adjustment must be a bool")
        if isinstance(mode, OptimizeResult):
            if mode.jacobian_adjustment != jacobian_adjustment:
                raise ValueError("Mode and Laplace jacobian_adjustment must match")
            mode = mode.native_fit
        elif isinstance(mode, InferenceResult):
            raise TypeError("mode must be an optimization result or native mode")
        if "optimize_kwargs" in options:
            raise TypeError("Use optimize_options rather than optimize_kwargs")
        if mode is None:
            optimizer = dict(optimize_options or {})
            forbidden = {
                "iter",
                "inits",
                "init",
                "seed",
                "jacobian",
                "jacobian_adjustment",
                "threads",
                "progress",
                "background",
                "coords",
                "dims",
                "cancel_token",
            }
            if forbidden & optimizer.keys():
                raise TypeError(
                    f"Use Laplace's shared arguments and max_iterations, not {sorted(forbidden & optimizer.keys())}"
                )
            optimizer["iter"] = optimizer.pop("max_iterations", 2000)
            optimizer["inits"] = init
            optimizer["threads"] = threads
            options["optimize_kwargs"] = optimizer
        elif optimize_options is not None or not (isinstance(init, str) and init == "random"):
            raise ValueError("init and optimize_options are only used when finding a Laplace mode")
        return self._infer(
            "laplace_sample",
            dict(
                mode=mode,
                draws=draws,
                jacobian=jacobian_adjustment,
                seed=seed,
                threads=threads,
                progress=progress,
                **options,
            ),
            background=background,
            timing=timing,
            telemetry=telemetry,
        )

    def generate_quantities(
        self,
        result,
        *,
        seed=None,
        background=False,
        progress=False,
        timing="basic",
        chunk_rows=None,
    ):
        """Evaluate transformed parameters and generated quantities on existing draws.

        Optional chunk_rows enables progress and cooperative cancellation
        between draw blocks, using the original chain/row seed mapping.
        """
        from ._progress import ProgressEvent, ProgressReporter

        if not isinstance(result, InferenceResult):
            raise TypeError("Expected an inference result")
        if getattr(result.native_fit, "is_raw_proposals", False):
            raise ValueError(
                "Raw Pathfinder proposals are not posterior samples; resample before generating quantities"
            )
        if type(background) is not bool:
            raise TypeError("background must be a bool")
        if chunk_rows is not None:
            chunk_rows = _int(chunk_rows, "chunk_rows", 1)
        timer = _Timer("generate_quantities", timing)
        data, dims, coords = self.data, self.dims, self.coords
        timer.mark("input_snapshot_seconds")

        def operation(run):
            reporter = ProgressReporter(progress, (1,), None, method="generate_quantities")
            try:

                def publish(phase, completed, total=None):
                    event = ProgressEvent(
                        1, phase, completed, total, completed, method="generate_quantities"
                    )
                    if run is not None:
                        run._observe(event)
                    reporter.update(event)

                publish("running", 0)
                if run is not None:
                    run._token.check()
                timer.mark("dispatch_seconds")
                with _service_scope(timer):
                    extra = {}
                    if chunk_rows is not None:

                        def chunk_progress(completed, total):
                            if run is not None:
                                run._token.check()
                            publish("running", completed, total)

                        extra = {"chunk_rows": chunk_rows, "on_chunk": chunk_progress}
                    fit = self._model.native_model.generate_quantities(
                        data, previous_fit=result.native_fit, seed=seed, **extra
                    )
                timer.mark("service_seconds")
                if run is not None:
                    run._token.check()
                fit.set_labels(dims=dims, coords=coords)
                total = fit.num_draws_sampling * fit.chains
                publish("done", total, total)
                wrapped = _wrap_result(fit)
                timer.mark("result_wrapper_seconds")
                return _attach_timing(wrapped, timer)
            finally:
                reporter.close()

        return (
            InferenceRun("generate_quantities", operation, timing=timing)
            if background
            else operation(None)
        )

    def checkpoint_run(
        self,
        directory,
        *,
        method="sample",
        init="random",
        seed=None,
        threads=1,
        progress=False,
        timing="basic",
        telemetry="basic",
        **options,
    ):
        """Create a durable run with an explicit native stateful engine.

        The common initialization choices are random, zero or a constrained mapping.
        A complete unconstrained vector is also supported by the explicit engines.
        Advance in blocks with run.warmup(), run.adapt() or run.advance().
        """
        return checkpoint_run(
            self,
            directory,
            method=method,
            init=init,
            seed=seed,
            threads=threads,
            progress=progress,
            timing=timing,
            telemetry=telemetry,
            options=options,
        )

    def resume(self, directory, *, progress=False, timing="basic", telemetry="basic"):
        """Reopen the latest committed state and history of a durable run."""
        return resume_run(self, directory, progress=progress, timing=timing, telemetry=telemetry)

    def close(self):
        """Release persistent density worker threads (recreated on next use)."""
        self._bound.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _numerical_input(value, copy):
    if type(copy) is not bool:
        raise TypeError("copy must be a bool")
    value = np.asarray(value)
    if value.dtype.kind not in "biuf":
        raise TypeError("Density inputs must contain real numbers")
    if copy:
        return np.array(value, dtype=np.float64, order="C", copy=True)
    return np.require(value, dtype=np.float64, requirements=["C", "A"])


def _readonly_result(result):
    if isinstance(result, tuple):
        return tuple(_readonly_result(part) for part in result)
    if isinstance(result, np.ndarray):
        result = result.view()
        result.setflags(write=False)
    return result


class _DensityKernel:
    """Callable scalar function of unconstrained coordinates, using native AD."""

    def __init__(self, native, *, propto=True, jacobian=True):
        self._bound = native
        self._options = {"propto": propto, "jacobian": jacobian}

    @property
    def derivative_order(self):
        return self._bound.derivative_order

    def __call__(self, theta, *, copy=True):
        return self._bound.log_prob(_numerical_input(theta, copy), **self._options)

    def gradient(self, theta, *, copy=True):
        result = self._bound.log_density_gradient(_numerical_input(theta, copy), **self._options)
        return result if copy else _readonly_result(result)

    def jacobian(self, theta, *, copy=True):
        value, gradient = self.gradient(theta, copy=copy)
        return value, gradient[None, :]

    def hessian(self, theta, *, method="autodiff", copy=True):
        """Exact by default; numerical curvature requires explicit opt-in."""
        result = self._bound.log_density_hessian(
            _numerical_input(theta, copy), method=method, **self._options
        )
        return result if copy else _readonly_result(result)

    def hvp(self, theta, *, direction, method="autodiff", copy=True):
        """Value, gradient and matrix-free Hessian-vector product."""
        theta = _numerical_input(theta, copy)
        value, gradient = self._bound.log_density_gradient(theta, **self._options)
        _, product = self._bound.hessian_vector_product(
            theta, _numerical_input(direction, copy), method=method, **self._options
        )
        return (value, gradient, product) if copy else _readonly_result((value, gradient, product))

    def jvp(self, theta, *, direction, copy=True):
        direction = self._direction(_numerical_input(direction, copy))
        value, gradient = self.gradient(theta, copy=copy)
        result = value, np.asarray([gradient @ direction])
        return result if copy else _readonly_result(result)

    def vjp(self, theta, *, cotangent, copy=True):
        cotangent = _numerical_input(cotangent, copy)
        if cotangent.shape != (1,):
            raise ValueError("Scalar density requires a cotangent of shape (1,)")
        value, gradient = self.gradient(theta, copy=copy)
        result = value, gradient * cotangent[0]
        return result if copy else _readonly_result(result)

    def third_product(self, theta, *, direction, second_direction=None, copy=True):
        x = _numerical_input(theta, copy)
        u = _numerical_input(direction, copy)
        v = u if second_direction is None else _numerical_input(second_direction, copy)
        result = self._bound.third_product(x, u, v, **self._options)
        return result if copy else _readonly_result(result)

    def _direction(self, direction):
        direction = np.asarray(direction, dtype=np.float64)
        if direction.shape != (self._bound.num_params,):
            raise ValueError("Direction must have the unconstrained parameter shape")
        return direction

    def _batch_inputs(self, theta, method, direction, second_direction, cotangent, curvature):
        rows = np.asarray(theta)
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
            direction = np.asarray(direction)
            if direction.shape not in {(n,), rows.shape}:
                raise ValueError("Expected shared or per-row direction")
        if second_direction is not None:
            second_direction = np.asarray(second_direction)
            if second_direction.shape not in {(n,), rows.shape}:
                raise ValueError("Expected shared or per-row second_direction")
        if cotangent is not None:
            cotangent = np.asarray(cotangent)
            if cotangent.shape not in {(1,), (len(rows), 1)}:
                raise ValueError("Expected shared (1,) or per-row (batch, 1) cotangent")
        if curvature not in {"autodiff", "numerical"}:
            raise ValueError("curvature must be autodiff or numerical")
        if method in {"hessian", "hvp"}:
            self._bound._method(curvature)
        if method == "third_product":
            self._bound._require_third()
        for array in (rows, direction, second_direction, cotangent):
            if array is not None and array.dtype.kind not in "biuf":
                raise TypeError("Density inputs must contain real numbers")
        return rows, direction, second_direction, cotangent

    def iter_batch(
        self,
        theta,
        *,
        method="value",
        direction=None,
        second_direction=None,
        cotangent=None,
        curvature="autodiff",
        chunk_rows=4096,
        chunk_bytes=64 * 1024**2,
        copy=True,
    ):
        """Stream contiguous native blocks in row order; zero rows yield no chunks.

        Compatible aligned float64 C-order inputs are borrowed with copy=False;
        callers must not mutate inputs while a chunk is being evaluated. The
        budget estimates numerical buffers, not Stan's internal AD allocations.
        An indivisible row (or shared argument) can exceed the target budget.
        """
        rows, direction, second_direction, cotangent = self._batch_inputs(
            theta, method, direction, second_direction, cotangent, curvature
        )
        chunk_rows = _int(chunk_rows, "chunk_rows", 1)
        chunk_bytes = _int(chunk_bytes, "chunk_bytes", 1, 2**63 - 1)
        if type(copy) is not bool:
            raise TypeError("copy must be a bool")
        n = self._bound.num_params
        # Include the returned arrays, work gradients and temporary native
        # parallel concatenation. This is intentionally a conservative estimate.
        output = {
            "value": 1,
            "gradient": 1 + n,
            "jacobian": 1 + n,
            "hessian": 1 + n + n * n,
            "hvp": 2 + 3 * n,
            "jvp": 2 + n,
            "vjp": 1 + 2 * n,
            "third_product": 1 + 2 * n,
        }[method]
        per_row = 8 * (n + output * (2 if self._bound.batch_workers > 1 else 1))
        shared_bytes = 0
        for array in (direction, second_direction, cotangent):
            if array is not None:
                if array.ndim == 1:
                    shared_bytes += 8 * array.size
                else:
                    per_row += 8 * array.shape[1]
        limit = min(chunk_rows, max(1, (chunk_bytes - shared_bytes) // max(1, per_row)))

        def prepare(array, start, stop):
            if array is None:
                return None
            part = array[start:stop] if array.ndim == 2 else array
            # np.require also checks alignment, which C-contiguity alone does not.
            if copy:
                return np.array(part, dtype=np.float64, order="C", copy=True)
            return np.require(part, dtype=np.float64, requirements=["C", "A"])

        # Prepare shared directions once; a per-row matrix is converted only
        # for the current chunk, not across the entire streamed input.
        shared = tuple(
            prepare(a, 0, 0) if a is not None and a.ndim == 1 else a
            for a in (direction, second_direction, cotangent)
        )
        for start in range(0, len(rows), limit):
            stop = min(start + limit, len(rows))
            args = [prepare(a, start, stop) if a is not None and a.ndim == 2 else a for a in shared]
            result = self._batch_block(prepare(rows, start, stop), method, *args, curvature)
            if not copy:
                result = _readonly_result(result)
            yield FunctionBatchChunk(start, stop, result)

    def batch(
        self,
        theta,
        *,
        method="value",
        direction=None,
        second_direction=None,
        cotangent=None,
        curvature="autodiff",
        chunk_rows=4096,
        chunk_bytes=64 * 1024**2,
        copy=True,
        stream=False,
    ):
        """Materialize native batch results or return a chunk iterator."""
        if type(stream) is not bool:
            raise TypeError("stream must be a bool")
        rows = np.asarray(theta)
        result = None
        chunks = self.iter_batch(
            rows,
            method=method,
            direction=direction,
            second_direction=second_direction,
            cotangent=cotangent,
            curvature=curvature,
            chunk_rows=chunk_rows,
            chunk_bytes=chunk_bytes,
            copy=copy,
        )
        if stream:
            return chunks
        for chunk in chunks:
            if chunk.start == 0 and chunk.stop == len(rows):
                return chunk.result
            parts = chunk.result if isinstance(chunk.result, tuple) else (chunk.result,)
            if result is None:
                result = tuple(np.empty((len(rows), *a.shape[1:]), dtype=a.dtype) for a in parts)
            for dest, src in zip(result, parts, strict=True):
                dest[chunk.start : chunk.stop] = src
        if result is None:
            # iter_batch validated the signature, including derivative capability.
            # The scalar density's output shape is known without evaluating a row.
            n = self._bound.num_params
            value = np.empty((0,), dtype=np.float64)
            gradient = np.empty((0, n), dtype=np.float64)
            result = {
                "value": (value,),
                "gradient": (value, gradient),
                "jacobian": (value, gradient[:, None, :]),
                "hessian": (value, gradient, np.empty((0, n, n))),
                "hvp": (value, gradient, np.empty((0, n))),
                "jvp": (value, np.empty((0, 1))),
                "vjp": (value, gradient),
                "third_product": (value, gradient, np.empty((0, n))),
            }[method]
        result = result if method != "value" else result[0]
        return result if copy else _readonly_result(result)

    def _batch_block(self, rows, method, direction, second_direction, cotangent, curvature):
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
