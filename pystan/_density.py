"""Persistent data-bound native model, suitable for external sampler adapters."""

import operator
from threading import RLock

import numpy as np

from .fit import _Layout


class BoundModel:
    """Evaluate unconstrained log density without rebuilding or reparsing data."""

    def __init__(self, native, *, contexts=(), owner=None, binding=None):
        self._native = native
        self._contexts = (native, *contexts)
        # External native callback addresses must remain alive as long as a
        # bound model can invoke them, even if the caller drops StanModel.
        self._owner = owner
        self._binding = binding
        from ._sampler_collection import _TaskPool

        self._workers = _TaskPool(len(self._contexts))
        self._worker_lock = RLock()
        self._layout, self.num_params = _Layout.from_metadata(native.metadata, ())
        self._parameters, _ = _Layout.from_metadata(native.metadata, (), parameters_only=True)
        self.unconstrained_param_names = tuple(
            line.split("\t")[1] for line in native.metadata.splitlines() if line.startswith("U\t")
        )
        self.param_names = tuple(self._parameters.variables)
        self.constrained_param_names = self._parameters.flat
        self.derivative_order = native.derivative_order

    def log_density_gradient(self, theta, *, propto=True, jacobian=True, out=None):
        """Return (log density, gradient), or scalar density when writing into out.

        ``out`` must be a writable contiguous float64 vector of length num_params.
        """
        if out is not None:
            if not isinstance(out, np.ndarray):
                raise TypeError("out must be a NumPy array")
            return self._native.gradient_into(theta, propto, jacobian, out)
        return self._native.evaluate(theta, propto, jacobian, False)

    def log_prob(self, theta, *, propto=True, jacobian=True):
        # For propto=False Stan can use plain double arithmetic. The
        # proportional case retains parameter dependence with var values.
        return self._native.log_prob(theta, propto, jacobian)

    @property
    def batch_workers(self):
        """Number of independent data-bound native contexts."""
        return len(self._contexts)

    def _worker_map(self, run, *args):
        # Serialise submissions from simultaneous callers. Native contexts
        # retain their own mutexes; each submission owns the pool until its
        # tasks finish (or the failure barrier joins them).
        with self._worker_lock:
            return list(self._workers.map(lambda values: run(*values), zip(*args, strict=True)))

    def close(self):
        """Release persistent batch worker threads; later calls can recreate them."""
        with self._worker_lock:
            self._workers.close()

    def _fork(self):
        """Create an independent, identically seeded native binding for a chain lane."""
        if self._owner is None or self._binding is None:
            raise ValueError("Parallel RMHMC requires a binding created by StanModel.bind")
        if getattr(self._owner, "_opencl", False):
            raise ValueError("Parallel RMHMC chains are not supported with OpenCL")
        if getattr(self._owner, "_external_functions", None):
            raise ValueError("Parallel RMHMC chains do not support registered external callbacks")
        encoded, seed = self._binding
        return self._owner._bind_encoded(encoded, seed, self.batch_workers)

    def _rmhmc_identity(self):
        """Identify the bound target, binary and numerical environment for resume."""
        import json

        from . import _checkpoint

        if self._owner is None or self._binding is None:
            raise ValueError("RMHMC checkpoints require a binding created by StanModel.bind")
        if getattr(self._owner, "_external_functions", None):
            raise ValueError("RMHMC checkpoints do not support registered external callbacks")
        if getattr(self._owner, "_opencl", False):
            raise ValueError("RMHMC checkpoints do not currently support OpenCL")
        encoded, seed = self._binding
        return {
            "environment": _checkpoint.environment(),
            "numpy": np.__version__,
            "model": self._owner.fingerprint,
            "library": _checkpoint.library_digest(self._owner._library),
            "data": _checkpoint.digest(_checkpoint.canonical_json(json.loads(encoded))),
            "binding_seed": seed,
            "batch_workers": self.batch_workers,
            "parameters": list(self.unconstrained_param_names),
        }

    def _batch(self, theta, propto, jacobian, gradient):
        if self.batch_workers == 1:
            return self._native.batch(theta, propto, jacobian, gradient)
        theta = np.asarray(theta, dtype=np.float64, order="C")
        if theta.ndim != 2 or theta.shape[1] != self.num_params:
            raise ValueError("Expected a (points, unconstrained parameters) array")
        workers = min(self.batch_workers, len(theta))
        if workers <= 1:
            return self._native.batch(theta, propto, jacobian, gradient)
        chunks = np.array_split(theta, workers)

        def run(native, chunk):
            return native.batch(chunk, propto, jacobian, gradient)

        # Each context has its own native mutex and autodiff evaluation stack.
        # The bridge releases the GIL for the complete chunk. Preserve input
        # row order, including when worker completion order differs.
        result = self._worker_map(run, self._contexts[:workers], chunks)
        if gradient:
            return np.concatenate([r[0] for r in result]), np.concatenate([r[1] for r in result])
        return np.concatenate(result)

    def log_prob_batch(self, theta, *, propto=True, jacobian=True):
        """Evaluate a (points, num_params) array, preserving row order."""
        return self._batch(theta, propto, jacobian, False)

    def log_density_gradient_batch(self, theta, *, propto=True, jacobian=True):
        """Return densities (points,) and gradients (points, num_params)."""
        return self._batch(theta, propto, jacobian, True)

    @property
    def hessian_method(self):
        """Default derivative method, reflecting the compiled capability."""
        return "autodiff" if self.derivative_order >= 2 else "numerical"

    def _method(self, method):
        if method == "auto":
            method = self.hessian_method
        if method == "autodiff":
            if self.derivative_order < 2:
                raise ValueError("Recompile with derivatives='second' for autodiff Hessians")
            return 1
        if method == "numerical":
            return 0
        raise ValueError("method must be auto, autodiff or numerical")

    def log_density_hessian(self, theta, *, propto=True, jacobian=True, method="auto"):
        """Return log density, gradient and dense unconstrained Hessian."""
        method_id = self._method(method)
        # The existing numerical Hessian uses coordinate-specific steps and
        # symmetrizes its output. Retain those semantics. Exact columns can
        # be evaluated independently by the explicitly requested contexts.
        if method_id == 1 and self.batch_workers > 1 and self.num_params > 1:
            theta = self._theta(theta)
            lp, grad = self.log_density_gradient(theta, propto=propto, jacobian=jacobian)
            hess = self._curvature(
                theta, list(range(self.num_params)), None, False, propto, jacobian, method_id
            )
            return lp, grad, hess
        return self._native.evaluate(theta, propto, jacobian, True, method_id)

    def hessian_vector_product(self, theta, vector, *, propto=True, jacobian=True, method="auto"):
        """Return (log density, Hessian @ vector) without constructing a Hessian."""
        return self._native.hvp(theta, vector, propto, jacobian, self._method(method))

    def _theta(self, theta):
        theta = np.asarray(theta, dtype=np.float64, order="C")
        if theta.shape != (self.num_params,):
            raise ValueError("Wrong parameter vector shape")
        return theta

    def _parallel_chunks(self, items, run):
        """Use at most one task per independent context; preserve input order."""
        workers = min(self.batch_workers, len(items))
        if workers <= 1:
            return [run(self._native, items)]
        bounds = [len(items) * i // workers for i in range(workers + 1)]
        chunks = [items[bounds[i] : bounds[i + 1]] for i in range(workers)]
        return self._worker_map(run, self._contexts[:workers], chunks)

    def hessian_vector_products(
        self, theta, directions, *, propto=True, jacobian=True, method="auto"
    ):
        """Evaluate multiple Hessian-vector products at a fixed position.

        Parameters
        ----------
        theta : array_like, shape (D,)
            Unconstrained parameter vector.
        directions : array_like, shape (M, D)
            One direction per row.
        propto, jacobian : bool, optional
            Stan density flags.
        method : {"auto", "autodiff", "numerical"}, optional
            Derivative method; auto preserves the compiled capability default.

        Returns
        -------
        log_density : ndarray, shape (M,)
            Density returned for each direction.
        products : ndarray, shape (M, D)
            Hessian-vector products in the same row order as directions.
        """
        method_id = self._method(method)
        theta = self._theta(theta)
        directions = np.asarray(directions, dtype=np.float64, order="C")
        if directions.ndim != 2 or directions.shape[1] != self.num_params:
            raise ValueError("Expected a (directions, unconstrained parameters) array")

        def run(native, chunk):
            return native.hvp_batch(theta, chunk, propto, jacobian, method_id)

        result = self._parallel_chunks(directions, run)
        if len(result) == 1:
            return result[0]
        return np.concatenate([r[0] for r in result]), np.concatenate([r[1] for r in result])

    def log_density_hessian_batch(self, theta, *, propto=True, jacobian=True, method="auto"):
        """Return (B,), (B,D), (B,D,D) for unconstrained positions (B,D).

        Each worker evaluates independent positions in one native call. Unlike
        the single-position exact Hessian, this parallelizes over positions,
        not Hessian columns. Dense output requires O(B D^2) memory.
        """
        method_id = self._method(method)
        theta = self._batch_array(theta)
        return self._combine(
            self._parallel_chunks(
                theta, lambda native, rows: native.hessian_batch(rows, propto, jacobian, method_id)
            )
        )

    def _batch_array(self, value, *, shared=False):
        value = np.asarray(value, dtype=np.float64, order="C")
        if shared and value.shape == (self.num_params,):
            return value
        if value.ndim != 2 or value.shape[1] != self.num_params:
            raise ValueError("Expected a (points, unconstrained parameters) array")
        return value

    @staticmethod
    def _combine(result):
        if len(result) == 1:
            return result[0]
        return tuple(np.concatenate(parts, axis=0) for parts in zip(*result, strict=True))

    def _product_batch(self, theta, direction, second_direction, propto, jacobian, third, method):
        arrays = [self._batch_array(a, shared=True) for a in (theta, direction)]
        if third:
            arrays.append(self._batch_array(second_direction, shared=True))
        counts = {len(a) for a in arrays if a.ndim == 2}
        if not counts:
            raise ValueError("At least one argument must be a matrix of rows")
        if len(counts) != 1:
            raise ValueError("Batch row counts differ")
        size = counts.pop()
        if not third:
            arrays.append(np.empty(0, dtype=np.float64))  # ignored by the native HVP path
        workers = max(1, min(self.batch_workers, size))

        # Shared arrays are passed by reference rather than copied to a (B,D) buffer.
        def run(native, start, stop):
            args = [a[start:stop] if a.ndim == 2 else a for a in arrays]
            return native.product_batch(*args, propto, jacobian, third, method)

        if workers == 1:
            return run(self._native, 0, size)
        bounds = [size * i // workers for i in range(workers + 1)]
        result = self._worker_map(run, self._contexts[:workers], bounds[:-1], bounds[1:])
        return self._combine(result)

    def hessian_vector_product_batch(
        self, theta, direction, *, propto=True, jacobian=True, method="auto"
    ):
        """Return densities (B,) and HVPs (B,D) at shared or varying positions.

        Both arguments may be (D,) or (B,D), with at least one matrix.
        One-dimensional arguments are broadcast over rows without tiling.
        """
        return self._product_batch(
            theta, direction, None, propto, jacobian, False, self._method(method)
        )

    def _require_third(self):
        if self.derivative_order < 3:
            raise ValueError("Recompile with derivatives='third' for third-order autodiff")

    def third_product(self, theta, direction, second_direction=None, *, propto=True, jacobian=True):
        """Return (log density, gradient, D^3 log_density[u,v,.]) in unconstrained coordinates.

        Directions are fixed, not differentiated. If v is omitted, use u twice.
        Requires derivatives='third'; never falls back to finite differences.
        """
        self._require_third()
        if second_direction is None:
            second_direction = direction
        return self._native.third_product(theta, direction, second_direction, propto, jacobian)

    def third_product_batch(
        self, theta, direction, second_direction=None, *, propto=True, jacobian=True
    ):
        """Return (B,), (B,D), (B,D) using shared or varying positions and directions."""
        self._require_third()
        if second_direction is None:
            second_direction = direction
        return self._product_batch(theta, direction, second_direction, propto, jacobian, True, 0)

    def hessian_directional_columns(self, theta, direction, indices, *, propto=True, jacobian=True):
        """Selected columns of D_direction Hessian(log_density), shape (D,K)."""
        self._require_third()
        theta, direction = self._theta(theta), self._theta(direction)
        if not np.isfinite(theta).all() or not np.isfinite(direction).all():
            raise ValueError("Third-product inputs must be finite")
        indices = self._indices(indices)
        result = self._parallel_chunks(
            indices,
            lambda native, chunk: native.third_columns(theta, direction, chunk, propto, jacobian),
        )
        return result[0] if len(result) == 1 else np.concatenate(result, axis=-1)

    def hessian_directional_derivative(self, theta, direction, *, propto=True, jacobian=True):
        """Directional derivative of the unconstrained Hessian, shape (D,D)."""
        result = self.hessian_directional_columns(
            theta, direction, range(self.num_params), propto=propto, jacobian=jacobian
        )
        # Analytical symmetry; remove only floating-point roundoff asymmetry.
        return 0.5 * result + 0.5 * result.T

    def softabs_metric(self, theta, *, alpha=1.0, propto=True, jacobian=True):
        """Return (log density, gradient, SoftAbsMetric) using the potential Hessian -H."""
        from ._softabs import SoftAbsMetric, _alpha

        alpha = _alpha(alpha)
        lp, grad, hess = self.log_density_hessian(
            theta, propto=propto, jacobian=jacobian, method="autodiff"
        )
        return lp, grad, SoftAbsMetric.from_hessian(-hess, alpha=alpha)

    def softabs_metric_directional(
        self, theta, direction, *, alpha=1.0, propto=True, jacobian=True
    ):
        """Return (log density, gradient, metric, D_direction metric) using third-order AD."""
        self._require_third()
        lp, grad, metric = self.softabs_metric(theta, alpha=alpha, propto=propto, jacobian=jacobian)
        dh = self.hessian_directional_derivative(theta, direction, propto=propto, jacobian=jacobian)
        return lp, grad, metric, metric.directional(-dh)

    def softabs_hamiltonian(self, theta, momentum, *, alpha=1.0, propto=True, jacobian=True):
        """Return (Hamiltonian, dH/dtheta, dH/dmomentum) for the SoftAbs metric.

        H = -log_density + 0.5*(logdet(G) + p.T @ inv(G) @ p).
        Omits the constant D/2 log(2*pi). Momentum is held fixed in dH/dtheta.
        Uses at most D contracted third derivatives, no rank-three tensor.
        This is a Hamiltonian evaluator, not an RMHMC integrator or sampler.
        """
        self._require_third()
        momentum = self._theta(momentum)
        if not np.isfinite(momentum).all():
            raise ValueError("Momentum must be finite")
        lp, grad, metric = self.softabs_metric(theta, alpha=alpha, propto=propto, jacobian=jacobian)
        velocity = metric.solve(momentum)
        energy = -lp + 0.5 * (metric.logdet + momentum @ velocity)
        force_gradient = self._softabs_force(
            theta, grad, metric, velocity, propto=propto, jacobian=jacobian
        )
        return float(energy), force_gradient, velocity

    def _softabs_force(
        self, theta, grad, metric, velocity, *, propto=True, jacobian=True, counts=None
    ):
        # Shared with the integrator: repeated momentum iterates at the same
        # position can reuse the Hessian/eigendecomposition.
        # Factor the symmetric spectral contraction weight to reduce D^2
        # pairwise third products to at most D rank-one third products.
        z = metric.eigenvectors.T @ velocity
        weight = (
            0.5
            * metric.divided_differences
            * (np.diag(1 / metric.metric_eigenvalues) - np.outer(z, z))
        )
        weights, basis = np.linalg.eigh(weight)
        keep = weights != 0
        directions = (metric.eigenvectors @ basis[:, keep]).T
        if counts is not None:
            counts["third_product_requests"] += len(directions)
        _, _, products = self.third_product_batch(
            theta, directions, propto=propto, jacobian=jacobian
        )
        # The metric is a spectral function of -H(log_density), hence minus.
        return -grad - weights[keep] @ products

    def sample_rmhmc(self, **kwargs):
        """Experimental fixed-length SoftAbs RMHMC (see :func:`pystan.sample_rmhmc`)."""
        from ._rmhmc import sample_rmhmc

        return sample_rmhmc(self, **kwargs)

    def resume_rmhmc(self, path, **kwargs):
        """Continue a trusted RMHMC checkpoint for this exact bound target."""
        from ._rmhmc import resume_rmhmc

        return resume_rmhmc(self, path, **kwargs)

    def _curvature(self, theta, columns, rows, diagonal, propto, jacobian, method_id):
        def run(native, chunk):
            return native.hvp_columns(theta, chunk, rows, diagonal, propto, jacobian, method_id)

        result = self._parallel_chunks(columns, run)
        return result[0] if len(result) == 1 else np.concatenate(result, axis=-1)

    def _indices(self, indices):
        out = []
        for value in indices:
            if isinstance(value, (bool, np.bool_)):
                raise TypeError("Hessian indices must be integers")
            index = operator.index(value)
            if not 0 <= index < self.num_params:
                raise IndexError("Hessian index out of bounds")
            out.append(index)
        return out

    def hessian_columns(self, theta, indices, *, propto=True, jacobian=True, method="auto"):
        """Selected columns in unconstrained parameter order, shape (D, K)."""
        return self._curvature(
            self._theta(theta),
            self._indices(indices),
            None,
            False,
            propto,
            jacobian,
            self._method(method),
        )

    def hessian_block(self, theta, indices, *, propto=True, jacobian=True, method="auto"):
        """Principal submatrix, shape (K, K), without storing D by K columns."""
        indices = self._indices(indices)
        return self._curvature(
            self._theta(theta), indices, indices, False, propto, jacobian, self._method(method)
        )

    def hessian_diagonal(self, theta, *, propto=True, jacobian=True, method="auto"):
        """Diagonal curvature; D directional evaluations, O(D) output storage."""
        return self._curvature(
            self._theta(theta),
            list(range(self.num_params)),
            None,
            True,
            propto,
            jacobian,
            self._method(method),
        )

    def unconstrain_params(self, params):
        from .model import _encode, _json_mapping

        return self._native.unconstrain(_encode(_json_mapping(params)))

    def unconstrain_array(self, params):
        return self._native.unconstrain_array(params)

    def constrain_params(
        self, theta, *, include_generated=False, include_transformed=None, seed=None
    ):
        """Constrain coordinates; transformed outputs can be requested without RNG GQ."""
        from .model import _seed

        transformed = (
            include_generated if include_transformed is None else bool(include_transformed)
        )
        if transformed and include_generated:
            layout = self._layout
        elif not (transformed or include_generated):
            layout = self._parameters
        else:
            cache = "_layout_transformed" if transformed else "_layout_generated"
            layout = getattr(self, cache, None)
            if layout is None:
                layout, _ = _Layout.from_metadata(
                    self._native.metadata,
                    (),
                    save_transformed=transformed,
                    save_generated=include_generated,
                )
                setattr(self, cache, layout)
        values = self._native.constrain(theta, _seed(seed), 1, transformed, include_generated)
        raw = np.asarray(values).reshape(1, 1, -1)
        return {name: layout.variable(name, raw)[0, 0] for name in layout.variables}
