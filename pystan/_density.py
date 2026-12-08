"""Persistent data-bound native model, suitable for external sampler adapters."""

import operator
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .fit import _Layout


class BoundModel:
    """Evaluate unconstrained log density without rebuilding or reparsing data."""

    def __init__(self, native, *, contexts=(), owner=None):
        self._native = native
        self._contexts = (native, *contexts)
        # External native callback addresses must remain alive as long as a
        # bound model can invoke them, even if the caller drops StanModel.
        self._owner = owner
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

        def run(item):
            native, chunk = item
            return native.batch(chunk, propto, jacobian, gradient)

        # Each context has its own native mutex and autodiff evaluation stack.
        # The bridge releases the GIL for the complete chunk. Preserve input
        # row order, including when worker completion order differs.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result = list(pool.map(run, zip(self._contexts[:workers], chunks, strict=True)))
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
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(run, self._contexts[:workers], chunks))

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

    def constrain_params(self, theta, *, include_generated=False, seed=None):
        from .model import _seed

        layout = self._layout if include_generated else self._parameters
        values = self._native.constrain(theta, _seed(seed), 1, include_generated, include_generated)
        raw = np.asarray(values).reshape(1, 1, -1)
        return {name: layout.variable(name, raw)[0, 0] for name in layout.variables}
