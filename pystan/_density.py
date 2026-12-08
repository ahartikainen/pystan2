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
        return self._native.evaluate(theta, propto, jacobian, True, self._method(method))

    def hessian_vector_product(self, theta, vector, *, propto=True, jacobian=True, method="auto"):
        """Return (log density, Hessian @ vector) without constructing a Hessian."""
        return self._native.hvp(theta, vector, propto, jacobian, self._method(method))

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

    def hessian_columns(self, theta, indices, **kwargs):
        """Selected columns in unconstrained parameter order, shape (D, K)."""
        indices = self._indices(indices)
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (self.num_params,):
            raise ValueError("Wrong parameter vector shape")
        out = np.empty((self.num_params, len(indices)))
        direction = np.zeros(self.num_params)
        for k, i in enumerate(indices):
            direction[i] = 1
            out[:, k] = self.hessian_vector_product(theta, direction, **kwargs)[1]
            direction[i] = 0
        return out

    def hessian_block(self, theta, indices, **kwargs):
        """Principal submatrix, shape (K, K), without storing D by K columns."""
        indices = self._indices(indices)
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (self.num_params,):
            raise ValueError("Wrong parameter vector shape")
        out = np.empty((len(indices), len(indices)))
        direction = np.zeros(self.num_params)
        for k, i in enumerate(indices):
            direction[i] = 1
            out[:, k] = self.hessian_vector_product(theta, direction, **kwargs)[1][indices]
            direction[i] = 0
        return out

    def hessian_diagonal(self, theta, **kwargs):
        """Diagonal curvature; D directional evaluations, O(D) output storage."""
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (self.num_params,):
            raise ValueError("Wrong parameter vector shape")
        out = np.empty(self.num_params)
        direction = np.zeros(self.num_params)
        for i in range(self.num_params):
            direction[i] = 1
            out[i] = self.hessian_vector_product(theta, direction, **kwargs)[1][i]
            direction[i] = 0
        return out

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
