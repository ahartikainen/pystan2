"""Persistent data-bound native model, suitable for external sampler adapters."""

import numpy as np

from .fit import _Layout


class BoundModel:
    """Evaluate unconstrained log density without rebuilding or reparsing data."""

    def __init__(self, native):
        self._native = native
        self._layout, self.num_params = _Layout.from_metadata(native.metadata, ())
        self._parameters, _ = _Layout.from_metadata(native.metadata, (), parameters_only=True)
        self.unconstrained_param_names = tuple(
            line.split("\t")[1] for line in native.metadata.splitlines() if line.startswith("U\t")
        )
        self.param_names = tuple(self._parameters.variables)
        self.constrained_param_names = self._parameters.flat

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

    def log_prob_batch(self, theta, *, propto=True, jacobian=True):
        """Evaluate a (points, num_params) array in one native call."""
        return self._native.batch(theta, propto, jacobian, False)

    def log_density_gradient_batch(self, theta, *, propto=True, jacobian=True):
        """Return densities (points,) and gradients (points, num_params)."""
        return self._native.batch(theta, propto, jacobian, True)

    def log_density_hessian(self, theta, *, propto=True, jacobian=True):
        """Return log density, gradient and finite-difference Hessian of the gradient."""
        return self._native.evaluate(theta, propto, jacobian, True)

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
