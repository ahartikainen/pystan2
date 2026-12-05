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

    def log_density_gradient(self, theta, *, propto=True, jacobian=True):
        """Return log density and reverse-mode gradient."""
        return self._native.evaluate(theta, propto, jacobian, False)

    def log_prob(self, theta, *, propto=True, jacobian=True):
        return self.log_density_gradient(theta, propto=propto, jacobian=jacobian)[0]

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
