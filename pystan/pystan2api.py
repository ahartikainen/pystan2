"""Opt-in PyStan 2 extraction defaults over the modern native implementation.

Existing top-level ordered draw access is unchanged. The compatibility flag is
stored on the real result, so pickling and fit archives keep the same behavior.
"""

from ._build import stanc
from ._result_io import load_fit as _load_fit
from .fit import StanFit
from .model import StanModel as _StanModel
from .model import stan as _stan


class StanModel(_StanModel):
    """Same compiled model, with historical defaults on sampling results."""

    def sampling(self, *args, **kwargs):
        fit = super().sampling(*args, **kwargs)
        fit._legacy_defaults = True
        return fit


def stan(*args, **kwargs):
    fit = _stan(*args, **kwargs)
    fit._legacy_defaults = True
    return fit


def load_fit(path, **kwargs):
    fit = _load_fit(path, **kwargs)
    if isinstance(fit, StanFit):
        fit._legacy_defaults = True
    return fit


load_model = StanModel.load
__all__ = ["StanModel", "stan", "stanc", "load_fit", "load_model"]
