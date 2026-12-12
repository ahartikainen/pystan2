"""Opt-in PyStan 2 extraction defaults over the modern native implementation.

Existing top-level ordered draw access is unchanged. The compatibility flag is
stored on the real result, so pickling and fit archives keep the same behavior.
"""

from . import diagnostics, misc
from ._arviz import inference_tree, to_arviz
from ._build import stanc
from ._csv import load_csv as _load_csv
from ._partial import read_partial
from ._result_io import load_fit as _load_fit
from ._result_io import open_fit
from ._stream import open_history
from .diagnostics import check_hmc_diagnostics
from .fit import StanFit
from .misc import read_rdump, stan_rdump, stansummary
from .model import StanModel as _StanModel
from .model import stan as _stan


class StanModel(_StanModel):
    """Same compiled model, with historical defaults on sampling results."""

    def sampling(self, *args, **kwargs):
        kwargs.setdefault("check_hmc_diagnostics", None)
        fit = super().sampling(*args, **kwargs)
        fit._legacy_defaults = True
        return fit


def stan(*args, **kwargs):
    kwargs.setdefault("check_hmc_diagnostics", None)
    fit = _stan(*args, **kwargs)
    fit._legacy_defaults = True
    return fit


def load_fit(path, **kwargs):
    fit = _load_fit(path, **kwargs)
    if isinstance(fit, StanFit):
        fit._legacy_defaults = True
    return fit


def load_csv(paths, **kwargs):
    fit = _load_csv(paths, **kwargs)
    if isinstance(fit, StanFit):
        fit._legacy_defaults = True
    return fit


load_model = StanModel.load
__all__ = [
    "StanModel",
    "stan",
    "stanc",
    "load_fit",
    "load_csv",
    "open_fit",
    "open_history",
    "read_partial",
    "inference_tree",
    "to_arviz",
    "load_model",
    "diagnostics",
    "misc",
    "check_hmc_diagnostics",
    "read_rdump",
    "stan_rdump",
    "stansummary",
]
