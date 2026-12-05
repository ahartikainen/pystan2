"""Experimental PyStan 2-style, in-process interface to modern Stan."""

from ._build import MATH_VERSION, STAN_VERSION, BuildError, build_models, install_stan, stanc
from .fit import StanFit
from .model import StanModel, stan

__version__ = "2026.12.5"
__all__ = ["StanModel", "StanFit", "stan", "stanc", "build_models", "install_stan",
           "BuildError", "STAN_VERSION", "MATH_VERSION", "__version__"]
