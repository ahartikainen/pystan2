"""Compatibility imports for the former pystan.api module."""

from ._build import stanc
from .model import stan

__all__ = ["stan", "stanc"]
