"""Chain-first result views over the existing lossless native result classes."""

from collections.abc import Mapping

import numpy as np

from .fit import (
    _STATS,
    StanFit,
    StanFixedParam,
    StanGeneratedQuantities,
    StanLaplace,
    StanOptimization,
    StanPathfinder,
    StanVariational,
)


class InferenceResult(Mapping):
    """Structured NumPy access, labeled exports and persistence without permutations.

    ``native_fit`` is an explicit bridge to the previous API. The modern view
    does not modify native draw storage or the native result archive format.
    """

    def __init__(self, native_fit):
        self._fit = native_fit

    @property
    def native_fit(self):
        """Original result, for advanced operations not yet migrated."""
        return self._fit

    @property
    def metadata(self):
        return self._fit.metadata

    @property
    def method(self):
        return self._fit.method

    @property
    def variable_names(self):
        return tuple(self)

    @property
    def variable_shapes(self):
        return self._fit.variable_shapes

    def __iter__(self):
        return iter(self._fit.variable_names)

    def __len__(self):
        return len(self._fit.variable_names)

    def __contains__(self, name):
        return name in self._fit.variable_names

    def __getitem__(self, name):
        return self.variable(name)

    def variable(self, name, *, copy=False):
        if name not in self:
            raise KeyError(name)
        array = np.asarray(self._fit.variable(name)).view()
        array.setflags(write=False)
        return array.copy() if copy else array

    def to_numpy(self, name=None, *, copy=False):
        """One named variable or a mapping of all selected variables."""
        if name is not None:
            return self.variable(name, copy=copy)
        return {key: self.variable(key, copy=copy) for key in self}

    @property
    def diagnostics(self):
        return self._fit.diagnostics

    @property
    def history(self):
        return self._fit.history

    @property
    def history_array(self):
        return self._fit.history_array

    def to_datatree(self, **kwargs):
        """Complete labeled inference groups, independent of ArviZ."""
        tree = self._fit.to_datatree(**kwargs)
        # The existing backend uses 'sample' for independent approximations.
        # Rename only sample axes, never the parameter/history axes or raw
        # Pathfinder proposal axis. Keep the compatibility archive unchanged.
        for name in list(tree.children):
            node = tree[name]
            ds = node.to_dataset()
            if ds.attrs.get("sample_dims") == ["sample"]:
                ds = ds.rename({"sample": "draw"})
                ds.attrs["sample_dims"] = ["draw"]
                tree[name] = ds
        return tree

    def to_xarray(self, group=None, **kwargs):
        """Primary Dataset or one explicitly requested group."""
        return self.to_datatree(**kwargs)[group or self._fit._primary_group].to_dataset()

    def set_groups(self, **groups):
        """Explicitly classify predictive, likelihood and observed-data variables."""
        self._fit.set_groups(**groups)
        return self

    def to_arviz(self, **kwargs):
        """Use the version-specific ArviZ adapter without guessing group names."""
        if isinstance(self._fit, StanFit) and self._fit._primary_group == "posterior":
            kwargs.setdefault(
                "log_likelihood",
                getattr(self._fit, "_group_options", {}).get("log_likelihood", False),
            )
        return self._fit.to_arviz(**kwargs)

    def save(self, path, **kwargs):
        """Write the existing versioned .nc or .zarr result archive."""
        from ._result_io import save_result

        return save_result(self, path, **kwargs)

    def to_netcdf(self, path, **kwargs):
        return self.save(path, format="netcdf", **kwargs)

    def to_zarr(self, path, **kwargs):
        return self.save(path, format="zarr", **kwargs)

    def __repr__(self):
        return f"<{type(self).__name__}: {self.method}, {len(self)} variables>"


class _DrawResult(InferenceResult):
    """Shared draw access for MCMC and approximate inference."""

    @property
    def _independent(self):
        return getattr(self._fit, "_source_method", self.method) in {
            "advi_meanfield",
            "advi_fullrank",
            "laplace",
            "pathfinder",
        }

    def _ordered(self, value):
        # Raw draw storage is (draw, chain, ...). Independent draws have
        # one sample axis, even when generated quantities inherit their source.
        array = np.asarray(value).swapaxes(0, 1)
        if self._independent:
            array = array.reshape((array.shape[0] * array.shape[1], *array.shape[2:]))
        array = array.view()
        array.setflags(write=False)
        return array

    def variable(self, name, *, copy=False):
        if name not in self:
            raise KeyError(name)
        array = self._ordered(self._fit.variable(name))
        return array.copy() if copy else array

    @property
    def draws(self):
        """Dictionary of structured posterior/approximation/simulation arrays."""
        return self.to_numpy()

    @property
    def num_draws(self):
        """Draws per chain for MCMC, total draws for independent approximations."""
        return self._fit.num_draws_sampling * (self._fit.chains if self._independent else 1)

    @property
    def sample_stats(self):
        """Analysis diagnostic names and values in the same draw order."""
        return self._stats(self._fit.method_variables())

    def _stats(self, values):
        result = {}
        for name, value in values.items():
            if name == "lp__" and self.method.startswith("advi_"):
                continue
            key, dtype = _STATS[name]
            array = self._ordered(value)
            result[key] = array if dtype is None else array.astype(dtype, copy=False)
        max_depth = self.metadata["settings"].get("max_depth")
        if "tree_depth" in result and max_depth is not None:
            result["reached_max_treedepth"] = result["tree_depth"] >= max_depth
        return result

    @property
    def diagnostics(self):
        return self.sample_stats

    def summary(self, *, probs=(0.025, 0.5, 0.975)):
        """Descriptive statistics over draw axes; use ArviZ for MCMC diagnostics.

        The returned mapping is variable -> {mean, sd, quantile}. Parameter
        axes (including empty axes) are preserved. Quantile is the first axis.
        """
        if getattr(self._fit, "is_raw_proposals", False):
            raise ValueError("Raw Pathfinder proposals are not posterior samples")
        probabilities = np.asarray(probs, dtype=float)
        if (
            probabilities.ndim != 1
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
        ):
            raise ValueError("probs must be a one-dimensional sequence in [0, 1]")
        axes = (0,) if self._independent else (0, 1)
        result = {}
        for name, value in self.items():
            count = np.prod(value.shape[: len(axes)])
            result[name] = {
                "mean": np.mean(value, axis=axes),
                "sd": np.std(value, axis=axes, ddof=1)
                if count > 1
                else np.full(value.shape[len(axes) :], np.nan),
                "quantile": np.quantile(value, probabilities, axis=axes)
                if value.size
                else np.full((len(probabilities), *value.shape[len(axes) :]), np.nan),
            }
        return result


class SampleResult(_DrawResult):
    """MCMC draws with shape (chain, draw, *parameter_shape)."""

    @property
    def chains(self):
        return self._fit.chains

    @property
    def chain_ids(self):
        return self._fit.chain_ids

    @property
    def warmup(self):
        count = self._fit.num_draws_warmup
        return {
            name: self._ordered(self._fit.variable(name, inc_warmup=True)[:count]) for name in self
        }

    @property
    def warmup_sample_stats(self):
        count = self._fit.num_draws_warmup
        return self._stats(
            {
                name: value[:count]
                for name, value in self._fit.method_variables(inc_warmup=True).items()
            }
        )

    @property
    def tuning(self):
        return self._fit.tuning


class FixedParamResult(_DrawResult):
    """Fixed-parameter simulations, with explicit chain and draw axes."""

    @property
    def chains(self):
        return self._fit.chains

    @property
    def chain_ids(self):
        return self._fit.chain_ids


class OptimizeResult(InferenceResult):
    """One point estimate; no synthetic chain or draw dimensions."""

    @property
    def parameters(self):
        names = self._fit.parameter_names
        return {name: self[name] for name in self if names is None or name in names}

    @property
    def objective(self):
        """Maximized Stan log density, not the negative objective."""
        return self._fit.lp

    @property
    def converged(self):
        return self._fit.converged


class VariationalResult(_DrawResult):
    """Independent approximate draws, with no manufactured MCMC chain."""

    @property
    def center(self):
        return self._fit.variational_mean


class PathfinderResult(_DrawResult):
    """Pathfinder posterior draws or explicitly requested raw proposals."""

    @property
    def is_raw_proposals(self):
        return self._fit.is_raw_proposals

    @property
    def path_ids(self):
        return self._fit.draw_path_ids


class LaplaceResult(_DrawResult):
    """Independent Gaussian approximation draws."""


class GeneratedQuantitiesResult(_DrawResult):
    """Generated quantities preserving the source inference axes."""

    @property
    def _point(self):
        return getattr(self._fit, "_source_method", None) == "optimize"

    def _ordered(self, value):
        if self._point:
            array = np.asarray(value)[0, 0].view()
            array.setflags(write=False)
            return array
        return super()._ordered(value)

    def summary(self, **kwargs):
        if self._point:
            raise ValueError("A generated point has no sampling distribution")
        return super().summary(**kwargs)


def _wrap_result(fit):
    """Preserve the exact existing result implementation and provenance."""
    for native, modern in (
        (StanOptimization, OptimizeResult),
        (StanFixedParam, FixedParamResult),
        (StanVariational, VariationalResult),
        (StanPathfinder, PathfinderResult),
        (StanLaplace, LaplaceResult),
        (StanGeneratedQuantities, GeneratedQuantitiesResult),
        (StanFit, SampleResult),
    ):
        if isinstance(fit, native):
            return modern(fit)
    raise TypeError("Expected an individual Stan inference result; collections use compatibility")


def load_result(path, **kwargs):
    """Read an existing versioned NetCDF or Zarr archive as a modern result."""
    from ._result_io import load_fit

    return _wrap_result(load_fit(path, **kwargs))
