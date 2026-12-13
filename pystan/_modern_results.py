"""Chain-first result views over the existing lossless native result classes."""

from collections.abc import Mapping
from pathlib import Path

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
    def timing(self):
        """Elapsed inference call; None for untimed or older/imported results."""
        return self.metadata.get("timing")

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

    @property
    def trace_array(self):
        """Native detailed records, or None if not captured."""
        raw = self._fit.trace_array
        if raw is None:
            return None
        result = np.asarray(raw).view()
        result.setflags(write=False)
        return result

    @property
    def trace_columns(self):
        """Column names for the captured native inner records."""
        return self._fit.trace_columns

    @property
    def trace_seen(self):
        """Number of eligible records emitted by the native trace sink."""
        return self._fit.trace_seen

    @property
    def trace_truncated(self):
        """Whether the native capture budget omitted records."""
        return self._fit.trace_truncated

    def to_datatree(self, **kwargs):
        """Complete labeled inference groups, independent of ArviZ."""
        return self._fit.to_datatree(**kwargs)

    def to_xarray(self, group=None, **kwargs):
        """Primary Dataset or one explicitly requested group."""
        return self.to_datatree(**kwargs)[group or self._fit._primary_group].to_dataset()

    def to_unconstrained(
        self, posterior=None, *, include_warmup=False, labeled=False, chunk_rows=1024
    ):
        """Reconstruct unconstrained coordinates with a compatible native model.

        Stored posterior draws are constrained. This is a transform, not an
        exact recovery of the original floating-point integrator states.
        Detached results require the originating bound model explicitly.
        """
        from ._checkpoint import canonical_json
        from ._modern import BoundModel
        from .model import _int

        chunk_rows = _int(chunk_rows, "chunk_rows", 1)
        if posterior is None:
            bound = self._fit.bound_model
        else:
            if not isinstance(posterior, BoundModel):
                raise TypeError("posterior must be a BoundModel")
            if self.metadata.get(
                "model_fingerprint"
            ) != posterior.model.fingerprint or canonical_json(self._fit.data) != canonical_json(
                posterior.data
            ):
                raise ValueError("Result and bound model/data fingerprints do not match")
            bound = posterior.native_bound
        point = isinstance(self._fit, StanOptimization) or (
            isinstance(self, GeneratedQuantitiesResult) and self._point
        )
        if include_warmup and not isinstance(self, SampleResult):
            raise ValueError("Warmup is available only for MCMC results")
        raw = (
            self._fit._output
            if isinstance(self._fit, StanOptimization)
            else self._fit.draws(inc_warmup=include_warmup)
        )
        names = bound.constrained_param_names
        if not set(names) <= self._fit._layout.lookup.keys():
            raise ValueError("Result omitted required constrained parameters")
        indices = [self._fit._layout.lookup[name] for name in names]
        draws, chains = raw.shape[:2]
        values = np.empty((chains, draws, bound.num_params), dtype=np.float64)
        for c in range(chains):
            for start in range(0, draws, chunk_rows):
                stop = min(start + chunk_rows, draws)
                points = np.ascontiguousarray(raw[start:stop, c, :][:, indices])
                if hasattr(bound._native, "unconstrain_batch"):
                    values[c, start:stop] = bound._native.unconstrain_batch(points)
                else:
                    for i, row in enumerate(points, start):
                        values[c, i] = bound.unconstrain_array(row)
        if point:
            values = values[0, 0]
            axes = ()
        elif self._independent:
            values = values.reshape((chains * draws, bound.num_params))
            axes = ("proposal",) if getattr(self._fit, "is_raw_proposals", False) else ("sample",)
        else:
            axes = ("chain", "draw")
        values.setflags(write=False)
        if not labeled:
            return values
        import xarray as xr

        coords = {"unconstrained_parameter": list(bound.unconstrained_param_names)}
        if "chain" in axes:
            coords["chain"] = list(self._fit.chain_ids)
        if "draw" in axes:
            if include_warmup:
                # A combined array indexes retained rows; unlike separate
                # posterior/warmup groups it has no common iteration origin.
                coords["draw"] = np.arange(values.shape[axes.index("draw")])
            else:
                primary = self.to_xarray()
                coords["draw"] = primary.coords["draw"].values
        if "sample" in axes or "proposal" in axes:
            axis = axes[0]
            coords[axis] = self.to_xarray().coords[axis].values
        return xr.DataArray(
            values, dims=(*axes, "unconstrained_parameter"), coords=coords, name="unconstrained"
        )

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
        """Write a .zip, .nc or .zarr result archive (not a checkpoint)."""
        if kwargs.get("format") == "zip" or (
            kwargs.get("format") is None and Path(path).suffix.lower() == ".zip"
        ):
            from ._result_zip import save_zip

            kwargs.pop("format", None)
            return save_zip(self._fit, path, **kwargs)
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
    def sampling_profile(self):
        """Opt-in per-chain native phase timings (may overlap)."""
        from copy import deepcopy

        return deepcopy(self._fit.sampling_profile)

    @property
    def draw_timing(self):
        """Opt-in native completion times; live results only."""
        return self._fit.draw_timing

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
    def jacobian_adjustment(self):
        """Whether the optimized objective includes the transformation Jacobian."""
        return self._fit.jacobian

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
    """Read a versioned ZIP, NetCDF or Zarr archive as a modern result."""
    if kwargs.get("format") == "zip" or (
        kwargs.get("format") is None and Path(path).suffix.lower() == ".zip"
    ):
        from ._result_zip import load_zip

        kwargs.pop("format", None)
        return _wrap_result(load_zip(path, **kwargs))
    from ._result_io import load_fit

    return _wrap_result(load_fit(path, **kwargs))
