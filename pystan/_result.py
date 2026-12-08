"""Shared, dependency-light result access and portable persistence entry points."""

from copy import deepcopy


class Result:
    """Common result protocol; optional libraries are imported on demand."""

    @property
    def metadata(self):
        """Return a detached copy of the inference provenance."""
        from . import MATH_VERSION, STAN_VERSION, __version__

        if hasattr(self, "_provenance"):
            return deepcopy(self._provenance)
        return deepcopy(
            {
                "method": self.method,
                "model_name": getattr(self, "model_name", None),
                "seed": self.seed,
                "pystan_version": __version__,
                "stan_version": STAN_VERSION,
                "stan_math_version": MATH_VERSION,
                "settings": getattr(self, "_inference_settings", {}),
            }
        )

    def set_labels(self, *, coords=None, dims=None):
        """Store dimension labels for subsequent exports; return this result.

        Parameters
        ----------
        coords : mapping, optional
            Dimension names mapped to one-dimensional coordinate values.
        dims : mapping, optional
            Variable names mapped to their nonsampling dimension names.
        """
        self._coords = deepcopy(dict(coords or {}))
        self._dims = deepcopy(dict(dims or {}))
        return self

    def set_groups(self, **groups):
        """Store explicit inference group mappings for labeled exports."""
        allowed = {
            "posterior_predictive",
            "predictions",
            "log_likelihood",
            "observed_data",
            "constant_data",
            "predictions_constant_data",
        }
        if groups.keys() - allowed:
            raise ValueError(f"Unknown group options: {groups.keys() - allowed}")
        self._group_options = deepcopy(groups)
        return self

    def variables(self, names=None, **kwargs):
        """Return a dictionary of structured variables in native order."""
        if names is None:
            names = getattr(self, "_selected", self._layout.variables)
        if isinstance(names, str):
            names = [names]
        return {name: self.variable(name, **kwargs) for name in names}

    def to_dict(self, names=None, **kwargs):
        """Return structured NumPy arrays without implicit permutation."""
        return self.variables(names, **kwargs)

    @property
    def profile(self):
        """Available profiling measurements, or None."""
        return getattr(self, "_sampling_profile", None)

    def to_xarray(self, group=None, **kwargs):
        """Return the primary labeled Dataset, or the requested group."""
        tree = self.to_datatree(**kwargs)
        return tree[group or self._primary_group].to_dataset()

    def to_netcdf(self, path, *, engine="h5netcdf", overwrite=False):
        """Save a complete versioned result to grouped NetCDF4."""
        from ._result_io import save_result

        return save_result(self, path, format="netcdf", engine=engine, overwrite=overwrite)

    def to_zarr(self, path, *, zarr_format=3, overwrite=False):
        """Save a complete versioned result to a Zarr v2 or v3 directory."""
        from ._result_io import save_result

        return save_result(self, path, format="zarr", zarr_format=zarr_format, overwrite=overwrite)

    def save(self, path, **kwargs):
        """Save a result; infer the storage backend from .nc or .zarr."""
        from ._result_io import save_result

        return save_result(self, path, **kwargs)
