"""Shared, dependency-light result access and portable persistence entry points."""

from collections.abc import Mapping
from copy import deepcopy

import numpy as np


class Result(Mapping):
    """Common result protocol; optional libraries are imported on demand."""

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("_native_library", "_native_owner", "_bound"):
            state.pop(name, None)
        return state

    @property
    def bound_model(self):
        """Live data-bound model, available after attaching a compatible model."""
        try:
            return self._bound
        except AttributeError as exc:
            raise RuntimeError(
                "Attach a compiled model before requesting density operations"
            ) from exc

    def __iter__(self):
        return iter(getattr(self, "_selected", self._layout.variables))

    def __len__(self):
        return len(getattr(self, "_selected", self._layout.variables))

    def __contains__(self, name):
        return name in getattr(self, "_selected", self._layout.variables)

    @property
    def variable_names(self):
        """Model output variable names, excluding method diagnostics."""
        return tuple(self)

    @property
    def variable_shapes(self):
        return {name: self._layout.variables[name].dims for name in self}

    @property
    def parameter_names(self):
        """Declared parameters, or None if the source did not identify them."""
        if hasattr(self, "_parameter_layout"):
            return (
                tuple(self._parameter_layout.variables)
                if getattr(self, "_parameter_layout_known", True)
                else None
            )
        return getattr(self, "_parameter_names", None)

    def attach_model(self, model, *, verify=True):
        """Reattach a compiled model to a detached result for density access.

        By default require a matching generated-source fingerprint. Imported CSV
        files without provenance require an explicit verify=False opt-in.
        """
        import json

        from ._build import _hash
        from .model import StanModel

        if not isinstance(model, StanModel):
            raise TypeError("Expected a compiled StanModel")
        if verify and self.metadata.get("model_fingerprint") != model.fingerprint:
            raise ValueError("Model fingerprint unavailable or does not match the result")
        if verify:
            expected_data = self.metadata.get("data_fingerprint")
            actual_data = _hash(json.dumps(self.data, sort_keys=True, allow_nan=False))
            if expected_data is not None and expected_data != actual_data:
                raise ValueError("Result data no longer matches the recorded fingerprint")
        bound = model.bind(self.data, seed=self.seed)
        if self.parameter_names is not None and self.parameter_names != bound.param_names:
            raise ValueError("Model parameter names do not match the result")
        for name in bound.param_names:
            if (
                name in self._layout.variables
                and self._layout.variables[name].dims != bound._parameters.variables[name].dims
            ):
                raise ValueError(f"Model parameter dimensions do not match: {name}")
        if hasattr(self, "_parameter_layout"):
            if not set(bound.param_names) <= self._layout.variables.keys():
                raise ValueError("Model parameters are missing from the result")
            self._parameter_layout = bound._parameters
            self._parameter_layout_known = True
        else:
            self._parameter_names = bound.param_names
        self._native_library = model._library
        self._native_owner = model
        self._bound = bound
        return self

    def to_csv(self, directory, *, inc_warmup=True):
        """Export scalar columns and method metadata; not a lossless archive."""
        from ._csv import save_csv

        return save_csv(self, directory, inc_warmup=inc_warmup)

    @property
    def metadata(self):
        """Return a detached copy of the inference provenance."""
        from . import MATH_VERSION, STAN_VERSION, __version__

        if hasattr(self, "_provenance"):
            return deepcopy(self._provenance)
        tuning = getattr(self, "tuning", None)
        fingerprints = getattr(self, "_result_fingerprints", {})
        if not fingerprints and tuning is not None:
            fingerprints = {
                "model_fingerprint": tuning.model_fingerprint,
                "data_fingerprint": tuning.data_fingerprint,
            }
        return deepcopy(
            {
                "method": self.method,
                "model_name": getattr(self, "model_name", None),
                "seed": self.seed,
                "pystan_version": __version__,
                "stan_version": STAN_VERSION,
                "stan_math_version": MATH_VERSION,
                "settings": getattr(self, "_inference_settings", {}),
                **fingerprints,
                "build_options": getattr(self, "_result_build_options", {}),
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
        labels = {name: np.array(values, copy=True) for name, values in (coords or {}).items()}
        # Pandas string indexes can arrive as object arrays. Normalize only
        # homogeneous strings; arbitrary objects are not portable metadata.
        for name, values in labels.items():
            if values.dtype.kind == "O" and all(isinstance(v, str) for v in values.flat):
                labels[name] = values.astype(str)
        if any(values.ndim != 1 for values in labels.values()):
            raise ValueError("Coordinates must be one-dimensional")
        self._coords = labels
        self._dims = {
            name: [axes] if isinstance(axes, str) else list(axes)
            for name, axes in (dims or {}).items()
        }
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
    def history_array(self):
        """Read-only float64 native iteration/diagnostic rows, or None."""
        return getattr(self, "_history", None)

    @property
    def history_columns(self):
        """Scalar column order of history_array, or an empty tuple."""
        return ()

    @property
    def _history_width(self):
        return len(self.history_columns)

    def _set_history(self, values):
        if values is None:
            return
        raw = np.asarray(values)
        if (
            raw.dtype != np.float64
            or raw.ndim != 2
            or raw.shape[1] != self._history_width
            or not self._history_width
        ):
            raise ValueError("Invalid native inference history shape or dtype")
        if self.method == "optimize" and (
            not len(raw) or not np.array_equal(raw[-1], self.optimized_params_np, equal_nan=True)
        ):
            raise ValueError("Optimizer history does not end at the returned optimum")
        if self.method.startswith("advi_"):
            iteration = raw[:, 0]
            if (
                not np.isfinite(iteration).all()
                or np.any(iteration <= 0)
                or np.any(iteration != np.floor(iteration))
                or np.any(np.diff(iteration) <= 0)
            ):
                raise ValueError("Invalid ADVI diagnostic iteration coordinates")
        if self.method == "pathfinder":
            iteration = raw[:, 0]
            if not len(iteration):
                raise ValueError("Missing Pathfinder diagnostic records")
            if getattr(self, "_history_multi", False):
                paths = raw[:, -1]
                if (
                    not np.isfinite(paths).all()
                    or np.any(paths < 1)
                    or np.any(paths != np.floor(paths))
                    or np.any(paths > 2**32 - 1)
                ):
                    raise ValueError("Invalid Pathfinder history path coordinates")
                sequences = (iteration[paths == path] for path in np.unique(paths))
            else:
                sequences = (iteration,)
            for sequence in sequences:
                if (
                    not len(sequence)
                    or sequence[0] != 0
                    or not np.isfinite(sequence).all()
                    or np.any(sequence != np.floor(sequence))
                    or np.any(np.diff(sequence) < 0)
                ):
                    raise ValueError("Invalid Pathfinder diagnostic iteration coordinates")
        if self.method == "laplace" and len(raw) != 1:
            raise ValueError("Laplace diagnostics require exactly one record")
        raw.setflags(write=False)
        self._history = raw

    @property
    def history(self):
        """Labeled inference history, or None if not captured; requires xarray."""
        if self.history_array is None:
            return None
        from ._result_xarray import history_dataset

        return history_dataset(self)

    @property
    def trace_array(self):
        """Detailed native evaluation or distribution-state rows, or None."""
        return getattr(self, "_trace", None)

    @property
    def trace_columns(self):
        """Scalar column names in the detailed native trace."""
        from ._history import trace_columns

        return (
            trace_columns(
                len(self._trace_names), self._trace_algorithm, getattr(self, "_trace_rank", 0)
            )
            if hasattr(self, "_trace")
            else ()
        )

    @property
    def trace_seen(self):
        """Total native records eligible for capture, including truncated rows."""
        return getattr(self, "_trace_seen", None)

    @property
    def trace_truncated(self):
        """Whether the evaluation cap omitted records (does not stop inference)."""
        return self.trace_seen is not None and self.trace_seen > len(self.trace_array)

    def _set_trace(self, values, names, seen, algorithm, rank=0):
        from ._history import trace_columns

        names = tuple(names)
        raw = np.asarray(values)
        valid_algorithm = (
            self.method == "optimize"
            and algorithm in {2, 3, 4}
            and self.algorithm == {2: "LBFGS", 3: "BFGS", 4: "NEWTON"}[algorithm]
            or self.method == "advi_meanfield"
            and algorithm == 5
            or self.method == "advi_fullrank"
            and algorithm == 6
            or self.method == "pathfinder"
            and algorithm in {8, 10}
        )
        if (
            not valid_algorithm
            or not names
            or not all(isinstance(n, str) and n for n in names)
            or len(set(names)) != len(names)
            or raw.dtype != np.float64
            or raw.ndim != 2
            or type(rank) is not int
            or not 0 <= rank <= len(names)
            or (rank and algorithm not in {8, 10})
            or raw.shape[1] != len(trace_columns(len(names), algorithm, rank))
            or not len(raw)
            or type(seen) is not int
            or seen < len(raw)
        ):
            raise ValueError("Invalid detailed native trace schema")
        iteration = raw[:, 0]
        if (
            not np.isfinite(iteration).all()
            or np.any(iteration < 0)
            or np.any(iteration != np.floor(iteration))
            or (algorithm not in {8, 10} and (iteration[0] != 0 or np.any(np.diff(iteration) < 0)))
        ):
            raise ValueError("Invalid native trace iteration coordinates")
        if algorithm in {2, 3, 4}:
            if (
                not np.isin(raw[:, 2], [0, 1, 2, 3]).all()
                or not np.isin(raw[:, 3], [0, 1]).all()
                or (algorithm != 4 and np.any((raw[:, 2] != 0) & (raw[:, 3] == 1)))
                or raw[0, 1] != 0
                or raw[0, 3] != 1
                or not np.isfinite(raw[:, 1]).all()
                or np.any(raw[:, 1] != np.floor(raw[:, 1]))
                or np.any(np.diff(raw[:, 1]) < 0)
            ):
                raise ValueError("Invalid native line-search records")
        elif algorithm in {8, 10}:
            paths = raw[:, 1]
            if (
                seen != len(raw)
                or not np.isfinite(paths).all()
                or np.any(paths < 1)
                or np.any(paths != np.floor(paths))
                or (algorithm == 8 and not np.all(paths == 1))
            ):
                raise ValueError("Invalid Pathfinder trace path coordinates")
            for path in np.unique(paths):
                seq = iteration[paths == path]
                if seq[0] != 0 or np.any(np.diff(seq) < 0):
                    raise ValueError("Invalid Pathfinder trace iteration coordinates")
            ranks = raw[:, 7]
            valid = np.isfinite(ranks)
            if (
                np.any(ranks[valid] < 1)
                or np.any(ranks[valid] > (rank or len(names)))
                or np.any(ranks[valid] != np.floor(ranks[valid]))
                or not np.isin(raw[valid, 6], [0, 1]).all()
            ):
                raise ValueError("Invalid Pathfinder trace factor ranks")
            self._trace_rank = rank
        elif seen != len(raw) or len(raw) < 2 or np.any(np.diff(iteration) <= 0):
            raise ValueError("Incomplete native variational state trace")
        raw.setflags(write=False)
        self._trace, self._trace_names, self._trace_seen, self._trace_algorithm = (
            raw,
            names,
            seen,
            algorithm,
        )

    @property
    def profile(self):
        """Available profiling measurements, or None."""
        return getattr(self, "_sampling_profile", None)

    def to_arviz(self, **kwargs):
        """Convert to the installed ArviZ generation; analysis remains optional."""
        from ._arviz import to_arviz

        return to_arviz(self, **kwargs)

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
