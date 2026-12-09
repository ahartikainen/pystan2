"""Build labeled inference datasets directly, independently of ArviZ."""

import numpy as np

_RESERVED = {"chain", "draw", "sample", "pred_id"}
_APPROXIMATE = {"advi_meanfield", "advi_fullrank", "laplace", "pathfinder"}


def _labels(fit, coords, dims):
    return (
        {**getattr(fit, "_coords", {}), **(coords or {})},
        {**getattr(fit, "_dims", {}), **(dims or {})},
    )


def _dataset(values, coords, dims, sample_coords=None, aliases=None):
    """Use explicit coordinate names, including for zero-length axes."""
    import xarray as xr

    sample_coords = sample_coords or {}
    aliases = aliases or {}
    axis_coords = dict(sample_coords)
    variables = {}
    for name, value in values.items():
        value = np.asarray(value)
        ndim = value.ndim - len(sample_coords)
        named = dims.get(name, dims.get(aliases.get(name, "")))
        if isinstance(named, str):
            named = (named,)
        axes = tuple(named if named is not None else (f"{name}_dim_{i}" for i in range(ndim)))
        if (
            len(axes) != ndim
            or len(set(axes)) != len(axes)
            or set(axes) & (_RESERVED | sample_coords.keys())
        ):
            raise ValueError(f"Invalid parameter dimensions for {name}: {axes}")
        for axis, length in zip(axes, value.shape[len(sample_coords) :], strict=True):
            coordinate = np.asarray(coords.get(axis, np.arange(length)))
            if coordinate.ndim != 1 or len(coordinate) != length:
                raise ValueError(f"Coordinate {axis} must have length {length}")
            if axis in axis_coords and len(axis_coords[axis]) != length:
                raise ValueError(f"Conflicting dimension lengths for {axis}")
            axis_coords[axis] = coordinate
        variables[name] = ((*sample_coords, *axes), value)
    if set(variables) & set(axis_coords):
        raise ValueError("Variable names must not equal dimension names; supply custom dims")
    ds = xr.Dataset(variables, coords=axis_coords)
    if sample_coords:
        ds.attrs["sample_dims"] = list(sample_coords)
    return ds


def _attrs(fit):
    metadata = fit.metadata
    return {
        "creation_library": "pystan",
        "creation_library_language": "Python",
        "creation_library_version": metadata.get("pystan_version", "unknown"),
        "inference_library": "stan",
        "inference_library_version": metadata.get("stan_version", "unknown"),
        "inference_method": fit.method,
        **{
            key: metadata[key]
            for key in ("model_fingerprint", "data_fingerprint")
            if key in metadata
        },
    }


def _profile_dataset(fit):
    import xarray as xr

    profile = fit.profile
    if profile is None:
        return None
    chains = profile.get("chains", {})
    values = {key: value for key, value in profile.items() if isinstance(value, (int, float))}
    if chains:
        keys = set.intersection(*(set(c) for c in chains.values()))
        values.update(
            {
                key: ("profile_chain", [c[key] for c in chains.values()])
                for key in sorted(keys)
                if all(isinstance(c[key], (int, float)) for c in chains.values())
            }
        )
    return xr.Dataset(values, coords={"profile_chain": list(chains)} if chains else {})


def history_dataset(fit, *, coords=None, dims=None):
    """Build method-specific numerical histories, not posterior samples."""
    import xarray as xr

    raw = fit.history_array
    if raw is None:
        return None
    if fit.method == "optimize":
        coords, dims = _labels(fit, coords, dims)
        values = {
            name: fit._layout.variable(name, raw[:, None, :])[:, 0]
            for name in fit._layout.variables
        }
        # Diagnostic names ending in __ are reserved by Stan.
        values["lp__"] = raw[:, 0]
        codes = raw[:, 1]
        values["converged__"] = codes.astype(np.int64) if np.isfinite(codes).all() else codes
        used = (
            set(values)
            | set(coords)
            | {
                axis
                for axes in dims.values()
                for axis in ((axes,) if isinstance(axes, str) else axes)
            }
        )
        axis = "iteration" if "iteration" not in used else "iteration__"
        while axis in used:
            axis += "_"
        # Raw diagnostic columns are scalars regardless of user variable labels.
        dims = {k: v for k, v in dims.items() if k not in {"lp__", "converged__"}}
        ds = _dataset(values, coords, dims, {axis: np.arange(len(raw))})
        ds.attrs.pop("sample_dims", None)
        ds.attrs["description"] = (
            "Native optimizer states, including initialization and the final point"
        )
    elif fit.method == "pathfinder":
        from ._history import PATHFINDER_SCALARS, PATHFINDER_VECTORS

        names = fit.history_parameter_names
        n = len(names)
        values = {key: ("record", raw[:, j]) for j, key in enumerate(PATHFINDER_SCALARS) if j}
        values.update(
            {
                key: (("record", "unconstrained_parameter"), raw[:, 6 + j * n : 6 + (j + 1) * n])
                for j, key in enumerate(PATHFINDER_VECTORS)
            }
        )
        ds = xr.Dataset(
            values,
            coords={
                "record": np.arange(len(raw)),
                "iteration": ("record", raw[:, 0].astype(np.int64)),
                "unconstrained_parameter": list(names),
            },
            attrs={
                "description": "Native Pathfinder records; missing fields are NaN. Gradients and positions are as emitted by Stan, not necessarily the accepted current state."
            },
        )
        if getattr(fit, "_history_multi", False):
            ds = ds.assign_coords(path=("record", raw[:, -1].astype(np.int64)))
    elif fit.method == "laplace":
        names = list(fit.history_parameter_names)
        n = len(names)
        row = raw[0]
        ds = xr.Dataset(
            {
                "lp_mode": row[0],
                "mode": ("unconstrained_parameter", row[1 : 1 + n]),
                "gradient": ("unconstrained_parameter", row[1 + n : 1 + 2 * n]),
                "hessian": (
                    ("unconstrained_parameter", "unconstrained_parameter2"),
                    row[1 + 2 * n :].reshape(n, n),
                ),
            },
            coords={"unconstrained_parameter": names, "unconstrained_parameter2": names},
            attrs={"description": "Native Laplace derivatives on the unconstrained scale"},
        )
    else:
        ds = xr.Dataset(
            {"elapsed_seconds": ("iteration", raw[:, 1]), "elbo": ("iteration", raw[:, 2])},
            coords={"iteration": raw[:, 0].astype(np.int64)},
            attrs={"description": "ADVI ELBO evaluations during stochastic gradient ascent"},
        )
    ds.attrs.update(_attrs(fit))
    return ds


def draw_tree(fit, *, coords=None, dims=None, save_warmup=True, **kwargs):
    """Translate native draw arrays into method-appropriate inference groups."""
    import xarray as xr

    coords, dims = _labels(fit, coords, dims)
    pred_coords = kwargs.pop("pred_coords", None) or {}
    pred_dims = kwargs.pop("pred_dims", None) or {}
    options = {"log_likelihood": False, **getattr(fit, "_group_options", {}), **kwargs}
    raw_proposals = getattr(fit, "is_raw_proposals", False)
    if raw_proposals and any(
        options.get(k) for k in ("posterior_predictive", "predictions", "log_likelihood")
    ):
        raise ValueError(
            "Raw Pathfinder proposals are not posterior samples; resample with PSIS for inference groups"
        )
    groups = fit._groups(save_warmup=save_warmup, **options)
    ll = options.get("log_likelihood")
    aliases = ll if isinstance(ll, dict) else {}
    result = {}
    source_method = getattr(fit, "_source_method", fit.method)
    approximate = source_method in _APPROXIMATE
    point = source_method == "optimize"
    thin = fit.metadata["settings"].get("thin", 1)
    for name, values in groups.items():
        sample_coords = {}
        if name not in {"observed_data", "constant_data", "predictions_constant_data"}:
            first = next(iter(values.values()))
            chains, draws = first.shape[:2]
            if point:
                if (chains, draws) != (1, 1):
                    raise ValueError("Optimization-derived quantities require a single point")
                values = {k: v[0, 0] for k, v in values.items()}
            elif approximate:
                values = {k: v.reshape((chains * draws, *v.shape[2:])) for k, v in values.items()}
                sample_coords = {
                    "proposal" if raw_proposals else "sample": np.arange(chains * draws)
                }
            else:
                sample_coords = {
                    "chain": np.asarray(fit.chain_ids),
                    "draw": np.arange(draws) * thin,
                }
        key = name
        if name == "posterior" and fit._primary_group != "posterior":
            key = fit._primary_group
        if name == "sample_stats" and fit._primary_group == "fixed_param":
            key = "sample_stats_fixed_param"
        elif name == "sample_stats" and raw_proposals:
            key = "pathfinder_proposal_stats"
        is_prediction = name in {"predictions", "predictions_constant_data", "warmup_predictions"}
        result[key] = _dataset(
            values,
            {**coords, **pred_coords} if is_prediction else coords,
            {**dims, **pred_dims} if is_prediction else dims,
            sample_coords,
            aliases if name.endswith("log_likelihood") else None,
        )
    if fit._primary_group not in result:
        # Preserve a well-defined empty primary group, e.g. diagnostics-only output.
        if point:
            sc = {}
        elif approximate:
            sc = {
                "proposal" if raw_proposals else "sample": np.arange(
                    fit.chains * fit.num_draws_sampling
                )
            }
        else:
            sc = {
                "chain": np.asarray(fit.chain_ids),
                "draw": np.arange(fit.num_draws_sampling) * thin,
            }
        result[fit._primary_group] = _dataset({}, coords, dims, sc)
    if hasattr(fit, "variational_mean"):
        result["variational_center"] = _dataset(fit.variational_mean, coords, dims)
        result["variational_center"].attrs["description"] = (
            "Stan-reported transformed variational center, not necessarily E[parameter]"
        )
    if fit.history_array is not None:
        result[fit._history_group] = history_dataset(fit, coords=coords, dims=dims)
    tuning = fit.tuning
    if tuning is not None:
        axes = ("chain", "unconstrained_parameter")
        tc = {
            "chain": list(tuning.chain_ids),
            "unconstrained_parameter": list(tuning.unconstrained_param_names),
        }
        if tuning.metric == "dense_e":
            axes += ("unconstrained_parameter2",)
            tc["unconstrained_parameter2"] = list(tuning.unconstrained_param_names)
        result["tuning"] = xr.Dataset(
            {
                "inverse_metric": (axes, tuning.inverse_metric),
                "step_size": ("chain", tuning.step_size),
            },
            coords=tc,
            attrs={
                "metric": tuning.metric,
                "model_fingerprint": tuning.model_fingerprint,
                "data_fingerprint": tuning.data_fingerprint,
            },
        )
    profile = _profile_dataset(fit)
    if profile is not None:
        result["profiling"] = profile
    for ds in result.values():
        ds.attrs.update(_attrs(fit))
    if raw_proposals:
        for group in (fit._primary_group, "pathfinder_proposal_stats"):
            ds = result[group]
            ds.attrs.pop("sample_dims", None)
            ds.attrs["description"] = "Unresampled Pathfinder proposals; not posterior samples"
    if not raw_proposals and (fit.method == "sample" or fit.method in _APPROXIMATE):
        sampled = [
            name
            for name in getattr(fit, "_parameter_names", ())
            if name in result[fit._primary_group].data_vars
        ]
        if sampled:
            result[fit._primary_group].attrs["sampled_variables"] = sampled
            if "warmup_posterior" in result:
                result["warmup_posterior"].attrs["sampled_variables"] = sampled
    return xr.DataTree.from_dict(
        {"/": xr.Dataset(attrs={**_attrs(fit), "name": fit.model_name}), **result}
    )


def optimization_tree(fit, *, coords=None, dims=None):
    """Point estimates have no fabricated chain or draw dimensions."""
    import xarray as xr

    coords, dims = _labels(fit, coords, dims)
    groups = {
        "optimum": _dataset(fit.variables(), coords, dims),
        "optimization_stats": xr.Dataset(fit.diagnostics),
    }
    for name, keys in getattr(fit, "_group_options", {}).items():
        if name not in {"observed_data", "constant_data"}:
            raise ValueError(f"{name} is not applicable to point optimization")
        if isinstance(keys, str):
            keys = [keys]
        if keys is not None:
            groups[name] = _dataset({key: fit.data[key] for key in keys}, coords, dims)
    if fit.history_array is not None:
        groups[fit._history_group] = history_dataset(fit, coords=coords, dims=dims)
    for ds in groups.values():
        ds.attrs.update(_attrs(fit))
    return xr.DataTree.from_dict({"/": xr.Dataset(attrs=_attrs(fit)), **groups})
