"""Explicit interoperability with ArviZ; xarray construction needs no ArviZ."""


def _unwrap(fit):
    return getattr(fit, "native_fit", fit)


def _arviz_major(az):
    # ArviZ 1.x exposes a migration alias named InferenceData in some releases.
    # Do not use hasattr(InferenceData) to detect the old API.
    return int(az.__version__.split(".", 1)[0])


def inference_tree(
    posterior=None,
    *,
    prior=None,
    prior_predictive=None,
    prior_coords=None,
    prior_dims=None,
    prior_dtypes=None,
    **kwargs,
):
    """Construct an analysis DataTree with an explicitly supplied prior run.

    A fixed-parameter simulation may be supplied as a prior only by explicit
    request. No prior is inferred from posterior or generated-quantity draws.
    The prior has independent sample coordinates, labels, and diagnostic groups.
    """
    import xarray as xr

    from ._result import Result
    from ._rmhmc import RMHMCResult
    from .fit import StanFit

    if posterior is None and prior is None:
        raise ValueError("Supply a posterior or prior result")
    if prior is None and any(
        v is not None for v in (prior_predictive, prior_coords, prior_dims, prior_dtypes)
    ):
        raise ValueError("Prior options require a prior result")
    if posterior is None:
        extra = set(kwargs) - {
            "coords",
            "dims",
            "dtypes",
            "save_warmup",
            "observed_data",
            "constant_data",
        }
        if extra:
            raise TypeError(f"Posterior options require a posterior result: {sorted(extra)}")
        tree = xr.DataTree()
    else:
        posterior = _unwrap(posterior)
        if not isinstance(posterior, (Result, RMHMCResult)):
            raise TypeError("Supply an individual inference result, not a collection")
        if getattr(posterior, "is_raw_proposals", False):
            raise ValueError(
                "Raw Pathfinder proposals are not posterior samples; use to_datatree() for inspection"
            )
        tree = posterior.to_datatree(**kwargs)
    if prior is not None:
        prior = _unwrap(prior)
        if (
            not isinstance(prior, StanFit)
            or prior.method == "generate_quantities"
            or getattr(prior, "is_raw_proposals", False)
        ):
            raise TypeError(
                "Prior must be an explicit draw-producing inference or simulation result"
            )
        # Never route prior diagnostics to the posterior's sample_stats group.
        options = dict(getattr(prior, "_group_options", {}))
        if prior_predictive is not None:
            options["posterior_predictive"] = prior_predictive
        options["log_likelihood"] = False
        options["predictions"] = None
        options["predictions_constant_data"] = None
        for key in ("observed_data", "constant_data"):
            if key in kwargs and posterior is None:
                options[key] = kwargs[key]
        pt = prior.to_datatree(
            coords=prior_coords if prior_coords is not None else kwargs.get("coords"),
            dims=prior_dims if prior_dims is not None else kwargs.get("dims"),
            dtypes=prior_dtypes if prior_dtypes is not None else kwargs.get("dtypes"),
            save_warmup=kwargs.get("save_warmup", True),
            **options,
        )
        mapping = {
            prior._primary_group: "prior",
            "sample_stats": "sample_stats_prior",
            "sample_stats_fixed_param": "sample_stats_prior",
            "posterior_predictive": "prior_predictive",
            "warmup_posterior": "warmup_prior",
            "warmup_sample_stats": "warmup_sample_stats_prior",
            "warmup_posterior_predictive": "warmup_prior_predictive",
            "observed_data": "observed_data",
            "constant_data": "constant_data",
        }
        if posterior is None:
            tree.attrs.update(pt.attrs)
        for old, new in mapping.items():
            if old not in pt.children:
                continue
            ds = pt[old].to_dataset()
            if new in tree.children:
                # Shared data must describe the same experiment. Metadata may
                # differ across runs; compare actual variables and coordinates.
                if not tree[new].to_dataset().equals(ds):
                    raise ValueError(f"Posterior and prior disagree on {new}")
                continue
            tree[new] = ds
    return tree


def _legacy_dataset(ds):
    """Use legacy ArviZ's required chain/draw layout for independent draws."""
    if "sample" in ds.dims and "sample" in ds.attrs.get("sample_dims", []):
        ds = ds.rename(sample="draw").expand_dims(chain=[0])
        ds.attrs = {**ds.attrs, "sample_dims": ["chain", "draw"], "independent_samples": 1}
        # The singleton chain is an interchange axis, not an MCMC chain.
        # ArviZ 0.x cannot describe unchained posterior samples otherwise.
    return ds


def to_arviz(posterior=None, *, prior=None, **kwargs):
    """Return a DataTree (ArviZ 1.x) or InferenceData (ArviZ 0.x).

    No ArviZ is needed for ``to_datatree`` or ``inference_tree``. For legacy
    ArviZ, independent draws use one artificial chain for storage only;
    MCMC convergence statistics are not applicable to them. Point estimates
    and native diagnostics retain their own groups.
    """
    import arviz as az

    from .fit import StanFit

    if isinstance(_unwrap(posterior), StanFit) and _unwrap(posterior)._primary_group == "posterior":
        if "log_likelihood" not in kwargs:
            kwargs["log_likelihood"] = getattr(_unwrap(posterior), "_group_options", {}).get(
                "log_likelihood"
            )
    tree = inference_tree(posterior, prior=prior, **kwargs)
    if _arviz_major(az) >= 1:
        return tree
    groups = {name: _legacy_dataset(node.to_dataset()) for name, node in tree.children.items()}
    return az.InferenceData(attrs=dict(tree.attrs), warn_on_custom_groups=False, **groups)
