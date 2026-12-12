"""Shared helpers for examples; no inference is run on import."""

import argparse
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parent / "models"


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--quick", action="store_true", help="Short smoke-test inference budgets")
    parser.add_argument(
        "--no-storage", action="store_true", help="Skip optional fit/model archives"
    )
    options = parser.parse_args()
    options.output_dir.mkdir(parents=True, exist_ok=False)
    import matplotlib

    matplotlib.use("Agg")
    return options


def compile_model(name):
    import pystan.compatibility as pystan

    return pystan.StanModel(file=MODELS / f"{name}.stan", model_name=name, build_jobs=2)


def sampling_options(quick):
    return dict(
        chains=2 if quick else 4,
        parallel_chains=2,
        iter_warmup=200 if quick else 1000,
        iter_sampling=200 if quick else 1000,
        save_warmup=True,
    )


def summary(fit, names, *, independent=False):
    """Use ArviZ's descriptive stats for approximations, never MCMC diagnostics."""
    import arviz as az

    kwargs = {"var_names": names}
    if independent:
        kwargs["kind"] = "stats"
        if int(az.__version__.split(".")[0]) >= 1:
            kwargs["sample_dims"] = ["sample"]
    return az.summary(fit.to_arviz(), **kwargs)


def save_roundtrip(fit, directory):
    """Demonstrate lossless native archives and numerical CSV exchange."""
    import pystan.compatibility as pystan

    for path, options in (
        (directory / "fit.nc", {}),
        (directory / "fit-v2.zarr", {"zarr_format": 2}),
        (directory / "fit-v3.zarr", {"zarr_format": 3}),
    ):
        fit.save(path, **options)
        restored = pystan.load_fit(path)
        assert type(restored) is type(fit)
        np.testing.assert_array_equal(
            restored.to_numpy(inc_warmup=True), fit.to_numpy(inc_warmup=True)
        )
    paths = fit.to_csv(directory / "chains", inc_warmup=True)
    csv_fit = pystan.load_csv(paths, data=fit.data)
    np.testing.assert_array_equal(csv_fit.draws(inc_warmup=True), fit.draws(inc_warmup=True))
