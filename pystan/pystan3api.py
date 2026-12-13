"""Selected PyStan 3-style interfaces backed by this in-process StanModel.

Use ``from pystan.compatibility import pystan3api as stan``. This does not install or
replace the top-level ``stan`` package, start httpstan, or emulate its HTTP API.
"""

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from copy import deepcopy

import numpy as np

from ._arviz import inference_tree as inference_tree
from ._arviz import to_arviz as to_arviz
from ._cancel import CancellationToken
from ._partial import read_partial as read_partial
from ._result_io import open_fit as open_fit
from ._stream import open_history as open_history
from .model import StanModel, _json_mapping, _seed


class Fit(Mapping):
    """PyStan 3 draw access over a native fit, with the original fit retained."""

    def __init__(self, fit):
        self.native_fit = fit
        self.param_names = tuple(fit._layout.variables)
        self.constrained_param_names = fit._layout.flat
        self.dims = tuple(v.dims for v in fit._layout.variables.values())
        self.sample_and_sampler_param_names = fit._layout.diagnostics
        self.num_chains = fit.chains
        settings = getattr(fit, "_inference_settings", {})
        self.num_thin = settings.get("thin", 1)
        self.num_warmup = settings.get("iter_warmup", fit.num_draws_warmup)
        self.num_samples = settings.get("iter_sampling", fit.num_draws_sampling)
        self.save_warmup = settings.get("save_warmup", bool(fit.num_draws_warmup))

    def __iter__(self):
        return iter(self.param_names)

    def __len__(self):
        return len(self.param_names)

    def __contains__(self, key):
        return key in self.param_names

    def __getitem__(self, key):
        fit = self.native_fit
        if key in fit._layout.lookup:
            # Scalar names (including individual indexed columns and sampler
            # diagnostics) always have a leading dimension of size one.
            value = fit.draws(inc_warmup=True)[:, :, fit._layout.lookup[key]]
        elif key in fit._layout.variables:
            value = fit.variable(key, inc_warmup=True)
        else:
            raise KeyError(key)
        total = value.shape[0] * value.shape[1]
        if value.ndim == 2:
            result = value.reshape(1, total, order="C")
        else:
            result = np.moveaxis(value, (0, 1), (-2, -1)).reshape(
                (*value.shape[2:], total), order="C"
            )
        result.setflags(write=False)
        return result

    def to_frame(self):
        """Pandas columns in Stan order; rows interleave chains at each draw."""
        import pandas as pd

        raw = self.native_fit.draws(inc_warmup=True)
        frame = pd.DataFrame(
            raw.reshape(-1, raw.shape[-1], order="C"), columns=self.native_fit.column_names
        )
        frame.index.name = "draws"
        frame.columns.name = "parameters"
        return frame

    def to_xarray(self, group=None, **kwargs):
        return self.native_fit.to_xarray(group=group, **kwargs)

    def to_arviz(self, **kwargs):
        return self.native_fit.to_arviz(**kwargs)

    def to_inference_data(self, **kwargs):
        return self.native_fit.to_inference_data(**kwargs)

    def save(self, path, **kwargs):
        return self.native_fit.save(path, **kwargs)

    def to_csv(self, directory, **kwargs):
        return self.native_fit.to_csv(directory, **kwargs)

    def to_datatree(self, **kwargs):
        return self.native_fit.to_datatree(**kwargs)

    def to_netcdf(self, path, **kwargs):
        return self.native_fit.to_netcdf(path, **kwargs)

    def to_zarr(self, path, **kwargs):
        return self.native_fit.to_zarr(path, **kwargs)

    def __repr__(self):
        return f"<pystan3api.Fit {len(self)} variables, {self.num_chains} chains>"


async def _run_async(method, kwargs):
    """Keep the event loop responsive and request native cooperative cancellation."""
    options = dict(kwargs)
    token = options.get("cancel_token")
    if token is None:
        token = options["cancel_token"] = CancellationToken()
    if not isinstance(token, CancellationToken):
        raise TypeError("cancel_token must be a CancellationToken")
    task = asyncio.create_task(asyncio.to_thread(method, **options))

    def consume_failure(done):
        if not done.cancelled():
            done.exception()

    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        token.request()
        task.add_done_callback(consume_failure)
        # Do not release the session while a native worker is still running.
        # A second cancellation may interrupt this wait, but the worker still
        # receives the sticky stop request and owns its resources.
        with suppress(Exception):
            await asyncio.shield(task)
        raise


_CONTROL = {
    "delta": "adapt_delta",
    "gamma": "adapt_gamma",
    "kappa": "adapt_kappa",
    "t0": "adapt_t0",
    "init_buffer": "adapt_init_buffer",
    "term_buffer": "adapt_term_buffer",
    "window": "adapt_window",
    "max_depth": "max_treedepth",
    "stepsize": "stepsize",
    "stepsize_jitter": "stepsize_jitter",
    "adapt_engaged": "adapt_engaged",
}


class Model:
    """Compiled Stan model with data and seed bound at build time."""

    def __init__(self, native_model, data=None, random_seed=None):
        self.native_model = native_model
        self.program_code = native_model.model_code
        self.model_name = native_model.model_name
        self._data = _json_mapping(data)
        self.random_seed = None if random_seed is None else _seed(random_seed)
        self._bound = native_model.bind(self._data, seed=self.random_seed)
        layout = self._bound._layout
        self.param_names = tuple(layout.variables)
        self.constrained_param_names = layout.flat
        self.dims = tuple(v.dims for v in layout.variables.values())

    @property
    def data(self):
        return deepcopy(self._data)

    def _sample(self, num_chains, fixed, kwargs):
        options = dict(kwargs)
        for forbidden in ("data", "chain", "random_seed", "seed", "chains", "fixed_param"):
            if forbidden in options:
                raise TypeError(f"{forbidden} is managed by the PyStan 3 model")
        for old, new in (
            ("num_warmup", "iter_warmup"),
            ("num_samples", "iter_sampling"),
            ("num_thin", "thin"),
            ("init", "inits"),
        ):
            if old in options:
                if new in options:
                    raise TypeError(f"Specify only one spelling of {old}")
                options[new] = options.pop(old)
        options.setdefault("iter_warmup", 0 if fixed else 1000)
        options.setdefault("iter_sampling", 1000)
        if fixed and options["iter_warmup"] != 0:
            raise ValueError("Fixed parameter sampling requires zero warmup")
        control = dict(options.pop("control", {}))
        for old, new in _CONTROL.items():
            if old in options:
                if new in control:
                    raise TypeError(f"Duplicate sampler control {old}")
                control[new] = options.pop(old)
        if fixed and control:
            raise ValueError("NUTS controls do not apply to fixed parameters")
        if not fixed:
            options["control"] = control
        fit = self.native_model.sample(
            self._data, chains=num_chains, seed=self.random_seed, fixed_param=fixed, **options
        )
        return Fit(fit)

    def sample(self, *, num_chains=4, **kwargs):
        return self._sample(num_chains, False, kwargs)

    def hmc_nuts_diag_e_adapt(self, *, num_chains=4, **kwargs):
        if "metric" in kwargs and kwargs["metric"] != "diag_e":
            raise ValueError("This service requires a diagonal metric")
        if kwargs.get("adapt_engaged", True) is not True:
            raise ValueError("This service requires adaptation")
        kwargs["metric"] = "diag_e"
        kwargs["adapt_engaged"] = True
        return self.sample(num_chains=num_chains, **kwargs)

    def fixed_param(self, *, num_chains=4, **kwargs):
        return self._sample(num_chains, True, kwargs)

    def _inference(self, method, kwargs):
        options = dict(kwargs)
        for forbidden in ("data", "random_seed", "seed"):
            if forbidden in options:
                raise TypeError(f"{forbidden} is managed by the PyStan 3 model")
        if "init" in options:
            if "inits" in options:
                raise TypeError("Specify init or inits, not both")
            options["inits"] = options.pop("init")
        return getattr(self.native_model, method)(self._data, seed=self.random_seed, **options)

    # Extensions to the upstream PyStan 3-style interface return native results.
    def optimize(self, **kwargs):
        return self._inference("optimize", kwargs)

    def variational(self, **kwargs):
        return self._inference("vi", kwargs)

    vi = variational

    def pathfinder(self, **kwargs):
        return self._inference("pathfinder", kwargs)

    def laplace_sample(self, **kwargs):
        return self._inference("laplace_sample", kwargs)

    def optimize_restarts(self, **kwargs):
        return self._inference("optimize_restarts", kwargs)

    def vi_restarts(self, **kwargs):
        return self._inference("vi_restarts", kwargs)

    async def sample_async(self, **kwargs):
        return await _run_async(self.sample, kwargs)

    async def fixed_param_async(self, **kwargs):
        return await _run_async(self.fixed_param, kwargs)

    async def optimize_async(self, **kwargs):
        return await _run_async(self.optimize, kwargs)

    async def vi_async(self, **kwargs):
        return await _run_async(self.vi, kwargs)

    variational_async = vi_async

    async def pathfinder_async(self, **kwargs):
        return await _run_async(self.pathfinder, kwargs)

    async def laplace_sample_async(self, **kwargs):
        return await _run_async(self.laplace_sample, kwargs)

    async def optimize_restarts_async(self, **kwargs):
        return await _run_async(self.optimize_restarts, kwargs)

    async def vi_restarts_async(self, **kwargs):
        return await _run_async(self.vi_restarts, kwargs)

    def generate_quantities(self, *, previous_fit, **kwargs):
        if isinstance(previous_fit, Fit):
            previous_fit = previous_fit.native_fit
        return self._inference("generate_quantities", {**kwargs, "previous_fit": previous_fit})

    def session(self, **kwargs):
        return self._inference("session", kwargs)

    def notebook(self, **kwargs):
        return self._inference("notebook", kwargs)

    def save(self, path):
        """Save the portable source model; provide data again when loading."""
        return self.native_model.save(path)

    def log_prob(self, unconstrained_parameters, adjust_transform=True):
        return self._bound.log_prob(unconstrained_parameters, jacobian=adjust_transform)

    def grad_log_prob(self, unconstrained_parameters, adjust_transform=True):
        return self._bound.log_density_gradient(
            unconstrained_parameters, jacobian=adjust_transform
        )[1]

    def unconstrain_pars(self, constrained_parameters):
        return self._bound.unconstrain_array(constrained_parameters)

    def constrain_pars(self, unconstrained_parameters, include_tparams=True, include_gqs=True):
        return self._bound._native.constrain(
            unconstrained_parameters,
            _seed(self.random_seed),
            1,
            bool(include_tparams),
            bool(include_gqs),
        )


def build(program_code, data=None, random_seed=None, **build_options):
    """Compile a model and bind its data, using the existing native cache."""
    return Model(StanModel(model_code=program_code, **build_options), data, random_seed)


async def build_async(program_code, data=None, random_seed=None, **build_options):
    """Compile off the event loop. Compilation itself is not interruptible."""
    return await asyncio.to_thread(build, program_code, data, random_seed, **build_options)


def load_model(path, data=None, random_seed=None, **build_options):
    """Load a portable model bundle and bind data."""
    return Model(StanModel.load(path, **build_options), data, random_seed)


def load_fit(path, **kwargs):
    """Restore sampling adapter results; leave other result types native."""
    from ._result_io import load_fit as restore
    from .fit import StanFixedParam, StanMCMC

    fit = restore(path, **kwargs)
    return Fit(fit) if isinstance(fit, (StanMCMC, StanFixedParam)) else fit


def load_csv(paths, **kwargs):
    """Restore sampling adapter results from supported numerical CSV files."""
    from ._csv import load_csv as restore
    from .fit import StanFixedParam, StanMCMC

    fit = restore(paths, **kwargs)
    return Fit(fit) if isinstance(fit, (StanMCMC, StanFixedParam)) else fit
