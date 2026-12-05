"""Compile Stan models and run independent chains directly in the Python process."""

from __future__ import annotations

import inspect
import json
import logging
import math
import numbers
import operator
import os
import secrets
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import _build
from .fit import FIXED_COLUMNS, NUTS_COLUMNS, OPT_COLUMNS, StanFit, _Layout

logger = logging.getLogger(__name__)


def _int(value, name, minimum=0, maximum=2**31 - 1):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _real(value, name, *, lower=0, upper=math.inf, strict=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or not lower <= value <= upper or (strict and value == lower):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def _seed(value):
    if value is None:
        return secrets.randbelow(2**32 - 1) + 1
    if isinstance(value, np.random.Generator):
        value = value.integers(1, 2**32, dtype=np.uint64)
    elif isinstance(value, np.random.RandomState):
        value = value.randint(1, 2**32, dtype=np.uint32)
    return _int(value, "seed", 0, 2**32 - 1)


def _json_value(value):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Stan data names must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "b":
            value = value.astype(np.int32)
        return value.tolist()
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def _json_mapping(value):
    if value is None:
        return {}
    if isinstance(value, (str, os.PathLike)):
        value = json.loads(Path(value).read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("Stan data and initial values must be mappings or JSON files")
    return _json_value(value)


def _encode(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _chain_ids(chains, chain_ids):
    if chain_ids is None:
        return list(range(1, chains + 1))
    if isinstance(chain_ids, numbers.Integral):
        start = _int(chain_ids, "chain_id", 1, 2**32 - 1)
        chain_ids = range(start, start + chains)
    ids = [_int(x, "chain_id", 1, 2**32 - 1) for x in chain_ids]
    if len(ids) != chains or len(set(ids)) != chains:
        raise ValueError("chain IDs must be unique and match the number of chains")
    return ids


def _inits(init, ids, radius):
    if callable(init):
        parameters = inspect.signature(init).parameters
        accepts_chain = "chain_id" in parameters or any(
            p.kind == p.VAR_KEYWORD for p in parameters.values()
        )
        values = [init(chain_id=chain) if accepts_chain else init() for chain in ids]
    elif isinstance(init, Sequence) and not isinstance(init, (str, bytes, Mapping)):
        values = list(init)
        if len(values) != len(ids):
            raise ValueError("Supply one initial value mapping per chain")
    else:
        values = [init] * len(ids)
    result = []
    for value in values:
        r = radius
        if value is None or (isinstance(value, str) and value == "random"):
            data = {}
        elif isinstance(value, numbers.Real) or (isinstance(value, str) and value == "0"):
            r = _real(float(value), "init radius")
            data = {}
        else:
            data = _json_mapping(value)
        result.append((_encode(data), r))
    return result


def _control(control, warmup):
    settings = dict(control or {})
    metric = settings.pop("metric", "diag_e")
    if metric != "diag_e":
        raise NotImplementedError("Only the diagonal Euclidean metric is implemented")
    adapt = settings.pop("adapt_engaged", warmup > 0)
    if not isinstance(adapt, (bool, np.bool_)):
        raise ValueError("adapt_engaged must be boolean")
    if adapt and not warmup:
        raise ValueError("Adaptation requires positive warmup")
    options = {
        "adapt": int(adapt),
        "max_depth": _int(settings.pop("max_treedepth", 10), "max_treedepth", 1, 30),
        "stepsize": _real(settings.pop("stepsize", 1.0), "stepsize", strict=True),
        "jitter": _real(settings.pop("stepsize_jitter", 0.0), "stepsize_jitter", upper=1),
        "delta": _real(settings.pop("adapt_delta", 0.8), "adapt_delta", upper=1, strict=True),
        "gamma": _real(settings.pop("adapt_gamma", 0.05), "adapt_gamma", strict=True),
        "kappa": _real(settings.pop("adapt_kappa", 0.75), "adapt_kappa", upper=1, strict=True),
        "t0": _real(settings.pop("adapt_t0", 10.0), "adapt_t0", strict=True),
        "init_buffer": _int(settings.pop("adapt_init_buffer", 75), "adapt_init_buffer"),
        "term_buffer": _int(settings.pop("adapt_term_buffer", 50), "adapt_term_buffer"),
        "window": _int(settings.pop("adapt_window", 25), "adapt_window", 1),
    }
    if options["delta"] >= 1:
        raise ValueError("adapt_delta must be less than 1")
    if settings:
        raise NotImplementedError(f"Unsupported control options: {', '.join(settings)}")
    return options


def _native_module():
    try:
        from . import _native
    except ImportError as exc:
        raise RuntimeError("The pybind11 bridge is not installed; run pip install .") from exc
    return _native


def _workers(n_jobs, chains):
    if n_jobs is None or n_jobs == -1:
        return min(chains, os.cpu_count() or 1)
    return min(chains, _int(n_jobs, "parallel_chains", 1))


class StanModel:
    """Compiled Stan model with content-addressed native library reuse."""

    def __init__(
        self,
        file=None,
        charset="utf-8",
        model_name="anon_model",
        model_code=None,
        stanc_ret=None,
        include_paths=None,
        *,
        stan_home=None,
        build_jobs=None,
        stanc_options=None,
        verbose=False,
        obfuscate_model_name=True,
    ):
        if stanc_ret is None:
            translated = _build.stanc(
                file=file,
                charset=charset,
                model_code=model_code,
                model_name=model_name,
                include_paths=include_paths,
                stanc_options=stanc_options,
                stan_home=stan_home,
                verbose=verbose,
                obfuscate_model_name=obfuscate_model_name,
                build_jobs=build_jobs,
            )
        else:
            if file is not None or model_code is not None:
                raise ValueError("Do not supply source and stanc_ret together")
            if stanc_ret.get("stan_version") != _build.STAN_VERSION or stanc_ret.get("status") != 0:
                raise ValueError("stanc_ret must come from this version of pystan.stanc")
            translated = stanc_ret
        self.model_code = translated["model_code"]
        self.model_name = translated["model_name"]
        self._cppcode = translated["cppcode"]
        self._stan_home = _build._root_path(stan_home or translated.get("stan_home"))
        self.model_include_paths = translated["include_paths"]
        self.library_path = _build.build_model(self._cppcode, self._stan_home, jobs=build_jobs)
        self._library = _build.load_library(self.library_path, self._stan_home)

    def get_cppcode(self):
        return self._cppcode

    def get_include_paths(self):
        return list(self.model_include_paths)

    def sample(
        self,
        data=None,
        *,
        chains=4,
        iter_warmup=1000,
        iter_sampling=1000,
        thin=1,
        seed=None,
        inits="random",
        save_warmup=False,
        parallel_chains=None,
        chain_ids=None,
        control=None,
        fixed_param=False,
        init_radius=2.0,
        pars=None,
    ):
        """Sample using diagonal-metric NUTS or the fixed-parameter service."""
        chains = _int(chains, "chains", 1)
        warmup = _int(iter_warmup, "iter_warmup")
        samples = _int(iter_sampling, "iter_sampling", 1)
        thin = _int(thin, "thin", 1)
        if warmup + samples > 2**31 - 1:
            raise ValueError("Total iterations exceed the Stan service's int range")
        if fixed_param and warmup:
            raise ValueError("fixed_param requires iter_warmup=0")
        if fixed_param and control:
            raise ValueError("NUTS control options are not applicable to fixed_param")
        seed = _seed(seed)
        ids = _chain_ids(chains, chain_ids)
        input_data = _json_mapping(data)
        encoded = _encode(input_data)
        initial = _inits(inits, ids, _real(init_radius, "init_radius"))
        control_options = _control(control, warmup)
        diagnostics = FIXED_COLUMNS if fixed_param else NUTS_COLUMNS
        layout, nparams = _Layout.from_metadata(self._library.describe(encoded, seed), diagnostics)
        if nparams == 0 and not fixed_param:
            raise ValueError("Model has no unconstrained parameters; use fixed_param=True")
        if pars is not None:
            pars = [pars] if isinstance(pars, str) else list(pars)
            if any(name not in layout.variables and name != "lp__" for name in pars):
                raise ValueError("Unknown variable in pars")
        saved_warmup = (warmup + thin - 1) // thin if save_warmup else 0
        saved_samples = (samples + thin - 1) // thin
        draws = np.empty(
            (saved_warmup + saved_samples, chains, len(layout.columns)), dtype=np.float64, order="F"
        )
        cancel = _native_module().Cancel()
        settings = {
            **control_options,
            "seed": seed,
            "warmup": warmup,
            "samples": samples,
            "thin": thin,
            "save_warmup": int(bool(save_warmup)),
            "algorithm": int(bool(fixed_param)),
        }
        messages, adaptation = [""] * chains, [""] * chains

        def run(index):
            init_json, radius = initial[index]
            return self._library.run(
                encoded,
                init_json,
                {**settings, "chain": ids[index], "init_radius": radius},
                draws,
                index,
                cancel,
            )

        # All Python-side metadata and init callbacks are resolved before worker
        # threads start. The pybind bridge releases the GIL for every native run.
        with ThreadPoolExecutor(max_workers=_workers(parallel_chains, chains)) as pool:
            futures = {pool.submit(run, c): c for c in range(chains)}
            try:
                for future in as_completed(futures):
                    c = futures[future]
                    messages[c], adaptation[c] = future.result()
            except BaseException:
                cancel.request()
                for future in futures:
                    future.cancel()
                raise
        return StanFit(
            draws,
            layout,
            warmup=saved_warmup,
            seed=seed,
            chain_ids=ids,
            data=input_data,
            model_code=self.model_code,
            model_name=self.model_name,
            pars=pars,
            messages=messages,
            adaptation=adaptation,
        )

    def sampling(
        self,
        data=None,
        pars=None,
        chains=4,
        iter=2000,
        warmup=None,
        thin=1,
        seed=None,
        init="random",
        sample_file=None,
        diagnostic_file=None,
        verbose=False,
        algorithm=None,
        control=None,
        n_jobs=-1,
        **kwargs,
    ):
        """PyStan 2 compatibility entry point (iter includes warmup)."""
        if sample_file is not None or diagnostic_file is not None:
            raise NotImplementedError("CSV and diagnostic-file writing are not implemented")
        total = _int(iter, "iter", 1)
        warmup = total // 2 if warmup is None else _int(warmup, "warmup")
        algorithm = (algorithm or "NUTS").lower()
        if algorithm not in ("nuts", "fixed_param"):
            raise NotImplementedError(f"Unsupported sampling algorithm: {algorithm}")
        fixed = algorithm == "fixed_param"
        if fixed:
            warmup = 0
        save_warmup = kwargs.pop("save_warmup", True)
        chain_ids = kwargs.pop("chain_id", None)
        init_radius = kwargs.pop("init_r", 2.0)
        # Legacy progress and automatic diagnostics are intentionally not run.
        kwargs.pop("refresh", None)
        kwargs.pop("check_hmc_diagnostics", None)
        if kwargs:
            raise NotImplementedError(f"Unsupported sampling arguments: {', '.join(kwargs)}")
        return self.sample(
            data,
            chains=chains,
            iter_warmup=warmup,
            iter_sampling=total - warmup,
            thin=thin,
            seed=seed,
            inits=init,
            save_warmup=save_warmup,
            parallel_chains=n_jobs,
            chain_ids=chain_ids,
            control=control,
            fixed_param=fixed,
            init_radius=init_radius,
            pars=pars if pars is not None and len(pars) else None,
        )

    def optimizing(
        self,
        data=None,
        seed=None,
        init="random",
        sample_file=None,
        algorithm=None,
        verbose=False,
        as_vector=True,
        **kwargs,
    ):
        """Legacy LBFGS point estimate (unadjusted log density)."""
        if (algorithm or "LBFGS").upper() != "LBFGS" or sample_file is not None:
            raise NotImplementedError("Only in-memory LBFGS optimization is supported")
        iterations = _int(kwargs.pop("iter", 2000), "iter", 1)
        kwargs.pop("refresh", None)
        if kwargs:
            raise NotImplementedError(f"Unsupported optimizer options: {', '.join(kwargs)}")
        seed = _seed(seed)
        encoded = _encode(_json_mapping(data))
        init_json, radius = _inits(init, [1], 2.0)[0]
        layout, _ = _Layout.from_metadata(self._library.describe(encoded, seed), OPT_COLUMNS)
        output = np.empty((1, 1, len(layout.columns)), dtype=np.float64, order="F")
        settings = {
            **_control(None, 0),
            "seed": seed,
            "chain": 1,
            "warmup": 0,
            "samples": iterations,
            "thin": 1,
            "save_warmup": 0,
            "algorithm": 2,
            "init_radius": radius,
        }
        cancel = _native_module().Cancel()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self._library.run, encoded, init_json, settings, output, 0, cancel)
            try:
                future.result()
            except BaseException:
                cancel.request()
                raise
        params = OrderedDict((n, layout.variable(n, output)[0, 0]) for n in layout.variables)
        if as_vector:
            return params
        return OrderedDict(par=params, value=float(output[0, 0, 0]))

    def optimize(self, data=None, *, seed=None, inits="random", iter=2000):
        return self.optimizing(data, seed=seed, init=inits, iter=iter, as_vector=False)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_library")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.library_path = _build.build_model(self._cppcode, self._stan_home)
        self._library = _build.load_library(self.library_path, self._stan_home)

    def __repr__(self):
        return f"StanModel(model_name={self.model_name!r}, stan={_build.STAN_VERSION})"


def stan(
    file=None,
    model_name="anon_model",
    model_code=None,
    fit=None,
    data=None,
    *,
    stan_home=None,
    build_jobs=None,
    include_paths=None,
    stanc_options=None,
    **kwargs,
):
    """Legacy one-call compile-and-sample helper."""
    if fit is not None:
        if file is not None or model_code is not None:
            raise ValueError("Do not supply fit and model source together")
        model_code, model_name = fit.get_stancode(), fit.model_name
    model = StanModel(
        file=file,
        model_name=model_name,
        model_code=model_code,
        stan_home=stan_home,
        build_jobs=build_jobs,
        include_paths=include_paths,
        stanc_options=stanc_options,
    )
    return model.sampling(data=data, **kwargs)
