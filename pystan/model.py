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
import tempfile
import time
import warnings
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import RLock

import numpy as np

from . import _build
from ._cancel import bind_cancel, check_cancel
from ._timing import _finish_service, _service_timer
from ._tuning import METRICS as _METRICS
from ._tuning import SamplingTuning, metric_array, step_array
from .fit import (
    FIXED_COLUMNS,
    LAPLACE_COLUMNS,
    NUTS_COLUMNS,
    OPT_COLUMNS,
    PATHFINDER_COLUMNS,
    STATIC_COLUMNS,
    VI_COLUMNS,
    StanFit,
    StanFixedParam,
    StanGeneratedQuantities,
    StanLaplace,
    StanMCMC,
    StanOptimization,
    StanPathfinder,
    StanVariational,
    _Layout,
)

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


def _optimizer_options(
    history_size, init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param
):
    return {
        "history_size": _int(history_size, "history_size", 1),
        **{
            name: _real(value, name)
            for name, value in {
                "init_alpha": init_alpha,
                "tol_obj": tol_obj,
                "tol_rel_obj": tol_rel_obj,
                "tol_grad": tol_grad,
                "tol_rel_grad": tol_rel_grad,
                "tol_param": tol_param,
            }.items()
        },
    }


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


_METRIC_SERVICES = {0: "nuts", 1: "nuts_unit", 2: "nuts_dense"}


def _control(control, warmup, metric=None):
    settings = dict(control or {})
    previous = settings.pop("metric", None)
    if previous is not None and metric is not None and previous != metric:
        raise ValueError("Conflicting metric and control['metric']")
    metric = metric if metric is not None else previous if previous is not None else "diag_e"
    if metric not in _METRICS:
        raise ValueError("metric must be diag_e, unit_e or dense_e")
    adapt = settings.pop("adapt_engaged", warmup > 0)
    if not isinstance(adapt, (bool, np.bool_)):
        raise ValueError("adapt_engaged must be boolean")
    if adapt and not warmup:
        raise ValueError("Adaptation requires positive warmup")
    options = {
        "metric": _METRICS[metric],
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


def _workers(n_jobs, chains, threads_per_chain=1):
    if n_jobs is None or n_jobs == -1:
        available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        return min(chains, max(1, available // threads_per_chain))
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
        build_profile=None,
        cpu_target=None,
        derivatives=None,
        services=None,
        lto=None,
        opencl=None,
        opencl_device=None,
        stanc_options=None,
        user_header=None,
        cpp_include_paths=None,
        external_functions=None,
        external_key="",
        verbose=False,
        obfuscate_model_name=True,
    ):
        started = time.perf_counter()
        self._build_profile, self._cpu_target, self._derivatives = _build._build_settings(
            build_profile, cpu_target, derivatives
        )
        build_jobs = _build._jobs(build_jobs)
        self._build_jobs = build_jobs
        self._services = _build._service_mode(services)
        self._lto = _build._lto_setting(lto)
        from . import _external, _opencl

        translated_opencl = stanc_ret.get("opencl", False) if stanc_ret is not None else False
        self._opencl = translated_opencl if opencl is None else opencl
        self._opencl_device = _opencl.settings(self._opencl, opencl_device)
        if stanc_ret is not None and translated_opencl != self._opencl:
            raise ValueError(
                "stanc_ret OpenCL setting does not match model; translate the source again"
            )
        if self._opencl:
            if self._derivatives != "first":
                raise ValueError("OpenCL currently supports first-order autodiff only")
            if (
                external_functions
                or user_header is not None
                or (stanc_ret or {}).get("user_header")
            ):
                raise ValueError(
                    "OpenCL does not yet support custom C++ model headers or callbacks"
                )
            self.opencl_device = _opencl.require_device(self._opencl_device)
        else:
            self.opencl_device = None

        external, addresses = _external.validate(external_functions, self._derivatives)
        external_names = tuple(sorted(external))
        if external and user_header is not None:
            raise ValueError("Use either external_functions or user_header, not both")
        if stanc_ret is None:
            with tempfile.TemporaryDirectory(prefix="pystan-external-") as temp:
                if external:
                    user_header = Path(temp) / "external.hpp"
                    user_header.write_text(
                        _external.header(external_names, external_key), encoding="utf-8"
                    )
                translated = _build.stanc(
                    file=file,
                    charset=charset,
                    model_code=model_code,
                    model_name=model_name,
                    include_paths=include_paths,
                    stanc_options=stanc_options,
                    opencl=self._opencl,
                    user_header=user_header,
                    cpp_include_paths=cpp_include_paths,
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
            if tuple(translated.get("external_names", ())) != external_names:
                raise ValueError("External callbacks must match the model bundle requirements")
        self._external_names = external_names
        self._external_functions = external
        self._external_addresses = addresses
        self.model_code = translated["model_code"]
        self.model_name = translated["model_name"]
        self._cppcode = translated["cppcode"]
        self._stan_home = _build._root_path(stan_home or translated.get("stan_home"))
        self.model_include_paths = translated["include_paths"]
        self._source_files = translated.get("source_files")
        self._user_header = translated.get("user_header")
        self._stanc_options = translated.get("stanc_options", ())
        self._headers = {
            n: b for n, b in (self._source_files or {}).items() if n.startswith("cpp_")
        }
        self.build_info = {
            "translation_seconds": time.perf_counter() - started,
            "translation": dict(translated.get("translation_info", {})),
            "build_profile": self._build_profile,
            "cpu_target": self._cpu_target,
            "services": self._services,
        }
        self.library_path = _build.build_model(
            self._cppcode,
            self._stan_home,
            jobs=build_jobs,
            headers=self._headers,
            build_profile=self._build_profile,
            cpu_target=self._cpu_target,
            derivatives=self._derivatives,
            services=self._services,
            lto=self._lto,
            opencl_device=self._opencl_device,
            info=self.build_info,
        )
        self._library = _build.load_library(self.library_path, self._stan_home)
        _external.register(self.library_path, external, addresses)
        self.build_info["total_seconds"] = time.perf_counter() - started
        self._initialize_services()

    def _initialize_services(self):
        self._service_lock = RLock()
        self._service_libraries = {_build._service_variant(self._services): self._library}
        if not hasattr(self, "build_info"):
            self.build_info = {}
        self.build_info["service_builds"] = {}

    def _service_library(self, service):
        """Load a service-specific library once, without replacing existing handles."""
        if getattr(self, "_services", "all") == "all":
            return self._library
        with self._service_lock:
            if service not in self._service_libraries:
                from . import _external

                info = {}
                started = time.perf_counter()
                path = _build.build_model(
                    self._cppcode,
                    self._stan_home,
                    jobs=self._build_jobs,
                    headers=self._headers,
                    build_profile=self._build_profile,
                    cpu_target=self._cpu_target,
                    derivatives=self._derivatives,
                    services=service,
                    lto=self._lto,
                    opencl_device=getattr(self, "_opencl_device", None),
                    expected_model_directory=(
                        self.library_path.parent if hasattr(self, "library_path") else None
                    ),
                    info=info,
                )
                library = _build.load_library(path, self._stan_home)
                _external.register(path, self._external_functions, self._external_addresses)
                self._service_libraries[service] = library
                info["total_seconds"] = time.perf_counter() - started
                self.build_info["service_builds"][service] = info
            return self._service_libraries[service]

    def expose_functions(self):
        """Compile the model's frozen Stan functions as independent CPU callables.

        No data or parameter instance is bound. Custom C++ headers and external
        callbacks are not yet supported by the standalone function interface.
        """
        from ._functions import _compile_snapshot

        if not self._source_files:
            raise ValueError("Standalone functions require a frozen Stan source snapshot")
        if self._user_header or self._external_names:
            raise ValueError(
                "Standalone functions do not yet support custom C++ headers or callbacks"
            )
        return _compile_snapshot(
            self._source_files,
            stan_home=self._stan_home,
            stanc_options=self._stanc_options,
            build_jobs=self._build_jobs,
            build_profile=self._build_profile,
            cpu_target=self._cpu_target,
            lto=self._lto,
        )

    def save(self, path):
        """Save a portable source ZIP, including frozen Stan and C++ includes."""
        from ._bundle import write_bundle

        if self._source_files is None:
            raise ValueError("This model has no frozen source snapshot")
        return write_bundle(
            path,
            self._source_files,
            self._user_header,
            self._stanc_options,
            self.model_name,
            derivatives=getattr(self, "_derivatives", "first"),
            external_names=getattr(self, "_external_names", ()),
            build_options={
                "build_profile": self._build_profile,
                "cpu_target": self._cpu_target,
                "services": self._services,
                "lto": self._lto,
                **(
                    {"opencl": True, "opencl_device": list(self._opencl_device)}
                    if getattr(self, "_opencl", False)
                    else {}
                ),
            },
        )

    @classmethod
    def load(
        cls,
        path,
        *,
        stan_home=None,
        build_jobs=None,
        build_profile=None,
        cpu_target=None,
        derivatives=None,
        services=None,
        lto=None,
        opencl=None,
        opencl_device=None,
        external_functions=None,
    ):
        """Compile a trusted portable source bundle or reuse the local cache."""
        from ._bundle import read_bundle

        info, files = read_bundle(path)
        if set(info.get("external_names", ())) != set(external_functions or {}):
            raise ValueError("External callbacks must match the model bundle requirements")
        saved = info.get("build_options", {})
        from . import _opencl

        enabled = saved.get("opencl", False) if opencl is None else opencl
        if enabled and opencl_device is None:
            opencl_device = saved.get("opencl_device")
        ids = _opencl.settings(enabled, opencl_device)
        root = _build._root_path(stan_home)
        result = _build._translated(
            files,
            info["user_header"],
            info["stanc_options"],
            info["model_name"],
            root,
            build_jobs,
            opencl=enabled,
        )
        result["external_names"] = info.get("external_names", ())
        return cls(
            stanc_ret=result,
            stan_home=root,
            build_jobs=build_jobs,
            build_profile=build_profile
            if build_profile is not None
            else saved.get("build_profile"),
            cpu_target=cpu_target if cpu_target is not None else saved.get("cpu_target"),
            derivatives=derivatives
            if derivatives is not None
            else info.get("derivatives", "first"),
            services=services if services is not None else saved.get("services"),
            lto=lto if lto is not None else saved.get("lto"),
            opencl=enabled,
            opencl_device=ids,
            external_functions=external_functions,
        )

    @property
    def fingerprint(self):
        """Identity of the generated model and frozen C++ dependencies."""
        return _build._hash(
            self.model_code,
            getattr(self, "_cppcode", ""),
            *(item for pair in sorted(getattr(self, "_headers", {}).items()) for item in pair),
        )

    def _record_result_provenance(self, fit):
        """Record native model/data identities independently of result type."""
        tuning = getattr(fit, "tuning", None)
        if tuning is None:
            model_fingerprint = _build._hash(
                self.model_code,
                getattr(self, "_cppcode", ""),
                *(item for pair in sorted(getattr(self, "_headers", {}).items()) for item in pair),
            )
            data_fingerprint = _build._hash(json.dumps(fit.data, sort_keys=True, allow_nan=False))
        else:
            model_fingerprint, data_fingerprint = tuning.model_fingerprint, tuning.data_fingerprint
        # Keep external callback addresses alive while a fit can evaluate a model.
        if isinstance(fit, StanFit):
            fit._native_owner = self
        fit._result_fingerprints = {
            "model_fingerprint": model_fingerprint,
            "data_fingerprint": data_fingerprint,
        }
        fit._result_build_options = {
            key: getattr(self, "_" + key)
            for key in ("build_profile", "cpu_target", "derivatives", "services", "lto")
            if hasattr(self, "_" + key)
        }
        if getattr(self, "_opencl", False):
            fit._result_build_options.update(opencl=True, opencl_device=list(self._opencl_device))
        return fit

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
        save_initial=True,
        parallel_chains=None,
        threads_per_chain=1,
        chain_ids=None,
        control=None,
        metric=None,
        inverse_metric=None,
        step_size=None,
        tuning=None,
        initialization=None,
        initialization_options=None,
        fixed_param=False,
        algorithm="nuts",
        int_time=None,
        init_radius=2.0,
        pars=None,
        output_vars=None,
        save_transformed=True,
        save_generated=True,
        progress=False,
        on_draws=None,
        draws_path=None,
        cancel_token=None,
        refresh=1,
        profile=False,
        draw_timing=False,
        coords=None,
        dims=None,
    ):
        """Sample using Stan NUTS, static HMC (all three metrics) or fixed parameters.

        With ``profile=True``, expose per-chain native phase timings and
        overall wall time in ``fit.sampling_profile``. Timings overlap
        (storage is part of service time), and parallel chain times are not
        additive wall time. ``draw_timing=True`` records native completion
        timestamps for every retained posterior draw, without Python polling.
        """
        check_cancel(cancel_token)
        started_at = time.perf_counter() if profile else None
        chains = _int(chains, "chains", 1)
        threads_per_chain = _int(threads_per_chain, "threads_per_chain", 1)
        workers = _workers(parallel_chains, chains, threads_per_chain)
        if getattr(self, "_opencl", False):
            if threads_per_chain != 1 or (parallel_chains not in (None, -1) and workers != 1):
                raise ValueError("OpenCL currently requires one CPU thread and serial chains")
            workers = 1
        warmup = _int(iter_warmup, "iter_warmup")
        samples = _int(iter_sampling, "iter_sampling", 1)
        thin = _int(thin, "thin", 1)
        if warmup + samples > 2**31 - 1:
            raise ValueError("Total iterations exceed the Stan service's int range")
        algorithm = str(algorithm).lower()
        if algorithm not in {"nuts", "hmc", "static", "fixed_param"}:
            raise ValueError("algorithm must be nuts, static/hmc or fixed_param")
        fixed_param = bool(fixed_param or algorithm == "fixed_param")
        static = algorithm in {"hmc", "static"}
        if fixed_param and static:
            raise ValueError("Static HMC and fixed_param are mutually exclusive")
        control = dict(control or {})
        if "int_time" in control:
            if int_time is not None:
                raise ValueError("Specify int_time or control['int_time'], not both")
            int_time = control.pop("int_time")
        if not static and int_time is not None:
            raise ValueError("int_time is only applicable to static HMC")
        if static and "max_treedepth" in control:
            raise ValueError("max_treedepth is only applicable to NUTS")
        integration_time = (
            _real(2 * math.pi if int_time is None else int_time, "int_time", strict=True)
            if static
            else None
        )
        if fixed_param and warmup:
            raise ValueError("fixed_param requires iter_warmup=0")
        if fixed_param and (
            control or any(v is not None for v in (metric, inverse_metric, step_size, tuning))
        ):
            raise ValueError("NUTS control options are not applicable to fixed_param")
        seed = _seed(seed)
        ids = _chain_ids(chains, chain_ids)
        input_data = _json_mapping(data)
        encoded = _encode(input_data)
        init_radius = _real(init_radius, "init_radius")
        if tuning is not None:
            if not isinstance(tuning, SamplingTuning):
                raise TypeError("tuning must be a SamplingTuning record")
            if any(v is not None for v in (metric, inverse_metric, step_size)) or (
                control and any(k in control for k in ("metric", "stepsize"))
            ):
                raise ValueError("tuning cannot be combined with explicit metric or step size")
            metric = tuning.metric
        if step_size is not None and control and "stepsize" in control:
            raise ValueError("step_size conflicts with control['stepsize']")
        control_options = _control(control, warmup, metric)
        initialization_info = None
        if initialization is not None:
            if initialization not in {"hessian", "pathfinder"}:
                raise ValueError("initialization must be hessian or pathfinder")
            if fixed_param or static or not control_options["adapt"]:
                raise ValueError("Approximate initialization requires NUTS warmup and adaptation")
            if (
                tuning is not None
                or inverse_metric is not None
                or not (inits is None or (isinstance(inits, str) and inits == "random"))
            ):
                raise ValueError(
                    "Approximate initialization cannot be combined with inits, tuning or inverse_metric"
                )
        elif initialization_options is not None:
            raise ValueError("initialization_options requires initialization")
        diagnostics = FIXED_COLUMNS if fixed_param else STATIC_COLUMNS if static else NUTS_COLUMNS
        library = self._service_library(
            "fixed"
            if fixed_param
            else "static_hmc"
            if static
            else _METRIC_SERVICES[control_options["metric"]]
        )
        check_cancel(cancel_token)
        metadata_start = time.perf_counter() if profile else None
        metadata = library.describe(encoded, seed)
        check_cancel(cancel_token)
        layout, nparams = _Layout.from_metadata(
            metadata,
            diagnostics,
            save_transformed=bool(save_transformed),
            save_generated=bool(save_generated),
        )
        metadata_seconds = time.perf_counter() - metadata_start if profile else None
        if nparams == 0 and not fixed_param:
            raise ValueError("Model has no unconstrained parameters; use fixed_param=True")
        param_layout, _ = _Layout.from_metadata(metadata, (), parameters_only=True)
        coordinates = tuple(
            line.split("\t")[1] for line in metadata.splitlines() if line.startswith("U\t")
        )
        metric_name = next(
            name for name, code in _METRICS.items() if code == control_options["metric"]
        )
        if initialization is not None:
            from ._initialization import prepare_initialization

            init_started = time.perf_counter()
            inits, inverse_metric, initialization_info = prepare_initialization(
                self,
                input_data,
                seed=seed,
                chains=chains,
                metric=metric_name,
                method=initialization,
                options=initialization_options,
                cancel_token=cancel_token,
            )
            initialization_info["seconds"] = time.perf_counter() - init_started
        check_cancel(cancel_token)
        initial = _inits(inits, ids, init_radius)
        initial_metrics, initial_steps, metric_json = None, None, [None] * chains
        if not fixed_param:
            # Include C++ and user headers, not only the Stan source string.
            model_fingerprint = _build._hash(
                self.model_code,
                getattr(self, "_cppcode", ""),
                *(item for pair in sorted(getattr(self, "_headers", {}).items()) for item in pair),
            )
            data_fingerprint = _build._hash(json.dumps(input_data, sort_keys=True, allow_nan=False))
            if tuning is not None:
                if (
                    tuning.model_fingerprint != model_fingerprint
                    or tuning.unconstrained_param_names != coordinates
                    or tuning.chain_ids != tuple(ids)
                ):
                    raise ValueError("Tuning model, coordinate order or chain IDs do not match")
                if tuning.data_fingerprint != data_fingerprint:
                    warnings.warn(
                        "Reusing tuning on different data; verify adaptation and diagnostics",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                inverse_metric, step_size = tuning.inverse_metric, tuning.step_size
            if metric_name == "unit_e" and inverse_metric is not None and tuning is None:
                raise ValueError("Unit metric does not accept a custom inverse_metric")
            initial_metrics = metric_array(metric_name, inverse_metric, chains, nparams)
            initial_steps = step_array(
                control_options["stepsize"] if step_size is None else step_size, chains
            )
            if static and np.any(initial_steps <= integration_time / (2**31 - 1)):
                raise ValueError("int_time / step_size exceeds the native leapfrog count range")
            if inverse_metric is not None and metric_name != "unit_e":
                metric_json = [_encode({"inv_metric": arr.tolist()}) for arr in initial_metrics]

        selection = None
        if output_vars is not None:
            layout, selection = layout.select(output_vars)
        if pars is not None:
            pars = [pars] if isinstance(pars, str) else list(pars)
            if any(name not in layout.variables and name != "lp__" for name in pars):
                raise ValueError("Unknown variable in pars")
        saved_warmup = (warmup + thin - 1) // thin if save_warmup else 0
        saved_samples = (samples + thin - 1) // thin
        from ._stream import allocate_draws, complete_draws

        draws, draws_marker = allocate_draws(
            (saved_warmup + saved_samples, chains, len(layout.columns)), draws_path
        )
        from ._progress import DrawBatch, ProgressEvent, ProgressReporter, batch_rows

        refresh = _int(refresh, "refresh")
        if refresh == 0:
            progress = False
        if on_draws is not None and not callable(on_draws):
            raise TypeError("on_draws must be callable")
        check_cancel(cancel_token)
        native = _native_module()
        group = None
        if getattr(cancel_token, "_per_chain_pause", False) and chains > 1:
            from ._session import _GateGroup

            if workers != chains:
                raise ValueError("Sessions require all chains to run concurrently")
            group = _GateGroup(native.Cancel() for _ in ids)
            cancel = group
            chain_gates = group.gates
        else:
            cancel = native.Cancel()
            chain_gates = (cancel,) * chains
        reporter = ProgressReporter(
            progress, ids, warmup + samples, method="fixed_param" if fixed_param else "sample"
        )
        observe = reporter.enabled or on_draws is not None
        counters = [native.Progress() if observe or draw_timing else None for _ in ids]
        if draw_timing:
            for counter in counters:
                counter.enable_draw_timing(warmup, saved_warmup, saved_samples)
        settings = {
            **control_options,
            "seed": seed,
            "warmup": warmup,
            "samples": samples,
            "thin": thin,
            "save_warmup": int(bool(save_warmup)),
            "save_transformed": int(bool(save_transformed)),
            "save_generated": int(bool(save_generated)),
            "algorithm": 9 if static else int(bool(fixed_param)),
            **({"int_time": integration_time} if static else {}),
            "threads_per_chain": threads_per_chain,
            "profile": bool(profile),
            "return_tuning": not fixed_param,
            "return_initial": bool(save_initial),
        }
        messages, adaptation = [""] * chains, [""] * chains
        timings = [None] * chains
        initial_positions, initial_unconstrained = [None] * chains, [None] * chains
        adapted_metrics, adapted_steps = [None] * chains, [None] * chains

        def run_chain(index):
            check_cancel(cancel_token)
            init_json, radius = initial[index]
            return library.run(
                encoded,
                init_json,
                {
                    **settings,
                    "chain": ids[index],
                    "init_radius": radius,
                    "stepsize": settings["stepsize"] if fixed_param else initial_steps[index],
                    "inverse_metric_json": metric_json[index],
                },
                draws,
                index,
                chain_gates[index],
                counters[index],
                selection,
            )

        def run(index):
            try:
                return run_chain(index)
            finally:
                if group is not None:
                    group.complete(index)

        # Stan publishes saved rows with release/acquire ordering. Only the
        # calling Python thread runs display and user callbacks. Never expose
        # the mutable shared buffer while native workers are writing it.
        emitted = [0] * chains
        stats_seen = [0] * chains
        saved_divergences = [0] * chains
        last = [None] * chains
        finished = set()

        def poll():
            if not observe:
                return
            for c, counter in enumerate(counters):
                started, saved = counter.snapshot()
                completed = (
                    warmup + samples
                    if c in finished
                    else min(max(started - 1, 0), warmup + samples)
                )
                phase = (
                    "done"
                    if c in finished
                    else "initializing"
                    if not started
                    else "warmup"
                    if started <= warmup
                    else "sampling"
                )
                metrics = {}
                if reporter.enabled and saved:
                    for key, label in (
                        ("accept_stat__", "last_saved_acceptance"),
                        ("n_leapfrog__", "last_saved_leapfrog"),
                    ):
                        if key in layout.lookup:
                            metrics[label] = float(draws[saved - 1, c, layout.lookup[key]])
                    if "divergent__" in layout.lookup:
                        saved_divergences[c] += int(
                            np.count_nonzero(
                                draws[stats_seen[c] : saved, c, layout.lookup["divergent__"]]
                            )
                        )
                        metrics["saved_divergences"] = saved_divergences[c]
                    stats_seen[c] = saved
                event = ProgressEvent(
                    ids[c],
                    phase,
                    completed,
                    warmup + samples,
                    saved,
                    method="fixed_param" if fixed_param else "sample",
                    metrics=metrics,
                )
                previous = last[c]
                if previous != event and (
                    previous is None
                    or phase != previous.phase
                    or completed - previous.completed >= max(refresh, 1)
                ):
                    reporter.update(event)
                    last[c] = event
                publish_draws(c, saved)

        def publish_draws(c, saved):
            if on_draws is None:
                return
            if not emitted[c] <= saved <= draws.shape[0]:
                raise RuntimeError("Invalid native published draw count")
            while saved > emitted[c]:
                start = emitted[c]
                stop = min(saved, start + batch_rows(len(layout.columns)))
                values = draws[start:stop, c, :].copy()
                values.setflags(write=False)
                on_draws(
                    DrawBatch(
                        ids[c],
                        start,
                        stop,
                        saved_warmup,
                        layout.columns,
                        values,
                        method="fixed_param" if fixed_param else "sample",
                    )
                )
                emitted[c] = stop

        try:
            with bind_cancel(cancel_token, cancel), ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run, c): c for c in range(chains)}
                pending = set(futures)
                try:
                    while pending:
                        done, pending = wait(
                            pending, timeout=0.1 if observe else None, return_when=FIRST_COMPLETED
                        )
                        poll()
                        for future in done:
                            c = futures[future]
                            result = future.result()
                            messages[c], adaptation[c] = result[:2]
                            if profile:
                                timings[c] = {
                                    key: value
                                    for key, value in result[2].items()
                                    if key
                                    not in {
                                        "tuning",
                                        "initial_constrained",
                                        "initial_unconstrained",
                                    }
                                }
                            if save_initial and "initial_constrained" in result[2]:
                                raw_initial = result[2]["initial_constrained"].reshape(1, 1, -1)
                                initial_positions[c] = {
                                    name: np.array(
                                        param_layout.variable(name, raw_initial)[0, 0], copy=True
                                    )
                                    for name in param_layout.variables
                                }
                                initial_unconstrained[c] = result[2]["initial_unconstrained"]
                            if not fixed_param and control_options["adapt"]:
                                tuned = result[2]["tuning"]
                                adapted_metrics[c] = tuned["inverse_metric"].reshape(
                                    initial_metrics[c].shape
                                )
                                adapted_steps[c] = tuned["stepsize"]
                            finished.add(c)
                        poll()
                except BaseException as exc:
                    cancel.request()
                    for future in futures:
                        future.cancel()
                    # A different chain can have committed rows after the last poll.
                    # Drain only on a native failure, never retry a failed user callback.
                    native_failed = any(
                        f.done() and not f.cancelled() and f.exception() is exc for f in futures
                    )
                    if native_failed and on_draws is not None:
                        wait(futures)
                        for c, counter in enumerate(counters):
                            _, saved = counter.snapshot()
                            publish_draws(c, saved)
                    raise
        finally:
            reporter.close()
        result_type = StanFixedParam if fixed_param else StanMCMC
        fit = result_type(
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
            method="fixed_param" if fixed_param else "sample",
        )._attach_library(library)
        fit.set_labels(coords=coords, dims=dims)
        fit._inference_settings = {
            **control_options,
            "iter_warmup": warmup,
            "iter_sampling": samples,
            "thin": thin,
            "save_warmup": bool(save_warmup),
            "save_initial": bool(save_initial),
            "parallel_chains": workers,
            "threads_per_chain": threads_per_chain,
            "init_radius": init_radius,
            "save_generated": bool(save_generated),
            "save_transformed": bool(save_transformed),
            "metric": None if fixed_param else metric_name,
            "algorithm": "fixed_param" if fixed_param else "static" if static else "nuts",
            **({"int_time": integration_time} if static else {}),
        }
        if static:
            fit._inference_settings.pop("max_depth", None)
        fit._parameter_names = tuple(param_layout.variables)
        if save_initial and all(item is not None for item in initial_positions):
            fit._initial_positions = initial_positions
            fit._initial_unconstrained = np.stack(initial_unconstrained)
        fit._initialization_info = initialization_info
        if not fixed_param:
            fit._tuning = SamplingTuning(
                metric_name,
                np.stack(adapted_metrics) if control_options["adapt"] else initial_metrics,
                np.asarray(adapted_steps) if control_options["adapt"] else initial_steps,
                tuple(ids),
                coordinates,
                model_fingerprint,
                data_fingerprint,
            )
        if draw_timing:
            from ._draw_timing import DrawTiming

            first, sampling, times = zip(*(c.draw_timing() for c in counters), strict=True)
            fit._draw_timing = DrawTiming(first, sampling, times)
        if profile:
            fit._sampling_profile = {
                "wall_seconds": time.perf_counter() - started_at,
                "metadata_seconds": metadata_seconds,
                "chains": dict(zip(ids, timings, strict=True)),
            }
        fit = self._record_result_provenance(fit)
        complete_draws(draws, draws_marker)
        return fit

    def mcmc(self, data=None, *, warmup=None, draws=None, **kwargs):
        """Alias for sample with optional concise iteration names."""
        for name, value in (("iter_warmup", warmup), ("iter_sampling", draws)):
            if value is not None:
                if name in kwargs:
                    raise TypeError(f"Specify only one spelling of {name}")
                kwargs[name] = value
        return self.sample(data, **kwargs)

    def session(self, data=None, *, method="sample", **kwargs):
        """Create a context-managed, cooperatively suspended native inference run."""
        from ._session import InferenceSession

        return InferenceSession(self, data, method=method, **kwargs)

    def notebook(
        self,
        data=None,
        *,
        method=None,
        trace=None,
        trace_points=250,
        auto_start=False,
        checkpoint_dir=None,
        **kwargs,
    ):
        """Display an interactive, nonblocking Jupyter inference dashboard.

        ``trace`` is an optional scalar output column (e.g. "lp__" or "beta.1").
        Use ``await dashboard.wait()`` to retrieve the current run's result.
        Supply checkpoint_dir for exact native continuation and durable output;
        otherwise use the service dashboard with cancellation and warm restarts.
        """
        if checkpoint_dir is not None:
            from ._checkpoint_notebook import CheckpointNotebookInference

            dashboard = CheckpointNotebookInference(
                self,
                checkpoint_dir,
                data,
                method=method,
                trace=trace,
                trace_points=trace_points,
                **kwargs,
            )
        else:
            from ._notebook import NotebookInference

            dashboard = NotebookInference(
                self,
                data,
                method="mcmc" if method is None else method,
                trace=trace,
                trace_points=trace_points,
                **kwargs,
            )
        dashboard.show()
        if auto_start:
            dashboard.start()
        return dashboard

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
        if diagnostic_file is not None:
            raise NotImplementedError("Raw HMC diagnostic-file writing is not implemented")
        total = _int(iter, "iter", 1)
        warmup = total // 2 if warmup is None else _int(warmup, "warmup")
        algorithm = (algorithm or "NUTS").lower()
        if algorithm not in ("nuts", "hmc", "static", "fixed_param"):
            raise NotImplementedError(f"Unsupported sampling algorithm: {algorithm}")
        fixed = algorithm == "fixed_param"
        if fixed:
            warmup = 0
        save_warmup = kwargs.pop("save_warmup", True)
        save_initial = kwargs.pop("save_initial", True)
        chain_ids = kwargs.pop("chain_id", None)
        init_radius = kwargs.pop("init_r", 2.0)
        refresh = kwargs.pop("refresh", 1)
        progress = kwargs.pop("progress", False)
        on_draws = kwargs.pop("on_draws", None)
        output_vars = kwargs.pop("output_vars", None)
        profile = kwargs.pop("profile", False)
        metric = kwargs.pop("metric", None)
        inverse_metric = kwargs.pop("inverse_metric", None)
        step_size = kwargs.pop("step_size", None)
        int_time = kwargs.pop("int_time", None)
        tuning = kwargs.pop("tuning", None)
        initialization = kwargs.pop("initialization", None)
        initialization_options = kwargs.pop("initialization_options", None)
        save_transformed = kwargs.pop("save_transformed", True)
        save_generated = kwargs.pop("save_generated", True)
        threads_per_chain = kwargs.pop("threads_per_chain", 1)
        coords = kwargs.pop("coords", None)
        dims = kwargs.pop("dims", None)
        check_diagnostics = kwargs.pop("check_hmc_diagnostics", False)
        if check_diagnostics is not None and not isinstance(check_diagnostics, (bool, np.bool_)):
            raise TypeError("check_hmc_diagnostics must be boolean or None")
        control = dict(control or {})
        if "inv_metric" in control:
            if inverse_metric is not None:
                raise ValueError("Specify inverse_metric or control['inv_metric'], not both")
            inverse_metric = control.pop("inv_metric")
            if isinstance(inverse_metric, (str, os.PathLike)):
                raise NotImplementedError(
                    "Use a numerical inverse metric array rather than a legacy metric file"
                )
        if "stepsize" in control and not np.isscalar(control["stepsize"]):
            if step_size is not None:
                raise ValueError("Specify step_size or control['stepsize'], not both")
            step_size = control.pop("stepsize")
        draws_path = kwargs.pop("draws_path", None)
        cancel_token = kwargs.pop("cancel_token", None)
        if kwargs.pop("append_samples", False):
            raise NotImplementedError("Appending to existing CSV files is not supported")
        if kwargs:
            raise NotImplementedError(f"Unsupported sampling arguments: {', '.join(kwargs)}")
        fit = self.sample(
            data,
            chains=chains,
            iter_warmup=warmup,
            iter_sampling=total - warmup,
            thin=thin,
            seed=seed,
            inits=init,
            save_warmup=save_warmup,
            save_initial=save_initial,
            parallel_chains=n_jobs,
            threads_per_chain=threads_per_chain,
            chain_ids=chain_ids,
            control=control,
            metric=metric,
            inverse_metric=inverse_metric,
            step_size=step_size,
            tuning=tuning,
            initialization=initialization,
            initialization_options=initialization_options,
            fixed_param=fixed,
            algorithm=algorithm,
            int_time=int_time,
            init_radius=init_radius,
            pars=pars if pars is not None and len(pars) else None,
            output_vars=output_vars,
            progress=progress,
            on_draws=on_draws,
            refresh=refresh,
            profile=profile,
            coords=coords,
            dims=dims,
            save_transformed=save_transformed,
            save_generated=save_generated,
            draws_path=draws_path,
            cancel_token=cancel_token,
        )
        if sample_file is not None:
            from ._csv import save_sample_file

            save_sample_file(fit, sample_file)
        if verbose:
            for chain, message in zip(fit.chain_ids, fit.messages, strict=True):
                if message:
                    logger.info("Chain %s: %s", chain, message.rstrip())
        if (
            not fixed
            and check_diagnostics is not False
            and (check_diagnostics is None or bool(check_diagnostics))
        ):
            checks = (
                ["divergence", "treedepth", "energy"]
                if check_diagnostics is None and len(fit.flatnames) > 1000
                else None
            )
            fit.check_hmc_diagnostics(checks=checks)
        return fit

    def bind(self, data=None, *, seed=None, batch_workers=1):
        """Bind data for native evaluation; optionally allocate parallel batch contexts.

        Each worker owns a separate data-bound model with the same seed. The
        default uses one context. Density/gradient/Hessian batches, HVP and
        third-product batches, and selected curvature columns can use the
        additional contexts. Single density, gradient, HVP and third-product
        evaluations use the first context. Contexts replicate model data.
        """
        workers = _int(batch_workers, "batch_workers", 1)
        if getattr(self, "_opencl", False) and workers != 1:
            raise ValueError("OpenCL currently requires batch_workers=1")
        encoded, seed = _encode(_json_mapping(data)), _seed(seed)
        return self._bind_encoded(encoded, seed, workers)

    def _bind_encoded(self, encoded, seed, workers):
        from ._density import BoundModel

        contexts = tuple(self._library.bind(encoded, seed) for _ in range(workers))
        return BoundModel(contexts[0], contexts=contexts[1:], owner=self, binding=(encoded, seed))

    def log_prob(self, params, data=None, *, jacobian=True, propto=True, gradient=True):
        """Constrained-input convenience; gradient=False requests density only."""
        bound = self.bind(data)
        theta = bound.unconstrain_params(params)
        if gradient:
            return bound.log_density_gradient(theta, jacobian=jacobian, propto=propto)
        return bound.log_prob(theta, jacobian=jacobian, propto=propto)

    def sample_rmhmc(self, data=None, *, seed=None, batch_workers=1, **kwargs):
        """Experimental SoftAbs RMHMC, requiring derivatives='third'.

        parallel_chains controls independent chain lanes; batch_workers controls
        native contractions within each lane. The default uses one of each.
        This does not use Stan's NUTS/HMC services or their checkpoint formats.
        """
        check_cancel(kwargs.get("cancel_token"))
        if getattr(self, "_derivatives", None) != "third":
            raise ValueError("Recompile with derivatives='third' for RMHMC")
        seed = _seed(seed)
        bound = self.bind(data, seed=seed, batch_workers=batch_workers)
        try:
            return bound.sample_rmhmc(seed=seed, **kwargs)
        finally:
            bound.close()

    def resume_rmhmc(self, path, data=None, **kwargs):
        """Resume a trusted RMHMC archive using the saved binding seed and worker count."""
        from ._rmhmc_checkpoint import read_metadata

        check_cancel(kwargs.get("cancel_token"))
        metadata = read_metadata(path)
        identity = metadata["identity"]
        bound = self.bind(
            data, seed=identity["binding_seed"], batch_workers=identity["batch_workers"]
        )
        try:
            return bound.resume_rmhmc(path, **kwargs)
        finally:
            bound.close()

    def sample_external(self, sampler, data=None, *, seed=None, **kwargs):
        """Call a third-party sampler adapter with a persistent BoundModel."""
        return sampler(self.bind(data, seed=seed), **kwargs)

    def sample_nutpie(self, data=None, **kwargs):
        """Optional nuts-rs via nutpie's own BridgeStan compiler (separate build)."""
        if (
            getattr(self, "_user_header", None)
            or any(n.startswith("stan_") for n in (getattr(self, "_source_files", None) or {}))
            or getattr(self, "_stanc_options", ())
        ):
            raise NotImplementedError(
                "nutpie adapter currently supports self-contained default Stan source only"
            )
        import nutpie

        # nutpie uses a separate compiler and its own model caching; do not
        # imply that our private ABI is a BridgeStan library.
        compiled = nutpie.compile_stan_model(code=self.model_code)
        return nutpie.sample(compiled.with_data(**_json_mapping(data)), **kwargs)

    def _single_service(
        self,
        data,
        seed,
        inits,
        algorithm,
        diagnostics,
        rows,
        options,
        *,
        threads=1,
        init_radius=2.0,
        progress=False,
        cancel_token=None,
        save_history=False,
        on_history=None,
        draws_path=None,
        history_path=None,
        on_draws=None,
        trace_path=None,
        on_trace=None,
    ):
        timer = _service_timer("single_service")
        if on_trace is not None and (not callable(on_trace) or "trace_limit" not in options):
            raise TypeError("on_trace requires a callable and a supported detailed trace")
        if on_draws is not None and (not callable(on_draws) or algorithm <= 4):
            raise TypeError("on_draws requires a callable and an approximation service")
        if on_history is not None and not callable(on_history):
            raise TypeError("on_history must be callable")
        save_history = bool(save_history or on_history is not None or history_path is not None)
        check_cancel(cancel_token)
        seed = _seed(seed)
        input_data = _json_mapping(data)
        encoded = _encode(input_data)
        init_json, radius = _inits(inits, [1], _real(init_radius, "init_radius"))[0]
        service = {
            2: "optimize",
            3: "optimize",
            4: "optimize",
            5: "variational",
            6: "variational",
            7: "laplace",
            8: "pathfinder",
            10: "pathfinder_multi",
        }[algorithm]
        if timer is not None:
            timer.operation = service
            timer.mark("input_and_initialization_seconds")
        library = self._service_library(service)
        if timer is not None:
            timer.mark("service_build_and_load_seconds")
        check_cancel(cancel_token)
        metadata = library.describe(encoded, seed)
        check_cancel(cancel_token)
        layout, nparams = _Layout.from_metadata(metadata, diagnostics)
        if not nparams:
            raise ValueError("Inference requires at least one unconstrained parameter")
        from ._stream import allocate_draws, allocate_history, complete_history

        output, marker = allocate_draws((rows, 1, len(layout.columns)), draws_path)
        settings = {
            **_control(None, 0),
            "seed": seed,
            "chain": 1,
            "warmup": 0,
            "samples": rows,
            "thin": 1,
            "save_warmup": 0,
            "algorithm": algorithm,
            "init_radius": radius,
            **options,
            "save_history": bool(save_history),
        }
        from ._progress import DrawBatch, HistoryBatch, ProgressEvent, ProgressReporter, batch_rows

        check_cancel(cancel_token)
        native = _native_module()
        cancel = native.Cancel()
        settings["threads_per_chain"] = _int(threads, "threads", 1)
        if getattr(self, "_opencl", False) and settings["threads_per_chain"] != 1:
            raise ValueError("OpenCL currently requires threads=1")
        from ._history import (
            laplace_columns,
            parameter_names,
            pathfinder_columns,
            trace_columns,
            trace_group,
        )

        history_columns = (
            layout.columns
            if algorithm <= 4
            else pathfinder_columns(nparams, multi=algorithm == 10)
            if algorithm in {8, 10}
            else laplace_columns(nparams)
            if algorithm == 7
            else ("iteration", "elapsed_seconds", "elbo")
        )
        history_buffer = history_marker = None
        if history_path is not None:
            capacity = (
                settings["samples"] + 1
                if algorithm <= 4
                else settings["iterations"] // settings["eval_elbo"]
                if algorithm in {5, 6}
                else (settings["iterations"] + 2) * settings.get("num_paths", 1)
                if algorithm in {8, 10}
                else 1
            )
            history_buffer, history_marker = allocate_history(
                (capacity, len(history_columns)), history_path
            )
            settings["history_buffer"] = history_buffer
        trace_buffer = trace_marker = None
        trace = eta_history = None
        if "trace_limit" in settings:
            trace_names = parameter_names(metadata, nparams)
            trace_rank = (
                min(nparams, 2 * settings["history_size"])
                if settings.get("trace_matrices", False)
                else 0
            )
            trace_cols = trace_columns(nparams, algorithm, trace_rank)
            if trace_path is not None:
                trace_buffer, trace_marker = allocate_history(
                    (settings["trace_limit"], len(trace_cols)), trace_path
                )
                settings["trace_buffer"] = trace_buffer
        if timer is not None:
            timer.mark("describe_and_allocate_seconds")
        reporter = ProgressReporter(progress, [1], None, method=service)
        counter = (
            native.Progress()
            if reporter.enabled
            or on_history is not None
            or on_draws is not None
            or on_trace is not None
            else None
        )
        offset = trace_offset = 0
        emitted_draws = 0
        draw_method = {
            5: "advi_meanfield",
            6: "advi_fullrank",
            7: "laplace",
            8: "pathfinder",
            10: "pathfinder" if settings.get("psis_resample", True) else "pathfinder_proposals",
        }.get(algorithm)
        center_rows = int(algorithm in {5, 6})
        last_metrics = {}

        def publish_history():
            nonlocal offset, last_metrics
            if not save_history or counter is None:
                return
            limit = batch_rows(len(history_columns))
            while True:
                batch = counter.history_since(offset, limit)
                if not len(batch):
                    return
                stop = offset + len(batch)
                if algorithm <= 4:
                    last_metrics = {"history_rows": stop, "lp": float(batch[-1, 0])}
                elif algorithm in {5, 6}:
                    last_metrics = {"iteration": int(batch[-1, 0]), "elbo": float(batch[-1, 2])}
                elif algorithm in {8, 10}:
                    last_metrics = {"iteration": int(batch[-1, 0]), "history_rows": stop}
                    if algorithm == 10:
                        last_metrics["path"] = int(batch[-1, -1])
                if on_history is not None:
                    batch.setflags(write=False)
                    on_history(HistoryBatch(1, service, offset, stop, history_columns, batch))
                offset = stop
                if len(batch) < limit:
                    return

        def publish_trace():
            nonlocal trace_offset
            if on_trace is None:
                return
            limit = batch_rows(len(trace_cols))
            while True:
                batch = counter.trace_since(trace_offset, limit)
                if not len(batch):
                    return
                stop = trace_offset + len(batch)
                batch.setflags(write=False)
                on_trace(
                    HistoryBatch(1, trace_group(algorithm), trace_offset, stop, trace_cols, batch)
                )
                trace_offset = stop
                if len(batch) < limit:
                    return

        def publish_draws():
            nonlocal emitted_draws
            if on_draws is None:
                return
            _, saved = counter.snapshot()
            if not 0 <= saved <= rows:
                raise RuntimeError("Invalid native published draw count")
            saved = max(0, saved - center_rows)
            while emitted_draws < saved:
                stop = min(saved, emitted_draws + batch_rows(len(layout.columns)))
                values = output[emitted_draws + center_rows : stop + center_rows, 0, :].copy()
                values.setflags(write=False)
                on_draws(
                    DrawBatch(1, emitted_draws, stop, 0, layout.columns, values, method=draw_method)
                )
                emitted_draws = stop

        if timer is not None:
            timer.mark("callback_setup_seconds")
        try:
            with bind_cancel(cancel_token, cancel), ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    library.run, encoded, init_json, settings, output, 0, cancel, counter
                )
                try:
                    if reporter.enabled:
                        reporter.update(ProgressEvent(1, "running", 0, None, 0, method=service))
                    if counter is not None:
                        previous = None
                        while not wait([future], timeout=0.1).done:
                            publish_history()
                            publish_trace()
                            publish_draws()
                            if reporter.enabled:
                                started, saved = counter.snapshot()
                                event = ProgressEvent(
                                    1,
                                    "running",
                                    saved,
                                    None,
                                    saved,
                                    method=service,
                                    metrics={
                                        "native_interrupt_calls": started,
                                        "saved_rows": saved,
                                        **last_metrics,
                                    },
                                )
                                if event != previous:
                                    reporter.update(event)
                                    previous = event
                        # Drain the final published rows even for very short runs.
                        publish_history()
                        publish_trace()
                        publish_draws()
                    native_result = future.result()
                    if timer is not None:
                        timer.mark("execution_and_publication_seconds")
                    messages = native_result[0]
                    history = native_result[2]["history"] if save_history else None
                    if history_buffer is not None:
                        if not np.shares_memory(history, history_buffer) and len(history):
                            raise RuntimeError(
                                "Native bridge does not support disk-backed history; rebuild the extension"
                            )
                        complete_history(
                            history_buffer, history_marker, len(history), history_columns, service
                        )
                    if "trace_limit" in settings:
                        trace_raw = native_result[2]["trace"]
                        trace_seen = native_result[2]["trace_seen"]
                        trace = (trace_raw, trace_names, trace_seen, algorithm, trace_rank)
                        if trace_buffer is not None:
                            if not np.shares_memory(trace_raw, trace_buffer) and len(trace_raw):
                                raise RuntimeError(
                                    "Native bridge does not support disk-backed traces"
                                )
                            complete_history(
                                trace_buffer,
                                trace_marker,
                                len(trace_raw),
                                trace_cols,
                                trace_group(algorithm),
                                seen_rows=trace_seen,
                            )
                    if settings.get("save_eta_history", False):
                        eta_history = native_result[2]["eta_history"]
                    if reporter.enabled:
                        reporter.update(
                            ProgressEvent(
                                1, "done", rows, None, rows, method=service, metrics=last_metrics
                            )
                        )
                except BaseException:
                    cancel.request()
                    raise
        finally:
            reporter.close()
        if timer is not None:
            timer.mark("finalize_buffers_seconds")
            _finish_service(timer)
        return (
            output,
            layout,
            metadata,
            input_data,
            seed,
            messages,
            history,
            marker,
            trace,
            eta_history,
        )

    def optimizer(self, data=None, **kwargs):
        """Create an explicit native LBFGS/BFGS/Newton session with a growable step budget.

        ``initial`` is an unconstrained vector, a complete constrained mapping,
        or None for zeros. See :class:`pystan.OptimizerSession` for options.
        Unlike session(method="optimize"), no worker or fixed budget is needed.
        """
        from ._optimizer_state import OptimizerSession

        return OptimizerSession(self, data, **kwargs)

    def variational_session(self, data=None, **kwargs):
        """Create an explicit meanfield/fullrank ADVI stochastic-ascent session."""
        from ._variational_state import VariationalSession

        return VariationalSession(self, data, **kwargs)

    def sampler(self, data=None, **kwargs):
        """Create an explicit NUTS/static HMC chain, optionally with checkpointable adaptive warmup."""
        from ._sampler_state import SamplerSession

        return SamplerSession(self, data, **kwargs)

    def samplers(self, data=None, **kwargs):
        """Create independent explicit chains with synchronized blocks and checkpoints."""
        from ._sampler_collection import SamplerCollection

        return SamplerCollection(self, data, **kwargs)

    def pathfinder_session(self, data=None, **kwargs):
        """Create an explicit single-path Pathfinder search."""
        from ._pathfinder_state import PathfinderSession

        return PathfinderSession(self, data, **kwargs)

    def pathfinders(self, data=None, **kwargs):
        """Create independently checkpointable Pathfinder searches."""
        from ._pathfinder_state import PathfinderCollection

        return PathfinderCollection(self, data, **kwargs)

    def load_checkpoint(self, path):
        """Restore a trusted native checkpoint for this exact compiled model."""
        from ._optimizer_state import load_checkpoint

        return load_checkpoint(path, model=self)

    def checkpoint_run(self, directory, data=None, *, method="sample", **kwargs):
        """Start an explicit inference run with automatic blockwise checkpoints."""
        from ._checkpoint_run import CheckpointRun

        return CheckpointRun(self, directory, data, method=method, **kwargs)

    def resume_run(self, directory, *, on_progress=None):
        """Resume a trusted checkpoint run from its latest committed generation."""
        from ._checkpoint_run import CheckpointRun

        return CheckpointRun.restore(self, directory, on_progress=on_progress)

    def optimize(
        self,
        data=None,
        *,
        seed=None,
        inits="random",
        iter=2000,
        algorithm="LBFGS",
        jacobian=False,
        history_size=5,
        init_alpha=0.001,
        tol_obj=1e-12,
        tol_rel_obj=1e4,
        tol_grad=1e-8,
        tol_rel_grad=1e7,
        tol_param=1e-8,
        coords=None,
        dims=None,
        threads=1,
        init_radius=2.0,
        progress=False,
        cancel_token=None,
        save_history=False,
        on_history=None,
        history_path=None,
        save_evaluations=False,
        evaluation_path=None,
        max_evaluations=100000,
        on_trace=None,
    ):
        """CmdStanPy-style point optimization with LBFGS, BFGS or Newton.

        ``save_evaluations`` captures actual BFGS/LBFGS/Newton evaluations.
        ``max_evaluations`` limits retained rows without limiting inference;
        ``evaluation_path`` enables direct disk-backed capture.
        """
        algorithms = {"LBFGS": 2, "BFGS": 3, "NEWTON": 4}
        algorithm = algorithm.upper()
        if algorithm not in algorithms:
            raise ValueError(f"Unsupported optimizer: {algorithm}")
        options = _optimizer_options(
            history_size, init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param
        )
        capture = bool(save_evaluations or evaluation_path is not None or on_trace is not None)
        trace_options = (
            {"trace_limit": _int(max_evaluations, "max_evaluations", 1), "trace_stride": 1}
            if capture
            else {}
        )
        raw, layout, meta, data, seed, messages, history, _, trace, _ = self._single_service(
            data,
            seed,
            inits,
            algorithms[algorithm],
            OPT_COLUMNS,
            1,
            {
                **options,
                **trace_options,
                "samples": _int(iter, "iter", 1),
                "jacobian": int(bool(jacobian)),
            },
            threads=threads,
            init_radius=init_radius,
            progress=progress,
            cancel_token=cancel_token,
            save_history=save_history,
            on_history=on_history,
            history_path=history_path,
            trace_path=evaluation_path,
            on_trace=on_trace,
        )
        params, _ = _Layout.from_metadata(meta, (), parameters_only=True)
        fit = StanOptimization(
            raw,
            layout,
            params,
            jacobian=bool(jacobian),
            algorithm=algorithm,
            seed=seed,
            data=data,
            messages=messages,
            model_name=self.model_name,
            model_code=self.model_code,
        )
        fit._set_history(history)
        if trace is not None:
            fit._set_trace(*trace)
        fit._inference_settings = {
            **options,
            "save_history": history is not None,
            "algorithm": algorithm,
            "jacobian": bool(jacobian),
            "iter": iter,
            "save_evaluations": capture,
            "max_evaluations": trace_options.get("trace_limit"),
        }
        fit._inference_settings["threads"] = _int(threads, "threads", 1)
        return self._record_result_provenance(fit.set_labels(coords=coords, dims=dims))

    def optimize_restarts(self, data=None, **kwargs):
        """Run independent optimizers; return an ordered InferenceRuns collection.

        ``runs``, ``parallel_runs``, ``seed`` and ``inits`` govern restarts;
        ``history_directory`` and ``evaluation_directory`` create separate
        memory-mapped histories and evaluation traces per run;
        remaining options are passed to :meth:`optimize` for each run.
        """
        from ._restarts import run_restarts

        return run_restarts(self, "optimize", data, **kwargs)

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
        """Legacy PyStan 2 optimizer and return format."""
        kwargs.pop("refresh", None)
        if "save_iterations" in kwargs:
            if "save_history" in kwargs:
                raise TypeError("Specify save_iterations or save_history, not both")
            kwargs["save_history"] = kwargs.pop("save_iterations")
        if "init_r" in kwargs:
            if "init_radius" in kwargs:
                raise TypeError("Specify init_r or init_radius, not both")
            kwargs["init_radius"] = kwargs.pop("init_r")
        result = self.optimize(
            data, seed=seed, inits=init, algorithm=algorithm or "LBFGS", **kwargs
        )
        if sample_file is not None:
            from ._csv import save_sample_file

            save_sample_file(result, sample_file)
        return (
            result.stan_variables()
            if as_vector
            else OrderedDict(par=result.stan_variables(), value=result.lp)
        )

    def _service_fit(self, result, method, *, drop_first=False, history_multi=False):
        raw, layout, metadata, data, seed, messages, history, marker, trace, eta_history = result
        result_type = (
            StanVariational
            if method.startswith("advi_")
            else StanLaplace
            if method == "laplace"
            else StanPathfinder
        )
        fit = result_type(
            (raw[1:] if marker is not None else np.asfortranarray(raw[1:])) if drop_first else raw,
            layout,
            _allow_column_stride=drop_first and marker is not None,
            seed=seed,
            data=data,
            model_code=self.model_code,
            model_name=self.model_name,
            messages=[messages],
            method=method,
        )
        param_layout, nparams = _Layout.from_metadata(metadata, (), parameters_only=True)
        fit._parameter_names = tuple(param_layout.variables)
        if drop_first:
            fit._variational_center_row = raw[0, 0, :].copy()
            fit.variational_mean = {n: layout.variable(n, raw)[0, 0] for n in layout.variables}
        if history is not None:
            if method in {"laplace", "pathfinder"}:
                from ._history import parameter_names

                fit._history_param_names = parameter_names(metadata, nparams)
            if history_multi:
                fit._history_multi = True
            fit._set_history(history)
        if trace is not None:
            fit._set_trace(*trace)
        if eta_history is not None:
            fit._set_eta_history(eta_history)
        from ._stream import complete_draws

        complete_draws(raw, marker)
        return fit._attach_library(self._library)

    def variational(
        self,
        data=None,
        *,
        seed=None,
        inits="random",
        algorithm="meanfield",
        iter=10000,
        grad_samples=1,
        elbo_samples=100,
        eta=1.0,
        adapt_engaged=True,
        adapt_iter=50,
        tol_rel_obj=0.01,
        eval_elbo=100,
        output_samples=1000,
        coords=None,
        dims=None,
        threads=1,
        init_radius=2.0,
        progress=False,
        cancel_token=None,
        draws_path=None,
        history_path=None,
        on_draws=None,
        save_history=True,
        on_history=None,
        save_state=False,
        state_stride=1,
        state_path=None,
        save_eta_history=False,
        on_trace=None,
    ):
        """Native meanfield/fullrank ADVI. Return approximate draws and variational_mean.

        ``save_state`` captures the unconstrained distribution after adaptation,
        at each ``state_stride`` iteration and at termination. ``state_path``
        enables disk-backed capture; ELBO history remains a separate stream.
        ``save_eta_history`` captures the initial ELBO, tested eta candidates
        and the actual selected eta separately from the ascent history.
        """
        algorithm = algorithm.lower()
        if algorithm not in {"meanfield", "fullrank"}:
            raise ValueError("algorithm must be meanfield or fullrank")
        draws = _int(output_samples, "output_samples", 1, 2**31 - 2)
        iterations = _int(iter, "iter", 1)
        capture = bool(save_state or state_path is not None or on_trace is not None)
        stride = _int(state_stride, "state_stride", 1)
        trace_options = (
            {"trace_limit": iterations // stride + 2, "trace_stride": stride} if capture else {}
        )
        result = self._single_service(
            data,
            seed,
            inits,
            5 if algorithm == "meanfield" else 6,
            VI_COLUMNS,
            draws + 1,
            {
                "samples": draws,
                "iterations": iterations,
                **trace_options,
                "grad_samples": _int(grad_samples, "grad_samples", 1),
                "elbo_samples": _int(elbo_samples, "elbo_samples", 1),
                "eta": _real(eta, "eta", strict=True),
                "adapt": int(bool(adapt_engaged)),
                "adapt_iterations": _int(adapt_iter, "adapt_iter", 1),
                "save_eta_history": bool(save_eta_history),
                "tol_rel_obj": _real(tol_rel_obj, "tol_rel_obj", strict=True),
                "eval_elbo": _int(eval_elbo, "eval_elbo", 1),
            },
            threads=threads,
            init_radius=init_radius,
            progress=progress,
            cancel_token=cancel_token,
            save_history=save_history,
            history_path=history_path,
            on_draws=on_draws,
            draws_path=draws_path,
            on_history=on_history,
            trace_path=state_path,
            on_trace=on_trace,
        )
        fit = self._service_fit(result, "advi_" + algorithm, drop_first=True)
        fit._inference_settings = {
            "algorithm": algorithm,
            "save_history": fit.history_array is not None,
            "iter": iter,
            "output_samples": draws,
            "grad_samples": grad_samples,
            "elbo_samples": elbo_samples,
            "eta": eta,
            "adapt_engaged": bool(adapt_engaged),
            "adapt_iter": adapt_iter,
            "tol_rel_obj": tol_rel_obj,
            "eval_elbo": eval_elbo,
            "save_state": capture,
            "state_stride": stride if capture else None,
            "save_eta_history": bool(save_eta_history),
        }
        fit._inference_settings["threads"] = _int(threads, "threads", 1)
        return self._record_result_provenance(fit.set_labels(coords=coords, dims=dims))

    def vi(self, data=None, *, draws=None, **kwargs):
        """Alias for variational with an optional concise draw count."""
        if draws is not None:
            if "output_samples" in kwargs:
                raise TypeError("Specify draws or output_samples, not both")
            kwargs["output_samples"] = draws
        return self.variational(data, **kwargs)

    def vi_restarts(self, data=None, **kwargs):
        """Run independent ADVI fits without pooling approximate draws.

        Use fresh ``history_directory``, ``draws_directory`` or
        ``state_directory`` paths for per-run memory mappings. Callbacks carry the corresponding run IDs.
        """
        from ._restarts import run_restarts

        return run_restarts(self, "vi", data, **kwargs)

    def vb(self, data=None, *, seed=None, init="random", algorithm="meanfield", **kwargs):
        """Core legacy ADVI mapping with optional sample CSV output."""
        kwargs.pop("verbose", None)
        sample_file = kwargs.pop("sample_file", None)
        if kwargs.pop("diagnostic_file", None) is not None:
            raise NotImplementedError(
                "Legacy ADVI diagnostic files are not supported; use vi().history"
            )
        if "init_r" in kwargs:
            if "init_radius" in kwargs:
                raise TypeError("Specify init_r or init_radius, not both")
            kwargs["init_radius"] = kwargs.pop("init_r")
        fit = self.variational(data, seed=seed, inits=init, algorithm=algorithm, **kwargs)
        from .fit import _legacy_name

        paths = None
        if sample_file is not None:
            from ._csv import save_sample_file

            paths = save_sample_file(fit, sample_file)
        names = fit._layout.flat
        mean = [
            np.asarray(fit.variational_mean[n.split(".")[0]])[
                tuple(int(i) - 1 for i in n.split(".")[1:])
            ]
            for n in names
        ]
        return {
            "args": {
                "seed": fit.seed,
                "algorithm": algorithm,
                "sample_file": str(paths[0]) if paths else None,
            },
            "sampler_param_names": [_legacy_name(n) for n in names],
            "sampler_params": [fit.stan_variable(n) for n in names],
            "mean_par_names": [_legacy_name(n) for n in names],
            "mean_pars": mean,
        }

    def laplace_sample(
        self,
        data=None,
        *,
        mode=None,
        draws=1000,
        jacobian=True,
        seed=None,
        calculate_lp=True,
        optimize_kwargs=None,
        coords=None,
        dims=None,
        threads=1,
        progress=False,
        cancel_token=None,
        draws_path=None,
        history_path=None,
        on_draws=None,
        save_history=False,
        on_history=None,
    ):
        """Native Gaussian Laplace approximation around a compatible mode."""
        check_cancel(cancel_token)
        if isinstance(mode, StanOptimization) and data is None:
            data = mode.data
        if mode is None:
            options = dict(optimize_kwargs or {})
            if cancel_token is not None:
                if "cancel_token" in options:
                    raise ValueError("Specify the parent cancel_token only")
                options["cancel_token"] = cancel_token
            if "progress" not in options and progress:
                if callable(progress):
                    from dataclasses import replace

                    options["progress"] = lambda event: progress(
                        replace(event, phase=f"mode:{event.phase}", method="laplace_mode")
                    )
                else:
                    options["progress"] = progress
            mode = self.optimize(data, seed=seed, jacobian=jacobian, **options)
        if isinstance(mode, StanOptimization):
            fingerprint = mode.metadata.get("model_fingerprint")
            if fingerprint is not None and fingerprint != self.fingerprint:
                raise ValueError("Mode was optimized with a different model")
            if mode.jacobian != bool(jacobian):
                raise ValueError("Mode and Laplace Jacobian settings must match")
            if _json_mapping(data) != mode.data:
                raise ValueError("Mode was optimized with different data")
            mode = mode.create_inits()
        if not isinstance(mode, Mapping):
            raise TypeError("mode must be a StanOptimization or constrained parameter mapping")
        result = self._single_service(
            data,
            seed,
            mode,
            7,
            LAPLACE_COLUMNS,
            _int(draws, "draws", 1),
            {"jacobian": int(bool(jacobian)), "calculate_lp": int(bool(calculate_lp))},
            threads=threads,
            progress=progress,
            cancel_token=cancel_token,
            save_history=save_history,
            on_history=on_history,
            history_path=history_path,
            on_draws=on_draws,
            draws_path=draws_path,
        )
        fit = self._service_fit(result, "laplace")
        fit._inference_settings = {
            "jacobian": bool(jacobian),
            "draws": draws,
            "calculate_lp": bool(calculate_lp),
            "save_history": fit.history_array is not None,
        }
        fit._inference_settings["threads"] = _int(threads, "threads", 1)
        return self._record_result_provenance(fit.set_labels(coords=coords, dims=dims))

    def pathfinder(
        self,
        data=None,
        *,
        seed=None,
        inits="random",
        num_paths=1,
        num_draws=1000,
        num_multi_draws=None,
        psis_resample=True,
        num_elbo_draws=25,
        max_lbfgs_iters=1000,
        calculate_lp=True,
        history_size=5,
        init_alpha=0.001,
        tol_obj=1e-12,
        tol_rel_obj=1e4,
        tol_grad=1e-8,
        tol_rel_grad=1e7,
        tol_param=1e-8,
        coords=None,
        dims=None,
        threads=1,
        init_radius=2.0,
        progress=False,
        cancel_token=None,
        draws_path=None,
        history_path=None,
        on_draws=None,
        save_history=False,
        on_history=None,
        save_approximation=False,
        save_matrices=False,
        approximation_path=None,
        on_trace=None,
    ):
        """Native Pathfinder; multiple paths use Stan's own PSIS resampling.

        ``num_draws`` counts proposals per path. ``num_multi_draws`` counts
        returned resampled draws (defaults to num_draws). Set
        ``psis_resample=False`` for raw proposals, not posterior samples.
        All paths must succeed in raw mode. Histories have a path coordinate
        in multipath runs. A common initialization context is used.
        ``save_approximation`` records actual per-iteration ELBO estimates.
        ``save_matrices`` additionally retains native Taylor factors; use
        ``approximation_path`` for disk-backed capture of either form.
        """
        num_paths = _int(num_paths, "num_paths", 1)
        multi = num_paths > 1
        if multi and getattr(self, "_opencl", False):
            raise ValueError("OpenCL currently requires a single Pathfinder path")
        if not isinstance(psis_resample, (bool, np.bool_)):
            raise ValueError("psis_resample must be boolean")
        if multi and psis_resample and not calculate_lp:
            raise ValueError("PSIS resampling requires calculate_lp=True")
        if num_multi_draws is not None and (not multi or not psis_resample):
            raise ValueError("num_multi_draws requires multiple paths with PSIS resampling")
        options = _optimizer_options(
            history_size, init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param
        )
        draws = _int(num_draws, "num_draws", 1)
        returned = _int(
            num_multi_draws if num_multi_draws is not None else draws, "num_multi_draws", 1
        )
        if multi and num_paths * draws > 2**31 - 1:
            raise ValueError("Total Pathfinder proposals exceed the supported int range")
        if multi and not psis_resample:
            returned = num_paths * draws
        iterations = _int(max_lbfgs_iters, "max_lbfgs_iters", 1)
        capture = bool(
            save_approximation
            or save_matrices
            or approximation_path is not None
            or on_trace is not None
        )
        trace_options = (
            {
                "trace_limit": (iterations + 2) * num_paths,
                "trace_stride": 1,
                "trace_matrices": int(bool(save_matrices)),
            }
            if capture
            else {}
        )
        result = self._single_service(
            data,
            seed,
            inits,
            10 if multi else 8,
            PATHFINDER_COLUMNS,
            returned,
            {
                **options,
                "iterations": iterations,
                **trace_options,
                "elbo_samples": _int(num_elbo_draws, "num_elbo_draws", 1, draws),
                "calculate_lp": int(bool(calculate_lp)),
                **(
                    {
                        "num_paths": num_paths,
                        "path_draws": draws,
                        "psis_resample": int(psis_resample),
                    }
                    if multi
                    else {}
                ),
            },
            threads=threads,
            init_radius=init_radius,
            progress=progress,
            cancel_token=cancel_token,
            save_history=save_history,
            history_path=history_path,
            on_draws=on_draws,
            draws_path=draws_path,
            on_history=on_history,
            trace_path=approximation_path,
            on_trace=on_trace,
        )
        if multi and not psis_resample:
            from ._history import complete_path_counts

            if not complete_path_counts(result[0][:, 0, 2], num_paths, draws):
                raise RuntimeError("Incomplete or invalid raw Pathfinder path counts")
        fit = self._service_fit(result, "pathfinder", history_multi=multi)
        fit._inference_settings = {
            **options,
            "num_paths": num_paths,
            "num_draws": draws,
            "num_multi_draws": returned if multi and psis_resample else None,
            "psis_resample": bool(multi and psis_resample),
            "num_elbo_draws": num_elbo_draws,
            "max_lbfgs_iters": max_lbfgs_iters,
            "save_approximation": capture,
            "save_matrices": bool(save_matrices),
            "calculate_lp": bool(calculate_lp),
            "save_history": fit.history_array is not None,
        }
        fit._inference_settings["threads"] = _int(threads, "threads", 1)
        return self._record_result_provenance(fit.set_labels(coords=coords, dims=dims))

    def generate_quantities(
        self, data=None, *, previous_fit, seed=None, chunk_rows=None, on_chunk=None
    ):
        """Evaluate transformed parameters and generated quantities on existing draws."""
        timer = _service_timer("generated_quantities")
        if not isinstance(previous_fit, (StanFit, StanOptimization)):
            from ._csv import load_csv

            previous_fit = load_csv(previous_fit, data=data)
        if getattr(previous_fit, "is_raw_proposals", False):
            raise ValueError(
                "Generated quantities require a posterior approximation, not raw Pathfinder proposals"
            )
        input_data = _json_mapping(previous_fit.data if data is None else data)
        seed = _seed(seed)
        if timer is not None:
            timer.mark("input_seconds")
        bound = self.bind(input_data, seed=seed)
        if timer is not None:
            timer.mark("native_context_seconds")
        source = previous_fit.draws() if isinstance(previous_fit, StanFit) else previous_fit._output
        missing = set(bound.constrained_param_names) - previous_fit._layout.lookup.keys()
        if missing:
            raise ValueError("Previous fit omitted required constrained parameters")
        indices = [previous_fit._layout.lookup[n] for n in bound.constrained_param_names]
        rows, chains = source.shape[:2]
        points = np.ascontiguousarray(source[:, :, indices].transpose(1, 0, 2))
        # Preserve the old chain-major seed order. Stan's RNG itself still
        # executes inside the native constrain operation for each draw.
        seeds = (
            np.random.default_rng(seed).integers(1, 2**32, size=(chains, rows)).astype(np.uint32)
        )
        if timer is not None:
            timer.mark("prepare_points_and_seeds_seconds")
        if on_chunk is not None and not callable(on_chunk):
            raise TypeError("on_chunk must be callable")
        if chunk_rows is None:
            output = bound._native.generated_batch(points, seeds)
            if on_chunk is not None:
                on_chunk(rows * chains, rows * chains)
        else:
            step = _int(chunk_rows, "chunk_rows", 1)
            if on_chunk is not None:
                on_chunk(0, rows * chains)
            output = None
            for start in range(0, rows, step):
                stop = min(rows, start + step)
                block = bound._native.generated_batch(
                    np.ascontiguousarray(points[:, start:stop]),
                    np.ascontiguousarray(seeds[:, start:stop]),
                )
                if output is None:
                    output = np.empty((rows, chains, block.shape[2]), dtype=np.float64, order="F")
                output[start:stop] = block
                if on_chunk is not None:
                    on_chunk(stop * chains, rows * chains)
            if output is None:
                output = bound._native.generated_batch(points, seeds)
        if timer is not None:
            timer.mark("native_batch_seconds")
        fit = StanGeneratedQuantities(
            output,
            bound._layout,
            chain_ids=previous_fit.chain_ids if isinstance(previous_fit, StanFit) else [1],
            data=input_data,
            seed=seed,
            model_name=self.model_name,
            model_code=self.model_code,
            method="generate_quantities",
        )._attach_library(self._library)
        fit._source_method = getattr(previous_fit, "_source_method", previous_fit.method)
        fit._inference_settings = {"thin": previous_fit.metadata["settings"].get("thin", 1)}
        result = self._record_result_provenance(
            fit.set_labels(
                coords=getattr(previous_fit, "_coords", None),
                dims=getattr(previous_fit, "_dims", None),
            )
        )
        if timer is not None:
            timer.mark("finalize_result_seconds")
            _finish_service(timer)
        return result

    def __getstate__(self):
        if getattr(self, "_external_names", ()):
            raise TypeError(
                "External callbacks cannot be pickled; save a source bundle and register on load"
            )
        state = self.__dict__.copy()
        for name in (
            "_library",
            "_service_libraries",
            "_service_lock",
            "_external_functions",
            "_external_addresses",
        ):
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._services = getattr(self, "_services", "all")
        self._lto = getattr(self, "_lto", False)
        self._opencl = getattr(self, "_opencl", False)
        self._opencl_device = getattr(self, "_opencl_device", None)
        if self._opencl:
            from . import _opencl

            self.opencl_device = _opencl.require_device(self._opencl_device)
        else:
            self.opencl_device = None
        self._build_jobs = getattr(self, "_build_jobs", None)
        self._external_functions, self._external_addresses = {}, ()
        self.library_path = _build.build_model(
            self._cppcode,
            self._stan_home,
            jobs=self._build_jobs,
            headers=getattr(self, "_headers", {}),
            build_profile=getattr(self, "_build_profile", None),
            cpu_target=getattr(self, "_cpu_target", None),
            derivatives=getattr(self, "_derivatives", None),
            services=self._services,
            lto=self._lto,
            opencl_device=self._opencl_device,
        )
        self._library = _build.load_library(self.library_path, self._stan_home)
        self._initialize_services()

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
    build_profile=None,
    cpu_target=None,
    derivatives=None,
    services=None,
    lto=None,
    opencl=None,
    opencl_device=None,
    include_paths=None,
    stanc_options=None,
    user_header=None,
    cpp_include_paths=None,
    external_functions=None,
    external_key="",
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
        build_profile=build_profile,
        cpu_target=cpu_target,
        derivatives=derivatives,
        services=services,
        lto=lto,
        opencl=opencl,
        opencl_device=opencl_device,
        include_paths=include_paths,
        stanc_options=stanc_options,
        user_header=user_header,
        cpp_include_paths=cpp_include_paths,
        external_functions=external_functions,
        external_key=external_key,
    )
    return model.sampling(data=data, **kwargs)
