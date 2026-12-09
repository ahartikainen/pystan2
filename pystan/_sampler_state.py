"""Explicit fixed-tuning NUTS and transition-boundary checkpoints."""

import json
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from . import _build, _checkpoint
from ._optimizer_state import _check_model, _ExplicitSession
from ._tuning import METRICS, SamplingTuning, metric_array
from .fit import NUTS_COLUMNS, StanMCMC, _Layout
from .model import _METRIC_SERVICES, _int, _real


def _settings(metric, stepsize, stepsize_jitter, max_depth, chain_id):
    if metric not in METRICS:
        raise ValueError("Unknown NUTS metric")
    jitter = _real(stepsize_jitter, "stepsize_jitter", upper=1)
    if jitter == 1:
        raise ValueError("stepsize_jitter must be less than one")
    return {
        "algorithm": 0,
        "metric": METRICS[metric],
        "stepsize": _real(stepsize, "stepsize", strict=True),
        "jitter": jitter,
        "max_depth": _int(max_depth, "max_depth", 1, 30),
        "chain": _int(chain_id, "chain_id", 1, 2**32 - 1),
    }


def _metric(settings, value, n):
    if not n or (settings["metric"] == 2 and n * n > (1 << 25)):
        raise ValueError("Unsupported explicit sampler parameter dimension")
    name = next(k for k, v in METRICS.items() if v == settings["metric"])
    return metric_array(name, value, 1, n)[0]


def _native_settings(settings):
    metric = settings["inverse_metric"]
    return {
        **settings,
        "inverse_metric_json": None
        if metric is None or settings["metric"] == 1
        else json.dumps({"inv_metric": metric}, allow_nan=False),
    }


@dataclass(frozen=True, eq=False)
class SamplerState:
    """Detached state at a completed NUTS transition."""

    iteration: int
    lp: float
    accept_stat: float | None
    position: np.ndarray
    parameter_names: tuple[str, ...]
    chain_id: int
    metric: str
    step_size: float
    inverse_metric: np.ndarray

    def to_xarray(self):
        import xarray as xr

        parameter = "unconstrained_parameter"
        second = "unconstrained_parameter_2"
        coords = {parameter: list(self.parameter_names)}
        dims = (parameter,)
        if self.metric == "dense_e":
            dims = (parameter, second)
            coords[second] = list(self.parameter_names)
        return xr.Dataset(
            {
                "position": (parameter, self.position),
                "inverse_metric": (dims, self.inverse_metric),
                "lp": self.lp,
                "accept_stat": np.nan if self.accept_stat is None else self.accept_stat,
                "iteration": self.iteration,
                "step_size": self.step_size,
            },
            coords=coords,
            attrs={"chain_id": self.chain_id, "metric": self.metric},
        )


class SamplerSession(_ExplicitSession):
    """Own one fixed-tuning native NUTS chain with an extensible draw budget.

    No adaptation, thinning or warmup is performed. Set a suitable metric and
    step size, for example from an independent adapted fit. Each advance(n)
    returns a new StanMCMC block of n successive transitions. Blocks from the
    same session are NOT independent chains. Checkpoints include the complete
    RNG, including the consumption by generated quantities; they exclude the
    previous output blocks. Save those separately if needed.
    """

    def __init__(
        self,
        model,
        data=None,
        *,
        initial=None,
        seed=None,
        metric="diag_e",
        inverse_metric=None,
        stepsize=0.1,
        stepsize_jitter=0.0,
        max_depth=10,
        chain_id=1,
    ):
        _check_model(model)
        settings = _settings(metric, stepsize, stepsize_jitter, max_depth, chain_id)
        library, bound, encoded, initial, metadata = self._initial_context(
            "sampler", _METRIC_SERVICES[settings["metric"]], model, data, seed, settings, initial
        )
        values = _metric(settings, inverse_metric, bound.num_params)
        settings["inverse_metric"] = None if inverse_metric is None else values.tolist()
        metadata["settings"] = settings.copy()
        native = library.algorithm_state(
            encoded, metadata["seed"], _native_settings(settings), initial, None
        )
        self._initialize(model, library, metadata, native, bound)
        values.setflags(write=False)
        self._inverse_metric = values

    @classmethod
    def restore(cls, model, path):
        return cls._restore(model, *_checkpoint.read_checkpoint(path))

    @classmethod
    def _restore(cls, model, metadata, state):
        settings = metadata.get("settings") if isinstance(metadata, dict) else None
        if not isinstance(settings, dict) or set(settings) != {
            "algorithm",
            "metric",
            "stepsize",
            "jitter",
            "max_depth",
            "chain",
            "inverse_metric",
        }:
            raise ValueError("Invalid sampler checkpoint settings")
        names = {code: name for name, code in METRICS.items()}
        if settings["algorithm"] != 0 or settings["metric"] not in names:
            raise ValueError("Invalid checkpoint sampler algorithm")
        normalized = _settings(
            names[settings["metric"]],
            settings["stepsize"],
            settings["jitter"],
            settings["max_depth"],
            settings["chain"],
        )
        library, bound, encoded = cls._restore_context(
            model, metadata, "sampler", _METRIC_SERVICES[settings["metric"]]
        )
        values = _metric(normalized, settings["inverse_metric"], bound.num_params)
        normalized["inverse_metric"] = (
            None if settings["inverse_metric"] is None else values.tolist()
        )
        if normalized != settings:
            raise ValueError("Invalid checkpoint sampler settings")
        native = library.algorithm_state(
            encoded, metadata["seed"], _native_settings(normalized), None, state
        )
        result = cls.__new__(cls)
        result._initialize(model, library, metadata, native, bound)
        values.setflags(write=False)
        result._inverse_metric = values
        return result

    @property
    def state(self):
        with self._lock:
            self._require_open()
            iteration, _, _, lp, position, _ = self._native.inspect()
            details = self._native.details()
            if details.shape != (1,):
                raise RuntimeError("Wrong native sampler details shape")
            settings = self._metadata_value["settings"]
            metric = next(k for k, v in METRICS.items() if v == settings["metric"])
            position.setflags(write=False)
            values = self._inverse_metric.copy()
            values.setflags(write=False)
            return SamplerState(
                iteration,
                lp,
                float(details[0]) if iteration else None,
                position,
                self._names,
                settings["chain"],
                metric,
                settings["stepsize"],
                values,
            )

    def advance(self, n=1, *, coords=None, dims=None):
        """Return the next n transitions, keeping the native RNG and position."""
        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            before, _, _, _, _, _ = self._native.inspect()
            meta = self._metadata_value
            settings = meta["settings"]
            name = next(k for k, v in METRICS.items() if v == settings["metric"])
            layout, _ = _Layout.from_metadata(self._bound.metadata, NUTS_COLUMNS)
            parameters, _ = _Layout.from_metadata(self._bound.metadata, (), parameters_only=True)
            raw = self._native.draw(n, len(layout.columns), 0)
            fit = StanMCMC(
                raw,
                layout,
                seed=meta["seed"],
                chain_ids=[settings["chain"]],
                data=deepcopy(meta["data"]),
                model_code=self._model.model_code,
                model_name=self._model.model_name,
            )._attach_library(self._library)
            fit._parameter_names = tuple(parameters.variables)
            fit._tuning = SamplingTuning(
                name,
                self._inverse_metric,
                settings["stepsize"],
                (settings["chain"],),
                self._names,
                self._model.fingerprint,
                _build._hash(json.dumps(fit.data, sort_keys=True, allow_nan=False)),
            )
            fit._inference_settings = {
                "algorithm": "nuts",
                "metric": name,
                "adapt": 0,
                "iter_warmup": 0,
                "iter_sampling": n,
                "thin": 1,
                "save_warmup": False,
                "stepsize": settings["stepsize"],
                "jitter": settings["jitter"],
                "max_depth": settings["max_depth"],
                "threads_per_chain": 1,
                "save_generated": True,
                "save_transformed": True,
                "stateful": True,
                "transition_start": before,
                "transition_stop": before + n,
            }
            return self._model._record_result_provenance(fit.set_labels(coords=coords, dims=dims))
