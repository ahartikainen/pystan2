"""Explicit NUTS, adaptive warmup and transition-boundary checkpoints."""

import json
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from . import _build, _checkpoint
from ._optimizer_state import _check_model, _ExplicitSession
from ._tuning import METRICS, SamplingTuning, metric_array
from .fit import NUTS_COLUMNS, StanMCMC, _Layout
from .model import _METRIC_SERVICES, _int, _real


def _settings(
    metric,
    stepsize,
    stepsize_jitter,
    max_depth,
    chain_id,
    num_warmup=0,
    adapt_delta=0.8,
    adapt_gamma=0.05,
    adapt_kappa=0.75,
    adapt_t0=10.0,
    adapt_init_buffer=75,
    adapt_term_buffer=50,
    adapt_window=25,
):
    if metric not in METRICS:
        raise ValueError("Unknown NUTS metric")
    jitter = _real(stepsize_jitter, "stepsize_jitter", upper=1)
    if jitter == 1:
        raise ValueError("stepsize_jitter must be less than one")
    warmup = _int(num_warmup, "num_warmup", 0, 1 << 29)
    delta = _real(adapt_delta, "adapt_delta", upper=1, strict=True)
    if delta == 1:
        raise ValueError("adapt_delta must be less than one")
    return {
        "algorithm": 0,
        "metric": METRICS[metric],
        "stepsize": _real(stepsize, "stepsize", upper=1e7 if warmup else float("inf"), strict=True),
        "jitter": jitter,
        "max_depth": _int(max_depth, "max_depth", 1, 30),
        "chain": _int(chain_id, "chain_id", 1, 2**32 - 1),
        "warmup": warmup,
        "adapt": int(warmup > 0),
        "delta": delta,
        "gamma": _real(adapt_gamma, "adapt_gamma", strict=True),
        "kappa": _real(adapt_kappa, "adapt_kappa", upper=1, strict=True),
        "t0": _real(adapt_t0, "adapt_t0", strict=True),
        "init_buffer": _int(adapt_init_buffer, "adapt_init_buffer", 0, 1 << 29),
        "term_buffer": _int(adapt_term_buffer, "adapt_term_buffer", 0, 1 << 29),
        "window": _int(adapt_window, "adapt_window", 1, 1 << 29),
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
    num_warmup: int = 0

    @property
    def warmup_completed(self):
        return min(self.iteration, self.num_warmup)

    @property
    def warmup_remaining(self):
        return self.num_warmup - self.warmup_completed

    @property
    def adapting(self):
        return self.warmup_remaining > 0

    @property
    def sampling_iteration(self):
        return max(0, self.iteration - self.num_warmup)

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
                "warmup_completed": self.warmup_completed,
                "warmup_remaining": self.warmup_remaining,
                "sampling_iteration": self.sampling_iteration,
            },
            coords=coords,
            attrs={
                "chain_id": self.chain_id,
                "metric": self.metric,
                "num_warmup": self.num_warmup,
                "adapting": int(self.adapting),
            },
        )


class SamplerSession(_ExplicitSession):
    """Own a native NUTS chain with an extensible posterior draw budget.

    With num_warmup > 0, warmup(n) advances the original Stan adaptation
    schedule and returns a DataTree containing only warmup groups. The schedule
    is fixed at creation (window boundaries depend on its total length).
    advance(n) is available after warmup and returns consecutive posterior
    draws, not independent chains. All transitions write generated quantities
    into their output, including during warmup; their RNG consumption is part
    of the exact checkpoint. Checkpoints exclude the earlier output blocks.
    num_warmup=0 retains the original fixed-tuning behavior.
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
        num_warmup=0,
        adapt_delta=0.8,
        adapt_gamma=0.05,
        adapt_kappa=0.75,
        adapt_t0=10.0,
        adapt_init_buffer=75,
        adapt_term_buffer=50,
        adapt_window=25,
    ):
        _check_model(model)
        settings = _settings(
            metric,
            stepsize,
            stepsize_jitter,
            max_depth,
            chain_id,
            num_warmup,
            adapt_delta,
            adapt_gamma,
            adapt_kappa,
            adapt_t0,
            adapt_init_buffer,
            adapt_term_buffer,
            adapt_window,
        )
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
            "warmup",
            "adapt",
            "delta",
            "gamma",
            "kappa",
            "t0",
            "init_buffer",
            "term_buffer",
            "window",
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
            settings["warmup"],
            settings["delta"],
            settings["gamma"],
            settings["kappa"],
            settings["t0"],
            settings["init_buffer"],
            settings["term_buffer"],
            settings["window"],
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
        return result

    @property
    def state(self):
        with self._lock:
            self._require_open()
            iteration, _, _, lp, position, _ = self._native.inspect()
            details = self._native.details()
            settings = self._metadata_value["settings"]
            metric = next(k for k, v in METRICS.items() if v == settings["metric"])
            n = len(self._names)
            shape = (n, n) if metric == "dense_e" else (n,)
            if details.shape != (2 + int(np.prod(shape)),):
                raise RuntimeError("Wrong native sampler details shape")
            position.setflags(write=False)
            # Native Eigen matrix serialization is column major. Preserve the
            # actual matrix, rather than averaging its two triangles.
            values = details[2:].reshape(shape, order="F").copy()
            values.setflags(write=False)
            return SamplerState(
                iteration,
                lp,
                float(details[0]) if iteration else None,
                position,
                self._names,
                settings["chain"],
                metric,
                float(details[1]),
                values,
                settings["warmup"],
            )

    def warmup(self, n=None, *, coords=None, dims=None):
        """Advance up to the fixed warmup boundary, returning labeled warmup.

        n=None completes the remaining warmup. A completed schedule cannot
        be extended: Stan's metric windows depend on its planned length.
        Every warmup transition is written, including generated quantities.
        No warmup draw is exposed through a posterior fit.
        """
        import xarray as xr

        with self._lock:
            self._require_open()
            iteration, _, _, _, _, _ = self._native.inspect()
            total = self._metadata_value["settings"]["warmup"]
            remaining = total - iteration
            if remaining <= 0:
                raise ValueError("No adaptive warmup remains")
            n = remaining if n is None else _int(n, "n", 1)
            if n > remaining:
                raise ValueError("Warmup block exceeds the configured warmup schedule")
            fit = self._draw_block(n, phase=1, coords=coords, dims=dims)
            tree = fit.to_datatree(log_likelihood=False)
            groups = {
                "warmup_" + name: tree[name]
                .to_dataset()
                .assign_coords(draw=np.arange(iteration, iteration + n))
                for name in ("posterior", "sample_stats")
                if name in tree.children
            }
            return xr.DataTree.from_dict(
                {
                    "/": xr.Dataset(
                        attrs={
                            "phase": "warmup",
                            "num_warmup": total,
                            "transition_start": iteration,
                            "transition_stop": iteration + n,
                        }
                    ),
                    **groups,
                }
            )

    def advance(self, n=1, *, coords=None, dims=None):
        """Return the next n posterior transitions with the existing tuning/RNG."""
        n = _int(n, "n", 1)
        with self._lock:
            self._require_open()
            if self._native.inspect()[0] < self._metadata_value["settings"]["warmup"]:
                raise ValueError("Complete adaptive warmup before drawing posterior samples")
            return self._draw_block(n, phase=0, coords=coords, dims=dims)

    def _draw_block(self, n, *, phase, coords, dims):
        before, _, _, _, _, _ = self._native.inspect()
        meta = self._metadata_value
        settings = meta["settings"]
        name = next(k for k, v in METRICS.items() if v == settings["metric"])
        layout, _ = _Layout.from_metadata(self._bound.metadata, NUTS_COLUMNS)
        parameters, _ = _Layout.from_metadata(self._bound.metadata, (), parameters_only=True)
        raw = self._native.draw(n, len(layout.columns), phase)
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
        state = self.state
        if phase == 0:
            fit._tuning = SamplingTuning(
                name,
                state.inverse_metric,
                state.step_size,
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
            "stepsize": state.step_size,
            "jitter": settings["jitter"],
            "max_depth": settings["max_depth"],
            "threads_per_chain": 1,
            "save_generated": True,
            "save_transformed": True,
            "stateful": True,
            "stateful_warmup": settings["warmup"],
            "transition_start": before,
            "transition_stop": before + n,
        }
        return self._model._record_result_provenance(fit.set_labels(coords=coords, dims=dims))
