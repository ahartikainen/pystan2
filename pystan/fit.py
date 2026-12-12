"""Draw access with explicit index ordering and no redundant analysis implementation."""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ._result import Result

NUTS_COLUMNS = (
    "lp__",
    "accept_stat__",
    "stepsize__",
    "treedepth__",
    "n_leapfrog__",
    "divergent__",
    "energy__",
)
STATIC_COLUMNS = ("lp__", "accept_stat__", "stepsize__", "int_time__", "energy__")
FIXED_COLUMNS = ("lp__", "accept_stat__")
OPT_COLUMNS = ("lp__", "converged__")
VI_COLUMNS = ("lp__", "log_p__", "log_g__")
LAPLACE_COLUMNS = ("log_p__", "log_q__")
PATHFINDER_COLUMNS = ("lp_approx__", "lp__", "path__")
_STATS = {
    "lp__": ("lp", None),
    "accept_stat__": ("acceptance_rate", None),
    "stepsize__": ("step_size", None),
    "int_time__": ("integration_time", None),
    "treedepth__": ("tree_depth", np.int64),
    "n_leapfrog__": ("n_steps", np.int64),
    "divergent__": ("diverging", bool),
    "energy__": ("energy", None),
    "log_p__": ("log_p", None),
    "log_g__": ("log_g", None),
    "log_q__": ("log_q", None),
    "lp_approx__": ("lp_approx", None),
    "path__": ("path", np.int64),
}


def _names(value):
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _legacy_name(name):
    base, *indices = name.split(".")
    return base + ("[" + ",".join(indices) + "]" if indices else "")


def _dot_name(name):
    return name.replace("[", ".").replace(",", ".").replace("]", "")


@dataclass(frozen=True)
class _Variable:
    dims: tuple[int, ...]
    columns: tuple[int, ...]  # ordered by NumPy Fortran indexes
    strides: tuple[int, ...] | None  # in units of scalar columns

    def view(self, draws):
        if not self.columns:
            result = np.empty((*draws.shape[:2], *self.dims), dtype=draws.dtype)
            result.setflags(write=False)
            return result
        if not self.dims:
            return draws[:, :, self.columns[0]]
        if self.strides is not None:
            # Layout was fully validated against the actual Stan index names.
            # The anchor keeps the original array alive, including for slices.
            anchor = draws[:, :, self.columns[0]]
            return np.lib.stride_tricks.as_strided(
                anchor,
                shape=(*draws.shape[:2], *self.dims),
                strides=(*anchor.strides, *(s * draws.strides[2] for s in self.strides)),
                writeable=False,
            )
        values = draws[:, :, self.columns]
        result = values.reshape((*draws.shape[:2], *self.dims), order="F")
        result.setflags(write=False)
        return result


class _Layout:
    def __init__(self, names, dims, flat, diagnostics):
        self.flat = tuple(flat)
        self.diagnostics = tuple(diagnostics)
        self.columns = self.diagnostics + self.flat
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Duplicate scalar column names")
        if len(names) != len(dims) or len(set(names)) != len(names):
            raise ValueError("Invalid Stan parameter metadata")
        self.variables = {}
        indexed = {name: {} for name in names}
        for column, full in enumerate(self.flat, start=len(diagnostics)):
            name, *indices = full.split(".")
            if name not in indexed or any(not part.isdecimal() for part in indices):
                raise NotImplementedError(f"Unsupported complex/tuple output variable: {full}")
            index = tuple(int(i) - 1 for i in indices)
            if index in indexed[name]:
                raise ValueError(f"Duplicate Stan output index: {full}")
            indexed[name][index] = column
        for name, shape in zip(names, dims, strict=True):
            shape = tuple(shape)
            mapping = indexed[name]
            count = math.prod(shape)
            if count != len(mapping) or any(
                len(idx) != len(shape)
                or any(i < 0 or i >= d for i, d in zip(idx, shape, strict=True))
                for idx in mapping
            ):
                raise NotImplementedError(f"Unsupported/nonrectangular output variable: {name}")
            if count == 0:
                self.variables[name] = _Variable(shape, (), None)
                continue
            if not shape:
                self.variables[name] = _Variable(shape, (mapping[()],), ())
                continue
            # Stan's array vs matrix flattening has differed by type/version;
            # derive the mapping from the names, never assume all arrays are F-order.
            offsets = [0] * count
            for idx, col in mapping.items():
                pos = 0
                multiplier = 1
                for i, size in zip(idx, shape, strict=True):
                    pos += i * multiplier
                    multiplier *= size
                offsets[pos] = col
            zero = (0,) * len(shape)
            start = mapping[zero]
            strides = []
            for axis, length in enumerate(shape):
                index = list(zero)
                index[axis] = 1 if length > 1 else 0
                strides.append(mapping[tuple(index)] - start)
            affine = all(
                start + sum(i * step for i, step in zip(idx, strides, strict=True)) == col
                for idx, col in mapping.items()
            )
            self.variables[name] = _Variable(
                shape, tuple(offsets), tuple(strides) if affine else None
            )
        self.lookup = dict(zip(self.columns, range(len(self.columns)), strict=True))

    @classmethod
    def from_metadata(
        cls, text, diagnostics, *, parameters_only=False, save_transformed=True, save_generated=True
    ):
        names, dims, flat = [], [], []
        nparams = None
        blocks = {"T": set(), "G": set()}
        parameters_only = parameters_only or not (save_transformed or save_generated)
        for line in text.splitlines():
            kind, *items = line.split("\t")
            if kind == "P":
                nparams = int(items[0])
            elif kind == ("A" if parameters_only else "V"):
                names.append(items[0])
                dims.append(tuple(map(int, items[1:])))
            elif kind == ("B" if parameters_only else "C"):
                flat.append(items[0])
            elif kind in blocks:
                blocks[kind].add(items[0])
            elif kind not in {"A", "B", "U", "V", "C"}:
                raise ValueError(f"Unknown model metadata record: {kind}")
        if nparams is None:
            raise ValueError("Stan metadata has no unconstrained parameter count")
        if not parameters_only and not (save_transformed and save_generated):
            allowed = blocks["T" if save_transformed else "G"]
            keep = [(name, dim) for name, dim in zip(names, dims, strict=True) if name in allowed]
            names, dims = [item[0] for item in keep], [item[1] for item in keep]
            flat = [name for name in flat if name.split(".")[0] in allowed]
        return cls(names, dims, flat, diagnostics), nparams

    def select(self, names):
        """Keep complete variables in native column order and all diagnostics."""
        requested = set(_names(names))
        if not requested <= self.variables.keys():
            raise ValueError(f"Unknown output variables: {requested - self.variables.keys()}")
        keep = [name for name in self.variables if name in requested]
        flat = [col for col in self.flat if col.split(".")[0] in requested]
        layout = _Layout(keep, [self.variables[n].dims for n in keep], flat, self.diagnostics)
        return layout, tuple(self.lookup[n] for n in layout.columns)

    def variable(self, name, draws):
        if name in self.variables:
            return self.variables[name].view(draws)
        name = _dot_name(name)
        try:
            return draws[:, :, self.lookup[name]]
        except KeyError:
            raise KeyError(f"Unknown Stan variable: {name}") from None


class _LegacyHolder(dict):
    """View-only shim for ArviZ 0.x's PyStan2 converter."""

    def __init__(self, fit, chain):
        raw = fit._draws
        names = fit._layout.lookup
        self.chains = OrderedDict(
            (_legacy_name(n), raw[:, chain, names[n]]) for n in fit._legacy_cols
        )
        sampler_names = [n for n in fit._layout.diagnostics if n != "lp__"]
        super().__init__(
            sampler_param_names=sampler_names,
            sampler_params=[raw[:, chain, names[n]] for n in sampler_names],
        )
        self.args = {"seed": fit.seed, "chain_id": fit.chain_ids[chain], "init": "unknown"}
        # Do not fabricate constrained initial values or inverse metrics.
        self.inits = None
        self.adaptation_info = fit._adaptation[chain]


class StanFit(Result):
    """In-memory sampling result; raw storage is (draw, chain, scalar column).

    Accessors return read-only views when possible. A chain concatenation with
    discarded warmup, advanced indexing, dtype conversions or permutations can copy.
    """

    _primary_group = "posterior"

    def __init__(
        self,
        draws,
        layout,
        *,
        warmup=0,
        seed=1,
        chain_ids=None,
        data=None,
        model_code="",
        model_name="anon_model",
        pars=None,
        messages=None,
        adaptation=None,
        method="sample",
        _allow_column_stride=False,
    ):
        draws = np.asarray(draws)
        if (
            draws.ndim != 3
            or draws.dtype != np.float64
            or not (
                draws.flags.f_contiguous
                or (
                    _allow_column_stride
                    and draws.shape[1] == 1
                    and draws.strides[0] == 8
                    and draws.strides[2] >= draws.shape[0] * 8
                )
            )
            or draws.shape[2] != len(layout.columns)
        ):
            raise ValueError("Expected a Fortran-order float64 (draw, chain, column) buffer")
        if not 0 <= warmup < draws.shape[0] or draws.shape[1] < 1:
            raise ValueError("Invalid saved warmup or chain count")
        draws.setflags(write=False)
        self._draws = draws
        self._layout = layout
        self.method = method
        self._warmup = warmup
        self.seed = seed
        self.chain_ids = tuple(range(1, draws.shape[1] + 1) if chain_ids is None else chain_ids)
        if len(self.chain_ids) != draws.shape[1]:
            raise ValueError("Invalid chain IDs")
        self.data = {} if data is None else data
        self.model_code = model_code
        self.model_name = model_name
        self.messages = tuple(messages or [""] * self.chains)
        self._adaptation = tuple(adaptation or [""] * self.chains)
        self.mode = 0  # legacy ArviZ expects this attribute
        self.model_pars = list(layout.variables)
        self.par_dims = [list(v.dims) for v in layout.variables.values()]
        requested = _names(pars) if pars is not None else self.model_pars
        if any(name not in layout.variables and name != "lp__" for name in requested):
            raise ValueError("sampling(pars=...) accepts complete Stan variable names only")
        selected = set(requested)
        self._selected = tuple(n for n in self.model_pars if n in selected)
        self._legacy_lp = ("lp__",) if "lp__" in layout.lookup else ()
        self._legacy_cols = (
            tuple(n for n in layout.flat if n.split(".")[0] in selected) + self._legacy_lp
        )
        self.flatnames = [_legacy_name(n) for n in self._legacy_cols]

    @property
    def tuning(self):
        """Full-precision nominal NUTS tuning, or None for other methods."""
        return getattr(self, "_tuning", None)

    @property
    def inverse_metric(self):
        """Per-chain inverse mass matrices on the unconstrained scale."""
        return None if self.tuning is None else self.tuning.inverse_metric

    @property
    def step_size(self):
        """Per-chain nominal (unjittered) step sizes."""
        return None if self.tuning is None else self.tuning.step_size

    @property
    def last_position(self):
        """Last saved constrained parameter values, one mapping per chain.

        With thinning, this need not be the last internal transition state.
        Requires that every parameter was retained in the output.
        """
        names = getattr(self, "_parameter_names", None)
        if names is None or any(name not in self._layout.variables for name in names):
            raise ValueError("Fit does not retain every required parameter")
        return [
            {name: np.array(self.variable(name)[-1, c], copy=True) for name in names}
            for c in range(self.chains)
        ]

    def create_inits(self, seed=None, chains=4):
        """Select saved constrained draws for warm restarts, excluding warmup.

        Prefer distinct source chains if possible. Return independent copies
        containing only declared parameters, not transformed outputs.
        """
        from .model import _int, _seed

        names = self.parameter_names
        if names is None or any(name not in self._layout.variables for name in names):
            raise ValueError("Fit does not retain every required parameter")
        if self.method in {"fixed_param", "generate_quantities"}:
            raise ValueError(
                "Simulation and generated-quantity results are not initialization sources"
            )
        count = _int(chains, "chains", 1)
        rng = np.random.default_rng(_seed(seed))
        selected = rng.permutation(self.chains)[:count]
        if count > self.chains:
            selected = np.concatenate(
                (selected, rng.integers(self.chains, size=count - self.chains))
            )
        draws = rng.integers(self.num_draws_sampling, size=count)
        arrays = {name: self.variable(name) for name in names}
        return [
            {name: np.array(values[d, c], copy=True) for name, values in arrays.items()}
            for d, c in zip(draws, selected, strict=True)
        ]

    @property
    def initialization_info(self):
        """Approximate initialization diagnostics, or None for ordinary NUTS."""
        return getattr(self, "_initialization_info", None)

    @property
    def draw_timing(self):
        """Per-chain posterior completion timestamps, or None unless requested."""
        return getattr(self, "_draw_timing", None)

    @property
    def sampling_profile(self):
        """Native per-chain timing report, or None unless profiling was enabled."""
        return getattr(self, "_sampling_profile", None)

    @property
    def chains(self):
        return self._draws.shape[1]

    @property
    def num_draws_sampling(self):
        return self._draws.shape[0] - self._warmup

    @property
    def num_draws_warmup(self):
        return self._warmup

    @property
    def column_names(self):
        return self._layout.columns

    def _slice(self, inc_warmup=False):
        return self._draws if inc_warmup else self._draws[self._warmup :]

    def draws(self, *, inc_warmup=False, concat_chains=False):
        """CmdStanPy-style array including method and model columns."""
        arr = self._slice(inc_warmup)
        if concat_chains:
            arr = arr.reshape((-1, arr.shape[2]), order="F")
            arr.setflags(write=False)
        return arr

    def variable(self, name, *, inc_warmup=False, copy=False):
        """Return a structured (draw, chain, ...) array in sampling order.

        Contiguous/affine Stan layouts share the original buffer; non-affine
        layouts require a gather. Use copy=True for a writable independent array.
        """
        arr = self._layout.variable(name, self._slice(inc_warmup))
        return arr.copy() if copy else arr

    def stan_variable(self, var, *, inc_warmup=False):
        """Structured variable with leading axis (chain1 draws, chain2 draws, ...)."""
        arr = self._layout.variable(var, self._slice(inc_warmup))
        result = arr.reshape((arr.shape[0] * arr.shape[1], *arr.shape[2:]), order="F")
        result.setflags(write=False)
        return result

    def stan_variables(self, *, inc_warmup=False):
        return {name: self.stan_variable(name, inc_warmup=inc_warmup) for name in self._selected}

    def method_variables(self, *, inc_warmup=False):
        arr = self._slice(inc_warmup)
        return {name: arr[:, :, i] for i, name in enumerate(self._layout.diagnostics)}

    def draws_pd(self, vars=None, *, inc_warmup=False):
        import pandas as pd

        raw = self._slice(inc_warmup)
        names = self.column_names
        if vars is not None:
            wanted = set(_names(vars))
            valid = set(names) | set(self._layout.variables)
            if not wanted <= valid:
                raise KeyError(f"Unknown variables: {wanted - valid}")
            indices = [i for i, n in enumerate(names) if n in wanted or n.split(".")[0] in wanted]
            names = tuple(names[i] for i in indices)
            raw = raw[:, :, indices]
        raw = raw.reshape((raw.shape[0] * raw.shape[1], raw.shape[2]), order="F")
        return pd.DataFrame(raw, columns=[_legacy_name(n) for n in names], copy=False)

    def draws_xr(self, vars=None, *, inc_warmup=False, coords=None, dims=None):
        """Legacy labeled chain/draw layout, including for approximate draws."""
        from ._result_xarray import _dataset, _labels

        raw = self._slice(inc_warmup)
        variables = self._selected if vars is None else _names(vars)
        coords, dims = _labels(self, coords, dims)
        return _dataset(
            {name: self._layout.variable(name, raw).swapaxes(0, 1) for name in variables},
            coords,
            dims,
            {"chain": np.asarray(self.chain_ids), "draw": np.arange(raw.shape[0])},
        )

    def to_numpy(self, *, inc_warmup=False, concat_chains=False, copy=False):
        """Return flat scalar columns in native draw/chain order."""
        raw = self.draws(inc_warmup=inc_warmup, concat_chains=concat_chains)
        return raw.copy(order="F") if copy else raw

    def to_pandas(self, vars=None, *, inc_warmup=False):
        """Return a chain-major tabular representation."""
        return self.draws_pd(vars, inc_warmup=inc_warmup)

    @property
    def diagnostics(self):
        """Return the retained native diagnostic columns."""
        return self.method_variables()

    @property
    def posterior(self):
        """Labeled posterior draws; not applicable to other output groups."""
        if self._primary_group != "posterior":
            raise AttributeError(f"{type(self).__name__} does not represent posterior draws")
        return self.to_xarray()

    @cached_property
    def _permutations(self):
        # Identical permutation across all variables in a chain, preserving joint draws.
        rng = np.random.default_rng(self.seed)
        return [rng.permutation(self.num_draws_sampling) for _ in range(self.chains)]

    def extract(self, pars=None, permuted=None, inc_warmup=False, dtypes=None):
        """Preserve chain and draw order by default; opt in to legacy permutation."""
        if permuted is None:
            permuted = getattr(self, "_legacy_defaults", False)
        if permuted and inc_warmup:
            warnings.warn("inc_warmup is ignored for permuted extraction", stacklevel=2)
            inc_warmup = False
        raw = self._slice(inc_warmup)
        if not permuted and pars is None:
            # Legacy order is model columns followed by lp__, not CmdStan order.
            result = raw[:, :, [self._layout.lookup[n] for n in self._legacy_cols]]
            return np.asfortranarray(result)
        chosen = (*self._selected, *self._legacy_lp) if pars is None else _names(pars)
        result = OrderedDict()
        for name in chosen:
            if name in result:
                continue
            arr = self._layout.variable(name, raw)
            if permuted:
                arr = np.concatenate(
                    [arr[p, chain, ...] for chain, p in enumerate(self._permutations)]
                )
            if dtypes and name in dtypes:
                arr = arr.astype(dtypes[name], copy=False)
            result[name] = arr
        return result

    def __getitem__(self, key):
        if getattr(self, "_legacy_defaults", False):
            arr = self.variable(key)
            return np.concatenate(
                [arr[p, chain, ...] for chain, p in enumerate(self._permutations)]
            )
        return self.variable(key)

    def get_inits(self):
        """Accepted constrained initialization, one independent mapping per chain."""
        from copy import deepcopy

        if not hasattr(self, "_initial_positions"):
            raise ValueError("Accepted initial positions were not retained")
        return deepcopy(self._initial_positions)

    @property
    def initial_unconstrained(self):
        """Actual accepted initial unconstrained vector for each chain, or None."""
        values = getattr(self, "_initial_unconstrained", None)
        if values is None:
            return None
        result = values.view()
        result.setflags(write=False)
        return result

    def get_posterior_mean(self):
        """Per-chain means in flatnames order (including lp__ when present)."""
        if getattr(self, "is_raw_proposals", False):
            raise ValueError("Raw Pathfinder proposals do not define a posterior mean")
        columns = [self._layout.lookup[name] for name in self._legacy_cols]
        return self.draws()[:, :, columns].mean(axis=0).T

    def summary(self, pars=None, probs=None, *, diagnostics="auto"):
        """Legacy-shaped summary with optional ArviZ(-stats) MCMC diagnostics."""
        from ._summary import summarize

        return summarize(self, pars, probs, diagnostics=diagnostics)

    def stansummary(self, pars=None, probs=None, digits_summary=2, *, diagnostics="auto"):
        from ._summary import summary_string

        return summary_string(self, pars, probs, digits_summary, diagnostics=diagnostics)

    def to_dataframe(
        self,
        pars=None,
        permuted=False,
        dtypes=None,
        inc_warmup=False,
        diagnostics=True,
        header=True,
        *,
        legacy_header=None,
    ):
        """Legacy tabular export with bracket names and chain/draw identifiers."""
        import pandas as pd

        from ._summary import _columns

        if permuted:
            names = _columns(self, pars)
            columns = {
                _legacy_name(name): self.extract(name, permuted=True)[name] for name in names
            }
            frame = pd.DataFrame(columns, index=range(self.num_draws_sampling * self.chains))
        else:
            names = list(self._legacy_cols) if pars is None else _columns(self, pars)
            raw = self._slice(inc_warmup)
            if inc_warmup:
                warmup = self._warmup
            else:
                warmup = 0
            n, chains = raw.shape[:2]
            legacy = (
                getattr(self, "_legacy_defaults", False) if legacy_header is None else legacy_header
            )
            base = 0 if legacy else 1
            ids = np.arange(chains) if legacy else self.chain_ids
            frame = pd.DataFrame(
                {
                    "chain": np.repeat(ids, n),
                    "draw": np.tile(np.arange(base - warmup, n + base - warmup), chains),
                    "warmup": np.tile(np.arange(n) < warmup, chains).astype(np.int64),
                }
                if header
                else {},
                index=range(n * chains),
            )
            if diagnostics:
                names += [name for name in self._layout.diagnostics if name not in names]
            for name in names:
                label = _legacy_name(name)
                if label in frame.columns:
                    raise ValueError(
                        f"Variable conflicts with a reserved dataframe column: {label}"
                    )
                values = raw[:, :, self._layout.lookup[name]].ravel(order="F")
                if legacy and name in {"divergent__", "treedepth__", "n_leapfrog__"}:
                    if np.isfinite(values).all():
                        values = values.astype(np.int64)
                frame[label] = values
        if dtypes:
            for name, dtype in dtypes.items():
                for column in frame.columns:
                    if column == name or column.startswith(name + "["):
                        frame[column] = frame[column].astype(dtype)
        return frame

    def plot(self, pars=None, **kwargs):
        """Optional trace plotting; inference itself does not depend on ArviZ."""
        import arviz as az

        if not hasattr(az, "plot_trace"):
            raise RuntimeError("The installed ArviZ does not provide plot_trace")
        if self.method != "sample":
            raise ValueError(
                "Trace plots require MCMC chains; use distribution plots for other methods"
            )
        data = self.to_arviz(save_warmup=False)
        return az.plot_trace(data, var_names=_names(pars) if pars is not None else None, **kwargs)

    traceplot = plot

    def _attach_library(self, library):
        self._native_library = library
        return self

    @cached_property
    def _bound(self):
        from ._density import BoundModel
        from .model import _encode

        if not hasattr(self, "_native_library"):
            raise RuntimeError(
                "Density operations require a live compiled model; use model.bind(fit.data)"
            )
        from .model import _seed

        return BoundModel(
            self._native_library.bind(_encode(self.data), _seed(self.seed)),
            owner=getattr(self, "_native_owner", None),
        )

    def log_prob(self, upar, adjust_transform=True, gradient=False):
        """Legacy unnormalized log density; gradient flag retains scalar return."""
        return self._bound.log_prob(np.asarray(upar).ravel(), jacobian=adjust_transform)

    def grad_log_prob(self, upar, adjust_transform=True):
        return self._bound.log_density_gradient(
            np.asarray(upar).ravel(), jacobian=adjust_transform
        )[1]

    def unconstrain_pars(self, par):
        return self._bound.unconstrain_params(par)

    def constrain_pars(self, upar):
        return self._bound._native.constrain(upar, self.seed, 1, False, False)

    def num_pars_unconstrained(self):
        return self._bound.num_params

    def get_sampler_params(self, inc_warmup=True):
        stats = self.method_variables(inc_warmup=inc_warmup)
        return [
            OrderedDict((n, a[:, c]) for n, a in stats.items() if n != "lp__")
            for c in range(self.chains)
        ]

    def check_hmc_diagnostics(self, *args, **kwargs):
        """Run available post-warmup HMC checks."""
        from .diagnostics import check_hmc_diagnostics

        return check_hmc_diagnostics(self, *args, **kwargs)

    def get_logposterior(self, inc_warmup=True):
        stats = self.method_variables(inc_warmup=inc_warmup)
        key = "log_p__" if self.method.startswith("advi_") or self.method == "laplace" else "lp__"
        if key not in stats:
            raise ValueError(f"{self.method} has no log posterior column")
        arr = stats[key]
        return [arr[:, c] for c in range(self.chains)]

    def get_stancode(self):
        return self.model_code

    def get_seed(self):
        return self.seed

    def get_adaptation_info(self):
        return list(self._adaptation)

    @cached_property
    def sim(self):
        """Lazy legacy compatibility structure; scalar arrays share memory."""
        return {
            "samples": [_LegacyHolder(self, c) for c in range(self.chains)],
            "pars_oi": [*self._selected, *self._legacy_lp],
            "dims_oi": [list(self._layout.variables[n].dims) for n in self._selected]
            + [[] for _ in self._legacy_lp],
            "fnames_oi": self.flatnames,
            "n_flatnames": len(self.flatnames),
            "n_save": [self._draws.shape[0]] * self.chains,
            "warmup2": [self._warmup] * self.chains,
            "chains": self.chains,
            "permutation": self._permutations,
        }

    def _groups(
        self,
        *,
        posterior_predictive=None,
        predictions=None,
        log_likelihood=None,
        observed_data=None,
        constant_data=None,
        predictions_constant_data=None,
        save_warmup=False,
        dtypes=None,
    ):
        """Return nested dict following current ArviZ chain/draw conventions."""
        predictive = _names(posterior_predictive)
        predicted = _names(predictions)
        if log_likelihood is True or log_likelihood is None:
            ll = {"log_lik": "log_lik"} if "log_lik" in self._layout.variables else {}
        elif log_likelihood is False:
            ll = {}
        elif isinstance(log_likelihood, dict):
            ll = log_likelihood
        else:
            ll = {n: n for n in _names(log_likelihood)}
        reserved = set(predictive) | set(predicted) | set(ll.values())
        if len(reserved) != len(set(predictive)) + len(set(predicted)) + len(set(ll.values())):
            raise ValueError("A variable cannot be assigned to multiple inference groups")

        def group(raw, mapping):
            result = {}
            for key, name in mapping.items():
                arr = self._layout.variable(name, raw).swapaxes(0, 1)
                dtype = (dtypes or {}).get(key, (dtypes or {}).get(name))
                result[key] = arr if dtype is None else arr.astype(dtype, copy=False)
            return result

        def sample_groups(raw):
            posterior = group(raw, {n: n for n in self._selected if n not in reserved})
            stats = {}
            for i, name in enumerate(self._layout.diagnostics):
                if name == "lp__" and self.method.startswith("advi_"):
                    continue  # ADVI writes a historical zero placeholder.
                key, dtype = _STATS[name]
                arr = raw[:, :, i].T
                stats[key] = arr if dtype is None else arr.astype(dtype, copy=False)
            max_depth = self.metadata["settings"].get("max_depth")
            if "tree_depth" in stats and max_depth is not None:
                stats["reached_max_treedepth"] = stats["tree_depth"] >= max_depth
            return {
                k: v
                for k, v in {
                    "posterior": posterior,
                    "sample_stats": stats,
                    "posterior_predictive": group(raw, {n: n for n in predictive}),
                    "predictions": group(raw, {n: n for n in predicted}),
                    "log_likelihood": group(raw, ll),
                }.items()
                if v
            }

        groups = sample_groups(self._slice())
        if save_warmup and self._warmup:
            groups.update(
                {"warmup_" + k: v for k, v in sample_groups(self._draws[: self._warmup]).items()}
            )
        for name, keys in (
            ("observed_data", observed_data),
            ("constant_data", constant_data),
            ("predictions_constant_data", predictions_constant_data),
        ):
            if keys is not None:
                values = {
                    key: np.asarray(self.data[key], dtype=(dtypes or {}).get(key))
                    for key in _names(keys)
                }
                if values:
                    groups[name] = values
        return groups

    def to_datatree(self, *, coords=None, dims=None, save_warmup=True, **kwargs):
        """Build an ArviZ-style xarray DataTree, without importing ArviZ."""
        from ._result_xarray import draw_tree

        return draw_tree(self, coords=coords, dims=dims, save_warmup=save_warmup, **kwargs)

    def to_inference_data(self, *, coords=None, dims=None, save_warmup=False, **kwargs):
        """Compatibility spelling: InferenceData on 0.x, DataTree on 1.x."""
        return self.to_arviz(coords=coords, dims=dims, save_warmup=save_warmup, **kwargs)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("sim", None)
        state.pop("_permutations", None)
        state.pop("_native_library", None)
        state.pop("_native_owner", None)
        state.pop("_bound", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._draws.setflags(write=False)

    def __repr__(self):
        return (
            f"{type(self).__name__}(model={self.model_name!r}, chains={self.chains}, "
            f"draws={self.num_draws_sampling}, saved_warmup={self._warmup}, "
            f"variables={len(self._selected)})"
        )


class StanOptimization(Result):
    """One optimized point, not posterior samples."""

    method = "optimize"
    _primary_group = "optimum"
    _history_group = "optimization_history"

    @property
    def history_columns(self):
        """Scalar native optimizer output columns, including lp__ and converged__."""
        return self.column_names

    def __init__(
        self,
        output,
        layout,
        parameter_layout,
        *,
        jacobian,
        algorithm,
        seed,
        data,
        messages,
        model_name="anon_model",
        model_code="",
    ):
        output = np.asarray(output)
        if output.dtype != np.float64 or output.shape != (1, 1, len(layout.columns)):
            raise ValueError("Invalid optimization output buffer")
        self.model_name = model_name
        self.model_code = model_code
        self._output = output
        self._output.setflags(write=False)
        self._layout = layout
        self._parameter_layout = parameter_layout
        self.jacobian = jacobian
        self.algorithm = algorithm
        self.seed = seed
        self.data = data
        self.messages = messages

    @property
    def column_names(self):
        return self._layout.columns

    @property
    def optimized_params_np(self):
        return self._output[0, 0, :]

    @property
    def optimized_params_dict(self):
        return OrderedDict(zip(self.column_names, self.optimized_params_np, strict=True))

    @property
    def lp(self):
        return float(self._output[0, 0, 0])

    @property
    def termination_code(self):
        value = self._output[0, 0, 1]
        return int(value) if np.isfinite(value) else None

    @property
    def converged(self):
        code = self.termination_code
        return None if code is None else code in {10, 20, 21, 30, 31}

    def stan_variable(self, name):
        return self._layout.variable(name, self._output)[0, 0]

    def stan_variables(self):
        return OrderedDict((n, self.stan_variable(n)) for n in self._layout.variables)

    def create_inits(self, seed=None, chains=None):
        """One constrained optimum, suitable for initialization of any chain."""
        if self.parameter_names is None:
            raise ValueError("The optimization result does not identify its parameter block")
        return OrderedDict(
            (n, np.array(self.stan_variable(n), copy=True))
            for n in self._parameter_layout.variables
        )

    def __getitem__(self, name):
        if name == "par" and name not in self._layout.variables:
            return self.stan_variables()
        if name == "value" and name not in self._layout.variables:
            return self.lp
        return self.stan_variable(name)

    def variable(self, name, *, copy=False):
        """Return a parameter estimate with no artificial sampling axes."""
        value = self.stan_variable(name)
        return np.array(value, copy=True) if copy else value

    def to_numpy(self, *, copy=False):
        """Return the flat point estimate and native diagnostic columns."""
        return self.optimized_params_np.copy() if copy else self.optimized_params_np

    def to_pandas(self):
        """Return a one-row table of scalar output columns."""
        import pandas as pd

        return pd.DataFrame([self.optimized_params_np], columns=self.column_names)

    @property
    def diagnostics(self):
        """Native termination status and objective."""
        return {
            "lp": self.lp,
            "termination_code": self.termination_code
            if self.termination_code is not None
            else np.nan,
            "converged": self.converged if self.converged is not None else np.nan,
        }

    def evaluate_history_gradients(self, model=None):
        """Re-evaluate accepted history points, not the internal line-search trace.

        Return an xarray Dataset on the unconstrained scale. This performs
        additional model evaluations; it does not reconstruct rejected steps
        or gradients previously used by the native optimizer.
        """
        import xarray as xr

        if self.history_array is None:
            raise ValueError("Run optimize(save_history=True) first")
        if model is not None:
            self.attach_model(model)
        bound = self.bound_model
        names = self.parameter_names
        if names is None:
            raise ValueError("The result does not identify its parameter block")
        raw = self.history_array[:, None, :]
        parameters = {name: self._layout.variable(name, raw)[:, 0] for name in names}
        theta = np.stack(
            [
                bound.unconstrain_params({n: v[i] for n, v in parameters.items()})
                for i in range(len(raw))
            ]
        )
        lp, grad = bound.log_density_gradient_batch(theta, jacobian=self.jacobian)
        return xr.Dataset(
            {
                "unconstrained": (("history_row", "unconstrained_parameter"), theta),
                "gradient": (("history_row", "unconstrained_parameter"), grad),
                "evaluated_lp": ("history_row", lp),
                "gradient_norm": ("history_row", np.linalg.norm(grad, axis=1)),
            },
            coords={
                "history_row": np.arange(len(raw)),
                "unconstrained_parameter": list(bound.unconstrained_param_names),
            },
            attrs={"source": "reevaluated_accepted_history_points", "jacobian": int(self.jacobian)},
        )

    @property
    def evaluation_history(self):
        """Actual BFGS/LBFGS/Newton evaluations, including rejected candidates."""
        from ._result_xarray import trace_dataset

        return trace_dataset(self) if self.trace_array is not None else None

    @property
    def optimum(self):
        """Labeled optimized point estimate."""
        return self.to_xarray()

    def to_datatree(self, *, coords=None, dims=None):
        """Return the optimum and separate optimization diagnostics."""
        from ._result_xarray import optimization_tree

        return optimization_tree(self, coords=coords, dims=dims)


class StanMCMC(StanFit):
    """NUTS draws, warmup, diagnostics and optional tuning."""

    @property
    def sample_stats(self):
        """Labeled sampling diagnostics."""
        return self.to_xarray(group="sample_stats")

    @property
    def warmup_posterior(self):
        """Labeled saved warmup, or None if not retained."""
        return self.to_xarray(group="warmup_posterior") if self._warmup else None


class StanFixedParam(StanFit):
    """Fixed-parameter simulation; not a Markov-chain posterior fit."""

    _primary_group = "fixed_param"

    @property
    def simulations(self):
        """Labeled fixed-parameter simulation output."""
        return self.to_xarray()


class StanVariational(StanFit):
    """Approximate ADVI draws and the reported variational center."""

    _history_group = "variational_history"

    @property
    def history_columns(self):
        """Native ADVI diagnostic columns in row order."""
        return ("iteration", "elapsed_seconds", "elbo")

    @property
    def state_history(self):
        """Native ADVI distribution states on the unconstrained scale."""
        from ._result_xarray import trace_dataset

        return trace_dataset(self) if self.trace_array is not None else None

    def _set_eta_history(self, values):
        raw = np.asarray(values)
        if raw.dtype != np.float64 or raw.ndim != 2 or raw.shape[1] != 4:
            raise ValueError("Invalid ADVI eta history buffer")
        if len(raw):
            if (
                not 3 <= len(raw) <= 7
                or raw[0, 0] != 0
                or raw[-1, 0] != 2
                or not np.all(raw[1:-1, 0] == 1)
                or not np.isin(raw[:, 3], [0, 1]).all()
                or not np.isfinite(raw[1:, 1]).all()
                or np.any(raw[1:, 1] <= 0)
                or raw[-1, 1] not in raw[1:-1, 1]
            ):
                raise ValueError("Invalid ADVI eta adaptation records")
        raw.setflags(write=False)
        self._eta_history = raw

    @property
    def eta_adaptation(self):
        """Initial ELBO, eta candidates and selected eta, or None if not retained."""
        from ._result_xarray import eta_dataset

        return eta_dataset(self) if hasattr(self, "_eta_history") else None

    def state_covariance(self, index=-1):
        """Reconstruct one covariance, without expanding all saved factors."""
        if self.trace_array is None:
            raise ValueError("No variational state history; use save_state=True")
        n = len(self._trace_names)
        scale = self.trace_array[index, 2 + n :]
        if self._trace_algorithm == 5:
            return np.diag(np.exp(2 * scale))
        factor = np.zeros((n, n), dtype=np.float64)
        factor[np.tril_indices(n)] = scale
        return factor @ factor.T


class StanLaplace(StanFit):
    """Draws from the Gaussian Laplace approximation."""

    _history_group = "laplace_diagnostics"

    @property
    def history_parameter_names(self):
        """Native unconstrained coordinate names for the captured derivatives."""
        return getattr(self, "_history_param_names", ())

    @property
    def _history_width(self):
        return (len(self.history_parameter_names) + 1) ** 2 if self.history_parameter_names else 0

    @property
    def history_columns(self):
        from ._history import laplace_columns

        return (
            laplace_columns(len(self.history_parameter_names))
            if self.history_parameter_names
            else ()
        )

    @property
    def laplace_diagnostics(self):
        """Mode, log density, gradient and Hessian computed by the native service."""
        return self.history


class StanPathfinder(StanFit):
    """Single-path draws, native multi-path PSIS, or raw multipath proposals."""

    _history_group = "pathfinder_history"

    @property
    def is_raw_proposals(self):
        """Whether these are unresampled proposals from multiple paths."""
        settings = getattr(self, "_inference_settings", {})
        return settings.get("num_paths", 1) > 1 and not settings.get("psis_resample", False)

    @property
    def _primary_group(self):
        return "pathfinder_proposals" if self.is_raw_proposals else "posterior"

    @property
    def draw_path_ids(self):
        """Path ID for every returned row (including PSIS duplicates)."""
        return self.method_variables()["path__"][:, 0].astype(np.int64)

    def history_for_path(self, path):
        """Return the captured history for one path, in its original order."""
        history = self.history
        if history is None:
            raise ValueError("No Pathfinder history was captured")
        if "path" not in history.coords:
            if path != 1:
                raise KeyError(path)
            return history
        indices = np.flatnonzero(history.path.values == path)
        if not len(indices):
            raise KeyError(path)
        return history.isel(record=indices)

    @property
    def approximation_history(self):
        """ELBO and optional native Taylor factor histories, separate from draws."""
        from ._result_xarray import trace_dataset

        return trace_dataset(self) if self.trace_array is not None else None

    def approximation_for_path(self, path):
        history = self.approximation_history
        if history is None:
            raise ValueError("No Pathfinder approximation history was captured")
        indices = np.flatnonzero(history.path.values == path)
        if not len(indices):
            raise KeyError(path)
        return history.isel(approximation=indices)

    def approximation_covariance(self, index=-1):
        """Reconstruct one proposal covariance from the native Taylor factors."""
        ds = self.approximation_history
        if ds is None or "L_approx" not in ds:
            raise ValueError("Use save_matrices=True to retain the native Taylor factors")
        record = ds.isel(approximation=index)
        if not np.isfinite(record["rank"].item()):
            raise ValueError("This record has no successful Taylor approximation")
        rank = int(record["rank"].item())
        L = record.L_approx.values[:rank, :rank]
        if record.full.item() == 1:
            return L.T @ L
        Q = record.Qk.values[:, :rank]
        transform = np.eye(len(self._trace_names)) + Q @ (L - np.eye(rank)) @ Q.T
        transform = np.sqrt(record.alpha.values)[:, None] * transform
        return transform @ transform.T

    @property
    def log_importance_ratio(self):
        """Per-row target minus path-specific proposal log density (not normalized weights)."""
        columns = self.method_variables()
        return (columns["lp__"] - columns["lp_approx__"])[:, 0]

    @property
    def history_parameter_names(self):
        return getattr(self, "_history_param_names", ())

    @property
    def history_columns(self):
        from ._history import pathfinder_columns

        return (
            pathfinder_columns(
                len(self.history_parameter_names), multi=getattr(self, "_history_multi", False)
            )
            if self.history_parameter_names
            else ()
        )


class StanGeneratedQuantities(StanFit):
    """Generated quantities associated with an existing result."""

    _primary_group = "generated_quantities"

    @property
    def generated_quantities(self):
        """Labeled generated output, in the source result's sample layout."""
        return self.to_xarray()
