"""Legacy-shaped summaries with optional, explicitly delegated diagnostics."""

import warnings
from collections import OrderedDict

import numpy as np

from .fit import _dot_name, _legacy_name, _names

_DEFAULT_PROBS = (0.025, 0.25, 0.5, 0.75, 0.975)


def _columns(fit, pars=None):
    """Expand complete variables in row-major index order, not storage order."""
    names = [*fit._selected, *fit._legacy_lp] if pars is None else _names(pars)
    columns = []
    for key in names:
        name = _dot_name(key)
        if name in fit._layout.variables:
            shape = fit._layout.variables[name].dims
            columns.extend(
                name + "".join(f".{i + 1}" for i in index) for index in np.ndindex(shape)
            )
        elif name in fit._layout.lookup:
            columns.append(name)
        else:
            raise KeyError(key)
    return list(dict.fromkeys(columns))


def _diagnostics(mode):
    if mode is False:
        return None
    if mode not in (True, "auto"):
        raise ValueError("diagnostics must be True, False or 'auto'")
    try:
        from arviz_stats.base import array_stats

        return array_stats
    except ImportError:
        try:
            import arviz as az

            if all(hasattr(az, name) for name in ("ess", "rhat", "mcse")):
                return az
        except ImportError:
            pass
    if mode is True:
        raise ImportError("Install arviz-stats or legacy ArviZ for MCMC diagnostics")
    warnings.warn(
        "No optional diagnostic backend; MCSE, ESS and Rhat are NaN", RuntimeWarning, stacklevel=3
    )
    return None


def summarize(fit, pars=None, probs=None, *, diagnostics="auto"):
    """Descriptive statistics over saved post-warmup rows, without permutation.

    Use a modern mean-ESS and rank-normalized split R-hat if the optional
    backend is available; these need not equal historical PyStan 2 estimates.
    No MCMC convergence statistics are computed for non-MCMC results.
    """
    if getattr(fit, "is_raw_proposals", False):
        raise ValueError(
            "Raw Pathfinder proposals are not posterior samples; inspect them with to_xarray()"
        )
    probs = np.asarray(_DEFAULT_PROBS if probs is None else probs, dtype=float)
    if probs.ndim != 1 or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("probs must be a one-dimensional sequence in [0, 1]")
    if diagnostics not in (True, False, "auto"):
        raise ValueError("diagnostics must be True, False or 'auto'")
    names = _columns(fit, pars)
    labels = [f"{100 * p:.12g}%" for p in probs]
    result = np.full((len(names), 5 + len(probs)), np.nan)
    chains = np.full((len(names), 2 + len(probs), fit.chains), np.nan)
    backend = _diagnostics(diagnostics) if fit.method == "sample" and names else None
    for i, name in enumerate(names):
        values = fit.variable(name)
        result[i, 0] = values.mean()
        chains[i, 0] = values.mean(axis=0)
        if values.size > 1:
            result[i, 2] = values.std(ddof=1)
        if len(values) > 1:
            chains[i, 1] = values.std(axis=0, ddof=1)
        result[i, 3 : 3 + len(probs)] = np.quantile(values, probs)
        chains[i, 2:] = np.quantile(values, probs, axis=0)
        if backend is not None and len(values) >= 4 and np.isfinite(values).all():
            # Both optional APIs accept a (chain, draw) NumPy array.
            result[i, 1] = backend.mcse(values.T, method="mean")
            result[i, -2] = backend.ess(values.T, method="mean")
            if fit.chains > 1:
                result[i, -1] = backend.rhat(values.T, method="rank")
    rows = [_legacy_name(n) for n in names]
    return OrderedDict(
        summary=result,
        summary_rownames=rows,
        summary_colnames=["mean", "se_mean", "sd", *labels, "n_eff", "Rhat"],
        c_summary=chains,
        c_summary_rownames=rows,
        c_summary_colnames=["mean", "sd", *labels],
        c_summary_chainnames=[f"chain:{i}" for i in fit.chain_ids],
    )


def summary_string(fit, pars=None, probs=None, digits_summary=2, *, diagnostics="auto"):
    from .model import _int

    digits = _int(digits_summary, "digits_summary", 1, 17)
    out = summarize(fit, pars, probs, diagnostics=diagnostics)
    rows = [
        [name, *(f"{x:.{digits}g}" for x in values)]
        for name, values in zip(out["summary_rownames"], out["summary"], strict=True)
    ]
    rows.insert(0, ["", *out["summary_colnames"]])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return f"{fit!r}\n" + "\n".join(
        "  ".join(v.rjust(w) for v, w in zip(row, widths, strict=True)) for row in rows
    )
