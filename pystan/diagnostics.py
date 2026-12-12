"""PyStan-style HMC checks; ESS and R-hat delegate to optional ArviZ Stats."""

import logging

import numpy as np

from ._summary import _columns, _diagnostics

logger = logging.getLogger("pystan")


def _mcmc(fit):
    fit = getattr(fit, "native_fit", fit)
    if getattr(fit, "method", None) != "sample":
        raise ValueError("HMC diagnostics require actual MCMC draws")
    return fit


def _stat(fit, name):
    fit = _mcmc(fit)
    try:
        return fit.method_variables()[name]
    except KeyError as exc:
        raise ValueError(f"Missing diagnostic {name}") from exc


def _count_check(fit, mask, label, verbose, per_chain):
    count = int(mask.sum())
    if count and verbose > 0:
        logger.warning("%d of %d saved transitions %s", count, mask.size, label)
        if per_chain:
            for chain, n in zip(fit.chain_ids, mask.sum(axis=0), strict=True):
                logger.warning("Chain %s: %d / %d", chain, n, len(mask))
    elif verbose > 2:
        logger.info("No saved transitions %s", label)
    return count == 0


def check_div(fit, verbose=True, per_chain=False):
    """Return False if any saved post-warmup transition diverged."""
    fit = _mcmc(fit)
    values = _stat(fit, "divergent__")
    return _count_check(fit, ~np.isfinite(values) | (values != 0), "diverged", verbose, per_chain)


def check_treedepth(fit, verbose=True, per_chain=False, *, max_treedepth=None):
    """Check against the recorded tree-depth limit, never an assumed default."""
    fit = _mcmc(fit)
    values = _stat(fit, "treedepth__")
    limit = fit.metadata["settings"].get("max_depth") if max_treedepth is None else max_treedepth
    if limit is None:
        raise ValueError("The maximum tree depth was not recorded")
    from .model import _int

    limit = _int(limit, "max_treedepth", 1, 30)
    return _count_check(
        fit,
        ~np.isfinite(values) | (values >= limit),
        f"reached tree depth {limit}",
        verbose,
        per_chain,
    )


def energy_bfmi(fit):
    """Per-chain energy BFMI over saved draws; undefined values are NaN."""
    energy = _stat(fit, "energy__")
    if len(energy) < 2:
        return np.full(energy.shape[1], np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = np.mean(np.diff(energy, axis=0) ** 2, axis=0) / np.var(energy, axis=0, ddof=1)
    return np.where(np.isfinite(ratio), ratio, np.nan)


def check_energy(fit, verbose=True, *, threshold=0.2):
    """Check finite E-BFMI against the legacy default threshold (0.2)."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive and finite")
    fit = _mcmc(fit)
    values = energy_bfmi(fit)
    good = np.isfinite(values) & (values >= threshold)
    if verbose > 0:
        for chain, value, ok in zip(fit.chain_ids, values, good, strict=True):
            if not ok:
                logger.warning(
                    "Chain %s: E-BFMI %g is below %g or undefined", chain, value, threshold
                )
    return bool(good.all())


def _parameter_check(fit, pars, verbose, statistic, threshold):
    fit = _mcmc(fit)
    names = _columns(fit, pars)
    if not names or fit.num_draws_sampling < 4 or (statistic == "Rhat" and fit.chains < 2):
        raise ValueError(f"Insufficient draws or chains for {statistic}")
    backend = _diagnostics(True)
    good = True
    for name in names:
        value = fit.variable(name).T
        if not np.isfinite(value).all():
            score = np.nan
        elif statistic == "Rhat":
            score = float(backend.rhat(value, method="rank"))
        else:
            score = float(backend.ess(value, method="bulk")) / value.size
        ok = np.isfinite(score) and (
            0.9 <= score <= threshold if statistic == "Rhat" else score >= threshold
        )
        if not ok:
            good = False
            if verbose > 1:
                logger.warning("%s: %s = %g", name, statistic, score)
    if not good and verbose > 0:
        logger.warning(
            "%s check failed (threshold %g or undefined statistic)", statistic, threshold
        )
    return good


def check_n_eff(fit, pars=None, verbose=True, *, min_ratio=0.001):
    """Legacy ESS-ratio check, using modern bulk ESS rather than old Cython."""
    if not np.isfinite(min_ratio) or min_ratio <= 0:
        raise ValueError("min_ratio must be positive and finite")
    return _parameter_check(fit, pars, verbose, "n_eff", min_ratio)


def check_rhat(fit, pars=None, verbose=True, *, max_rhat=1.1):
    """Legacy threshold applied to modern rank-normalized split R-hat."""
    if not np.isfinite(max_rhat) or max_rhat < 1:
        raise ValueError("max_rhat must be finite and at least one")
    return _parameter_check(fit, pars, verbose, "Rhat", max_rhat)


def check_hmc_diagnostics(fit, pars=None, verbose=True, per_chain=False, checks=None):
    """Run available checks; unavailable checks are omitted, not passed.

    This is a compatibility interface, not a certificate of convergence.
    Rank R-hat and bulk ESS require the optional analysis backend. Individual
    functions raise when required data or dependencies are missing.
    """
    fit = _mcmc(fit)
    functions = {
        "n_eff": lambda: check_n_eff(fit, pars, verbose),
        "Rhat": lambda: check_rhat(fit, pars, verbose),
        "divergence": lambda: check_div(fit, verbose, per_chain),
        "treedepth": lambda: check_treedepth(fit, verbose, per_chain),
        "energy": lambda: check_energy(fit, verbose),
    }
    if pars is not None:
        _columns(fit, pars)  # Invalid selections are caller errors, not skipped diagnostics.
    names = (
        list(functions)
        if checks is None
        else ([checks] if isinstance(checks, str) else list(checks))
    )
    names = ["Rhat" if name == "rhat" else name for name in names]
    if set(names) - functions.keys():
        raise TypeError(f"Unknown HMC checks: {set(names) - functions.keys()}")
    result = {}
    for name in dict.fromkeys(names):
        try:
            result[name] = bool(functions[name]())
        except (ValueError, ImportError) as exc:
            if verbose > 0:
                logger.warning("Skipping %s: %s", name, exc)
    return result


__all__ = [
    "check_div",
    "check_treedepth",
    "check_energy",
    "energy_bfmi",
    "check_n_eff",
    "check_rhat",
    "check_hmc_diagnostics",
]
