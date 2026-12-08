"""Optional approximate initialization of ordinary Stan NUTS."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _regularized_covariance(matrix, floor, *, precision=False):
    """Regularize a covariance or inverse covariance and return covariance."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Initialization curvature must be finite")
    if matrix.ndim == 1:
        scale = max(float(np.max(np.abs(matrix))), 1.0)
        values = np.maximum(matrix, floor * scale)
        return 1.0 / values if precision else values
    values, vectors = np.linalg.eigh(0.5 * matrix + 0.5 * matrix.T)
    scale = max(float(np.max(np.abs(values))), 1.0)
    values = np.maximum(values, floor * scale)
    if precision:
        values = 1.0 / values
    result = (vectors * values) @ vectors.T
    return 0.5 * result + 0.5 * result.T


def _finite_position(bound, theta):
    if not np.isfinite(theta).all():
        return False
    try:
        lp, grad = bound.log_density_gradient(theta, jacobian=True)
        return bool(np.isfinite(lp) and np.isfinite(grad).all())
    except (ValueError, RuntimeError, OverflowError):
        return False


def prepare_initialization(
    model, data, *, seed, chains, metric, method, options, cancel_token=None
):
    """Construct constrained initial values and an optional inverse metric.

    Parameters
    ----------
    model : StanModel
        Compiled Stan model.
    data : mapping
        Data passed to NUTS.
    seed : int
        Sampling seed. Approximation and jitter use derived random streams.
    chains : int
        Number of chains.
    metric : str
        Stan metric type.
    method : {'hessian', 'pathfinder'}
        Optimization plus local curvature or single-path approximation.
    options : mapping or None
        Optional regularization, maximum dimension, Hessian method, jitter,
        and keyword arguments for the selected approximation service.

    Returns
    -------
    inits : list of dict
        One complete constrained parameter mapping per chain.
    inverse_metric : ndarray or None
        Initial inverse mass matrix on the unconstrained scale. Unit metric
        returns None. This is an approximation, not a posterior guarantee.
    info : dict
        Diagnostics describing the approximation.
    """
    from ._cancel import check_cancel
    from .model import _int, _real

    check_cancel(cancel_token)

    if options is not None and not isinstance(options, Mapping):
        raise TypeError("initialization_options must be a mapping")
    options = dict(options or {})
    floor = _real(options.pop("regularization", 1e-6), "regularization", strict=True, upper=1)
    max_dim = _int(options.pop("max_dimension", 256), "max_dimension", 1)
    service = options.pop("service_kwargs", {})
    if not isinstance(service, Mapping):
        raise TypeError("service_kwargs must be a mapping")
    service = dict(service)
    if {"data", "seed", "jacobian"} & service.keys():
        raise ValueError("Initialization controls data, seed and Jacobian adjustment")
    if cancel_token is not None:
        if "cancel_token" in service:
            raise ValueError("Specify the parent cancel_token only")
        service["cancel_token"] = cancel_token
    if method == "hessian":
        derivative = options.pop("hessian_method", "auto")
        if derivative not in {"auto", "autodiff", "numerical"}:
            raise ValueError("hessian_method must be auto, autodiff or numerical")
        jitter = _real(options.pop("jitter", 0.1), "jitter", strict=True)
    if options:
        raise ValueError(f"Unknown initialization options: {', '.join(options)}")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x484D43]))
    approx_seed = int(rng.integers(1, 2**31 - 1))
    bound = model.bind(data, seed=seed)
    dimension = bound.num_params
    if metric != "unit_e" and dimension > max_dim:
        raise ValueError(
            "Initialization curvature exceeds max_dimension; explicitly raise the limit"
        )
    info = {"method": method, "approximation_seed": approx_seed, "dimension": dimension}
    if method == "hessian":
        optimum = model.optimize(data, seed=approx_seed, jacobian=True, **service)
        check_cancel(cancel_token)
        if not optimum.converged:
            raise RuntimeError("Hessian initialization optimizer did not converge")
        center = bound.unconstrain_params(optimum.create_inits())
        if not _finite_position(bound, center):
            raise ValueError("Optimized position is not finite for the sampling model")
        if metric == "dense_e":
            _, _, hessian = bound.log_density_hessian(center, method=derivative, jacobian=True)
            inv_metric = _regularized_covariance(-hessian, floor, precision=True)
            transform = np.linalg.cholesky(inv_metric)
        elif metric == "diag_e":
            diagonal = bound.hessian_diagonal(center, method=derivative, jacobian=True)
            inv_metric = _regularized_covariance(-diagonal, floor, precision=True)
            transform = np.sqrt(inv_metric)
        else:
            inv_metric = None
            transform = np.ones(dimension)
        candidates = []
        reduced = 0
        for _ in range(chains):
            check_cancel(cancel_token)
            noise = rng.standard_normal(dimension)
            displacement = transform @ noise if transform.ndim == 2 else transform * noise
            for attempt in range(12):
                point = center + jitter * 0.5**attempt * displacement
                if _finite_position(bound, point):
                    reduced += int(attempt > 0)
                    candidates.append(point)
                    break
            else:
                raise RuntimeError("Could not find a finite jittered Hessian initialization")
        info.update(regularization=floor, reduced_jitter_chains=reduced, optimizer_lp=optimum.lp)
    elif method == "pathfinder":
        service.setdefault("num_draws", max(200, 4 * chains))
        approx = model.pathfinder(data, seed=approx_seed, **service)
        arrays = {name: approx.variable(name)[:, 0] for name in bound.param_names}
        points = []
        for row in range(approx.num_draws_sampling):
            check_cancel(cancel_token)
            try:
                theta = bound.unconstrain_params({name: a[row] for name, a in arrays.items()})
            except (ValueError, RuntimeError, OverflowError):
                continue
            if np.isfinite(theta).all():
                points.append(theta)
        valid = [point for point in points if _finite_position(bound, point)]
        if len(valid) < max(chains, 2):
            raise RuntimeError("Pathfinder produced too few finite positions for initialization")
        values = np.stack(valid)
        candidates = values[rng.choice(len(values), chains, replace=False)]
        if metric == "dense_e":
            centered = values - values.mean(axis=0)
            inv_metric = _regularized_covariance(centered.T @ centered / (len(values) - 1), floor)
        elif metric == "diag_e":
            inv_metric = _regularized_covariance(values.var(axis=0, ddof=1), floor)
        else:
            inv_metric = None
        info.update(
            regularization=floor, valid_draws=len(valid), total_draws=approx.num_draws_sampling
        )
    else:
        raise ValueError("initialization must be hessian or pathfinder")
    inits = [bound.constrain_params(point, seed=seed) for point in candidates]
    return inits, inv_metric, info
