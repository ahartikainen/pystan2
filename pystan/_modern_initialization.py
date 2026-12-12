"""Translate modern initialization choices for the explicit stateful engines."""

from collections.abc import Mapping
from numbers import Real

import numpy as np

from .model import _int, _real, _seed


def checkpoint_initialization(posterior, method, init, seed, options):
    """Resolve random/zero initialization once, before committing generation zero.

    Ordinary services use Stan's native initializer. Explicit engines take a
    complete position; random positions here use a separately seeded stream.
    Reopening a journal never runs this initializer again.
    """
    if method not in {"sample", "optimize", "variational", "pathfinder"}:
        raise ValueError("Checkpointable methods: sample, optimize, variational, pathfinder")
    from ._optimizer_state import _check_model

    _check_model(posterior.model.native_model)
    seed = _seed(seed)
    radius = _real(options.pop("init_radius", 2.0), "init_radius")
    ids = None
    if method == "sample":
        from ._sampler_collection import _ids

        raw_ids = options.get("chain_ids")
        if isinstance(raw_ids, (int, np.integer)):
            count = _int(options.get("chains", 4), "chains", 1, 1024)
            raw_ids = tuple(range(int(raw_ids), int(raw_ids) + count))
            options["chain_ids"] = raw_ids
        ids = _ids(options.get("chains"), raw_ids)
    elif method == "pathfinder":
        count = _int(options.get("paths", 4), "paths", 1, 1024)
        if count > 1:
            raw_ids = options.get("path_ids")
            ids = tuple(
                _int(i, "path_id", 1, 2**32 - 1)
                for i in (range(1, count + 1) if raw_ids is None else raw_ids)
            )
            if len(ids) != count or len(set(ids)) != count:
                raise ValueError("Expected distinct path IDs, one per path")
    # Mapping values are complete constrained positions. A sequence of
    # mappings can supply independent positions for separate chains/paths.
    if (
        ids is not None
        and isinstance(init, (list, tuple))
        and init
        and all(isinstance(value, Mapping) for value in init)
    ):
        if len(init) != len(ids):
            raise ValueError("Supply one initial mapping per chain/path")
        return dict(initials=list(init), seed=seed)
    if isinstance(init, (bool, np.bool_)):
        raise TypeError("init must not be a bool")
    if callable(init):
        raise TypeError("Durable initialization requires explicit values, not a callback")
    if init is None or (isinstance(init, str) and init == "random"):
        init = radius
    elif isinstance(init, str) and init == "0":
        init = 0
    if isinstance(init, Real) and not isinstance(init, (bool, np.bool_)):
        radius = _real(init, "init")
        if radius == 0:
            return dict(initial=None, seed=seed)
        # Bind with the run's actual resolved seed (transformed data can use
        # RNG). This temporary binding is not shared with the inference engine.
        bound = posterior.model.native_model.bind(posterior.data, seed=seed)
        positions = []
        try:
            adjustment = options.get("jacobian_adjustment", False) if method == "optimize" else True
            for identifier in ids or (options.get("path_id", 1),):
                identifier = _int(identifier, "initialization ID", 1, 2**32 - 1)
                rng = np.random.default_rng(np.random.SeedSequence([seed, identifier, 0x50595354]))
                last_error = None
                for _ in range(100):
                    position = rng.uniform(-radius, radius, size=bound.num_params)
                    try:
                        lp, grad = bound.log_density_gradient(position, jacobian=adjustment)
                    except (ValueError, RuntimeError, FloatingPointError, OverflowError) as exc:
                        last_error = exc
                        continue
                    if np.isfinite(lp) and np.isfinite(grad).all():
                        positions.append(position)
                        break
                else:
                    raise ValueError(
                        "Cannot find a finite initial position; supply explicit init"
                    ) from last_error
        finally:
            bound.close()
        return (
            dict(initials=positions, seed=seed)
            if ids is not None
            else dict(initial=positions[0], seed=seed)
        )
    return dict(initial=init, seed=seed)
