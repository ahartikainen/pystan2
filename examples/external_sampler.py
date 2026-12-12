"""Minimal external Metropolis sampler consuming any scalar log-density callable."""

import numpy as np


def random_walk(log_density, initial, *, draws=1000, warmup=200, scale=0.5, seed=42):
    if draws < 1 or warmup < 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid run length or proposal scale")
    rng = np.random.default_rng(seed)
    q = np.array(initial, dtype=float, copy=True)
    if q.ndim != 1 or not np.isfinite(q).all():
        raise ValueError("Expected a finite unconstrained vector")
    lp = float(log_density(q))
    if not np.isfinite(lp):
        raise ValueError("Initial log density must be finite")
    out = np.empty((draws, q.size))
    accepted = np.empty(draws, dtype=bool)
    for i in range(warmup + draws):
        proposal = q + scale * rng.normal(size=q.shape)
        proposed_lp = float(log_density(proposal))
        accept = np.isfinite(proposed_lp) and -rng.exponential() < proposed_lp - lp
        if accept:
            q, lp = proposal, proposed_lp
        if i >= warmup:
            out[i - warmup] = q
            accepted[i - warmup] = accept
    return out, accepted


if __name__ == "__main__":
    import pystan

    model = pystan.compile_model("parameters { real x; } model { x ~ normal(0, 1); }")
    with model.bind({}) as posterior:
        positions, accepted = random_walk(posterior.log_density, [0.0], draws=2000)
        print(positions.mean(axis=0), accepted.mean())
