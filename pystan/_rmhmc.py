"""Experimental SoftAbs RMHMC with an implicit generalized leapfrog.

The exact implicit equations define a symmetric, symplectic map. Finite
fixed-point tolerances do not prove exact reversibility or volume preservation;
we reject failed solves and proposals that fail an explicit reverse check.
"""

import math
import operator
from dataclasses import dataclass

import numpy as np

from ._cancel import InferenceCancelled, check_cancel
from ._softabs import _alpha


class IntegrationError(RuntimeError):
    """A numerical trajectory failure; the sampler rejects the entire proposal."""

    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    value = operator.index(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _vector(value, shape=None):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 1 or (shape is not None and value.shape != shape):
        raise ValueError("Expected a vector of the unconstrained parameter dimension")
    if not np.isfinite(value).all():
        raise IntegrationError("nonfinite", "Nonfinite phase-space vector")
    return value


def _scaled_error(x, y, atol, rtol):
    # Scale before subtraction to avoid overflow for opposite, huge numbers.
    scale = np.maximum(1.0, np.maximum(np.abs(x), np.abs(y)))
    difference = np.abs(x / scale - y / scale)
    ratio = np.zeros_like(difference)
    # Exact equality also works when atol/scale underflows to zero.
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        np.divide(difference, atol / scale + rtol, out=ratio, where=difference != 0)
    return float(np.max(ratio, initial=0.0))


def _tolerances(atol, rtol):
    atol = _positive(atol, "atol")
    rtol = float(rtol)
    if not math.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative")
    return atol, rtol


@dataclass(frozen=True)
class LeapfrogInfo:
    """Fixed-point work and maximum scaled residual of the accepted roots."""

    momentum_iterations: int
    position_iterations: int
    residual: float


def _fixed_point(update, guess, *, atol, rtol, max_iterations, stage, cancel_token, counter):
    for i in range(1, max_iterations + 1):
        check_cancel(cancel_token)
        if counter is not None:
            counter[0] += 1
        next_value = _vector(update(guess), guess.shape)
        error = _scaled_error(next_value, guess, atol, rtol)
        if error <= 1:
            # Return the iterate AT WHICH the implicit residual was checked.
            # Returning next_value would accept an unverified root.
            return guess, i, error
        guess = next_value
    raise IntegrationError(stage, f"{stage} fixed-point solve exceeded {max_iterations} iterations")


def _evaluate(hamiltonian, q, p):
    energy, dq, dp = hamiltonian(q, p)
    if not np.isfinite(energy):
        raise IntegrationError("nonfinite", "Nonfinite Hamiltonian")
    return float(energy), _vector(dq, q.shape), _vector(dp, q.shape)


def _leapfrog(
    hamiltonian, q, p, eps, *, velocity, atol, rtol, max_iterations, cancel_token, counter=None
):
    half = eps / 2
    options = dict(
        atol=atol,
        rtol=rtol,
        max_iterations=max_iterations,
        cancel_token=cancel_token,
        counter=counter,
    )
    ph, ni, nr = _fixed_point(
        lambda ph: p - half * _evaluate(hamiltonian, q, ph)[1],
        p,
        stage="momentum",
        **options,
    )
    v0 = _vector(velocity(q, ph), q.shape)
    q1, qi, qr = _fixed_point(
        lambda q1: q + half * (v0 + _vector(velocity(q1, ph), q.shape)),
        _vector(q + eps * v0, q.shape),
        stage="position",
        **options,
    )
    check_cancel(cancel_token)
    p1 = _vector(ph - half * _evaluate(hamiltonian, q1, ph)[1], p.shape)
    return q1.copy(), p1, LeapfrogInfo(ni, qi, max(nr, qr))


def generalized_leapfrog(
    hamiltonian,
    position,
    momentum,
    step_size,
    *,
    velocity=None,
    atol=1e-10,
    rtol=1e-10,
    max_iterations=50,
    cancel_token=None,
):
    """One signed generalized leapfrog step for a nonseparable Hamiltonian.

    ``hamiltonian(q,p)`` returns (H, dH/dq, dH/dp). An optional ``velocity``
    returns just dH/dp. Both must be deterministic and must not mutate inputs.
    No input arrays are mutated. Raises IntegrationError on a failed solve.
    The fixed-point residual is checked componentwise; convergence is local,
    not guaranteed for arbitrary step sizes. Use negative step_size to test
    time reversal for a general (not necessarily momentum-even) Hamiltonian.
    """
    atol, rtol = _tolerances(atol, rtol)
    max_iterations = _integer(max_iterations, "max_iterations", 1)
    eps = float(step_size)
    if not math.isfinite(eps) or eps == 0:
        raise ValueError("step_size must be finite and nonzero")
    check_cancel(cancel_token)
    q = _vector(position).copy()
    p = _vector(momentum, q.shape).copy()
    if velocity is None:

        def velocity(q, p):
            return _evaluate(hamiltonian, q, p)[2]

    return _leapfrog(
        hamiltonian,
        q,
        p,
        eps,
        velocity=velocity,
        atol=atol,
        rtol=rtol,
        max_iterations=max_iterations,
        cancel_token=cancel_token,
    )


class _SoftAbsSystem:
    """One-chain cache for the repeated evaluations at the same position."""

    def __init__(self, bound, alpha):
        self.bound = bound
        self.alpha = alpha
        self.q = None

    @staticmethod
    def _call(callback, *args, **kwargs):
        try:
            return callback(*args, **kwargs)
        except InferenceCancelled:
            raise
        except (RuntimeError, ValueError, FloatingPointError, OverflowError) as exc:
            raise IntegrationError("model", str(exc)) from exc

    def at(self, q):
        if self.q is None or not np.array_equal(q, self.q):
            lp, grad, metric = self._call(self.bound.softabs_metric, q, alpha=self.alpha)
            if not np.isfinite(lp):
                raise IntegrationError("nonfinite", "Nonfinite log density")
            grad = _vector(grad, q.shape)
            self.lp, self.grad, self.metric = float(lp), grad, metric
            self.q = q.copy()
        return self.lp, self.grad, self.metric

    def velocity(self, q, p):
        return _vector(self.at(q)[2].solve(p), q.shape)

    def energy(self, q, p):
        lp, _, metric = self.at(q)
        result = -lp + 0.5 * (metric.logdet + p @ metric.solve(p))
        if not np.isfinite(result):
            raise IntegrationError("nonfinite", "Nonfinite Hamiltonian")
        return float(result)

    def __call__(self, q, p):
        lp, grad, metric = self.at(q)
        v = _vector(metric.solve(p), q.shape)
        energy = -lp + 0.5 * (metric.logdet + p @ v)
        if not np.isfinite(energy):
            raise IntegrationError("nonfinite", "Nonfinite Hamiltonian")
        dq = self._call(self.bound._softabs_force, q, grad, metric, v)
        return energy, dq, v


class _DualAveraging:
    """Bounded Stan-style log-step dual averaging; frozen after warmup."""

    def __init__(self, initial, target, low, high):
        self.target = target
        self.bounds = (math.log(low), math.log(high))
        self.mu = math.log(initial) + math.log(10.0)
        self.mean = math.log(initial)
        self.hbar = 0.0
        self.t = 0

    def update(self, acceptance):
        self.t += 1
        eta = 1 / (self.t + 10)
        self.hbar = (1 - eta) * self.hbar + eta * (self.target - acceptance)
        raw = self.mu - math.sqrt(self.t) * self.hbar / 0.05
        log_step = min(max(raw, self.bounds[0]), self.bounds[1])
        weight = self.t**-0.75
        self.mean = weight * log_step + (1 - weight) * self.mean
        return math.exp(log_step)

    @property
    def final(self):
        return math.exp(self.mean)


# Diagnostic types stay stable for empty warmup groups and xarray export.
_STATS = {
    "lp": np.float64,
    "energy": np.float64,
    "energy_error": np.float64,
    "acceptance_rate": np.float64,
    "accepted": bool,
    "diverging": bool,
    "step_size": np.float64,
    "n_steps": np.int64,
    "implicit_iterations": np.int64,
    "reverse_error": np.float64,
    "failure": "U24",
    "failure_message": "U256",
}


def _stats(chains, draws):
    return {name: np.empty((chains, draws), dtype=dtype) for name, dtype in _STATS.items()}


def _trajectory(system, q, p, step, n_steps, options, counter):
    for _ in range(n_steps):
        q, p, _ = _leapfrog(
            system, q, p, step, velocity=system.velocity, counter=counter, **options
        )
    return q, p


def _transition(
    system, q, rng, step, n_steps, options, reverse_atol, reverse_rtol, max_energy_error
):
    lp, _, metric = system.at(q)
    # Draw once regardless of numerical success; there are no retries at a
    # smaller step size, which would change the proposal mechanism.
    raw_momentum = metric.sample_momentum(rng)
    stats = dict(
        lp=lp,
        energy=np.nan,
        energy_error=np.nan,
        acceptance_rate=0.0,
        accepted=False,
        diverging=False,
        step_size=step,
        n_steps=n_steps,
        implicit_iterations=0,
        reverse_error=np.nan,
        failure="",
        failure_message="",
    )
    counter = [0]
    uniform = rng.random()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            p = _vector(raw_momentum, q.shape)
            initial = system.energy(q, p)
            stats["energy"] = initial
            proposal, momentum = _trajectory(system, q, p, step, n_steps, options, counter)
            final = system.energy(proposal, -momentum)
            delta = final - initial
            stats["energy_error"] = delta
            if not np.isfinite(delta) or abs(delta) > max_energy_error:
                raise IntegrationError("energy", "Excessive Hamiltonian error")
            try:
                reverse_q, reverse_p = _trajectory(
                    system, proposal, -momentum, step, n_steps, options, counter
                )
            except IntegrationError as exc:
                raise IntegrationError("reverse_solve", f"{exc.stage}: {exc}") from exc
            error = max(
                _scaled_error(q, reverse_q, reverse_atol, reverse_rtol),
                _scaled_error(-p, reverse_p, reverse_atol, reverse_rtol),
            )
            stats["reverse_error"] = error
            if not np.isfinite(error) or error > 1:
                raise IntegrationError("reverse", "Reverse trajectory did not recover phase space")
            probability = math.exp(min(0.0, -delta))
            stats["acceptance_rate"] = probability
            if uniform < probability:
                stats.update(accepted=True, lp=system.at(proposal)[0], energy=final)
                q = proposal
    except (IntegrationError, FloatingPointError) as exc:
        stage = exc.stage if isinstance(exc, IntegrationError) else "nonfinite"
        stats.update(diverging=True, failure=stage, failure_message=str(exc), acceptance_rate=0.0)
    stats["implicit_iterations"] = counter[0]
    return q, stats


def _constrain(bound, draws, cancel_token):
    result = {}
    for c, chain in enumerate(draws):
        for i, q in enumerate(chain):
            check_cancel(cancel_token)
            values = bound.constrain_params(q, seed=1, include_generated=False)
            for name, value in values.items():
                value = np.asarray(value)
                if name not in result:
                    result[name] = np.empty((*draws.shape[:2], *value.shape), dtype=value.dtype)
                result[name][c, i] = value
    return result


@dataclass(eq=False)
class RMHMCResult:
    """Separate experimental result type; all draw arrays use (chain, draw, ...)."""

    unconstrained: np.ndarray
    sample_stats: dict
    warmup_unconstrained: np.ndarray
    warmup_sample_stats: dict
    posterior: dict
    warmup_posterior: dict
    final_step_size: np.ndarray
    unconstrained_param_names: tuple
    seed: int
    alpha: float
    iter_warmup: int
    adapt_step_size: bool
    initial_unconstrained: np.ndarray
    settings: dict

    def __getitem__(self, name):
        return self.posterior[name]

    def variable(self, name):
        """Constrained posterior draws, with axes (chain, draw, ...)."""
        return self.posterior[name]

    def to_xarray(self, group=None, **kwargs):
        """Return the constrained posterior or another explicitly selected group."""
        return self.to_datatree(**kwargs)[
            group or ("posterior" if self.posterior else "unconstrained_posterior")
        ].to_dataset()

    def to_arviz(self, **kwargs):
        """Convert to the installed ArviZ generation."""
        from ._arviz import to_arviz

        return to_arviz(self, **kwargs)

    def to_datatree(self, *, coords=None, dims=None, save_warmup=True):
        """Export labeled posterior, unconstrained draws and sample statistics.

        The constrained posterior is absent if constrain=False was requested.
        Failure strings are included alongside standard numerical diagnostics.
        """
        import xarray as xr

        from ._result_xarray import _dataset

        groups = {}
        for prefix, q, stats, posterior in (
            ("", self.unconstrained, self.sample_stats, self.posterior),
            ("warmup_", self.warmup_unconstrained, self.warmup_sample_stats, self.warmup_posterior),
        ):
            if not q.shape[1] or (prefix and not save_warmup):
                continue
            labels = {"chain": np.arange(1, q.shape[0] + 1), "draw": np.arange(q.shape[1])}
            if posterior:
                groups[prefix + "posterior"] = _dataset(posterior, coords or {}, dims or {}, labels)
            groups[prefix + "unconstrained_posterior"] = xr.Dataset(
                {"position": (("chain", "draw", "unconstrained_parameter"), q)},
                coords={
                    **labels,
                    "unconstrained_parameter": np.asarray(
                        self.unconstrained_param_names, dtype=str
                    ),
                },
            )
            groups[prefix + "sample_stats"] = _dataset(stats, {}, {}, labels)
        groups["rmhmc_tuning"] = xr.Dataset(
            {
                "step_size": ("chain", self.final_step_size),
                "initial_position": (
                    ("chain", "unconstrained_parameter"),
                    self.initial_unconstrained,
                ),
            },
            coords={
                "chain": np.arange(1, len(self.final_step_size) + 1),
                "unconstrained_parameter": np.asarray(self.unconstrained_param_names, dtype=str),
            },
            attrs={
                "seed": str(self.seed),
                "alpha": self.alpha,
                "iter_warmup": self.iter_warmup,
                "adapt_step_size": int(self.adapt_step_size),
                "inference_method": "experimental_softabs_rmhmc",
                **self.settings,
            },
        )
        return xr.DataTree.from_dict(groups)


def sample_rmhmc(
    bound,
    *,
    initial_position=None,
    chains=4,
    iter_warmup=500,
    iter_sampling=500,
    step_size=0.05,
    n_steps=(3, 7),
    alpha=1.0,
    seed=None,
    adapt_step_size=True,
    target_accept=0.8,
    min_step_size=1e-5,
    max_step_size=1.0,
    solver_atol=1e-10,
    solver_rtol=1e-10,
    max_iterations=50,
    reverse_atol=1e-8,
    reverse_rtol=1e-8,
    max_energy_error=1000.0,
    save_warmup=False,
    constrain=True,
    cancel_token=None,
):
    """Sample using dense SoftAbs RMHMC and Metropolis correction.

    Requires a deterministic bound Stan model compiled with derivatives='third'.
    Always samples the unconstrained log density with its transform Jacobian.
    Initial positions are unconstrained: shape (D,) or (chains,D); default zero.
    ``n_steps`` is an integer or inclusive (min,max) independently sampled each
    transition. Chains are serial with independent NumPy SeedSequence streams.
    Warmup adapts only the step size, not alpha; no adaptation after warmup.
    Failed or non-reversible trajectories leave the position unchanged and are
    recorded as divergences. Finite-tolerance implicit solves remain experimental.
    """
    check_cancel(cancel_token)
    bound._require_third()
    d = bound.num_params
    chains = _integer(chains, "chains", 1)
    nw = _integer(iter_warmup, "iter_warmup", 0)
    ns = _integer(iter_sampling, "iter_sampling", 1)
    if isinstance(n_steps, (tuple, list)):
        if len(n_steps) != 2:
            raise ValueError("n_steps range must contain two endpoints")
        lo, hi = (_integer(v, "n_steps", 1) for v in n_steps)
        if lo > hi:
            raise ValueError("n_steps range must be ordered")
    else:
        lo = hi = _integer(n_steps, "n_steps", 1)
    if hi >= np.iinfo(np.int64).max:
        raise ValueError("n_steps is too large")
    alpha = _alpha(alpha)
    step_size = _positive(step_size, "step_size")
    low = _positive(min_step_size, "min_step_size")
    high = _positive(max_step_size, "max_step_size")
    if not low <= step_size <= high:
        raise ValueError("Require min_step_size <= step_size <= max_step_size")
    target_accept = float(target_accept)
    if not 0 < target_accept < 1:
        raise ValueError("target_accept must be between zero and one")
    max_energy_error = _positive(max_energy_error, "max_energy_error")
    atol, rtol = _tolerances(solver_atol, solver_rtol)
    reverse_atol, reverse_rtol = _tolerances(reverse_atol, reverse_rtol)
    options = dict(
        atol=atol,
        rtol=rtol,
        max_iterations=_integer(max_iterations, "max_iterations", 1),
        cancel_token=cancel_token,
    )
    if initial_position is None:
        initial_position = np.zeros(d)
    initial = np.asarray(initial_position, dtype=np.float64)
    if initial.shape == (d,):
        initial = np.broadcast_to(initial, (chains, d))
    if initial.shape != (chains, d) or not np.isfinite(initial).all():
        raise ValueError("initial_position must be finite, shape (D,) or (chains,D)")
    seed = None if seed is None else _integer(seed, "seed", 0)
    sequence = np.random.SeedSequence(seed)
    draws = np.empty((chains, ns, d))
    stats = _stats(chains, ns)
    warmup = np.empty((chains, nw if save_warmup else 0, d))
    wstats = _stats(chains, warmup.shape[1])
    final_steps = np.empty(chains)
    adapt = bool(adapt_step_size and nw)
    for c, chain_seed in enumerate(sequence.spawn(chains)):
        rng = np.random.default_rng(chain_seed)
        system = _SoftAbsSystem(bound, alpha)
        q = initial[c].copy()
        # Validate even the full third-order force at initialization. A broken
        # or unsupported model must fail rather than yield a chain of rejections.
        _evaluate(system, q, np.zeros(d))
        step = step_size
        averaging = _DualAveraging(step, target_accept, low, high)
        for i in range(nw + ns):
            check_cancel(cancel_token)
            if i == nw and adapt:
                step = averaging.final
            steps = lo if lo == hi else int(rng.integers(lo, hi + 1))
            q, diagnostic = _transition(
                system, q, rng, step, steps, options, reverse_atol, reverse_rtol, max_energy_error
            )
            if i < nw:
                if save_warmup:
                    warmup[c, i] = q
                    for name, value in diagnostic.items():
                        wstats[name][c, i] = value
                if adapt:
                    step = averaging.update(diagnostic["acceptance_rate"])
            else:
                draws[c, i - nw] = q
                for name, value in diagnostic.items():
                    stats[name][c, i - nw] = value
        final_steps[c] = step
    return RMHMCResult(
        draws,
        stats,
        warmup,
        wstats,
        _constrain(bound, draws, cancel_token) if constrain else {},
        _constrain(bound, warmup, cancel_token) if constrain else {},
        final_steps,
        bound.unconstrained_param_names,
        int(sequence.entropy),
        alpha,
        nw,
        adapt,
        initial.copy(),
        {
            "initial_step_size": step_size,
            "n_steps_min": lo,
            "n_steps_max": hi,
            "target_accept": target_accept,
            "min_step_size": low,
            "max_step_size": high,
            "solver_atol": atol,
            "solver_rtol": rtol,
            "max_iterations": options["max_iterations"],
            "reverse_atol": reverse_atol,
            "reverse_rtol": reverse_rtol,
            "max_energy_error": max_energy_error,
        },
    )
