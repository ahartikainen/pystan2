"""Experimental SoftAbs RMHMC with an implicit generalized leapfrog.

The exact implicit equations define a symmetric, symplectic map. Finite
fixed-point tolerances do not prove exact reversibility or volume preservation;
we reject failed solves and proposals that fail an explicit reverse check.
"""

import math
import operator
import time
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from filelock import FileLock

from ._cancel import InferenceCancelled, check_cancel
from ._draw_timing import DrawTiming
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
        self.counts = None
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
            if self.counts is not None:
                self.counts["hessian_requests"] += 1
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
        if self.counts is not None:
            self.counts["force_requests"] += 1
            dq = self._call(self.bound._softabs_force, q, grad, metric, v, counts=self.counts)
        else:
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


def _constrain(bound, draws, cancel_token, include_transformed=False):
    result = {}
    for c, chain in enumerate(draws):
        for i, q in enumerate(chain):
            check_cancel(cancel_token)
            values = bound.constrain_params(
                q, seed=1, include_generated=False, include_transformed=include_transformed
            )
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
    transitions_completed: int = 0
    planned_transitions: int = 0
    initial_step_sizes: np.ndarray | None = None
    step_search_evaluations: np.ndarray | None = None
    draw_timing: DrawTiming | None = None
    evaluation_counts: dict | None = None

    @property
    def completed(self):
        """Whether every planned warmup and sampling transition was executed."""
        return self.transitions_completed == self.planned_transitions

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
        tuning = {
            "step_size": ("chain", self.final_step_size),
            "initial_position": (
                ("chain", "unconstrained_parameter"),
                self.initial_unconstrained,
            ),
        }
        if self.initial_step_sizes is not None:
            tuning["initial_step_size"] = ("chain", self.initial_step_sizes)
        if self.step_search_evaluations is not None:
            tuning["step_search_evaluations"] = ("chain", self.step_search_evaluations)
        groups["rmhmc_tuning"] = xr.Dataset(
            tuning,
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
                "transitions_completed": self.transitions_completed,
                "planned_transitions": self.planned_transitions,
                **self.settings,
            },
        )
        return xr.DataTree.from_dict(groups)


def _find_step(
    system, q, rng, low, high, iterations, options, reverse_atol, reverse_rtol, max_energy_error
):
    """Bounded one-step search at the initial position using one fixed momentum.

    This is initialization, never a retry of an actual sampling proposal. The
    probe RNG is separate from the chain RNG; each candidate uses the same
    momentum and uniform variate to reduce noise in the search.
    """
    state = deepcopy(rng.bit_generator.state)
    step = min(max(0.05, low), high)
    best = None
    grow = None
    for _count in range(1, iterations + 1):
        check_cancel(options["cancel_token"])
        rng.bit_generator.state = deepcopy(state)
        _, diagnostic = _transition(
            system, q, rng, step, 1, options, reverse_atol, reverse_rtol, max_energy_error
        )
        acceptable = not diagnostic["diverging"] and diagnostic["acceptance_rate"] >= 0.5
        if acceptable:
            best = step
        if grow is None:
            grow = acceptable
        elif acceptable != grow:
            break
        next_step = min(high, step * 2) if grow else max(low, step / 2)
        if next_step == step:
            break
        step = next_step
    if best is None:
        raise IntegrationError("step_size", "No acceptable initial RMHMC step size found")
    return best, _count


@dataclass
class _Chain:
    q: np.ndarray
    rng: np.random.Generator
    step: float
    starting_step: float
    averaging: _DualAveraging
    search_evaluations: int = 0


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
    include_transformed=False,
    draw_timing=False,
    cancel_token=None,
    parallel_chains=1,
    step_search_iterations=32,
    checkpoint_path=None,
    checkpoint_every=25,
    max_transitions=None,
    resume=False,
):
    """Sample using dense SoftAbs RMHMC and Metropolis correction.

    Requires a deterministic bound Stan model compiled with derivatives='third'.
    Always samples the unconstrained log density with its transform Jacobian.
    Initial positions are unconstrained: shape (D,) or (chains,D); default zero.
    ``n_steps`` is an integer or inclusive (min,max) independently sampled each
    transition. Chain lanes are independent, with distinct SeedSequence streams.
    ``step_size="auto"`` enables a bounded initial search using a separate RNG.
    Warmup adapts only the step size, not alpha; no adaptation after warmup.
    ``checkpoint_path`` writes atomic synchronized snapshots, ``max_transitions``
    stops after that many additional transitions per chain. Resume with
    :func:`resume_rmhmc` to restore settings, RNG state and the complete prefix.
    Failed or non-reversible trajectories leave the position unchanged and are
    recorded as divergences. Finite-tolerance implicit solves remain experimental.
    ``draw_timing=True`` records per-draw completion including constrained
    posterior output (if requested). Timing is not available for checkpoint runs.
    ``include_transformed=True`` includes deterministic transformed parameters.
    Generated quantities are not evaluated.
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
    auto_step = isinstance(step_size, str) and step_size == "auto"
    if not auto_step:
        step_size = _positive(step_size, "step_size")
    low = _positive(min_step_size, "min_step_size")
    high = _positive(max_step_size, "max_step_size")
    if low > high or (not auto_step and not low <= step_size <= high):
        raise ValueError("Require min_step_size <= step_size <= max_step_size")
    parallel_chains = _integer(parallel_chains, "parallel_chains", 1)
    if parallel_chains > chains:
        raise ValueError("parallel_chains must not exceed chains")
    step_search_iterations = _integer(step_search_iterations, "step_search_iterations", 1)
    checkpoint_every = _integer(checkpoint_every, "checkpoint_every", 1)
    if max_transitions is not None:
        max_transitions = _integer(max_transitions, "max_transitions", 0)
    if draw_timing and checkpoint_path is not None:
        raise ValueError("draw_timing is not supported with RMHMC checkpoints")
    if checkpoint_path is None and (resume or max_transitions is not None):
        raise ValueError("resume and max_transitions require checkpoint_path")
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
    if resume and initial_position is not None:
        raise ValueError("Initial positions are restored from the checkpoint")
    if initial_position is None:
        initial_position = np.zeros(d)
    initial = np.asarray(initial_position, dtype=np.float64)
    if initial.shape == (d,):
        initial = np.broadcast_to(initial, (chains, d))
    if initial.shape != (chains, d) or not np.isfinite(initial).all():
        raise ValueError("initial_position must be finite, shape (D,) or (chains,D)")
    seed = None if seed is None else _integer(seed, "seed", 0)
    sequence = np.random.SeedSequence(seed)
    config = dict(
        chains=chains,
        iter_warmup=nw,
        iter_sampling=ns,
        step_size=step_size,
        n_steps=[lo, hi],
        alpha=alpha,
        seed=int(sequence.entropy),
        adapt_step_size=bool(adapt_step_size),
        target_accept=target_accept,
        min_step_size=low,
        max_step_size=high,
        solver_atol=atol,
        solver_rtol=rtol,
        max_iterations=options["max_iterations"],
        reverse_atol=reverse_atol,
        reverse_rtol=reverse_rtol,
        max_energy_error=max_energy_error,
        save_warmup=bool(save_warmup),
        step_search_iterations=step_search_iterations,
    )
    path = None if checkpoint_path is None else Path(checkpoint_path).expanduser().resolve()
    if path is not None and not path.parent.is_dir():
        raise FileNotFoundError(path.parent)
    lock = nullcontext() if path is None else FileLock(str(path) + ".lock", timeout=0)
    with lock:
        return _run_chains(
            bound,
            initial.copy(),
            config,
            options,
            sequence,
            parallel_chains,
            path,
            checkpoint_every,
            max_transitions,
            resume,
            constrain,
            include_transformed,
            draw_timing,
        )


def _run_chains(
    bound,
    initial,
    config,
    options,
    sequence,
    parallel_chains,
    path,
    checkpoint_every,
    max_transitions,
    resume,
    constrain,
    include_transformed,
    draw_timing,
):
    from . import _rmhmc_checkpoint as checkpoint
    from ._sampler_collection import _TaskPool

    chains, d = initial.shape
    nw, ns = config["iter_warmup"], config["iter_sampling"]
    save_warmup = config["save_warmup"]
    adapt = bool(config["adapt_step_size"] and nw)
    lo, hi = config["n_steps"]
    low, high = config["min_step_size"], config["max_step_size"]
    alpha, target = config["alpha"], config["target_accept"]
    reverse = (config["reverse_atol"], config["reverse_rtol"], config["max_energy_error"])
    token = options["cancel_token"]
    identity = None if path is None else bound._rmhmc_identity()
    if path is not None and path.exists() and not resume:
        raise FileExistsError(path)
    states = []
    first_transition = np.empty(chains) if draw_timing else None
    sampling_start = np.empty(chains) if draw_timing else None
    draw_completed = np.empty((chains, ns)) if draw_timing else None
    timed_outputs = [{} for _ in range(chains)] if draw_timing and constrain else None
    evaluation_counts = (
        {
            k: np.zeros((chains, ns), dtype=np.int64)
            for k in ("hessian_requests", "force_requests", "third_product_requests")
        }
        if draw_timing
        else None
    )
    completed = 0
    saved = False

    def shapes(count):
        nw_done = min(nw, count) if save_warmup else 0
        ns_done = max(0, count - nw)
        return {
            "initial": ((chains, d), np.float64),
            "position": ((chains, d), np.float64),
            "step": ((chains,), np.float64),
            "starting_step": ((chains,), np.float64),
            "mean": ((chains,), np.float64),
            "hbar": ((chains,), np.float64),
            "adapt_iterations": ((chains,), np.int64),
            "search_evaluations": ((chains,), np.int64),
            "draws": ((chains, ns_done, d), np.float64),
            "warmup": ((chains, nw_done, d), np.float64),
            **{f"stats_{k}": ((chains, ns_done), dt) for k, dt in _STATS.items()},
            **{f"warmup_stats_{k}": ((chains, nw_done), dt) for k, dt in _STATS.items()},
        }

    if resume:
        completed, rngs, arrays = checkpoint.read(path, identity, config, shapes)
    stop = nw + ns if max_transitions is None else min(nw + ns, completed + max_transitions)
    # Allocate only the prefix this invocation can actually populate, not the
    # entire schedule when stopping deliberately at an early checkpoint.
    draws = np.empty((chains, max(0, stop - nw), d))
    stats = _stats(chains, draws.shape[1])
    warmup = np.empty((chains, min(nw, stop) if save_warmup else 0, d))
    wstats = _stats(chains, warmup.shape[1])
    if resume:
        initial = arrays["initial"]
        if not np.isfinite(initial).all() or not np.isfinite(arrays["position"]).all():
            raise ValueError("Nonfinite RMHMC checkpoint position")
        if not isinstance(rngs, list) or len(rngs) != chains:
            raise ValueError("Invalid RMHMC checkpoint RNG count")
        nw_done = min(nw, completed) if save_warmup else 0
        ns_done = max(0, completed - nw)
        if not np.isfinite(arrays["draws"]).all() or not np.isfinite(arrays["warmup"]).all():
            raise ValueError("Nonfinite RMHMC checkpoint draws")
        draws[:, :ns_done] = arrays["draws"]
        warmup[:, :nw_done] = arrays["warmup"]
        for key in _STATS:
            stats[key][:, :ns_done] = arrays[f"stats_{key}"]
            wstats[key][:, :nw_done] = arrays[f"warmup_stats_{key}"]
        for c in range(chains):
            step, starting = (float(arrays[key][c]) for key in ("step", "starting_step"))
            if not all(low * (1 - 1e-14) <= x <= high * (1 + 1e-14) for x in (step, starting)):
                raise ValueError("Invalid RMHMC checkpoint step size")
            averaging = _DualAveraging(starting, target, low, high)
            averaging.mean = float(arrays["mean"][c])
            averaging.hbar = float(arrays["hbar"][c])
            averaging.t = int(arrays["adapt_iterations"][c])
            search = int(arrays["search_evaluations"][c])
            if (
                not math.log(low) - 1e-12 <= averaging.mean <= math.log(high) + 1e-12
                or not -1 <= averaging.hbar <= 1
                or averaging.t != (min(nw, completed) if adapt else 0)
                or not 0 <= search <= config["step_search_iterations"]
            ):
                raise ValueError("Invalid RMHMC checkpoint adaptation state")
            rng = np.random.default_rng()
            rng.bit_generator.state = rngs[c]
            states.append(
                _Chain(arrays["position"][c].copy(), rng, step, starting, averaging, search)
            )
        # A saved draw prefix and the continuation position must agree.
        last = (
            draws[:, ns_done - 1]
            if ns_done
            else warmup[:, nw_done - 1]
            if nw_done
            else initial
            if completed == 0
            else None
        )
        if last is not None and not np.array_equal(last, arrays["position"]):
            raise ValueError("RMHMC checkpoint position does not match draw prefix")
        del arrays, rngs
        saved = True

    # One independent bound model and metric cache per lane. Each lane can
    # use a persistent contraction pool. Each chain owns its RNG and tuning.
    lanes = [bound]
    tasks = _TaskPool(parallel_chains)
    try:
        for _ in range(1, parallel_chains):
            lanes.append(bound._fork())
        lane_systems = [_SoftAbsSystem(lane, alpha) for lane in lanes]
        systems = [lane_systems[c % parallel_chains] for c in range(chains)]
        groups = [range(i, chains, parallel_chains) for i in range(parallel_chains)]
        if not resume:
            chain_seeds = sequence.spawn(chains)

            def initialize(group):
                result = []
                for c in group:
                    rng = np.random.default_rng(chain_seeds[c])
                    system, q = systems[c], initial[c].copy()
                    _evaluate(system, q, np.zeros(d))
                    step = config["step_size"]
                    search = 0
                    if step == "auto":
                        probe = np.random.default_rng(chain_seeds[c].spawn(1)[0])
                        step, search = _find_step(
                            system,
                            q,
                            probe,
                            low,
                            high,
                            config["step_search_iterations"],
                            options,
                            *reverse,
                        )
                    result.append(
                        (
                            c,
                            _Chain(
                                q, rng, step, step, _DualAveraging(step, target, low, high), search
                            ),
                        )
                    )
                return result

            states = [
                state
                for _, state in sorted(
                    (item for group in tasks.map(initialize, groups) for item in group),
                    key=lambda item: item[0],
                )
            ]

        def publish():
            nonlocal saved
            nw_done = min(nw, completed) if save_warmup else 0
            ns_done = max(0, completed - nw)
            arrays = {
                "initial": initial,
                "position": np.stack([s.q for s in states]),
                "step": np.array([s.step for s in states], dtype=np.float64),
                "starting_step": np.array([s.starting_step for s in states], dtype=np.float64),
                "mean": np.array([s.averaging.mean for s in states], dtype=np.float64),
                "hbar": np.array([s.averaging.hbar for s in states], dtype=np.float64),
                "adapt_iterations": np.array([s.averaging.t for s in states], dtype=np.int64),
                "search_evaluations": np.array(
                    [s.search_evaluations for s in states], dtype=np.int64
                ),
                "draws": draws[:, :ns_done],
                "warmup": warmup[:, :nw_done],
                **{f"stats_{k}": a[:, :ns_done] for k, a in stats.items()},
                **{f"warmup_stats_{k}": a[:, :nw_done] for k, a in wstats.items()},
            }
            checkpoint.write(
                path,
                identity,
                config,
                completed,
                [s.rng.bit_generator.state for s in states],
                arrays,
                overwrite=saved,
            )
            saved = True

        if path is not None and not saved:
            publish()  # A recoverable initial state, even if the first block fails.
        if resume and stop == completed:
            # Persist a schedule extension even if no new transitions were requested.
            publish()
        while completed < stop:
            check_cancel(token)
            end = stop if path is None else min(stop, completed + checkpoint_every)

            def advance(group, begin=completed, end=end):
                for c in group:
                    state, system = states[c], systems[c]
                    for i in range(begin, end):
                        check_cancel(token)
                        if draw_timing:
                            if i == 0:
                                first_transition[c] = time.perf_counter()
                            if i == nw:
                                sampling_start[c] = (
                                    first_transition[c] if nw == 0 else time.perf_counter()
                                )
                        if draw_timing and i >= nw:
                            system.counts = dict.fromkeys(evaluation_counts, 0)
                        steps = lo if lo == hi else int(state.rng.integers(lo, hi + 1))
                        state.q, diagnostic = _transition(
                            system, state.q, state.rng, state.step, steps, options, *reverse
                        )
                        if i < nw:
                            if save_warmup:
                                warmup[c, i] = state.q
                                for name, value in diagnostic.items():
                                    wstats[name][c, i] = value
                            if adapt:
                                state.step = state.averaging.update(diagnostic["acceptance_rate"])
                                if i + 1 == nw:
                                    state.step = state.averaging.final
                        else:
                            draws[c, i - nw] = state.q
                            for name, value in diagnostic.items():
                                stats[name][c, i - nw] = value
                            if timed_outputs is not None:
                                # Include the deterministic output work before publication.
                                output = timed_outputs[c]
                                values = system.bound.constrain_params(
                                    state.q,
                                    seed=1,
                                    include_generated=False,
                                    include_transformed=include_transformed,
                                )
                                for name, value in values.items():
                                    value = np.asarray(value)
                                    if name not in output:
                                        output[name] = np.empty(
                                            (ns, *value.shape), dtype=value.dtype
                                        )
                                    output[name][i - nw] = value
                            if draw_timing:
                                for name, value in system.counts.items():
                                    evaluation_counts[name][c, i - nw] = value
                                system.counts = None
                                draw_completed[c, i - nw] = time.perf_counter()

            tasks.map(advance, groups)
            # The worker join barrier is the only commit point. Failure or
            # cancellation leaves the previous complete archive untouched.
            completed = end
            if path is not None:
                publish()
    finally:
        tasks.close()
        for lane in lanes[1:]:
            lane.close()
    nw_done = min(nw, completed) if save_warmup else 0
    ns_done = max(0, completed - nw)

    # Keep fully populated arrays directly; trim and release excess storage only
    # for partial runs (including interruption before the first sampling draw).
    def prefix(a, count):
        return a if count == a.shape[1] else a[:, :count].copy()

    draws, warmup = prefix(draws, ns_done), prefix(warmup, nw_done)
    stats = {k: prefix(a, ns_done) for k, a in stats.items()}
    wstats = {k: prefix(a, nw_done) for k, a in wstats.items()}
    posterior = (
        {name: np.stack([chain[name] for chain in timed_outputs]) for name in timed_outputs[0]}
        if timed_outputs is not None
        else _constrain(bound, draws, token, include_transformed)
        if constrain
        else {}
    )
    return RMHMCResult(
        draws,
        stats,
        warmup,
        wstats,
        posterior,
        _constrain(bound, warmup, token, include_transformed) if constrain else {},
        np.array([s.step for s in states]),
        bound.unconstrained_param_names,
        config["seed"],
        alpha,
        nw,
        adapt,
        initial.copy(),
        {
            "initial_step_size": config["step_size"],
            "n_steps_min": lo,
            "n_steps_max": hi,
            **{
                k: config[k]
                for k in (
                    "target_accept",
                    "min_step_size",
                    "max_step_size",
                    "solver_atol",
                    "solver_rtol",
                    "max_iterations",
                    "reverse_atol",
                    "reverse_rtol",
                    "max_energy_error",
                )
            },
            "parallel_chains": parallel_chains,
        },
        completed,
        nw + ns,
        np.array([s.starting_step for s in states]),
        np.array([s.search_evaluations for s in states], dtype=np.int64),
        DrawTiming(first_transition, sampling_start, draw_completed) if draw_timing else None,
        evaluation_counts,
    )


def resume_rmhmc(
    bound,
    path,
    *,
    iter_sampling=None,
    parallel_chains=1,
    checkpoint_every=25,
    max_transitions=None,
    constrain=True,
    include_transformed=False,
    cancel_token=None,
):
    """Resume a trusted checkpoint, optionally extending its sampling schedule.

    The target, compiled binary, binding seed and within-chain worker count
    must match. Only the execution lane count, checkpoint frequency, output
    transformation and total sampling length may change. The original seed,
    warmup, adaptation and algorithm settings are restored automatically.
    """
    from ._rmhmc_checkpoint import read_metadata

    check_cancel(cancel_token)
    metadata = read_metadata(path)
    config = dict(metadata["config"])
    if iter_sampling is not None:
        iter_sampling = _integer(iter_sampling, "iter_sampling", 1)
        if iter_sampling < config["iter_sampling"]:
            raise ValueError("Cannot shorten an RMHMC checkpoint sampling schedule")
        config["iter_sampling"] = iter_sampling
    return sample_rmhmc(
        bound,
        **config,
        checkpoint_path=path,
        resume=True,
        parallel_chains=parallel_chains,
        checkpoint_every=checkpoint_every,
        max_transitions=max_transitions,
        constrain=constrain,
        include_transformed=include_transformed,
        cancel_token=cancel_token,
    )
