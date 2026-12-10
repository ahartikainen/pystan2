"""Scalar observations of explicit algorithms, without additional native evaluations."""

from dataclasses import dataclass

import numpy as np

from ._evaluation_trace import EvaluationTrace
from ._progress import ProgressEvent

_METHOD = {
    "sampler": "sample",
    "sampler_collection": "sample",
    "optimizer": "optimize",
    "variational": "variational",
    "pathfinder": "pathfinder",
    "pathfinder_collection": "pathfinder",
}


@dataclass(frozen=True, eq=False)
class CheckpointTrace:
    """Detached diagnostic rows for one task in one committed generation.

    ``values`` has shape (observation, column). Iterations are native counters;
    for samplers they include warmup. Resolution is transition, step or block.
    Missing measurements are NaN, not estimated from other quantities.
    """

    generation: int
    phase: str
    method: str
    task_id: int
    resolution: str
    columns: tuple[str, ...]
    values: np.ndarray

    def to_xarray(self):
        """Return a labeled diagnostic dataset without importing xarray until needed."""
        import xarray as xr

        return xr.Dataset(
            {
                name: ("observation", self.values[:, i])
                for i, name in enumerate(self.columns[1:], 1)
            },
            coords={"iteration": ("observation", self.values[:, 0].astype(np.int64))},
            attrs={
                "generation": self.generation,
                "phase": self.phase,
                "method": self.method,
                "task_id": self.task_id,
                "resolution": self.resolution,
            },
        )


@dataclass(frozen=True)
class CheckpointEvent:
    """One committed block, published on the Python checkpoint worker thread.

    Budget counters belong to the current job, not cumulative native work.
    Callbacks run outside the journal lock; no uncommitted rows are published.
    """

    generation: int
    phase: str
    requested: int
    committed_budget: int
    tasks: tuple[ProgressEvent, ...]
    traces: tuple[CheckpointTrace, ...]
    evaluations: tuple[EvaluationTrace, ...] = ()


def _states(state):
    return state if isinstance(state, tuple) else (state,)


def _task_id(state, index):
    return getattr(state, "chain_id", getattr(state, "path_id", index + 1))


def _state_metrics(kind, state):
    """Use only already-computed state; never call a density or RNG."""
    row = {"iteration": state.iteration}
    if kind.startswith("sampler"):
        row.update(
            lp=state.lp,
            accept_stat=state.accept_stat,
            step_size=state.step_size,
            warmup_completed=state.warmup_completed,
            posterior=state.sampling_iteration,
        )
        if state.algorithm == "static":
            row.update(integration_time=state.integration_time, leapfrog_steps=state.leapfrog_steps)
        if state.leapfrogs_completed is not None:
            row.update(
                leapfrogs_completed=state.leapfrogs_completed,
                trajectory_in_flight=int(state.trajectory_in_flight),
                trajectory_ready=int(state.trajectory_ready),
            )
        if state.supports_stepsize_search:
            row.update(
                stepsize_search_active=int(state.stepsize_search_active),
                stepsize_probes=state.stepsize_probes,
                pending_warmup_draw=int(state.pending_warmup_draw),
            )
    elif kind == "variational":
        row.update(
            elbo=state.elbo,
            elbo_iteration=state.elbo_iteration,
            eta=state.eta,
            mean_gradient_norm=None
            if state.adapting
            else float(np.linalg.norm(state.mean_gradient)),
            scale_gradient_norm=None
            if state.adapting
            else float(np.linalg.norm(state.scale_gradient)),
        )
        if state.supports_evaluations:
            row.update(
                mc_phase={None: 0, "gradient": 1, "elbo": 2}[state.evaluation_phase],
                mc_successes=state.evaluations_completed,
                mc_dropped=state.evaluations_dropped,
                mc_attempts=state.evaluation_attempts,
            )
        adapt = state.adaptation
        row.update(
            adapting=int(state.adapting),
            eta_trials=None if adapt is None else adapt.trials_completed,
            eta_candidate_iteration=None if adapt is None else adapt.candidate_iteration,
            eta_updates=None if adapt is None else adapt.updates_completed,
            candidate_eta=None if adapt is None else adapt.candidate_eta,
            selected_eta=None if adapt is None else adapt.selected_eta,
            initial_elbo=None if adapt is None else adapt.initial_elbo,
        )
        for i, eta in enumerate((100, 10, 1, 0.1, 0.01)):
            row[f"candidate_elbo_{eta}"] = (
                adapt.candidate_elbos[i]
                if adapt is not None and i < len(adapt.candidate_elbos)
                else None
            )
    else:
        row.update(
            lp=state.lp,
            evaluations=state.evaluations,
            gradient_norm=float(np.linalg.norm(state.gradient)),
            termination_code=state.termination_code,
        )
        if getattr(state, "supports_evaluations", False):
            row.update(evaluation_attempts=state.evaluation_attempts)
            if kind == "optimizer":
                row["search_number"] = state.search_number
            else:
                row["proposal_evaluations"] = state.proposals_evaluated
                row["evaluation_phase"] = {None: 0, "line_search": 1, "proposal": 2}[
                    state.evaluation_phase
                ]
        if kind != "optimizer":
            row.update(
                best_iteration=state.best_iteration,
                best_elbo=state.best_elbo,
                last_elbo=state.last_elbo,
                elbo_evaluations=state.elbo_evaluations,
            )
    return row


def _observe(kind, snapshot, observations, *, skip=()):
    for i, state in enumerate(_states(snapshot)):
        task = _task_id(state, i)
        if task not in skip:
            observations.setdefault(task, []).append(_state_metrics(kind, state))


def _state_traces(kind, record, observations, resolution):
    traces = []
    for task, rows in observations.items():
        columns = tuple(rows[0])
        values = np.asarray([[row[key] for key in columns] for row in rows], dtype=np.float64)
        values.setflags(write=False)
        traces.append(
            CheckpointTrace(
                record["index"], record["phase"], _METHOD[kind], task, resolution, columns, values
            )
        )
    return tuple(traces)


def _sampling_traces(record, ids, columns, raw):
    """Copy only the diagnostic columns, not model parameters/generated quantities."""
    traces = []
    for j, task in enumerate(ids):
        values = np.empty((len(raw), len(columns) + 1), dtype=np.float64)
        values[:, 0] = np.arange(record["start"] + 1, record["start"] + len(raw) + 1)
        values[:, 1:] = raw[:, j, : len(columns)]
        values.setflags(write=False)
        traces.append(
            CheckpointTrace(
                record["index"],
                record["phase"],
                "sample",
                task,
                "transition",
                ("iteration", *columns),
                values,
            )
        )
    return tuple(traces)


def _trace_metrics(trace):
    """Last observed diagnostics and summaries over this block only."""
    if trace.method != "sample" or not len(trace.values):
        return {}
    metrics = dict(zip(trace.columns[1:], map(float, trace.values[-1, 1:]), strict=True))
    columns = {name: trace.values[:, i] for i, name in enumerate(trace.columns)}
    for name, reduction, output in (
        ("accept_stat__", np.mean, "block_mean_accept_stat"),
        ("divergent__", np.sum, "block_divergences"),
        ("treedepth__", np.max, "block_max_treedepth"),
        ("n_leapfrog__", np.sum, "block_leapfrog_steps"),
    ):
        if name in columns:
            metrics[output] = float(reduction(columns[name]))
    return metrics


def _event(kind, status, snapshot, traces):
    by_task = {trace.task_id: trace for trace in traces}
    phase = traces[0].phase if traces else status.phase
    tasks = []
    for i, state in enumerate(_states(snapshot)):
        task = _task_id(state, i)
        metrics = _state_metrics(kind, state)
        if task in by_task:
            metrics.update(_trace_metrics(by_task[task]))
        completed, total, saved = state.iteration, None, 0
        if kind.startswith("sampler"):
            saved = state.iteration
            if status.phase in {"warmup", "warmup_leapfrog"}:
                completed, total = state.warmup_completed, state.num_warmup
            else:
                completed = state.sampling_iteration
        elif status.phase in {"adapt", "mc_adapt"}:
            completed = state.adaptation.updates_completed
            total = 5 * state.adaptation.iterations_per_candidate
        tasks.append(ProgressEvent(task, phase, completed, total, saved, _METHOD[kind], metrics))
    return CheckpointEvent(
        status.committed_blocks,
        phase,
        status.requested,
        status.committed_budget,
        tuple(tasks),
        traces,
    )
