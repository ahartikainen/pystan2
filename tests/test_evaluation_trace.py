"""Bounded native events and transaction transport, using a synthetic plugin."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pystan._checkpoint import read_checkpoint
from pystan.compatibility import (
    CheckpointNotebookInference,
    CheckpointRetention,
    EvaluationKind,
    EvaluationTrace,
)
from tests.test_bridge import fake_model as fake_model
from tests.test_notebook import widget_stub as widget_stub


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["LBFGS", "BFGS", "Newton"])
def test_optimizer_trials_and_cap(fake_model, algorithm):
    with fake_model.optimizer(initial=[2.0], algorithm=algorithm, seed=3) as baseline:
        baseline.advance(7)
        expected = baseline._native.checkpoint()
    with fake_model.optimizer(initial=[2.0], algorithm=algorithm, seed=3) as session:
        state, trace = session.advance_traced(3, max_events=3)
        assert state.iteration == 3
        assert trace.seen == 6 and trace.truncated and len(trace.values) == 3
        assert trace.values[:, 0].tolist() == [1, 1, 2]
        assert (trace.values[:, 1] == EvaluationKind.OPTIMIZER_EVALUATION).all()
        assert trace.values[:, 3].tolist() == [1, 0, 1]
        assert trace.values[:, 4].tolist() == [0, 1, 0]
        assert np.isnan(trace.values[0, 6])
        _, other = session.advance_traced(4)
        assert other.seen == 8 and not other.truncated
        assert other.values[0, 0] == 4
        assert session._native.checkpoint() == expected
        assert not trace.values.flags.writeable
        ds = trace.to_xarray()
        assert ds.attrs["seen"] == 6
        np.testing.assert_array_equal(ds["event"], trace.values[:, 1])


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_advi_evaluations_and_adaptation(fake_model, tmp_path, algorithm):
    options = dict(initial=[0.0], algorithm=algorithm, seed=5, defer_adaptation=True, adapt_iter=3)
    with fake_model.variational_session(**options) as baseline:
        baseline.adapt()
        baseline.advance(6)
        expected = baseline._native.checkpoint()
    with fake_model.variational_session(**options) as session:
        with pytest.raises(ValueError, match="adapt_traced"):
            session.advance_traced()
        _, trace = session.adapt_traced(2)
        assert trace.phase == "adapt" and trace.seen == 4
        _, rest = session.adapt_traced()
        rows = np.concatenate((trace.values, rest.values))
        assert (np.diff(rows[:, 0]) >= 0).all()
        dropped = rows[(rows[:, 1] == EvaluationKind.ADVI_DENSITY_SAMPLE) & (rows[:, 3] == 1)]
        assert len(dropped) and np.isnan(dropped[:, 6]).all()
        with pytest.raises(ValueError, match="No deferred"):
            session.adapt_traced()
        _, trace = session.advance_traced(6)
        assert trace.phase == "advance"
        assert set(trace.values[:, 1]) == {2, 3, 6, 7}
        assert session._native.checkpoint() == expected


@pytest.mark.bridge
@pytest.mark.parametrize("method", ["pathfinder", "pathfinders"])
def test_pathfinder_events_and_parallel_isolation(fake_model, tmp_path, method):
    options = dict(initial=[2.0], seed=9)
    factory = fake_model.pathfinder_session if method == "pathfinder" else fake_model.pathfinders
    if method == "pathfinders":
        options.update(
            initial=None, initials=[[2.0], [-1.0]], path_ids=[3, 7], num_paths=2, parallel_paths=2
        )
    with factory(**options) as baseline:
        baseline.advance(5)
        expected = read_checkpoint(baseline.save(tmp_path / "baseline.zip"))[1]
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method=method, **options) as run:
        run.advance(2, native_trace_limit=4)
        run.advance(3, native_trace_limit=20)
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        traces = list(run.iter_evaluations())
        ids = {3, 7} if method == "pathfinders" else {1}
        assert {t.task_id for t in traces} == ids
        for task in ids:
            a, b = [t for t in traces if t.task_id == task]
            assert a.generation == 1 and a.seen == 6 and a.truncated
            assert b.generation == 2 and b.seen == 9 and not b.truncated
            assert set(b.values[:, 1]) == {1, 4, 5}
        assert run.verify() == 3


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["nuts", "hmc"])
@pytest.mark.parametrize("method", ["sampler", "sample"])
def test_sampler_event_journal_exact_draws(fake_model, tmp_path, algorithm, method):
    options = dict(algorithm=algorithm, seed=7, num_warmup=7, stepsize=0.1)
    factory = fake_model.sampler if method == "sampler" else fake_model.samplers
    if method == "sample":
        options.update(chain_ids=[3, 5], parallel_chains=2)
    with factory(**options) as baseline:
        warmup = baseline._warmup(7, raw_fit=True).draws()
        posterior = baseline.advance(6).draws()
        expected = read_checkpoint(baseline.save(tmp_path / "baseline.zip"))[1]
    events = []
    path = tmp_path / "run"
    with fake_model.checkpoint_run(
        path, method=method, retention=CheckpointRetention(keep_last=1), **options
    ) as run:
        run.warmup(4, block_size=2, native_trace_limit=5, on_progress=events.append)
    with fake_model.resume_run(path, on_progress=events.append) as run:
        run.warmup(native_trace_limit=1000)
        run.advance(6, block_size=2, native_trace_limit=1000)
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        np.testing.assert_array_equal(
            run.fit().draws(inc_warmup=True), np.concatenate((warmup, posterior))
        )
        assert run.verify() == 7
        assert run.storage().diagnostic_bytes > 0
        assert run.retained_checkpoints == (0, 6)
        traces = list(run.iter_evaluations())
        ids = {1} if method == "sampler" else {3, 5}
        assert {t.task_id for t in traces} == ids
        assert len(traces) == len(ids) * 6
        assert all(t.truncated for t in traces if t.generation <= 2)
        assert all(not t.truncated for t in traces if t.generation > 2)
        for task in ids:
            tail = [t.values for t in run.iter_evaluations(phase="posterior") if t.task_id == task]
            rows = np.concatenate(tail)
            assert set(rows[:, 0]) == set(range(8, 14))
            assert EvaluationKind.LEAPFROG in rows[:, 1]
            assert (EvaluationKind.NUTS_CRITERION in rows[:, 1]) == (algorithm == "nuts")
        assert all(e.evaluations for e in events)
        assert all(t.generation == e.generation for e in events for t in e.evaluations)
        assert not any(t.truncated for e in events[2:] for t in e.evaluations)


@pytest.mark.bridge
def test_evaluation_archive_failure_and_recovery(fake_model, tmp_path, monkeypatch):
    from pystan import _checkpoint_run

    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method="optimizer", initial=[1.0], seed=7) as run:
        run.advance(2, native_trace_limit=10)
        checkpoint = run.checkpoint_path.read_bytes()
        original = _checkpoint_run._write_evaluations

        def fail(*args):
            original(*args)
            raise OSError("simulated evaluation archive failure")

        monkeypatch.setattr(_checkpoint_run, "_write_evaluations", fail)
        with pytest.raises(OSError, match="simulated"):
            run.advance(3, native_trace_limit=10)
        assert run.checkpoint_path.read_bytes() == checkpoint
        assert run.status.lifecycle == "failed"
        assert len(list(run.iter_evaluations())) == 1
        monkeypatch.setattr(_checkpoint_run, "_write_evaluations", original)
        run.recover()
        run.advance(3, native_trace_limit=10)
        assert run.verify() == 3
        assert len(list(run.iter_evaluations())) == 2
        payload = path / "000000000001" / "evaluations.json"
        payload.write_bytes(payload.read_bytes() + b" ")
        with pytest.raises(ValueError, match="checksum"):
            run.verify()


@pytest.mark.bridge
def test_trace_validation_and_parallel_jobs(fake_model, tmp_path):
    def work(i):
        with fake_model.optimizer(seed=i, initial=[2.0]) as session:
            _, trace = session.advance_traced(5, max_events=i)
            return trace

    with ThreadPoolExecutor(4) as pool:
        traces = list(pool.map(work, range(1, 5)))
    assert [len(t.values) for t in traces] == [1, 2, 3, 4]
    assert all(t.seen == 10 and t.truncated for t in traces)
    with fake_model.checkpoint_run(tmp_path / "run", method="optimizer", initial=[1.0]) as run:
        for cap in (0, -1, 1_000_001, 1.5):
            with pytest.raises((TypeError, ValueError)):
                run.advance(native_trace_limit=cap)
        with pytest.raises(ValueError, match="Choose"):
            run.advance(trace_steps=True, native_trace_limit=5)
        assert run.status.committed_blocks == 0
    with pytest.raises(ValueError, match="coordinates"):
        EvaluationTrace(1, "advance", np.zeros((1, 9)), 1, 1)


@pytest.mark.bridge
def test_native_events_notebook(fake_model, widget_stub, tmp_path):
    async def exercise():
        path = tmp_path / "run"
        dashboard = CheckpointNotebookInference(
            fake_model,
            path,
            method="optimizer",
            initial=[2.0],
            steps=4,
            block_size=2,
            native_trace_limit=3,
            auto_result=False,
        )
        try:
            dashboard.start()
            await dashboard.wait()
            assert dashboard.monitor_error is None
            assert "3/4 recorded (truncated)" in dashboard.evaluation_view.value
            assert len(list(dashboard.run.iter_evaluations())) == 2
        finally:
            await dashboard.aclose()
        reopened = CheckpointNotebookInference(
            fake_model, path, resume=True, steps=0, auto_result=False
        )
        try:
            reopened.start()
            await reopened.wait()
            assert reopened.monitor_error is None
            assert "3/4 recorded (truncated)" in reopened.evaluation_view.value
        finally:
            await reopened.aclose()

    asyncio.run(exercise())
