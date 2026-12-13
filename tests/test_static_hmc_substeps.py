"""Substep checkpoint transport, journal publication and notebook behavior."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pystan._checkpoint import canonical_json, digest, read_checkpoint, write_checkpoint
from pystan.compatibility import (
    CheckpointNotebookInference,
    CheckpointRetention,
    EvaluationKind,
    load_checkpoint,
)
from tests.test_bridge import fake_model as fake_model
from tests.test_notebook import widget_stub as widget_stub

pytestmark = pytest.mark.bridge
_OPTIONS = dict(algorithm="static", num_warmup=0, int_time=1.0, stepsize=0.2, seed=92)


@pytest.mark.parametrize("cursor", range(1, 6))
def test_leapfrog_boundaries(fake_model, tmp_path, cursor):
    with fake_model.sampler(**_OPTIONS) as baseline:
        baseline.advance(2)
        expected, expected_trace = baseline.advance_traced(3)
        end = baseline._native.checkpoint()
    with fake_model.sampler(**_OPTIONS) as session:
        session.advance(2)
        before = session.state
        partial, trace = session.advance_leapfrogs_traced(cursor)
        assert partial.iteration == before.iteration == 2
        assert partial.trajectory_in_flight
        assert partial.trajectory_ready == (cursor == 5)
        assert partial.leapfrogs_completed == cursor
        assert partial.to_xarray().leapfrogs_completed.item() == cursor
        np.testing.assert_array_equal(partial.position, before.position)
        assert partial.lp == before.lp
        assert trace.seen == cursor
        assert trace.phase == "leapfrog"
        path = session.save(tmp_path / "partial.zip")
        saved = session._native.checkpoint()
    with load_checkpoint(path, model=fake_model) as resumed:
        assert resumed._native.checkpoint() == saved
        assert resumed.state.leapfrogs_completed == cursor
        actual, rest = resumed.advance_traced(3)
        assert resumed.state.leapfrogs_completed == 0
        assert not resumed.state.trajectory_in_flight
        assert resumed._native.checkpoint() == end
        np.testing.assert_array_equal(actual.draws(), expected.draws())
        # Fixture energies are synthetic and use different observations in its
        # separate draw and substep paths. Check the full coordinate sequence.
        np.testing.assert_array_equal(
            np.concatenate([trace.values[:, :3], rest.values[:, :3]]), expected_trace.values[:, :3]
        )


def test_ready_trajectory_is_idempotent(fake_model):
    with fake_model.sampler(**_OPTIONS) as session:
        first = session.advance_leapfrogs(2**31 - 1)
        assert first.trajectory_ready
        saved = session._native.checkpoint()
        state, trace = session.advance_leapfrogs_traced(3)
        assert state.trajectory_ready
        assert trace.seen == 0
        assert trace.values.shape == (0, len(trace.columns))
        assert session._native.checkpoint() == saved
        assert session.advance(1).num_draws_sampling == 1
        assert session.state.iteration == 1


@pytest.mark.parametrize("kw", [{}, {"algorithm": "nuts", "num_warmup": 5}])
def test_old_nuts_models_do_not_mutate(fake_model, kw):
    with fake_model.sampler(seed=1, **kw) as session:
        before = session._native.checkpoint()
        with pytest.raises(RuntimeError, match="rebuild"):
            session.advance_leapfrogs()
        assert session._native.checkpoint() == before


def test_old_model_reports_unsupported(fake_model, monkeypatch):
    with fake_model.sampler(**_OPTIONS) as session:
        native = session._native

        class OldModel:
            def inspect(self):
                iteration, _, _, lp, x, g = native.inspect()
                return iteration, 0, 0, lp, x, g

            def __getattr__(self, attr):
                return getattr(native, attr)

        monkeypatch.setattr(session, "_native", OldModel())
        before = native.checkpoint()
        assert session.state.leapfrogs_completed is None
        with pytest.raises(RuntimeError, match="rebuild"):
            session.advance_leapfrogs()
        assert native.checkpoint() == before
        assert session.advance(1).num_draws_sampling == 1


def test_invalid_step_requests(fake_model):
    with fake_model.sampler(**_OPTIONS) as session:
        before = session._native.checkpoint()
        for count in (0, -1, True, 1.5, 2**31):
            with pytest.raises(ValueError):
                session.advance_leapfrogs(count)
        assert session._native.checkpoint() == before


def test_reject_bad_partial_payload(fake_model, tmp_path):
    with fake_model.sampler(**_OPTIONS) as session:
        session.advance_leapfrogs(1)
        metadata, payload = session.metadata, session._native.checkpoint()
    for i, bad in enumerate((payload[:-1], payload + b"\x00", payload[:-8] + bytes(8))):
        path = write_checkpoint(tmp_path / f"bad-{i}.zip", metadata, bad)
        with pytest.raises(RuntimeError):
            load_checkpoint(path, model=fake_model)


def test_automatic_partial_journal_and_retention(fake_model, tmp_path):
    with fake_model.sampler(**_OPTIONS) as baseline:
        expected = baseline.advance(4)
        end = baseline._native.checkpoint()
    path = tmp_path / "run"
    with fake_model.checkpoint_run(
        path,
        method="sampler",
        retention=CheckpointRetention(keep_last=1, keep_initial=False),
        **_OPTIONS,
    ) as run:
        events = []

        def stop(event):
            events.append(event)
            if event.phase == "leapfrog" and event.tasks[0].metrics["trajectory_ready"]:
                run.pause()

        status = run.advance(4, leapfrog_block_size=2, native_trace_limit=1, on_progress=stop)
        assert status.committed_budget == 0
        assert run.state.trajectory_ready
        assert run.state.iteration == 0
        assert not tuple(run.iter_blocks())
        assert len(events) == 3
        assert [e.tasks[0].metrics["leapfrogs_completed"] for e in events] == [2, 4, 5]
        assert all(e.phase == "leapfrog" and not e.traces for e in events)
        assert [e.evaluations[0].seen for e in events] == [2, 2, 1]
        assert [e.evaluations[0].truncated for e in events] == [True, True, False]
        assert run.verify() == 4
        saved = read_checkpoint(run.checkpoint_path)[1]
        assert run.retained_checkpoints == (3,)
    with fake_model.resume_run(path) as restored:
        assert restored.state.trajectory_ready
        assert read_checkpoint(restored.checkpoint_path)[1] == saved
        status = restored.advance(4, leapfrog_block_size=3, native_trace_limit=10)
        assert status.committed_budget == 4
        assert restored.state.iteration == 4
        assert not restored.state.trajectory_in_flight
        np.testing.assert_array_equal(restored.fit().draws(), expected.draws())
        assert read_checkpoint(restored.checkpoint_path)[1] == end
        assert len(tuple(restored.iter_blocks())) == 4
        assert sum(len(t.values) for t in restored.iter_diagnostics(phase="posterior")) == 4
        batches = tuple(restored.iter_evaluations(phase="leapfrog"))
        assert sum(t.seen for t in batches) == 4 * 5
        assert all(np.all(t.values[:, 1] == EvaluationKind.LEAPFROG) for t in batches)
        assert restored.verify() == 14
        assert len(restored.retained_checkpoints) == 1


def test_manual_partial_journal_and_normal_advance(fake_model, tmp_path):
    with fake_model.sampler(**_OPTIONS) as baseline:
        expected = baseline.advance(4)
        final = baseline._native.checkpoint()
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method="sampler", **_OPTIONS) as run:
        run.advance(1)
        state = run.advance_leapfrogs(3, native_trace_limit=20)
        assert state.iteration == 1 and state.leapfrogs_completed == 3
        assert run.fit().num_draws_sampling == 1
        assert run.state_at(2).leapfrogs_completed == 3
    with fake_model.resume_run(path) as run:
        assert run.state.leapfrogs_completed == 3
        run.advance(3, block_size=2, native_trace_limit=20)
        np.testing.assert_array_equal(run.fit().draws(), expected.draws())
        assert read_checkpoint(run.checkpoint_path)[1] == final
        assert run.verify() == 5


def test_bad_journal_cursor(fake_model, tmp_path):
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method="sampler", **_OPTIONS) as run:
        run.advance_leapfrogs(2)
        record = path / "000000000001" / "commit.json"
    value = json.loads(record.read_text())
    value.pop("sha256")
    value["leapfrog_cursor"] = 3
    value["sha256"] = digest(canonical_json(value))
    record.write_bytes(canonical_json(value))
    with pytest.raises(ValueError, match="cursor does not match"):
        fake_model.resume_run(path)


def test_partial_commit_write_failure_recovers(fake_model, tmp_path, monkeypatch):
    from pystan import _checkpoint_run

    with fake_model.sampler(**_OPTIONS) as baseline:
        expected = baseline.advance(2)
        final = baseline._native.checkpoint()
    with fake_model.checkpoint_run(tmp_path / "run", method="sampler", **_OPTIONS) as run:
        run.advance_leapfrogs(2)
        previous = read_checkpoint(run.checkpoint_path)[1]
        write = _checkpoint_run._write_file

        def fail(path, payload):
            if path.name == "commit.json":
                raise OSError("simulated substep commit failure")
            write(path, payload)

        with monkeypatch.context() as patch:
            patch.setattr(_checkpoint_run, "_write_file", fail)
            with pytest.raises(OSError, match="simulated"):
                run.advance_leapfrogs(2)
        assert run.status.lifecycle == "failed"
        assert run.recover().leapfrogs_completed == 2
        assert read_checkpoint(run.checkpoint_path)[1] == previous
        run.advance(2, leapfrog_block_size=2)
        np.testing.assert_array_equal(run.fit().draws(), expected.draws())
        assert read_checkpoint(run.checkpoint_path)[1] == final


def test_process_exit_inside_substep_publication(fake_model, tmp_path):
    with fake_model.sampler(**_OPTIONS) as baseline:
        expected = baseline.advance(3)
        end = baseline._native.checkpoint()
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method="sampler", **_OPTIONS) as run:
        run.advance(1)
        run.advance_leapfrogs(1)
        saved = read_checkpoint(run.checkpoint_path)[1]
    script = """
import os, sys
from pystan.compatibility import StanModel
from pystan import _native, _checkpoint_run
model = object.__new__(StanModel)
model.model_code = model.model_name = 'fixture'
model._library = _native.Library(sys.argv[1])
write = _checkpoint_run._write_file
def interrupt(path, data):
    if path.name == 'commit.json':
        os._exit(79)
    write(path, data)
with model.resume_run(sys.argv[2]) as run:
    _checkpoint_run._write_file = interrupt
    run.advance_leapfrogs(2)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, fake_model._library.path, str(path)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert result.returncode == 79
    assert list(path.glob(".pending-*"))
    with fake_model.resume_run(path) as run:
        assert run.state.leapfrogs_completed == 1
        assert read_checkpoint(run.checkpoint_path)[1] == saved
        run.advance(2, leapfrog_block_size=2)
        np.testing.assert_array_equal(run.fit().draws(), expected.draws())
        assert read_checkpoint(run.checkpoint_path)[1] == end


def test_old_collection_mode_does_not_mutate(fake_model, tmp_path):
    with fake_model.checkpoint_run(tmp_path / "run", algorithm="nuts", chains=2) as run:
        with pytest.raises(RuntimeError, match="rebuild"):
            run.advance(1, leapfrog_block_size=1)
        with pytest.raises(RuntimeError, match="rebuild"):
            run.advance_leapfrogs(1)
        assert run.status.committed_blocks == 0
        assert all(state.iteration == 0 for state in run.state)


def test_notebook_reopens_partial_trajectory(fake_model, widget_stub, tmp_path):
    with fake_model.sampler(**_OPTIONS) as baseline:
        expected = baseline.advance(3)
        final = baseline._native.checkpoint()
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method="sampler", **_OPTIONS) as run:
        run.advance_leapfrogs(2)

    async def exercise():
        dashboard = CheckpointNotebookInference(
            fake_model, path, resume=True, steps=3, leapfrog_block_size=2, native_trace_limit=10
        )
        try:
            dashboard.start()
            fit = await dashboard.wait()
            assert dashboard.state == "completed"
            np.testing.assert_array_equal(fit.draws(), expected.draws())
            assert dashboard.remaining_steps == 0
            assert dashboard.progress_snapshot()[1]["leapfrogs_completed"] == 0
            assert dashboard.monitor_error is None
            assert read_checkpoint(dashboard.run.checkpoint_path)[1] == final
        finally:
            await dashboard.aclose()
        assert dashboard.leapfrog_field.closed

    asyncio.run(exercise())


def test_notebook_pauses_inside_trajectory(fake_model, widget_stub, tmp_path, monkeypatch):
    import threading

    with fake_model.sampler(**_OPTIONS) as baseline:
        expected = baseline.advance(2)
        final = baseline._native.checkpoint()
    started, release = threading.Event(), threading.Event()
    original = fake_model.checkpoint_run

    def create(*args, **kwargs):
        run = original(*args, **kwargs)
        step = run._session.advance_leapfrogs

        def held(n):
            started.set()
            assert release.wait(10)
            return step(n)

        run._session.advance_leapfrogs = held
        return run

    monkeypatch.setattr(fake_model, "checkpoint_run", create)

    async def exercise():
        dashboard = CheckpointNotebookInference(
            fake_model,
            tmp_path / "run",
            method="sampler",
            steps=2,
            leapfrog_block_size=2,
            **_OPTIONS,
        )
        try:
            dashboard.start_button.click()
            assert await asyncio.to_thread(started.wait, 10)
            dashboard.pause_button.click()
            release.set()
            assert await dashboard.wait() is None
            assert dashboard.state == "paused"
            assert dashboard.remaining_steps == 2
            assert dashboard.run.state.leapfrogs_completed == 2
            assert dashboard.run.state.iteration == 0
            assert dashboard.progress_snapshot()[1]["leapfrogs_completed"] == 2
            dashboard.resume_button.click()
            fit = await dashboard.wait()
            assert dashboard.remaining_steps == 0
            np.testing.assert_array_equal(fit.draws(), expected.draws())
            assert read_checkpoint(dashboard.run.checkpoint_path)[1] == final
        finally:
            release.set()
            await dashboard.aclose()

    asyncio.run(exercise())


def test_adaptive_partial_journal_transport(fake_model, tmp_path):
    opts = dict(_OPTIONS, num_warmup=8)
    with fake_model.sampler(**opts) as ordinary:
        warm = ordinary._warmup(None, raw_fit=True)
        posterior = ordinary.advance(3)
        expected = ordinary._native.checkpoint()
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method="sampler", **opts) as run:
        run.warmup(2)
        state = run.advance_leapfrogs(2, native_trace_limit=10)
        assert state.warmup_completed == 2 and state.trajectory_in_flight
        assert run.status.phase == "warmup_leapfrog"
        assert run.verify() == 3
        assert run.state_at(2).leapfrogs_completed == 2
        assert len(tuple(run.iter_evaluations(phase="warmup_leapfrog"))) == 1
    with fake_model.resume_run(path) as run:
        run.warmup(leapfrog_block_size=2)
        assert run.state.warmup_completed == 8
        run.advance_leapfrogs(2, native_trace_limit=10)
    with fake_model.resume_run(path) as run:
        assert not run.state.adapting and run.state.trajectory_in_flight
        run.advance(3, leapfrog_block_size=2)
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        np.testing.assert_array_equal(
            run.fit().draws(inc_warmup=True), np.concatenate([warm.draws(), posterior.draws()])
        )
        run.verify()


def test_multichain_partial_process_exit_and_cursor(fake_model, tmp_path):
    from pystan._sampler_collection import _pack

    options = dict(_OPTIONS, chains=2, parallel_chains=2, stepsize=[0.1, 0.4])
    with fake_model.samplers(**options) as baseline:
        expected = baseline.advance(3)
        final = _pack(baseline._sessions)
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, **options) as run:
        run.advance(1)
        first = run.advance_leapfrogs(2)
        assert [s.trajectory_ready for s in first] == [False, True]
        saved = read_checkpoint(run.checkpoint_path)[1]
        assert run.state_at(2)[1].trajectory_ready
    script = """
import os, sys
from pystan.compatibility import StanModel
from pystan import _native, _checkpoint_run
model = object.__new__(StanModel)
model.model_code = model.model_name = 'fixture'
model._library = _native.Library(sys.argv[1])
with model.resume_run(sys.argv[2]) as run:
    write = _checkpoint_run._write_file
    def fail(path, data):
        if path.name == 'commit.json': os._exit(79)
        write(path, data)
    _checkpoint_run._write_file = fail
    run.advance_leapfrogs(1)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, fake_model._library.path, str(path)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert result.returncode == 79
    with fake_model.resume_run(path) as run:
        assert read_checkpoint(run.checkpoint_path)[1] == saved
        assert [s.leapfrogs_completed for s in run.state] == [2, 2]
        run.advance(2, leapfrog_block_size=1)
        np.testing.assert_array_equal(run.fit().draws(), expected.draws())
        assert read_checkpoint(run.checkpoint_path)[1] == final
        run.verify()
        run.advance_leapfrogs(1)
        record = path / f"{run.status.committed_blocks:012d}" / "commit.json"
    value = json.loads(record.read_text())
    value.pop("sha256")
    value["leapfrog_cursors"][0] += 1
    value["sha256"] = digest(canonical_json(value))
    record.write_bytes(canonical_json(value))
    with pytest.raises(ValueError, match="cursor does not match"):
        fake_model.resume_run(path)


def test_multichain_failed_member_rolls_back(fake_model, tmp_path, monkeypatch):
    from pystan._sampler_collection import _pack

    options = dict(_OPTIONS, chains=2, parallel_chains=1, stepsize=[0.1, 0.4])
    with fake_model.samplers(**options) as baseline:
        expected = baseline.advance(2)
        final = _pack(baseline._sessions)
    with fake_model.checkpoint_run(tmp_path / "run", **options) as run:
        run.advance_leapfrogs(1)
        saved = read_checkpoint(run.checkpoint_path)[1]

        def fail(_):
            raise RuntimeError("failed second member")

        monkeypatch.setattr(run._session._sessions[1], "advance_leapfrogs", fail)
        with pytest.raises(RuntimeError, match="failed second member"):
            run.advance_leapfrogs(1)
        assert run.status.lifecycle == "failed"
        assert [s.leapfrogs_completed for s in run.recover()] == [1, 1]
        assert read_checkpoint(run.checkpoint_path)[1] == saved
        run.advance(2, leapfrog_block_size=2)
        np.testing.assert_array_equal(run.fit().draws(), expected.draws())
        assert read_checkpoint(run.checkpoint_path)[1] == final
