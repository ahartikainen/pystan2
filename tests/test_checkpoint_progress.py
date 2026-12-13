"""Committed progress events and durable scalar diagnostic traces."""

import asyncio
import json
from threading import get_ident

import numpy as np
import pytest

from pystan import _checkpoint_run
from pystan._checkpoint import canonical_json, digest, read_checkpoint
from pystan.compatibility import CheckpointEvent, CheckpointRetention, CheckpointTrace
from tests.test_bridge import fake_model as fake_model
from tests.test_notebook import widget_stub as widget_stub


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["nuts", "hmc"])
def test_sampling_progress_exact_rows(fake_model, tmp_path, algorithm):
    events = []
    caller = get_ident()
    options = dict(algorithm=algorithm, seed=7, chain_ids=[3, 5], num_warmup=7)
    with fake_model.samplers(**options) as baseline:
        warmup = baseline._warmup(7, raw_fit=True).draws()
        fit = baseline.advance(9)
        state = read_checkpoint(baseline.save(tmp_path / "baseline.zip"))[1]
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, **options) as run:

        def observe(event):
            assert get_ident() != caller
            assert isinstance(event, CheckpointEvent)
            assert run.status.committed_blocks == event.generation
            assert run.checkpoint_path.exists()
            assert all(isinstance(trace, CheckpointTrace) for trace in event.traces)
            assert all(not trace.values.flags.writeable for trace in event.traces)
            assert all(trace.phase == event.phase for trace in event.traces)
            events.append(event)

        run.warmup(block_size=3, on_progress=observe)
        run.advance(9, block_size=4, on_progress=observe)
        expected = np.concatenate((warmup, fit.draws()))
        np.testing.assert_array_equal(run.fit().draws(inc_warmup=True), expected)
        assert read_checkpoint(run.checkpoint_path)[1] == state
        assert [e.phase for e in events] == ["warmup"] * 3 + ["posterior"] * 3
        assert [e.committed_budget for e in events] == [3, 6, 7, 4, 8, 9]
        for j, chain in enumerate((3, 5)):
            traces = [t for e in events for t in e.traces if t.task_id == chain]
            assert all(t.resolution == "transition" for t in traces)
            columns = traces[0].columns
            assert columns == ("iteration", *fit._layout.diagnostics)
            rows = np.concatenate([t.values for t in traces])
            np.testing.assert_array_equal(rows[:, 0], np.arange(1, 17))
            np.testing.assert_array_equal(rows[:, 1:], expected[:, j, : len(columns) - 1])
            for e in events:
                task = e.tasks[j]
                values = e.traces[j].values
                assert task.chain_id == chain
                assert task.metrics["block_mean_accept_stat"] == np.mean(values[:, 2])
                assert ("block_divergences" in task.metrics) == (algorithm == "nuts")
        assert run.storage().diagnostic_bytes == 0
        before = list(run.iter_diagnostics())
        dataset = before[0].to_xarray()
        assert dataset.sizes["observation"] == len(before[0].values)
        assert dataset.attrs["resolution"] == "transition"
        np.testing.assert_array_equal(dataset["lp__"], before[0].values[:, 1])
    with fake_model.resume_run(path) as run:
        after = list(run.iter_diagnostics())
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a.values, b.values)
        assert run.diagnostic_tail("lp__", 3, phase="warmup")[3][-1][0] == 7
        assert run.diagnostic_tail("lp__", 3)[5][-1][0] == 16


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,options",
    [
        ("optimizer", {}),
        ("optimizer", {"algorithm": "Newton"}),
        ("vi", {"adapt_engaged": False, "eval_elbo": 3}),
        (
            "vi",
            {"defer_adaptation": True, "adapt_iter": 5, "eval_elbo": 2, "algorithm": "fullrank"},
        ),
        ("pathfinder", {}),
        ("pathfinders", {"num_paths": 2, "parallel_paths": 2}),
    ],
)
def test_step_traces_resume_and_retention(fake_model, tmp_path, method, options):
    factory = {
        "optimizer": fake_model.optimizer,
        "vi": fake_model.variational_session,
        "pathfinder": fake_model.pathfinder_session,
        "pathfinders": fake_model.pathfinders,
    }[method]
    kwargs = dict(options, seed=12, initial=[2.5])
    with factory(**kwargs) as baseline:
        if options.get("defer_adaptation"):
            baseline.adapt()
        baseline.advance(11)
        expected = read_checkpoint(baseline.save(tmp_path / "baseline.zip"))[1]
    events = []
    path = tmp_path / "run"
    policy = CheckpointRetention(keep_last=1, keep_initial=False)
    with fake_model.checkpoint_run(
        path, method=method, retention=policy, on_progress=events.append, **kwargs
    ) as run:
        if options.get("defer_adaptation"):
            run.adapt(7, block_size=4, trace_steps=True)
        else:
            run.advance(3, block_size=3, trace_steps=True)
    with fake_model.resume_run(path, on_progress=events.append) as run:
        if options.get("defer_adaptation"):
            run.adapt(block_size=4, trace_steps=True)
            run.advance(11, block_size=4, trace_steps=True)
        else:
            run.advance(8, block_size=4, trace_steps=True)
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        assert run.retained_checkpoints == (run.status.committed_blocks,)
        assert run.storage().diagnostic_bytes > 0
        assert run.verify() == run.status.committed_blocks + 1
        traces = list(run.iter_diagnostics(phase="advance"))
        assert all(t.resolution == "step" for t in traces)
        for task in {t.task_id for t in traces}:
            rows = np.concatenate([t.values for t in traces if t.task_id == task])
            np.testing.assert_array_equal(rows[:, 0], np.arange(1, 12))
        column = "elbo" if method == "vi" else "lp"
        tails = run.diagnostic_tail(column, 3)
        if method == "vi":
            stride = options["eval_elbo"]
            np.testing.assert_array_equal(
                [x for x, _ in tails[1]], np.arange(stride, 12, stride)[-3:]
            )
        else:
            assert tails[1][-1][0] == 11
        if options.get("defer_adaptation"):
            adaptation = list(run.iter_diagnostics(phase="adapt"))
            assert adaptation
            assert all(t.values[:, 0].tolist() == [0] * len(t.values) for t in adaptation)
            assert run.diagnostic_tail("eta_updates", 3, phase="adapt")[1]
        assert len(list(run.iter_diagnostics(include_initial=True))) > len(traces)
        assert all(t.generation > 0 for e in events for t in e.traces)
    assert list(run.iter_diagnostics(phase="advance"))  # durable after close


@pytest.mark.bridge
def test_callback_exception_stops_without_poisoning(fake_model, tmp_path):
    seen = []
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method="sampler", seed=4) as run:

        def fail(event):
            seen.append(event)
            raise RuntimeError("observer failed")

        with pytest.raises(RuntimeError, match="observer failed"):
            run.advance(9, block_size=3, on_progress=fail)
        assert len(seen) == 1
        assert run.status.lifecycle == "paused"
        assert run.status.committed_budget == 3
        assert run.fit().num_draws_sampling == 3
        run.advance(6)
        with fake_model.sampler(seed=4) as baseline:
            np.testing.assert_array_equal(run.fit().draws(), baseline.advance(9).draws())

        def pause(event):
            run.pause()

        run.advance(9, block_size=2, on_progress=pause)
        assert run.status.committed_budget == 2
        assert run.fit().num_draws_sampling == 11


@pytest.mark.bridge
def test_trace_commit_failure_and_corruption(fake_model, tmp_path, monkeypatch):
    path = tmp_path / "run"
    events = []
    with fake_model.checkpoint_run(path, method="optimizer", on_progress=events.append) as run:
        original = _checkpoint_run._write_traces

        def fail(*args):
            original(*args)
            raise OSError("diagnostic write failed")

        monkeypatch.setattr(_checkpoint_run, "_write_traces", fail)
        with pytest.raises(OSError, match="diagnostic write failed"):
            run.advance(5, trace_steps=True)
        assert run.status.lifecycle == "failed"
        assert run.status.committed_blocks == 0
        assert not events
        monkeypatch.setattr(_checkpoint_run, "_write_traces", original)
        run.recover()
        run.advance(5, trace_steps=True)
        assert run.state.iteration == 5
        assert len(events) == 1
        assert run.verify() == 2
        trace = path / "000000000001" / "diagnostics.json"
        trace.write_bytes(trace.read_bytes() + b"damage")
        with pytest.raises(ValueError, match="checksum"):
            run.verify()
        with pytest.raises(ValueError, match="checksum"):
            list(run.iter_diagnostics())
    trace.unlink()
    with pytest.raises(ValueError, match="contents"):
        fake_model.resume_run(path)


@pytest.mark.bridge
def test_legacy_journal_mixed_generations(fake_model, tmp_path):
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method="optimizer") as run:
        run.advance(6, block_size=3)
    # Recreate an actual schema-1 chain without scalar archives.
    previous = None
    for folder in sorted(path.glob("[0-9]*")):
        commit = folder / "commit.json"
        record = json.loads(commit.read_bytes())
        record.pop("sha256")
        record.pop("trace_sha256")
        record["schema"] = 1
        record["previous"] = previous
        previous = record["sha256"] = digest(canonical_json(record))
        commit.write_bytes(canonical_json(record))
        (folder / "diagnostics.json").unlink()
    with fake_model.resume_run(path) as run:
        assert [t.values[0, 0] for t in run.iter_diagnostics()] == [3, 6]
        run.advance(4, block_size=2, trace_steps=True)
        assert run.verify() == 5
        run.compact(CheckpointRetention(keep_last=1, keep_initial=False))
        traces = list(run.iter_diagnostics())
        assert [t.generation for t in traces] == [3, 4]
        assert run.diagnostic_tail("lp", 10)[1][-1][0] == 10
    with fake_model.resume_run(path) as run:
        assert run.verify() == 5
        assert len(list(run.iter_diagnostics())) == 2


@pytest.mark.bridge
def test_dashboard_durable_trace_and_phase(fake_model, widget_stub, tmp_path):
    from pystan.compatibility import CheckpointNotebookInference

    async def exercise():
        path = tmp_path / "run"
        dashboard = CheckpointNotebookInference(
            fake_model,
            path,
            method="vi",
            seed=7,
            adapt_iter=3,
            eval_elbo=1,
            steps=9,
            block_size=4,
            trace="elbo",
            trace_steps=True,
            trace_points=4,
            retention=CheckpointRetention(keep_last=1, keep_initial=False),
        )
        try:
            dashboard.start()
            await dashboard.wait()
            assert dashboard.monitor_error is None
            assert [x for x, _ in dashboard.trace_snapshot()[1]] == [6, 7, 8, 9]
            before = dashboard.trace_snapshot()
        finally:
            await dashboard.aclose()
        dashboard = CheckpointNotebookInference(
            fake_model,
            path,
            resume=True,
            steps=0,
            trace="elbo",
            trace_points=4,
        )
        try:
            dashboard.start()
            await dashboard.wait()
            assert dashboard.trace_snapshot() == before
            dashboard.trace_field.value = "eta_updates"
            dashboard.trace_phase.value = "adapt"
            await dashboard.refresh_chart()
            assert dashboard.monitor_error is None
            assert dashboard.trace_snapshot()[1]
            assert "Trace phase: adapt" in dashboard.trace_view.value
        finally:
            await dashboard.aclose()
        assert dashboard.trace_phase.closed and dashboard.trace_steps.closed

    asyncio.run(exercise())
