"""Live observations use only published native records; never alter inference."""

import asyncio
import json
from threading import Event

import numpy as np
import pytest
from test_bridge import fake_model  # noqa: F401
from test_modern_api import _mock_model

import pystan
from pystan._modern_execution import InferenceRun
from pystan._progress import DrawBatch, ProgressEvent, ProgressReporter
from pystan._telemetry import _TelemetryBuffer


def _draw_batch(start, stop, chain=1, warmup=2):
    values = np.column_stack((np.arange(start, stop), -np.arange(start, stop))).astype(float)
    values.setflags(write=False)
    return DrawBatch(chain, start, stop, warmup, ("mu", "lp__"), values, "sample")


def test_telemetry_budget_and_snapshot_exports(tmp_path):
    config = pystan.TelemetryConfig("detailed", max_bytes=48, max_batches=2)
    buffer = _TelemetryBuffer(config)
    buffer.add("draws", _draw_batch(0, 5))
    a = buffer.snapshot(())
    assert a.retained_bytes == 48
    assert a.dropped_records == {"draws": 2}
    assert a.draws[0].start == 2
    assert a.tail("mu") == {1: ((1, 2.0), (2, 3.0), (3, 4.0))}
    buffer.add("draws", _draw_batch(5, 6))
    b = buffer.snapshot((ProgressEvent(1, "sampling", 6, 8, 6),))
    assert b.retained_bytes == 16 and b.dropped_records == {"draws": 5}
    assert a.draws[0].start == 2  # existing snapshots are not overwritten
    assert not b.to_numpy()["draws"][0].flags.writeable
    path = b.save(tmp_path / "telemetry.npz")
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        assert meta["batches"]["draws_0"]["start"] == 5
        assert meta["progress"][0]["completed"] == 6
        np.testing.assert_array_equal(archive["draws_0"], [[5, -5]])
    with pytest.raises(FileExistsError):
        b.save(path)
    pytest.importorskip("xarray")
    tree = b.to_datatree()
    assert "posterior" not in tree.children
    assert tree["draws_0"].ds["values"].shape == (1, 2)


@pytest.mark.parametrize(
    "options",
    [{"level": "other"}, {"max_bytes": 0}, {"max_batches": True}, {"native_trace_limit": 1000001}],
)
def test_invalid_config(options):
    with pytest.raises(ValueError):
        pystan.TelemetryConfig(**options)


def test_live_dashboard_without_notebook(monkeypatch):
    ready, release = Event(), Event()

    def operation(run):
        run._observe(ProgressEvent(1, "sampling", 5, 10, 5, metrics={"<bad>": "<script>"}))
        run._observe_batch("draws", _draw_batch(0, 5))
        ready.set()
        assert release.wait(5)
        return 42

    with InferenceRun("sample", operation, telemetry="detailed") as run:
        try:
            assert ready.wait(5)
            view = pystan.LiveDashboard(run, columns=["mu", "<x>"])
            html = view.html()
            assert "<svg" in html and "&lt;script&gt;" in html and "&lt;x&gt;" in html
            assert "<script>" not in html
            view.close()
            assert run.status == "running"
        finally:
            release.set()
        assert run.result(5) == 42


def test_invalid_modes_before_dispatch(monkeypatch):
    model, calls = _mock_model(monkeypatch)
    posterior = model.bind({})
    with pytest.raises(ValueError, match="background"):
        posterior.sample(telemetry="detailed")
    with pytest.raises(ValueError, match="checkpoint"):
        posterior.sample(telemetry="trace", background=True)
    assert [name for name, *_ in calls] == ["bind"]


@pytest.mark.parametrize("mode", ["tqdm", "rich"])
def test_dynamic_progress_tasks_and_totals(mode):
    pytest.importorskip(mode)
    reporter = ProgressReporter(mode, (), None)
    try:
        reporter.update(ProgressEvent(5, "warmup", 4, 10, 4))
        reporter.update(ProgressEvent(5, "sampling", 1, None, 1))
        reporter.update(ProgressEvent(8, "sampling", 2, 10, 2))
        if mode == "tqdm":
            assert reporter.bars[5].n == 1 and reporter.bars[5].total is None
            assert reporter.bars[8].n == 2
        else:
            assert len(reporter.rich.tasks) == 2
            task = next(t for t in reporter.rich.progress.tasks if t.id == reporter.rich.tasks[5])
            assert task.total is None and task.completed == 1
    finally:
        reporter.close()


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,level,kwargs",
    [
        ("sample", "detailed", dict(chains=2, warmup=4, draws=8, save_warmup=True)),
        ("optimize", "trace", dict(max_iterations=20)),
        ("variational", "trace", dict(draws=8, max_iterations=20, eval_elbo=5)),
        ("pathfinder", "trace", dict(paths=2, draws=8, num_elbo_draws=4)),
        ("laplace", "detailed", dict(draws=8, save_history=True)),
    ],
)
def test_bridge_telemetry_matches_unobserved(fake_model, method, level, kwargs):  # noqa: F811
    posterior = pystan.CompiledModel(fake_model).bind({})
    if method == "laplace":
        kwargs = dict(kwargs, mode=posterior.optimize(seed=9, jacobian_adjustment=True))
    call = getattr(posterior, method)
    expected = call(seed=5, **kwargs)
    with call(seed=5, background=True, telemetry=level, **kwargs) as run:
        actual = run.result(10)
        for name in expected:
            np.testing.assert_array_equal(expected[name], actual[name])
        snapshot = run.telemetry
        assert snapshot.progress and snapshot.level == level
        if method != "optimize":
            assert snapshot.draws
        if level == "trace":
            assert snapshot.traces
        assert snapshot.retained_bytes <= 8 * 1024**2
        if method == "sample":
            assert set(snapshot.tail("x")) == set(actual.native_fit.chain_ids)


@pytest.mark.bridge
def test_durable_trace_and_progress(fake_model, tmp_path):  # noqa: F811
    posterior = pystan.CompiledModel(fake_model).bind({})
    options = dict(method="sample", chains=1, warmup=4, seed=2, init=[0.0])
    with posterior.checkpoint_run(tmp_path / "base", **options) as baseline:
        baseline.warmup()
        baseline.advance(6)
        expected = baseline.result()
    with posterior.checkpoint_run(
        tmp_path / "observed", telemetry="trace", progress="tqdm", **options
    ) as run:
        run.warmup(block_size=2)
        run.advance(6, block_size=2, background=True)
        actual = run.result(10)
        np.testing.assert_array_equal(actual["x"], expected["x"])
        assert run.telemetry.evaluations and run.telemetry.history
        assert run.posterior_tail("x", max_points=3)[1][-1][0] == 6
        assert tuple(run.iter_evaluations())
    with posterior.resume(tmp_path / "observed", telemetry="trace", progress="rich") as run:
        run.advance(2)
        assert run.telemetry.evaluations


@pytest.mark.bridge
@pytest.mark.parametrize("chunk_rows", [1, 3, 100])
def test_generated_quantities_chunking(fake_model, chunk_rows):  # noqa: F811
    posterior = pystan.CompiledModel(fake_model).bind({})
    source = posterior.sample(chains=2, warmup=2, draws=7, seed=1)
    expected = posterior.generate_quantities(source, seed=2)
    events = []
    with posterior.generate_quantities(
        source, seed=2, chunk_rows=chunk_rows, background=True, progress=events.append
    ) as run:
        actual = run.result(10)
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
    assert events[-1].completed == events[-1].total == 14
    assert events[1].total == 14 and len(events) >= 4


def test_widget_lifecycle(monkeypatch):
    pytest.importorskip("ipywidgets")
    display = pytest.importorskip("IPython.display")
    monkeypatch.setattr(display, "display", lambda _: None)
    release = Event()

    def work(run):
        assert release.wait(5)
        return 1

    async def check():
        with InferenceRun("sample", work, telemetry="detailed") as run:
            view = run.dashboard(refresh=0.1)
            await asyncio.sleep(0.01)
            assert view._widgets is not None
            view.close()
            assert not run.done
            release.set()
            assert await run.result_async(5) == 1

    try:
        asyncio.run(check())
    finally:
        release.set()


def test_pathfinder_grouping_and_observer_rates(monkeypatch):
    from pystan import _telemetry
    from pystan._modern_execution import RunHistoryBatch

    times = iter([10.0, 12.0, 14.0])
    monkeypatch.setattr(_telemetry.time, "monotonic", lambda: next(times))
    buffer = _TelemetryBuffer(pystan.TelemetryConfig("trace"))
    buffer.observe(ProgressEvent(1, "running", 2, None, 2))
    buffer.observe(ProgressEvent(1, "running", 8, None, 8))
    assert buffer.snapshot(()).task_rates[1]["completed_per_second"] == 3
    buffer.observe(ProgressEvent(1, "done", 8, 8, 8))
    assert buffer.snapshot(()).task_rates[1]["completed_per_second"] is None
    rows = np.array([[0, 2, -3], [0, 1, -2], [4, 2, -1], [4, 1, -0.5]], dtype=float)
    rows.setflags(write=False)
    buffer.add(
        "traces",
        RunHistoryBatch(
            1, "pathfinder_approximations", ("iteration", "path", "elbo"), rows, start=0, stop=4
        ),
    )
    assert buffer.snapshot(()).tail("elbo", category="traces") == {
        1: ((0, -2), (4, -0.5)),
        2: ((0, -3), (4, -1)),
    }


def test_display_coalescing_flushes_latest(monkeypatch):
    from pystan import _progress

    monkeypatch.setattr(_progress.time, "monotonic", lambda: 10.0)
    reporter = ProgressReporter(False, (), None, min_interval=0.25)
    reporter.enabled = True
    reporter.mode = "tqdm"
    rendered = []
    monkeypatch.setattr(reporter, "_render", rendered.append)
    for i in range(1, 5):
        reporter.update(ProgressEvent(1, "sampling", i, 5, i))
    assert [event.completed for event in rendered] == [1]
    reporter.close()
    assert [event.completed for event in rendered] == [1, 4]


@pytest.mark.bridge
def test_durable_draw_stream_offsets(fake_model, tmp_path):  # noqa: F811
    posterior = pystan.CompiledModel(fake_model).bind({})
    with posterior.checkpoint_run(
        tmp_path / "journal", chains=2, warmup=3, seed=2, init=[0.0]
    ) as run:
        run.warmup(block_size=2)
        run.advance(5, block_size=2)
        warmup = tuple(run.iter_draws(phase="warmup"))
        draws = tuple(run.iter_draws())
        for task in (1, 2):
            chain = [b for b in draws if b.chain_id == task]
            assert [b.start for b in chain] == [0, 2, 4]
            assert chain[-1].stop == 5
            assert all(b.warmup_rows == 0 for b in chain)
            rows = np.concatenate([b.values[:, b.columns.index("x")] for b in chain])
            np.testing.assert_array_equal(rows, run.result()["x"][task - 1])
            assert sum(len(b.values) for b in warmup if b.chain_id == task) == 3
        assert "<svg" in pystan.LiveDashboard(run, columns="x").html()


@pytest.mark.bridge
def test_trace_seen_and_callback_preserved(fake_model):  # noqa: F811
    posterior = pystan.CompiledModel(fake_model).bind({})
    batches = []
    with posterior.optimize(
        seed=4,
        background=True,
        telemetry=pystan.TelemetryConfig("trace", native_trace_limit=2),
        on_trace=batches.append,
    ) as run:
        fit = run.result(10)
        assert fit.trace_seen == 4 and fit.trace_truncated
        assert len(fit.trace_array) == 2 and fit.trace_columns
        assert not fit.trace_array.flags.writeable
        np.testing.assert_array_equal(batches[0].values, run.telemetry.traces[0].values)


@pytest.mark.bridge
def test_observability_benchmark_fixture(fake_model):  # noqa: F811
    from benchmarks.observability_overhead import benchmark

    with pystan.CompiledModel(fake_model).bind({}) as posterior:
        report = benchmark(posterior, repetitions=2, chains=2, warmup=3, draws=5, seed=4)
    assert report["numerical_equivalence"] and len(report["runs"]) == 6
    assert all(row["wall_seconds"] > 0 for row in report["runs"])
    assert all(
        row["retained_bytes"] > 0 for row in report["runs"] if row["mode"] == "background_detailed"
    )
