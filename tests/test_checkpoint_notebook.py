"""Widget controllers and persistent native state, including interrupted requests."""

import asyncio
import threading
from pathlib import Path

import numpy as np
import pytest
from filelock import Timeout

from pystan import _checkpoint_run
from pystan._checkpoint import read_checkpoint
from pystan.compatibility import CheckpointNotebookInference
from tests.test_bridge import fake_model as fake_model
from tests.test_notebook import widget_stub as widget_stub


async def _until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.005)


@pytest.mark.bridge
def test_persistent_dashboard_exact_pause_resume(fake_model, widget_stub, tmp_path, monkeypatch):
    """Pause in a known warmup and posterior block, then continue without restarting."""

    async def exercise():
        path = tmp_path / "run"
        options = dict(seed=19, chain_ids=[3, 5], num_warmup=7, parallel_chains=2)
        with fake_model.samplers(**options) as baseline:
            baseline.warmup(7)
            expected = baseline.advance(13)
            baseline.save(tmp_path / "expected.zip")
        warm_started, warm_release = threading.Event(), threading.Event()
        sample_started, sample_release = threading.Event(), threading.Event()
        original = fake_model.checkpoint_run

        def create(*args, **kwargs):
            assert threading.get_ident() != caller
            run = original(*args, **kwargs)
            warmup, sample = run._session._warmup, run._session.advance

            def held_warmup(*args, **kw):
                warm_started.set()
                assert warm_release.wait(10)
                return warmup(*args, **kw)

            def held_sample(*args, **kw):
                sample_started.set()
                assert sample_release.wait(10)
                return sample(*args, **kw)

            run._session._warmup = held_warmup
            run._session.advance = held_sample
            return run

        caller = threading.get_ident()
        monkeypatch.setattr(fake_model, "checkpoint_run", create)
        dashboard = CheckpointNotebookInference(
            fake_model, path, steps=9, block_size=2, trace="x", trace_points=4, **options
        )
        try:
            dashboard.start_button.click()
            assert await asyncio.to_thread(warm_started.wait, 10)
            assert dashboard.state == "running"
            assert dashboard.start_button.disabled
            dashboard.pause_button.click()
            assert dashboard.state == "pausing"
            warm_release.set()
            assert await dashboard.wait() is None
            assert dashboard.state == "paused"
            assert dashboard.remaining_steps == 9
            assert dashboard.run.state[0].warmup_completed == 2
            assert not dashboard.resume_button.disabled and dashboard.more_button.disabled
            assert dashboard.steps_field.disabled
            # Export the exact committed boundary, not the in-progress native context.
            snapshot = await dashboard.save_checkpoint(tmp_path / "warmup.zip")
            assert snapshot.read_bytes() == dashboard.run.checkpoint_path.read_bytes()
            assert await dashboard.save_checkpoint() == dashboard.run.checkpoint_path
            with pytest.raises(FileExistsError):
                await dashboard.save_checkpoint(snapshot)
            dashboard.resume_button.click()
            assert await asyncio.to_thread(sample_started.wait, 10)
            dashboard.pause_button.click()
            sample_release.set()
            first = await dashboard.wait()
            assert first.num_draws_sampling == 2
            assert dashboard.remaining_steps == 7
            assert dashboard.trace_snapshot()[3][-1][0] == 2
            dashboard.block_field.value = 3
            dashboard.resume_button.click()
            middle = await dashboard.wait()
            assert middle.num_draws_sampling == 9
            assert dashboard.state == "completed" and not dashboard.more_button.disabled
            assert dashboard.more_button.description == "More draws"
            dashboard.steps_field.value = 4
            dashboard.more_button.click()
            final = await dashboard.wait()
            assert final.num_draws_sampling == 13
            assert final.num_draws_warmup == 7
            np.testing.assert_array_equal(final.draws(), expected.draws())
            assert (
                read_checkpoint(dashboard.run.checkpoint_path)[1]
                == read_checkpoint(tmp_path / "expected.zip")[1]
            )
            for i, chain in enumerate(final.chain_ids):
                assert dashboard.trace_snapshot()[chain] == tuple(
                    zip(range(10, 14), final["x"][-4:, i], strict=True)
                )
            assert dashboard.progress_snapshot()[5]["posterior"] == 13
            assert "Committed blocks" in dashboard.progress.value
            assert dashboard.monitor_error is None
            assert first.num_draws_sampling == 2 and middle.num_draws_sampling == 9
        finally:
            warm_release.set()
            sample_release.set()
            await dashboard.aclose()
        assert dashboard.state == "closed"
        assert dashboard.widget.closed
        with fake_model.resume_run(path) as restored:
            np.testing.assert_array_equal(restored.fit().draws(), expected.draws())

    asyncio.run(exercise())


@pytest.mark.bridge
def test_dashboard_reopen_and_trace(fake_model, widget_stub, tmp_path):
    async def exercise():
        path = tmp_path / "run"
        with fake_model.checkpoint_run(path, method="sampler", chain_id=8, seed=3) as run:
            run.advance(6, block_size=2)
            expected = run.fit()
        dashboard = CheckpointNotebookInference(
            fake_model, path, resume=True, steps=0, trace="x", trace_points=3
        )
        try:
            dashboard.start()
            fit = await dashboard.wait()
            assert fit.num_draws_sampling == 6
            np.testing.assert_array_equal(fit.draws(), expected.draws())
            assert dashboard.trace_snapshot()[8] == tuple(
                zip(range(4, 7), expected["x"][-3:, 0], strict=True)
            )
            dashboard.trace_field.value = "unknown"
            dashboard.pause_updates.value = True
            dashboard.more_draws(2)
            await dashboard.wait()
            assert "not present" in dashboard.trace_view.value
            dashboard.trace_field.value = "x"
            dashboard.more_draws(1)
            await dashboard.wait()
            assert dashboard.trace_snapshot()[8][-1][0] == 9
            assert dashboard.progress_snapshot()[8]["posterior"] == 9
            with pytest.raises(Timeout):
                fake_model.resume_run(path)
            export = tmp_path / "snapshot.zip"
            dashboard.checkpoint_field.value = str(export)
            dashboard.save_button.click()
            await _until(lambda: dashboard._save_task.done())
            assert export.read_bytes() == dashboard.run.checkpoint_path.read_bytes()
            assert "Saved native checkpoint" in dashboard.checkpoint_status.value
        finally:
            await dashboard.aclose()

    asyncio.run(exercise())


@pytest.mark.bridge
def test_dashboard_failed_block_recovery(fake_model, widget_stub, tmp_path, monkeypatch):
    async def exercise():
        path = tmp_path / "run"
        with fake_model.sampler(seed=5) as baseline:
            expected = baseline.advance(10)
        dashboard = CheckpointNotebookInference(
            fake_model, path, method="sampler", seed=5, steps=3, block_size=2, num_warmup=0
        )
        try:
            dashboard.start()
            old = await dashboard.wait()
            original = _checkpoint_run._write_fit
            calls = 0

            def fail_second(*args):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("<failed write>")
                return original(*args)

            with monkeypatch.context() as m:
                m.setattr(_checkpoint_run, "_write_fit", fail_second)
                dashboard.more_draws(7)
                with pytest.raises(OSError, match="failed write"):
                    await dashboard.wait()
            assert dashboard.state == "failed"
            assert dashboard.remaining_steps == 5
            assert dashboard.run.state.iteration == 5
            assert dashboard.result is old
            assert "&lt;failed write&gt;" in dashboard.status.value
            assert not dashboard.resume_button.disabled and dashboard.more_button.disabled
            dashboard.resume()
            fit = await dashboard.wait()
            assert fit.num_draws_sampling == 10
            np.testing.assert_array_equal(fit.draws(), expected.draws())
        finally:
            await dashboard.aclose()

    asyncio.run(exercise())


@pytest.mark.bridge
def test_dashboard_close_during_preparation(fake_model, widget_stub, tmp_path, monkeypatch):
    async def exercise():
        entered, release = threading.Event(), threading.Event()
        original = fake_model.checkpoint_run

        def create(*args, **kwargs):
            entered.set()
            assert release.wait(10)
            return original(*args, **kwargs)

        monkeypatch.setattr(fake_model, "checkpoint_run", create)
        path = tmp_path / "run"
        dashboard = CheckpointNotebookInference(fake_model, path, method="sampler", seed=3)
        dashboard.start()
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            waiter = asyncio.create_task(dashboard.wait())
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert dashboard.state == "running"
            dashboard.close()
            assert dashboard.widget.closed
            assert not dashboard._task.done()
        finally:
            release.set()
            await dashboard.aclose()
        assert dashboard.state == "closed"
        assert dashboard.run.status.lifecycle == "closed"
        with fake_model.resume_run(path) as run:
            assert run.state.iteration == 0

    asyncio.run(exercise())


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,options,result_options,trace",
    [
        ("optimizer", {}, {}, "lp__"),
        ("vi", {"adapt_iter": 3, "eval_elbo": 1}, {"draws": 5, "seed": 13}, "elbo"),
        ("pathfinder", {}, {"draws": 5, "seed": 13}, "best_elbo"),
        ("pathfinders", {"num_paths": 2}, {"draws": 5, "seed": 13}, "lp"),
    ],
)
def test_dashboard_other_methods(
    fake_model, widget_stub, tmp_path, method, options, result_options, trace
):
    async def exercise():
        kw = dict(options, seed=42, initial=[2.5])
        baseline_options = {**kw, "defer_adaptation": True} if method == "vi" else kw
        with fake_model.checkpoint_run(
            tmp_path / "baseline", method=method, **baseline_options
        ) as baseline:
            if method == "vi" and baseline.state.adapting:
                baseline.adapt()
            baseline.advance(7)
            expected = baseline.result(**result_options)
        # The synthetic model has distinct eager and deferred adaptation paths.
        # Compare identical deferred training, including exact continuation.
        dashboard = CheckpointNotebookInference(
            fake_model,
            tmp_path / "run",
            method=method,
            steps=3,
            block_size=2,
            trace=trace,
            result_options=result_options,
            **kw,
        )
        try:
            dashboard.start()
            await dashboard.wait()
            dashboard.more_steps(4)
            result = await dashboard.wait()
            assert dashboard.state == "completed"
            assert dashboard.monitor_error is None
            assert "Observed committed states" in dashboard.trace_view.value
            assert dashboard.trace_snapshot()
            if method == "optimizer":
                np.testing.assert_array_equal(result.to_numpy(), expected.to_numpy())
            else:
                np.testing.assert_array_equal(result.draws(), expected.draws())
        finally:
            await dashboard.aclose()

    asyncio.run(exercise())


@pytest.mark.bridge
def test_dashboard_manual_result_and_model_entrypoint(
    fake_model, widget_stub, tmp_path, monkeypatch
):
    async def exercise():
        monkeypatch.setattr(CheckpointNotebookInference, "show", lambda self: self)
        dashboard = fake_model.notebook(
            checkpoint_dir=tmp_path / "run",
            method="sampler",
            num_warmup=0,
            steps=4,
            auto_result=False,
            auto_start=True,
            trace="x",
        )
        try:
            assert isinstance(dashboard, CheckpointNotebookInference)
            assert await dashboard.wait() is None
            fit = await asyncio.to_thread(dashboard.run.result, draws_path=tmp_path / "fit.npy")
            assert fit.num_draws_sampling == 4
            assert Path(tmp_path / "fit.npy").is_file()
            assert dashboard.trace_snapshot()[1][-1][0] == 4
        finally:
            await dashboard.aclose()
        with pytest.raises(ValueError, match="Reopening uses saved"):
            CheckpointNotebookInference(fake_model, tmp_path / "run", resume=True, seed=3)
        with pytest.raises(ValueError, match="auto_result=False"):
            CheckpointNotebookInference(
                fake_model, tmp_path / "other", result_options={"draws_path": "fit.npy"}
            )

    asyncio.run(exercise())


@pytest.mark.bridge
def test_dashboard_pause_during_advi_adaptation(fake_model, widget_stub, tmp_path, monkeypatch):
    async def exercise():
        options = dict(seed=5, adapt_iter=4, defer_adaptation=True, algorithm="fullrank")
        with fake_model.variational_session(**options) as baseline:
            baseline.adapt()
            baseline.advance(6)
            expected = baseline.result(draws=4, seed=13)
            baseline.save(tmp_path / "expected.zip")
        entered, release = threading.Event(), threading.Event()
        original = fake_model.checkpoint_run

        def create(*args, **kwargs):
            run = original(*args, **kwargs)
            adapt = run._session.adapt

            def held(n):
                entered.set()
                assert release.wait(10)
                return adapt(n)

            run._session.adapt = held
            return run

        monkeypatch.setattr(fake_model, "checkpoint_run", create)
        dashboard = CheckpointNotebookInference(
            fake_model,
            tmp_path / "run",
            method="vi",
            steps=6,
            block_size=2,
            result_options={"draws": 4, "seed": 13},
            **options,
        )
        try:
            dashboard.start()
            assert await asyncio.to_thread(entered.wait, 10)
            # The export made during an in-flight block is still generation zero.
            original_checkpoint = dashboard.run.checkpoint_path
            copied = await dashboard.save_checkpoint(tmp_path / "during-adaptation.zip")
            assert copied.read_bytes() == original_checkpoint.read_bytes()
            dashboard.pause()
            release.set()
            assert await dashboard.wait() is None
            assert dashboard.state == "paused"
            assert dashboard.remaining_steps == 6
            assert dashboard.run.state.adapting
            assert dashboard.run.state.iteration == 0
            dashboard.resume()
            fit = await dashboard.wait()
            assert not dashboard.run.state.adapting
            np.testing.assert_array_equal(fit.draws(), expected.draws())
            assert (
                read_checkpoint(dashboard.run.checkpoint_path)[1]
                == read_checkpoint(tmp_path / "expected.zip")[1]
            )
        finally:
            release.set()
            await dashboard.aclose()

    asyncio.run(exercise())


@pytest.mark.bridge
def test_dashboard_real_widgets(fake_model, tmp_path):
    pytest.importorskip("ipywidgets")

    async def exercise():
        dashboard = CheckpointNotebookInference(
            fake_model,
            tmp_path / "run",
            method="sampler",
            steps=4,
            num_warmup=0,
            trace="lp__",
        )
        try:
            dashboard.start_button.click()
            fit = await dashboard.wait()
            assert fit.num_draws_sampling == 4
            assert not dashboard.more_button.disabled
            assert "Saved draw" in dashboard.trace_view.value
        finally:
            await dashboard.aclose()

    asyncio.run(exercise())
