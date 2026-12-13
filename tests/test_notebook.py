"""Notebook state, safe cancellation, and bounded trace publication."""

import asyncio
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from pystan import CancellationToken, InferenceCancelled
from pystan._cancel import bind_cancel
from pystan._notebook import _Job, _normalize, _progress_html, _trace_html
from pystan._progress import DrawBatch, HistoryBatch, ProgressEvent
from pystan.compatibility import NotebookInference


def test_cancel_token():
    native = SimpleNamespace(request=lambda: calls.append("native"))
    calls = []
    token = CancellationToken()
    with pytest.raises(InferenceCancelled):
        with bind_cancel(token, native):
            token.request()
            raise RuntimeError("Stan service failed: Sampling cancelled")
    assert calls == ["native"] and token.requested
    with pytest.raises(InferenceCancelled):
        with bind_cancel(token, native):
            pytest.fail("Cancelled token started a native service")
    other = CancellationToken()
    with pytest.raises(RuntimeError, match="different failure"):
        with bind_cancel(other, native):
            other.request()
            raise RuntimeError("different failure")
    with bind_cancel(CancellationToken(), native):
        pass


def test_options_and_escaped_output():
    assert _normalize("mcmc", {"warmup": 0, "draws": 5}) == (
        "sample",
        {"iter_warmup": 0, "iter_sampling": 5},
    )
    assert _normalize("vi", {"draws": 10}) == ("variational", {"output_samples": 10})
    with pytest.raises(TypeError, match="only one"):
        _normalize("mcmc", {"warmup": 0, "iter_warmup": 0})
    for options in ({"progress": False}, {"refresh": 0}, {"cancel_token": None}):
        with pytest.raises(ValueError):
            _normalize("mcmc", options)
    with pytest.raises(ValueError, match="Unsupported"):
        _normalize("bad", {})
    markup = _progress_html({1: ProgressEvent(1, "<bad>", 2, None, 2, metrics={"msg": "<script>"})})
    assert "&lt;bad&gt;" in markup and "&lt;script&gt;" in markup
    assert "<progress></progress>" in markup
    trace = _trace_html("<bad>", {1: ((1, -1.7e308), (2, np.nan), (3, 1.7e308))}, False)
    assert "&lt;bad&gt;" in trace and "M40.00,155.00 M560.00,25.00" in trace
    assert "nan" not in trace and "inf" not in trace
    assert "not present" in _trace_html("missing", {}, True)


def test_background_job_and_cancelled_waiter():
    async def run():
        event = threading.Event()
        released = threading.Event()
        caller = threading.get_ident()

        def sample(data, *, progress, on_draws, cancel_token):
            assert threading.get_ident() != caller
            event.set()
            while not released.wait(0.01):
                cancel_token.check()
            progress(ProgressEvent(2, "done", 8, 8, 8))
            values = np.arange(8.0)[:, None]
            on_draws(DrawBatch(2, 0, 8, 3, ("x",), values))
            return "fit"

        job = _Job(asyncio.get_running_loop(), sample, {}, {}, "x", 3)
        try:
            assert await asyncio.to_thread(event.wait, 5)
            waiter = asyncio.create_task(job.wait())
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert not job.future.cancelled()
            released.set()
            assert await job.wait() == "fit"
            events, tails, missing = job.snapshot()
            assert events[2].completed == 8
            assert tails == {2: ((3, 5.0), (4, 6.0), (5, 7.0))}
            assert not missing
        finally:
            released.set()
            await job.wait()

    asyncio.run(run())


@pytest.fixture
def widget_stub(monkeypatch):
    """Exercise the controller without assuming an optional frontend package.

    This is deliberately separate from the real-widget and kernel tests.
    Enforce the important constraint that workers never mutate UI widgets.
    """
    caller = threading.get_ident()

    class Widget:
        def __init__(self, *children, **kwargs):
            self.value = kwargs.pop("value", "")
            self.disabled = False
            self.children = children
            self.closed = False
            self._callback = None
            self.__dict__.update(kwargs)

        def __setattr__(self, name, value):
            assert threading.get_ident() == caller
            super().__setattr__(name, value)

        def on_click(self, callback):
            self._callback = callback

        def click(self):
            if not self.disabled:
                self._callback(self)

        def close(self):
            self.closed = True

    monkeypatch.setitem(
        sys.modules,
        "ipywidgets",
        SimpleNamespace(
            **{
                name: Widget
                for name in (
                    "BoundedIntText",
                    "Dropdown",
                    "Text",
                    "Button",
                    "Layout",
                    "Checkbox",
                    "HTML",
                    "HBox",
                    "VBox",
                )
            }
        ),
    )
    return Widget


class DemoModel:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def optimize(self, data, *, iter, progress, cancel_token):
        self.started.set()
        assert self.release.wait(10), "Test worker was not released"
        for i in range(iter):
            cancel_token.check()
            progress(ProgressEvent(1, "running", i, None, i, method="optimize"))
        progress(ProgressEvent(1, "done", iter, None, iter, method="optimize"))
        return {"iterations": iter}


def _exercise_controller():
    async def run():
        model = DemoModel()
        dashboard = NotebookInference(model, method="optimize", iter=80)
        try:
            dashboard.start_button.click()
            assert dashboard.state == "running"
            assert dashboard.start_button.disabled and not dashboard.stop_button.disabled
            with pytest.raises(RuntimeError, match="already active"):
                dashboard.start()
            assert await asyncio.to_thread(model.started.wait, 10)
            dashboard.stop_button.click()
            assert dashboard.state == "stopping"
            model.release.set()
            with pytest.raises(InferenceCancelled):
                await dashboard.wait()
            assert dashboard.state == "cancelled" and dashboard.result is None
            assert dashboard.stop_button.disabled and not dashboard.start_button.disabled
            dashboard._fields["iter"].value = 2
            dashboard.pause_updates.value = True
            dashboard.start_button.click()
            result = await dashboard.wait()
            assert result == {"iterations": 2} and result is dashboard.result
            assert dashboard.state == "completed"
            assert "done" in dashboard.progress.value  # final refresh overrides freeze
            # A failed run must not destroy the previous completed result.
            dashboard._model = SimpleNamespace(
                optimize=lambda *a, **k: (_ for _ in ()).throw(ValueError("<bad>"))
            )
            dashboard.start()
            with pytest.raises(ValueError, match="bad"):
                await dashboard.wait()
            assert dashboard.state == "failed" and dashboard.result is result
            assert "&lt;bad&gt;" in dashboard.status.value
        finally:
            model.release.set()
            dashboard.close()
        with pytest.raises(RuntimeError, match="closed"):
            dashboard.start()

    asyncio.run(run())


def test_controller_state_without_frontend(widget_stub):
    _exercise_controller()


@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled"])
def test_wait_finalizes_already_done_worker(widget_stub, monkeypatch, outcome):
    """A finished future can be awaited before its done callback executes."""

    async def run():
        loop = asyncio.get_running_loop()
        worker = loop.create_future()
        monkeypatch.setattr(loop, "run_in_executor", lambda *a: worker)
        dashboard = NotebookInference(DemoModel(), method="optimize")
        previous = object()
        dashboard.result = previous
        try:
            dashboard.start()
            if outcome == "completed":
                fit = object()
                worker.set_result(fit)
                assert await dashboard.wait() is fit
                assert dashboard.result is fit
                assert dashboard.error is None
            else:
                error = ValueError("<bad>") if outcome == "failed" else InferenceCancelled("stop")
                worker.set_exception(error)
                with pytest.raises(type(error)) as caught:
                    await dashboard.wait()
                assert caught.value is error
                assert dashboard.result is previous
                assert dashboard.error is error
            assert dashboard.state == outcome
            assert dashboard._timer is None
            assert not dashboard.start_button.disabled and dashboard.stop_button.disabled
        finally:
            dashboard.close()

    asyncio.run(run())


def test_delayed_completion_cannot_finalize_new_run(widget_stub, monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()
        first, second = loop.create_future(), loop.create_future()
        workers = iter((first, second))
        monkeypatch.setattr(loop, "run_in_executor", lambda *a: next(workers))
        dashboard = NotebookInference(DemoModel(), method="optimize")
        try:
            dashboard.start()
            first.set_result(1)
            # The first done callback is queued, not yet executed.
            assert await dashboard.wait() == 1
            dashboard.start()
            timer = dashboard._timer
            barrier = loop.create_future()
            loop.call_soon(barrier.set_result, None)
            await barrier
            assert dashboard.state == "running"
            assert dashboard.result == 1
            assert dashboard._timer is timer and not timer.cancelled()
            assert dashboard.start_button.disabled and not dashboard.stop_button.disabled
            second.set_result(2)
            assert await dashboard.wait() == 2
            assert dashboard.state == "completed" and dashboard.result == 2
        finally:
            if not second.done():
                second.set_result(2)
            dashboard.close()

    asyncio.run(run())


def test_dashboard_waiters_and_unattended_completion(widget_stub):
    async def run():
        model = DemoModel()
        dashboard = NotebookInference(model, method="optimize", iter=2)
        try:
            dashboard.start()
            assert await asyncio.to_thread(model.started.wait, 10)
            entered = asyncio.Event()

            async def wait():
                entered.set()
                return await dashboard.wait()

            waiter = asyncio.create_task(wait())
            await entered.wait()
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert dashboard.state == "running"
            assert not dashboard._job.token.requested
            assert not dashboard._job.future.cancelled()

            async def check():
                result = await dashboard.wait()
                assert dashboard.state == "completed" and dashboard.result is result
                return result

            model.release.set()
            first, second = await asyncio.gather(check(), check())
            assert first is second and first == {"iterations": 2}
            # A user who never awaits wait() must still get a terminal UI.
            dashboard.start()
            finalized = asyncio.Event()
            dashboard._job.future.add_done_callback(lambda _: finalized.set())
            async with asyncio.timeout(10):
                await finalized.wait()
            assert dashboard.state == "completed" and dashboard._timer is None
        finally:
            model.release.set()
            dashboard.close()

    asyncio.run(run())


def test_real_widget_controller():
    pytest.importorskip("ipywidgets")
    _exercise_controller()


def test_dashboard_close_during_run(widget_stub):
    async def run():
        model = DemoModel()
        dashboard = NotebookInference(model, method="optimize", iter=100)
        try:
            dashboard.start()
            assert await asyncio.to_thread(model.started.wait, 10)
            dashboard.close()
            assert dashboard.widget.closed
            model.release.set()
            with pytest.raises(InferenceCancelled):
                await dashboard.wait()
            assert dashboard.state == "cancelled" and dashboard._timer is None
        finally:
            model.release.set()
            dashboard.close()

    asyncio.run(run())


@pytest.mark.parametrize("widgets", [False, True], ids=["async-job", "widget-comms"])
def test_widget_comms_in_real_kernel(widgets):
    """Verify a second kernel cell can run during an active inference job."""
    from pathlib import Path
    from queue import Empty

    if widgets:
        pytest.importorskip("ipywidgets")
    pytest.importorskip("ipykernel")
    jupyter = pytest.importorskip("jupyter_client")
    manager = jupyter.KernelManager(kernel_name="python3")
    client = None
    try:
        manager.start_kernel(cwd=str(Path(__file__).resolve().parents[1]))
        client = manager.client()
        client.start_channels()
        client.wait_for_ready(timeout=30)

        def execute(code):
            msg_id = client.execute(code)
            messages = []
            while True:
                try:
                    msg = client.get_iopub_msg(timeout=30)
                except Empty:
                    pytest.fail("Timed out waiting for the widget kernel")
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                if msg["msg_type"] == "error":
                    pytest.fail("\n".join(msg["content"]["traceback"]))
                messages.append(msg)
                if msg["msg_type"] == "status" and msg["content"]["execution_state"] == "idle":
                    return messages

        setup = (
            "import threading, asyncio\n"
            "from pystan._notebook import _Job\n"
            "from pystan.compatibility import NotebookInference, InferenceCancelled\n"
            "from pystan._progress import ProgressEvent\n"
            "class Demo:\n"
            "    def optimize(self, data, *, iter, progress, cancel_token):\n"
            "        progress(ProgressEvent(1, 'running', 0, None, 0, method='optimize'))\n"
            "        pending = threading.Event()\n"
            "        while True:\n"
            "            cancel_token.check()\n"
            "            pending.wait(.01)\n"
        )
        if widgets:
            messages = execute(
                setup + "dashboard = NotebookInference(Demo(), method='optimize', iter=1000)\n"
                "dashboard.show()\n"
                "dashboard.start_button.click()\n"
            )
            assert any(m["msg_type"] == "comm_open" for m in messages)
            assert any(
                m["msg_type"] == "display_data"
                and "application/vnd.jupyter.widget-view+json" in m["content"]["data"]
                for m in messages
            )
            stop = "assert dashboard.state == 'running'\ndashboard.stop_button.click()\n"
            wait = "    await dashboard.wait()\n"
            finish = "assert dashboard.state == 'cancelled'\ndashboard.close()\n"
        else:
            execute(
                setup
                + "job = _Job(asyncio.get_running_loop(), Demo().optimize, {}, {'iter': 1000}, None, 2)\n"
            )
            stop = "assert not job.future.done()\njob.token.request()\n"
            wait = "    await job.wait()\n"
            finish = "assert job.future.done()\n"
        # A second execution proves the first cell did not block on inference.
        execute(
            stop + "try:\n" + wait + "except InferenceCancelled:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('Expected cancelled run')\n" + finish
        )
    finally:
        if client is not None:
            client.stop_channels()
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)


@pytest.mark.parametrize(
    "method, trace, columns, rows, expected",
    [
        ("optimize", "lp__", ("lp__",), [[1.0], [2.0], [3.0]], ((1, 2.0), (2, 3.0))),
        (
            "variational",
            "elbo",
            ("iteration", "elapsed_seconds", "elbo"),
            [[10, 0.1, -3.0], [20, 0.2, -2.0], [30, 0.3, -1.0]],
            ((20, -2.0), (30, -1.0)),
        ),
    ],
)
def test_history_widget(method, trace, columns, rows, expected, widget_stub):
    async def run():
        def inference(data, *, progress, on_history, cancel_token, **kwargs):
            on_history(HistoryBatch(1, method, 0, len(rows), columns, np.array(rows)))
            progress(ProgressEvent(1, "done", 1, None, 1, method=method))
            return 42

        dashboard = NotebookInference(
            SimpleNamespace(**{method: inference}), method=method, trace=trace, trace_points=2
        )
        try:
            dashboard.start()
            assert await dashboard.wait() == 42
            assert dashboard.trace_snapshot() == {1: expected}
            assert "Iteration" in dashboard.trace_view.value
            assert "Run 1" in dashboard.trace_view.value
        finally:
            dashboard.close()

    asyncio.run(run())


def test_multipath_history_widget(widget_stub):
    async def run():
        def inference(data, *, progress, on_history, cancel_token, **kwargs):
            columns = ("iteration", "log_det_chol_hk", "path__")
            rows = np.array([[0, -2, 2], [0, -3, 1], [1, -1, 2], [1, -2, 1], [2, 0, 2]])
            on_history(HistoryBatch(1, "pathfinder_multi", 0, len(rows), columns, rows))
            progress(ProgressEvent(1, "done", 1, None, 1, method="pathfinder_multi"))
            return 42

        dashboard = NotebookInference(
            SimpleNamespace(pathfinder=inference),
            method="pathfinder",
            trace="log_det_chol_hk",
            trace_points=2,
        )
        try:
            dashboard.start()
            assert await dashboard.wait() == 42
            assert dashboard.trace_snapshot() == {
                1: ((0, -3.0), (1, -2.0)),
                2: ((1, -1.0), (2, 0.0)),
            }
            assert "Path 1" in dashboard.trace_view.value
            assert "Path 2" in dashboard.trace_view.value
        finally:
            dashboard.close()

    asyncio.run(run())


def test_detailed_pathfinder_widget(widget_stub):
    async def run():
        def inference(data, *, progress, on_trace, cancel_token, **kwargs):
            columns = ("iteration", "path", "elbo")
            rows = np.array([[0, 2, np.nan], [0, 1, np.nan], [1, 2, -1], [1, 1, -2], [2, 2, 0]])
            on_trace(HistoryBatch(1, "pathfinder_approximations", 0, len(rows), columns, rows))
            progress(ProgressEvent(1, "done", 1, None, 1, method="pathfinder_multi"))
            return 42

        dashboard = NotebookInference(
            SimpleNamespace(pathfinder=inference),
            method="pathfinder",
            trace="detail:elbo",
            trace_points=2,
        )
        try:
            dashboard.start()
            assert await dashboard.wait() == 42
            traces = dashboard.trace_snapshot()
            assert traces[1][-1] == (1, -2.0)
            assert traces[2] == ((1, -1.0), (2, 0.0))
            assert "Path 1" in dashboard.trace_view.value
            assert "Path 2" in dashboard.trace_view.value
        finally:
            dashboard.close()

    asyncio.run(run())
