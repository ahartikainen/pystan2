"""Progress renderers without requiring a browser or terminal frontend."""

import pytest

from pystan._progress import ProgressEvent, ProgressReporter


def test_rich_terminal(capsys):
    pytest.importorskip("rich")
    reporter = ProgressReporter("rich", [1, 2], 10)
    try:
        reporter.update(ProgressEvent(1, "sampling", 5, 10, 5, metrics={"saved_divergences": 0}))
        reporter.update(ProgressEvent(2, "done", 10, 10, 10))
    finally:
        reporter.close()
    out = capsys.readouterr().out
    assert "Chain 1 sampling" in out
    assert "Chain 2 done" in out


def test_rich_notebook_display_id(monkeypatch):
    pytest.importorskip("rich")
    display_module = pytest.importorskip("IPython.display")
    displayed, updates = [], []

    class Handle:
        def update(self, obj):
            updates.append(obj.data)

    def display(obj, *, display_id):
        assert display_id is True
        displayed.append(obj.data)
        return Handle()

    monkeypatch.setattr(display_module, "display", display)
    reporter = ProgressReporter("rich-notebook", [1, 2], 10)
    reporter.update(ProgressEvent(1, "sampling", 5, 10, 5, metrics={"saved_divergences": 0}))
    reporter.update(ProgressEvent(2, "done", 10, 10, 10))
    reporter.close()
    assert len(displayed) == 1
    assert len(updates) == 2
    assert "sampling" in updates[0]
    assert "done" in updates[1]
    assert "saved_divergences" in updates[0]
    assert "\x1b" not in "".join(displayed + updates)


def test_indeterminate_callback_and_disabled(capsys):
    seen = []
    event = ProgressEvent(3, "running", 2, None, 2, method="optimize")
    reporter = ProgressReporter(seen.append, [3], None, method="optimize")
    reporter.update(event)
    reporter.close()
    assert seen == [event]
    assert event.run_id == 3
    ProgressReporter(False, [3], None).update(event)
    assert capsys.readouterr().out == ""


def test_rich_live_in_real_jupyter_kernel():
    """Verify the actual display protocol; no browser is required."""
    from pathlib import Path
    from queue import Empty

    pytest.importorskip("rich")
    pytest.importorskip("ipykernel")
    jupyter = pytest.importorskip("jupyter_client")
    manager = jupyter.KernelManager(kernel_name="python3")
    client = None
    try:
        manager.start_kernel(cwd=str(Path(__file__).resolve().parents[1]))
        client = manager.client()
        client.start_channels()
        client.wait_for_ready(timeout=30)
        msg_id = client.execute(
            "from pystan._progress import ProgressReporter, ProgressEvent\n"
            "r = ProgressReporter('rich', [1, 2], 10)\n"
            "r.update(ProgressEvent(1, 'sampling', 5, 10, 5))\n"
            "r.update(ProgressEvent(2, 'done', 10, 10, 10))\n"
            "r.close()\n"
        )
        displays, updates = [], []
        while True:
            try:
                message = client.get_iopub_msg(timeout=30)
            except Empty:
                pytest.fail("Timed out waiting for the Jupyter kernel")
            if message.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            kind, content = message["msg_type"], message["content"]
            if kind == "error":
                pytest.fail("\n".join(content["traceback"]))
            if kind in {"display_data", "update_display_data"}:
                assert "text/html" in content["data"]
                entry = content["transient"]["display_id"]
                (displays if kind == "display_data" else updates).append(entry)
            if kind == "status" and content["execution_state"] == "idle":
                break
        assert len(displays) == 1
        assert updates == displays * 2
    finally:
        if client is not None:
            client.stop_channels()
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
