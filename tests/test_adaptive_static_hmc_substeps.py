"""Real Stan: trajectory suspension across static HMC adaptation windows."""

import asyncio
import json
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from pystan._checkpoint import canonical_json, digest, read_checkpoint
from pystan.compatibility import CheckpointNotebookInference, CheckpointRetention, StanModel
from tests.test_notebook import widget_stub as widget_stub

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]

_CODE = """parameters { vector[2] x; }
    model { x[1] ~ normal(0, 0.5); x[2] ~ normal(0.7*x[1], 2); }
    generated quantities { real y = normal_rng(x[1], 1); }"""
_OPTIONS = dict(
    algorithm="static",
    initial={"x": [0.1, -0.2]},
    seed=42,
    chain_id=3,
    stepsize=0.2,
    int_time=0.7,
    num_warmup=40,
    adapt_init_buffer=5,
    adapt_term_buffer=5,
    adapt_window=5,
)


@pytest.fixture(scope="module")
def model():
    return StanModel(model_code=_CODE, build_jobs=1, services="static_hmc")


def _draw(session, phase, count=1):
    if phase == "warmup":
        return session._warmup(count, raw_fit=True, trace_limit=100000)
    return session.advance_traced(count, max_events=100000)


@pytest.mark.parametrize("metric", ["unit_e", "diag_e", "dense_e"])
@pytest.mark.parametrize("jitter", [0.0, 0.15])
def test_adaptive_static_every_transition(model, tmp_path, metric, jitter):
    opts = dict(_OPTIONS, metric=metric, stepsize_jitter=jitter)
    expected = []
    metrics = set()
    stepsizes = set()
    with model.sampler(**opts) as ordinary:
        metrics.add(ordinary.state.inverse_metric.tobytes())
        for i in range(45):
            phase = "warmup" if i < 40 else "posterior"
            fit, trace = _draw(ordinary, phase)
            expected.append((ordinary._native.checkpoint(), fit.draws(), trace.values))
            metrics.add(ordinary.state.inverse_metric.tobytes())
            stepsizes.add(ordinary.state.step_size)
    assert len(stepsizes) > 2
    assert (len(metrics) > 1) == (metric != "unit_e")
    path = tmp_path / "partial.zip"
    # Restart at the first (even iterations) or last (odd) full leapfrog in
    # every transition. This includes metric updates and the final warmup.
    session = model.sampler(**opts)
    try:
        for i, (checkpoint, expected_draw, expected_trace) in enumerate(expected):
            before = session.state
            phase = "warmup" if i < 40 else "posterior"
            cursor = 1 if i % 2 == 0 else before.leapfrog_steps
            partial, first = session.advance_leapfrogs_traced(cursor, max_events=100000)
            assert first.phase == ("warmup_leapfrog" if i < 40 else "leapfrog")
            assert partial.iteration == before.iteration == i
            assert partial.leapfrogs_completed == cursor
            assert partial.step_size == before.step_size
            assert partial.inverse_metric.tobytes() == before.inverse_metric.tobytes()
            assert partial.position.tobytes() == before.position.tobytes()
            assert partial.trajectory_ready == (cursor == before.leapfrog_steps)
            saved = session._native.checkpoint()
            session.save(path, overwrite=True)
            session.close()
            session = model.load_checkpoint(path)
            assert session._native.checkpoint() == saved
            fit, rest = _draw(session, phase)
            assert session._native.checkpoint() == checkpoint, (metric, jitter, i)
            assert fit.draws().tobytes() == expected_draw.tobytes()
            assert np.concatenate([first.values, rest.values]).tobytes() == expected_trace.tobytes()
            assert not session.state.trajectory_in_flight
    finally:
        session.close()


def test_adaptive_static_journal_recovery(model, tmp_path):
    opts = dict(_OPTIONS, metric="dense_e", stepsize_jitter=0.15)
    with model.sampler(**opts) as ordinary:
        warm, warm_trace = _draw(ordinary, "warmup", 40)
        posterior, posterior_trace = _draw(ordinary, "posterior", 4)
        expected = ordinary._native.checkpoint()
    path = tmp_path / "run"
    with model.checkpoint_run(
        path,
        method="sampler",
        retention=CheckpointRetention(keep_last=1, keep_initial=False),
        **opts,
    ) as run:
        run.warmup(9, native_trace_limit=100000)
        events = []

        def stop(event):
            events.append(event)
            run.pause()

        status = run.warmup(leapfrog_block_size=1, native_trace_limit=100000, on_progress=stop)
        assert status.committed_budget == 0
        assert run.state.warmup_completed == 9
        assert events[0].phase == "warmup_leapfrog"
        assert events[0].tasks[0].completed == 9
        assert events[0].tasks[0].total == 40
        assert not events[0].traces
        assert run.state.trajectory_in_flight
        assert run.diagnostics_at(run.status.committed_blocks) == ()
        saved = read_checkpoint(run.checkpoint_path)[1]
        with pytest.raises(ValueError, match="warmup"):
            run.advance(1, leapfrog_block_size=1)
    script = """
import os, sys
from pystan.compatibility import StanModel
from pystan import _checkpoint_run
model = StanModel(model_code=sys.argv[1], build_jobs=1, services="static_hmc")
with model.resume_run(sys.argv[2]) as run:
    assert run.state.warmup_completed == 9 and run.state.trajectory_in_flight
    write = _checkpoint_run._write_file
    def fail(path, payload):
        if path.name == "commit.json": os._exit(78)
        write(path, payload)
    _checkpoint_run._write_file = fail
    run.warmup(1, leapfrog_block_size=1)
"""
    result = subprocess.run([sys.executable, "-c", script, _CODE, str(path)], check=False)
    assert result.returncode == 78
    with model.resume_run(path) as run:
        assert read_checkpoint(run.checkpoint_path)[1] == saved
        run.warmup(leapfrog_block_size=5, native_trace_limit=100000)
        assert run.state.warmup_remaining == 0
        run.advance(4, leapfrog_block_size=5, native_trace_limit=100000)
        fit = run.fit()
        assert fit.num_draws_warmup == 40 and fit.num_draws_sampling == 4
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        assert (
            fit.draws(inc_warmup=True).tobytes()
            == np.concatenate([warm.draws(), posterior.draws()]).tobytes()
        )
        assert len(run.retained_checkpoints) == 1
        assert (
            np.concatenate([t.values for t in run.iter_evaluations()]).tobytes()
            == np.concatenate([warm_trace.values, posterior_trace.values]).tobytes()
        )
        run.verify()
    with model.resume_run(path) as run:
        assert run.state.iteration == 44
        run.advance_leapfrogs(1)
        assert run.state.trajectory_in_flight and not run.state.adapting
    with model.resume_run(path) as run:
        run.advance(1)
        assert run.state.iteration == 45


def test_adaptive_static_journal_wrong_phase(model, tmp_path):
    path = tmp_path / "run"
    with model.checkpoint_run(path, method="sampler", **_OPTIONS) as run:
        run.advance_leapfrogs(1)
    commit = path / "000000000001" / "commit.json"
    record = json.loads(commit.read_text())
    record.pop("sha256")
    record["phase"] = "leapfrog"
    record["sha256"] = digest(canonical_json(record))
    commit.write_bytes(canonical_json(record))
    with pytest.raises(ValueError, match="cursor does not match"):
        model.resume_run(path)


def test_adaptive_static_notebook(model, tmp_path, widget_stub):
    opts = dict(_OPTIONS, num_warmup=12, metric="unit_e")
    with model.sampler(**opts) as ordinary:
        warm, _ = _draw(ordinary, "warmup", 12)
        posterior = ordinary.advance(2)
        expected = ordinary._native.checkpoint()
    entered, release = threading.Event(), threading.Event()

    def callback(event):
        if not entered.is_set():
            assert event.phase == "warmup_leapfrog"
            entered.set()
            assert release.wait(10)

    async def exercise():
        dashboard = CheckpointNotebookInference(
            model,
            tmp_path / "run",
            method="sampler",
            steps=2,
            leapfrog_block_size=1,
            on_progress=callback,
            **opts,
        )
        try:
            dashboard.start()
            assert await asyncio.to_thread(entered.wait, 10)
            dashboard.pause()
            release.set()
            assert await dashboard.wait() is None
            assert dashboard.state == "paused"
            assert dashboard.remaining_steps == 2
            assert dashboard.run.state.warmup_completed == 0
            assert dashboard.run.state.trajectory_in_flight
            dashboard.resume()
            fit = await dashboard.wait()
            assert dashboard.state == "completed"
            assert dashboard.remaining_steps == 0
            assert read_checkpoint(dashboard.run.checkpoint_path)[1] == expected
            assert (
                fit.draws(inc_warmup=True).tobytes()
                == np.concatenate([warm.draws(), posterior.draws()]).tobytes()
            )
        finally:
            release.set()
            await dashboard.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("metric", ["unit_e", "diag_e", "dense_e"])
def test_adaptive_static_short_warmup(model, tmp_path, metric):
    # Stan skips metric estimation for warmup < 20. The final dual-averaging
    # epsilon is still finalized, and the actual L is stored independently.
    opts = dict(_OPTIONS, metric=metric, num_warmup=1)
    with model.sampler(**opts) as ordinary:
        warm, _ = _draw(ordinary, "warmup")
        tuning = ordinary.state
        posterior = ordinary.advance(3)
        expected = ordinary._native.checkpoint()
    path = tmp_path / "short.zip"
    with model.sampler(**opts) as session:
        partial = session.advance_leapfrogs(2**31 - 1)
        assert partial.trajectory_ready and partial.warmup_remaining == 1
        session.save(path)
    with model.load_checkpoint(path) as restored:
        actual, _ = _draw(restored, "warmup")
        assert actual.draws().tobytes() == warm.draws().tobytes()
        assert restored.state.leapfrog_steps == tuning.leapfrog_steps
        assert restored.state.step_size == tuning.step_size
        restored.advance_leapfrogs(1)
        assert restored.advance(3).draws().tobytes() == posterior.draws().tobytes()
        assert restored._native.checkpoint() == expected
