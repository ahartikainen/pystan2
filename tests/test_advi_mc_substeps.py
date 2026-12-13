"""Real Stan comparisons of partial ADVI updates and durable MC attempts."""

import asyncio
import json
import os
import struct
import subprocess
import sys
import threading

import numpy as np
import pytest

from pystan._checkpoint import canonical_json, digest, read_checkpoint, write_checkpoint
from pystan.compatibility import (
    CheckpointNotebookInference,
    CheckpointRetention,
    EvaluationKind,
    StanModel,
)
from tests.test_notebook import widget_stub as widget_stub

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]

_CODE = """data { int<lower=1> N; vector[N] y; }
parameters { vector[2] x; }
model { x[1] ~ normal(0, 0.5); x[2] ~ normal(0.7*x[1], 2); y ~ normal(x[1]+x[2], 1); }
generated quantities { real z = normal_rng(x[1], 1); }"""
_DATA = {"N": 3, "y": [0.2, 0.4, -0.3]}
_OPTIONS = dict(
    initial=[0.0, 0.0],
    seed=42,
    eta=0.1,
    adapt_engaged=False,
    eval_elbo=1,
    grad_samples=3,
    elbo_samples=5,
)


@pytest.fixture(scope="module")
def model():
    return StanModel(model_code=_CODE, build_jobs=1, services="variational")


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
@pytest.mark.parametrize("split", range(1, 8))
def test_advi_mc_boundary(model, tmp_path, algorithm, split):
    opts = dict(_OPTIONS, algorithm=algorithm)
    with model.variational_session(_DATA, **opts) as ordinary:
        _, expected_trace = ordinary.advance_traced(3)
        expected = ordinary._native.checkpoint()
        fit = ordinary.result(draws=12, seed=3)
    with model.variational_session(_DATA, **opts) as session:
        before = session.state
        before_fit = session.result(draws=4, seed=3)
        partial, first = session.advance_evaluations_traced(split)
        assert partial.iteration == 0 and partial.update_in_flight
        assert partial.evaluation_attempts == split
        assert partial.evaluation_phase == ("gradient" if split < 3 else "elbo")
        np.testing.assert_array_equal(partial.mean, before.mean)
        np.testing.assert_array_equal(partial.scale, before.scale)
        np.testing.assert_array_equal(session.result(draws=4, seed=3).draws(), before_fit.draws())
        saved = session._native.checkpoint()
        path = session.save(tmp_path / "partial.zip")
        assert partial.to_xarray().attrs["evaluation_attempts"] == split
    with model.load_checkpoint(path) as restored:
        assert restored._native.checkpoint() == saved
        _, rest = restored.advance_traced(3)
        assert not restored.state.update_in_flight
        assert restored._native.checkpoint() == expected
        np.testing.assert_array_equal(
            np.concatenate([first.values, rest.values]), expected_trace.values
        )
        assert restored.result(draws=12, seed=3).draws().tobytes() == fit.draws().tobytes()


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_advi_mc_whole_and_skipped_elbo(model, algorithm):
    opts = dict(_OPTIONS, algorithm=algorithm, eval_elbo=3)
    with model.variational_session(_DATA, **opts) as ordinary:
        ordinary.advance(4)
        expected = ordinary._native.checkpoint()
    with model.variational_session(_DATA, **opts) as session:
        for i in range(1, 5):
            # Excess evaluation budget must never enter the next update.
            state = session.advance_evaluations(1000)
            assert state.iteration == i and not state.update_in_flight
            assert state.elbo_iteration == (3 if i >= 3 else None)
        assert session._native.checkpoint() == expected


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_advi_mc_deferred_eta(model, tmp_path, algorithm):
    opts = dict(
        _OPTIONS,
        algorithm=algorithm,
        adapt_engaged=True,
        adapt_iter=50,
        defer_adaptation=True,
        eval_elbo=3,
        elbo_samples=20,
    )
    with model.variational_session(_DATA, **opts) as ordinary:
        _, expected_trace = ordinary.adapt_traced()
        ordinary.advance(5)
        expected = ordinary._native.checkpoint()
    with model.variational_session(_DATA, **opts) as session:
        _, first = session.adapt_traced(49)
        partial, second = session.advance_evaluations_traced(4)
        assert partial.evaluation_phase == "elbo"
        assert partial.adaptation.updates_completed == 49
        assert partial.adapting and partial.iteration == 0
        path = session.save(tmp_path / "eta.zip")
    with model.load_checkpoint(path) as restored:
        _, third = restored.adapt_traced()
        np.testing.assert_array_equal(
            np.concatenate([first.values, second.values, third.values]), expected_trace.values
        )
        restored.advance(5)
        assert restored._native.checkpoint() == expected


@pytest.fixture(scope="module")
def retry_model():
    code = """parameters { vector[2] x; }
    model { if (x[1] > 0.8) reject("test domain");
    x[1] ~ normal(0,1); x[2] ~ normal(x[1]*0.5, 1); }"""
    return StanModel(model_code=code, build_jobs=1, services="variational")


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_advi_mc_dropped_attempts(retry_model, tmp_path, algorithm):
    opts = dict(_OPTIONS, algorithm=algorithm, eta=0.01, grad_samples=20, elbo_samples=20)
    with retry_model.variational_session(**opts) as ordinary:
        _, expected_trace = ordinary.advance_traced(1)
        expected = ordinary._native.checkpoint()
    traces, tested = [], set()
    with retry_model.variational_session(**opts) as session:
        for _ in range(250):
            before = session.state
            state, trace = session.advance_evaluations_traced(1)
            traces.append(trace.values)
            mc = trace.values[
                np.isin(
                    trace.values[:, 1],
                    [EvaluationKind.ADVI_GRADIENT_SAMPLE, EvaluationKind.ADVI_DENSITY_SAMPLE],
                )
            ]
            assert len(mc) == 1
            if state.update_in_flight:
                assert state.evaluation_attempts == before.evaluation_attempts + 1
                if state.evaluations_dropped and state.evaluation_phase not in tested:
                    tested.add(state.evaluation_phase)
                    path = session.save(tmp_path / "retry.zip", overwrite=True)
                    with retry_model.load_checkpoint(path) as restored:
                        assert restored._native.checkpoint() == session._native.checkpoint()
                        restored.advance(1)
                        assert restored._native.checkpoint() == expected
            else:
                break
        assert tested == {"gradient", "elbo"}
        assert session._native.checkpoint() == expected
        np.testing.assert_array_equal(np.concatenate(traces), expected_trace.values)


def test_advi_mc_retry_exhaustion(tmp_path):
    code = """parameters { real x; } model { if (abs(x) > 1e-12) reject("test domain"); x ~ normal(0,1); }"""
    model = StanModel(model_code=code, build_jobs=1, services="variational")
    opts = dict(_OPTIONS, initial=[0.0], grad_samples=2)
    with model.checkpoint_run(tmp_path / "run", method="vi", **opts) as run:
        state = run.advance_evaluations(5)
        assert state.evaluations_completed == 0 and state.evaluations_dropped == 5
        saved = read_checkpoint(run.checkpoint_path)[1]
        for _ in range(2):
            with pytest.raises(RuntimeError, match="retry limit"):
                run.advance_evaluations(15)
            assert run.status.lifecycle == "failed"
            assert run.verify() == 2
            run.recover()
            assert run.state.evaluations_dropped == 5
            assert read_checkpoint(run.checkpoint_path)[1] == saved


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
@pytest.mark.parametrize("threads", [1, 2])
def test_advi_mc_corrupt_suffix(model, tmp_path, algorithm, threads):
    with model.variational_session(
        _DATA, **_OPTIONS, algorithm=algorithm, threads=threads
    ) as session:
        ordinary = session._native.checkpoint()
        session.advance_evaluations(1)
        raw = session._native.checkpoint()
        meta = session.metadata
    # The completed payload length is the suffix offset; the RNG bytes are
    # fixed width but can vary with its textual representation, so locate the
    # unique versioned marker rather than assume a constant offset.
    offset = raw.rindex(struct.pack("<Q", 0x5053414456494D43))
    assert offset > 0 and len(raw) > len(ordinary)
    good = write_checkpoint(tmp_path / "good.zip", meta, raw)
    for i, malformed in enumerate(
        (raw[:-1], raw + b"x", raw[: offset + 24] + struct.pack("<Q", 3) + raw[offset + 32 :])
    ):
        path = write_checkpoint(tmp_path / f"bad-{i}.zip", meta, malformed)
        with pytest.raises(RuntimeError):
            model.load_checkpoint(path)
        # A failed restore must not poison the service or the valid checkpoint.
        with model.load_checkpoint(good) as restored:
            assert restored._native.checkpoint() == raw
            assert restored.state.evaluation_attempts == 1
            restored.advance_evaluations(1)


def test_advi_mc_journal_cross_process(model, tmp_path):
    with model.variational_session(_DATA, **_OPTIONS) as ordinary:
        _, expected_trace = ordinary.advance_traced(3)
        expected = ordinary._native.checkpoint()
    path = tmp_path / "run"
    with model.checkpoint_run(
        path,
        _DATA,
        method="vi",
        retention=CheckpointRetention(keep_last=1, keep_initial=False),
        **_OPTIONS,
    ) as run:
        events = []

        def stop(event):
            events.append(event)
            run.pause()

        status = run.advance(3, evaluation_block_size=2, native_trace_limit=100, on_progress=stop)
        assert status.committed_budget == 0 and run.state.evaluation_attempts == 2
        assert events[0].phase == "mc_advance" and not events[0].traces
        assert events[0].tasks[0].metrics["mc_attempts"] == 2
        assert run.diagnostics_at(1) == ()
        assert run.verify() == 2
    # Exit after writing the native state and event archive but before publishing
    # the corresponding commit. Recovery must discard the uncommitted attempt.
    script = """
import os, sys
from pystan.compatibility import StanModel
from pystan import _checkpoint_run
model = StanModel(model_code=sys.argv[1], build_jobs=1, services="variational")
with model.resume_run(sys.argv[2]) as run:
    assert run.state.evaluation_attempts == 2
    write = _checkpoint_run._write_file
    def fail(path, payload):
        if path.name == "commit.json": os._exit(77)
        write(path, payload)
    _checkpoint_run._write_file = fail
    run.advance_evaluations(2, native_trace_limit=100)
"""
    result = subprocess.run([sys.executable, "-c", script, _CODE, str(path)], check=False)
    assert result.returncode == 77
    with model.resume_run(path) as run:
        assert run.state.evaluation_attempts == 2
        assert run.verify() == 2
        run.advance(3, evaluation_block_size=2, native_trace_limit=100)
        assert run.state.iteration == run.status.committed_budget == 3
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        assert len(run.retained_checkpoints) == 1
        assert len(list(run.iter_diagnostics())) == 3
        np.testing.assert_array_equal(
            np.concatenate([t.values for t in run.iter_evaluations()]), expected_trace.values
        )
        run.verify()


def test_advi_mc_journal_cursor(model, tmp_path):
    path = tmp_path / "run"
    with model.checkpoint_run(path, _DATA, method="vi", **_OPTIONS) as run:
        run.advance_evaluations(1)
    record = path / "000000000001" / "commit.json"
    value = json.loads(record.read_text())
    value.pop("sha256")
    value["mc_cursor"] = 2
    value["sha256"] = digest(canonical_json(value))
    record.write_bytes(canonical_json(value))
    with pytest.raises(ValueError, match="cursor does not match"):
        model.resume_run(path)


def test_advi_mc_adaptation_journal(model, tmp_path):
    opts = dict(_OPTIONS, adapt_engaged=True, adapt_iter=50, defer_adaptation=True, elbo_samples=20)
    with model.variational_session(_DATA, **opts) as ordinary:
        ordinary.adapt()
        ordinary.advance(1)
        expected = ordinary._native.checkpoint()
    with model.checkpoint_run(tmp_path / "run", _DATA, method="vi", **opts) as run:

        def stop(event):
            assert event.phase == "mc_adapt"
            assert event.tasks[0].completed == 0
            run.pause()

        status = run.adapt(2, evaluation_block_size=1, on_progress=stop)
        assert status.committed_budget == 0 and run.state.adapting
    with model.resume_run(tmp_path / "run") as run:
        status = run.adapt(2, evaluation_block_size=2, trace_steps=True)
        assert status.committed_budget == 2
        assert run.state.adaptation.updates_completed == 2
        run.adapt()
        run.advance(1)
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        run.verify()


def test_advi_mc_notebook(model, tmp_path, widget_stub):
    async def exercise():
        with model.variational_session(_DATA, **_OPTIONS) as ordinary:
            ordinary.advance(2)
            expected = ordinary._native.checkpoint()
            expected_fit = ordinary.result(draws=4, seed=3)
        entered, release = threading.Event(), threading.Event()

        def callback(event):
            if not entered.is_set():
                assert event.phase == "mc_advance"
                entered.set()
                assert release.wait(10)

        dashboard = CheckpointNotebookInference(
            model,
            tmp_path / "run",
            _DATA,
            method="vi",
            steps=2,
            evaluation_block_size=1,
            on_progress=callback,
            result_options={"draws": 4, "seed": 3},
            **_OPTIONS,
        )
        try:
            dashboard.start()
            assert await asyncio.to_thread(entered.wait, 10)
            dashboard.pause()
            release.set()
            assert await dashboard.wait() is None
            assert dashboard.state == "paused" and dashboard.remaining_steps == 2
            assert dashboard.run.state.evaluation_attempts == 1
            dashboard.resume()
            fit = await dashboard.wait()
            assert read_checkpoint(dashboard.run.checkpoint_path)[1] == expected
            np.testing.assert_array_equal(fit.draws(), expected_fit.draws())
        finally:
            release.set()
            await dashboard.aclose()
        assert dashboard.evaluation_block_field.closed

    asyncio.run(exercise())
