"""Real Stan comparisons of deferred initial and metric-window step-size probes."""

import os

import numpy as np
import pytest

from pystan.compatibility import EvaluationKind
from tests.test_nuts_substeps import model as model

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]
_DATA = {"bound": 0.8}
_OPTIONS = dict(
    initial=[0.1, -0.2],
    seed=42,
    stepsize=0.15,
    stepsize_jitter=0.15,
    num_warmup=40,
    adapt_init_buffer=5,
    adapt_term_buffer=5,
    adapt_window=5,
)


def _options(algorithm, metric):
    return dict(
        _OPTIONS,
        algorithm=algorithm,
        metric=metric,
        **({"int_time": 0.7} if algorithm == "static" else {"max_depth": 5}),
    )


def _restore(model, session, path):
    raw = session._native.checkpoint()
    session.save(path, overwrite=True)
    session.close()
    session = model.load_checkpoint(path)
    assert session._native.checkpoint() == raw
    return session


@pytest.mark.parametrize("algorithm", ["static", "nuts"])
@pytest.mark.parametrize("metric", ["unit_e", "diag_e", "dense_e"])
def test_stepsize_every_probe(model, tmp_path, algorithm, metric):
    options = _options(algorithm, metric)
    session = model.sampler(_DATA, **options, defer_stepsize_search=True)
    path = tmp_path / "search.zip"
    try:
        with model.sampler(_DATA, **options) as ordinary:
            assert session.state.stepsize_search_phase == "initial"
            session = _restore(model, session, path)
            count = 0
            while session.state.stepsize_search_active:
                state, trace = session.advance_stepsize_evaluations_traced(1)
                assert state.iteration == 0
                assert trace.seen == 1
                assert trace.values[0, 1] == EvaluationKind.STEPSIZE_PROBE
                count += 1
                session = _restore(model, session, path)
                assert count < 100
            assert count >= 2
            assert session._native.checkpoint() == ordinary._native.checkpoint()
            windows = probes = 0
            for i in range(40):
                fit, expected_trace = ordinary._warmup(1, raw_fit=True, trace_limit=100000)
                before = session.state
                parts = []
                while not session.state.trajectory_ready:
                    state, trace = session.advance_leapfrogs_traced(4, max_events=100000)
                    parts.append(trace.values)
                state, trace = session.advance_stepsize_evaluations_traced(1)
                assert state.pending_warmup_draw
                assert state.iteration == i
                np.testing.assert_array_equal(state.position, before.position)
                windows += int(state.stepsize_search_active)
                probes += trace.seen
                session = _restore(model, session, path)
                while session.state.stepsize_search_active:
                    state, trace = session.advance_stepsize_evaluations_traced(1)
                    assert state.iteration == i
                    assert trace.seen == 1
                    probes += 1
                    session = _restore(model, session, path)
                assert session.state.trajectory_ready
                actual, trace = session._warmup(1, raw_fit=True, trace_limit=100000)
                assert actual.draws().tobytes() == fit.draws().tobytes(), (algorithm, metric, i)
                assert session._native.checkpoint() == ordinary._native.checkpoint(), (
                    algorithm,
                    metric,
                    i,
                )
                np.testing.assert_array_equal(
                    np.concatenate([*parts, trace.values]), expected_trace.values
                )
            assert (windows > 0) == (metric != "unit_e")
            assert (probes > 0) == (metric != "unit_e")
            actual = session.advance(5)
            fit = ordinary.advance(5)
            assert actual.draws().tobytes() == fit.draws().tobytes()
            assert session._native.checkpoint() == ordinary._native.checkpoint()
    finally:
        session.close()


@pytest.mark.parametrize("algorithm,chains", [("static", 1), ("nuts", 2)])
def test_stepsize_journal(model, tmp_path, monkeypatch, algorithm, chains):
    from pystan import _checkpoint_run
    from pystan._checkpoint import read_checkpoint
    from pystan._sampler_collection import _pack
    from pystan.compatibility import CheckpointRetention

    options = _options(algorithm, "diag_e")
    if chains > 1:
        options.update(
            chains=chains, parallel_chains=chains, chain_ids=[3, 7], stepsize=[0.07, 0.25]
        )
    factory = model.samplers if chains > 1 else model.sampler
    kind = "sample" if chains > 1 else "sampler"
    with factory(_DATA, **options) as ordinary:
        warm, wt = ordinary._warmup(40, raw_fit=True, trace_limit=100000)
        posterior, pt = ordinary.advance_traced(4, max_events=100000)
        expected = _pack(ordinary._sessions) if chains > 1 else ordinary._native.checkpoint()
    root = tmp_path / "run"
    with model.checkpoint_run(
        root,
        _DATA,
        method=kind,
        defer_stepsize_search=True,
        **options,
        retention=CheckpointRetention(keep_last=2, keep_initial=False),
    ) as run:
        run.advance_stepsize_evaluations(1, native_trace_limit=100000)
        saved = read_checkpoint(run.checkpoint_path)[1]
        write = _checkpoint_run._write_file

        def fail(path, payload):
            if path.name == "commit.json":
                raise OSError("injected step-size publication failure")
            write(path, payload)

        with monkeypatch.context() as m:
            m.setattr(_checkpoint_run, "_write_file", fail)
            with pytest.raises(OSError, match="injected"):
                run.advance_stepsize_evaluations(1)
        run.recover()
        assert read_checkpoint(run.checkpoint_path)[1] == saved
    with model.resume_run(root) as run:

        def stop(event):
            states = run.state if chains > 1 else (run.state,)
            if event.phase == "stepsize_search" and any(
                s.pending_warmup_draw and s.stepsize_search_active for s in states
            ):
                assert not event.traces
                run.pause()

        run.warmup(leapfrog_block_size=1, native_trace_limit=100000, on_progress=stop)
        states = run.state if chains > 1 else (run.state,)
        assert all(s.pending_warmup_draw for s in states)
        assert any(s.stepsize_search_active for s in states)
        assert 0 < states[0].iteration < 40
        with pytest.raises(ValueError, match="pending step-size search"):
            run.advance_leapfrogs(1)
        saved = read_checkpoint(run.checkpoint_path)[1]
    with model.resume_run(root) as run:
        assert read_checkpoint(run.checkpoint_path)[1] == saved
        run.warmup(leapfrog_block_size=4, native_trace_limit=100000)
        run.advance(4, leapfrog_block_size=4, native_trace_limit=100000)
        assert read_checkpoint(run.checkpoint_path)[1] == expected
        fit = run.fit()
        assert fit.num_draws_warmup == 40 and fit.num_draws_sampling == 4
        # All existing draws and trajectory traces remain identical. Probe
        # observations are additional, explicitly typed diagnostics.
        assert (
            fit.draws(inc_warmup=True).tobytes()
            == np.concatenate([warm.draws(), posterior.draws()], axis=0).tobytes()
        )
        wts = wt if chains > 1 else (wt,)
        pts = pt if chains > 1 else (pt,)
        for a, b in zip(wts, pts, strict=True):
            rows = np.concatenate(
                [t.values for t in run.iter_evaluations() if t.task_id == a.task_id]
            )
            assert np.any(rows[:, 1] == EvaluationKind.STEPSIZE_PROBE)
            rows = rows[rows[:, 1] != EvaluationKind.STEPSIZE_PROBE]
            np.testing.assert_array_equal(rows, np.concatenate([a.values, b.values]))
        assert len(run.retained_checkpoints) == 2
        run.verify()


def test_stepsize_malformed_cursor(model, tmp_path):
    import json

    from pystan._checkpoint import canonical_json, digest

    root = tmp_path / "bad"
    with model.checkpoint_run(
        root, _DATA, method="sampler", defer_stepsize_search=True, **_options("static", "diag_e")
    ) as run:
        run.advance_stepsize_evaluations(1)
    path = root / "000000000001" / "commit.json"
    value = json.loads(path.read_text())
    value.pop("sha256")
    value["stepsize_cursors"][0][1] += 1
    value["sha256"] = digest(canonical_json(value))
    path.write_bytes(canonical_json(value))
    with pytest.raises(ValueError, match="cursor does not match"):
        model.resume_run(root)
