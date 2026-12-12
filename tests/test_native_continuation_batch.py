"""Scalar cursor and native batch equivalence against ordinary Stan and Python grouping."""

import os
from threading import Event, Thread

import numpy as np
import pytest

from pystan._checkpoint import read_checkpoint
from pystan._continuation import snapshot_cursor, supports_batch
from pystan.compatibility import ContinuationCursor
from tests import (
    test_advi_mc_substeps,
    test_multipath_substeps,
    test_nuts_substeps,
    test_wolfe_substeps,
)

hmc_model = test_nuts_substeps.model
advi_model = test_advi_mc_substeps.model
optimizer_model = test_wolfe_substeps.model
pathfinder_model = test_multipath_substeps.model

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]
_DATA = {"bound": 10.0}
_OPTIONS = dict(
    algorithm="static",
    num_warmup=0,
    stepsize=0.1,
    int_time=1.0,
    initial=[0.1, -0.2],
    seed=42,
    metric="unit_e",
)


@pytest.mark.parametrize("algorithm", ["static", "nuts"])
def test_native_sampler_cursor_and_trace_prefix(hmc_model, tmp_path, algorithm):
    from pystan._native import Cancel

    options = dict(_OPTIONS, algorithm=algorithm)
    if algorithm == "nuts":
        options.pop("int_time")
        options["max_depth"] = 5
    with (
        hmc_model.sampler(_DATA, **options) as ordinary,
        hmc_model.sampler(_DATA, **options) as batched,
        hmc_model.sampler(_DATA, **options) as stepwise,
    ):
        assert supports_batch(batched)
        assert batched.cursor == snapshot_cursor(batched.state, "sampler")
        assert isinstance(batched.cursor, ContinuationCursor)
        assert not batched.cursor.in_flight
        expected, expected_trace = ordinary.advance_traced(1)
        stop = Cancel()
        stop.request()
        blocks, (values, seen) = batched._native.batch(0, 1, 60.0, 1, stop)
        assert blocks == 1 and len(values) == 1
        assert batched.cursor.attempts == 1
        assert batched.cursor == snapshot_cursor(batched.state, "sampler")
        first = values.copy()
        first_seen = seen
        path = batched.save(tmp_path / "partial.zip")
        with hmc_model.load_checkpoint(path) as restored:
            assert restored.cursor == batched.cursor
            blocks, (rest, rest_seen) = restored._native.batch(0, 1, 60.0, 2, Cancel())
            cursor = restored.cursor
            assert cursor.ready and cursor.iteration == 0
            assert cursor == snapshot_cursor(restored.state, "sampler")
            assert restored._native.batch(0, 1, 60.0, 0, Cancel()) == (0, None)
            # Compare a bounded prefix and exact event count to the same chunks.
            parts = []
            while not stepwise.state.trajectory_ready:
                _, trace = stepwise.advance_leapfrogs_traced(1)
                parts.append(trace.values)
            reference = np.concatenate(parts)
            np.testing.assert_array_equal(first, parts[0][:1])
            assert first_seen == len(parts[0])
            np.testing.assert_array_equal(
                rest, np.concatenate(parts[1:])[:2] if len(parts) > 1 else reference[:0]
            )
            assert rest_seen == len(reference) - first_seen
            actual, trace = restored.advance_traced(1)
            assert actual.draws().tobytes() == expected.draws().tobytes()
            np.testing.assert_array_equal(
                np.concatenate([reference, trace.values]), expected_trace.values
            )
            assert restored._native.checkpoint() == ordinary._native.checkpoint()
            assert restored.cursor.iteration == 1 and not restored.cursor.in_flight


@pytest.mark.parametrize("algorithm", ["BFGS", "LBFGS", "Newton"])
def test_native_optimizer_cursor(optimizer_model, algorithm):
    from pystan._native import Cancel

    options = dict(algorithm=algorithm, initial=[-1.2, 1.0], seed=7)
    if algorithm != "Newton":
        options["init_alpha"] = 10.0
    with optimizer_model.optimizer(**options) as opt:
        assert opt.cursor == snapshot_cursor(opt.state, "optimizer")
        assert opt.cursor.evaluation and not opt.cursor.in_flight
        blocks, _ = opt._native.batch(1, 1, 0.0, 0, Cancel())
        assert blocks == 1
        assert opt.cursor == snapshot_cursor(opt.state, "optimizer")
        if opt.cursor.in_flight:
            opt._native.batch(1, 1, 60.0, 0, Cancel())
        assert opt.cursor.iteration == 1 and not opt.cursor.in_flight


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_native_advi_adaptation(advi_model, tmp_path, algorithm):
    opts = dict(
        test_advi_mc_substeps._OPTIONS,
        algorithm=algorithm,
        adapt_engaged=True,
        adapt_iter=50,
        defer_adaptation=True,
        elbo_samples=20,
    )
    data = test_advi_mc_substeps._DATA
    with advi_model.checkpoint_run(tmp_path / "python", data, method="vi", **opts) as run:
        run.adapt(
            50,
            evaluation_block_size=1,
            checkpoint_interval=60,
            native_batch=False,
            native_trace_limit=100000,
        )
        reference = read_checkpoint(run.checkpoint_path)
        events = np.concatenate([t.values for t in run.iter_evaluations()])
    with advi_model.checkpoint_run(tmp_path / "native", data, method="vi", **opts) as run:
        assert run.cursor.adapting
        assert run.cursor == run._session.cursor
        run.adapt(50, evaluation_block_size=1, checkpoint_interval=60, native_trace_limit=100000)
        assert run.cursor == run._session.cursor
        assert read_checkpoint(run.checkpoint_path) == reference
        np.testing.assert_array_equal(
            np.concatenate([t.values for t in run.iter_evaluations()]), events
        )


def test_native_pathfinder_collection_cursors(pathfinder_model):
    options = test_multipath_substeps._OPTIONS
    with pathfinder_model.pathfinders(test_multipath_substeps._DATA, **options) as pf:
        assert pf.cursor == snapshot_cursor(pf.state, "pathfinder_collection")
        for _ in range(20):
            states = pf.advance_evaluations(1)
            assert pf.cursor == snapshot_cursor(states, "pathfinder_collection")
            if not any(s.update_in_flight for s in states):
                break
        assert [c.task_id for c in pf.cursor] == options["path_ids"]


def test_grouped_native_pause_and_recovery(hmc_model, tmp_path, monkeypatch):
    from pystan import _checkpoint_run

    options = dict(_OPTIONS, chains=2, parallel_chains=1, stepsize=[0.1, 0.2])
    with hmc_model.samplers(_DATA, **options) as ordinary:
        expected = ordinary.advance(4).draws().tobytes()
        final = ordinary._sessions[0]._native.checkpoint()
    root = tmp_path / "run"
    with hmc_model.checkpoint_run(root, _DATA, **options) as run:
        original = _checkpoint_run.batch_group
        entered, release = Event(), Event()

        def gated(*args):
            entered.set()
            assert release.wait(5)
            return original(*args)

        with monkeypatch.context() as m:
            m.setattr(_checkpoint_run, "batch_group", gated)
            future = run.submit(
                4, leapfrog_block_size=1, checkpoint_interval=60, native_trace_limit=2
            )
            try:
                assert entered.wait(5)
                # Pause from a second thread before dispatch; all active tasks
                # must commit exactly one chunk, even with serial scheduling.
                t = Thread(target=run.pause)
                t.start()
                t.join(5)
                assert not t.is_alive()
                assert all(c.attempts == 0 for c in run.cursor)
            finally:
                release.set()
            assert future.result(timeout=10).committed_budget == 0
        assert [c.attempts for c in run.cursor] == [1, 1]
        assert run.verify() == 2
        committed = read_checkpoint(run.checkpoint_path)
        original_write = _checkpoint_run._write_file

        def fail(path, value):
            if path.name == "commit.json":
                raise OSError("after native batch")
            original_write(path, value)

        with monkeypatch.context() as m:
            m.setattr(_checkpoint_run, "_write_file", fail)
            with pytest.raises(OSError, match="after native batch"):
                run.advance(4, leapfrog_block_size=1, checkpoint_interval=60)
        assert read_checkpoint(run.checkpoint_path) == committed
        run.recover()
        assert [c.attempts for c in run.cursor] == [1, 1]
    with hmc_model.resume_run(root) as run:
        run.advance(4, leapfrog_block_size=1, checkpoint_interval=60)
        assert run.fit().draws().tobytes() == expected
        assert run._session._sessions[0]._native.checkpoint() == final
        assert run.verify() == run.status.committed_blocks + 1


def test_cursor_inspection_does_not_export_arrays(hmc_model, monkeypatch):
    from benchmarks.cursors import measure

    with hmc_model.sampler(_DATA, **_OPTIONS) as session:
        session.advance_leapfrogs(2)
        expected = session.cursor
        native = session._native

        class ScalarOnly:
            def __getattr__(self, attr):
                if attr in {"inspect", "details"}:
                    pytest.fail("Scalar cursor must not export numerical arrays")
                return getattr(native, attr)

        with monkeypatch.context() as m:
            m.setattr(session, "_native", ScalarOnly())
            assert session.cursor == expected
            assert session._iteration() == expected.iteration
        result = measure(session, calls=3, repeats=2)
        assert result["equivalence_passed"] and result["native_cursor_bytes"] == 40
        assert result["median_cursor_seconds_per_call"] > 0


def test_invalid_native_batch_requests_do_not_mutate(hmc_model):
    from pystan._native import Cancel

    with hmc_model.sampler(_DATA, **_OPTIONS) as session:
        raw = session._native.checkpoint()
        for mode, count, interval in (
            (0, 0, 0),
            (0, 1, -1),
            (0, 1, float("nan")),
            (3, 1, 0),
            (1, 1, 0),
            (2, 1, 0),
        ):
            with pytest.raises(RuntimeError):
                session._native.batch(mode, count, interval, 0, Cancel())
            assert session._native.checkpoint() == raw


def test_native_batch_collection_failure_barrier(hmc_model, tmp_path, monkeypatch):
    options = dict(_OPTIONS, chains=2, parallel_chains=1, stepsize=[0.1, 0.2])
    with hmc_model.samplers(_DATA, **options) as ordinary:
        expected = ordinary.advance(3).draws().tobytes()
    with hmc_model.checkpoint_run(tmp_path / "run", _DATA, **options) as run:
        committed = read_checkpoint(run.checkpoint_path)
        chain = run._session._sessions[1]
        native = chain._native

        class FailedTask:
            def batch(self, *args):
                raise RuntimeError("Injected native batch failure")

            def __getattr__(self, attr):
                return getattr(native, attr)

        with monkeypatch.context() as m:
            m.setattr(chain, "_native", FailedTask())
            with pytest.raises(RuntimeError, match="Injected native batch failure"):
                run.advance(3, leapfrog_block_size=1, checkpoint_interval=60)
        assert run.status.lifecycle == "failed"
        assert run._session._sessions[0]._native.cursor()[1] > 0
        assert all(c.attempts == 0 for c in run.cursor)
        assert read_checkpoint(run.checkpoint_path) == committed
        run.recover()
        run.advance(3, leapfrog_block_size=1, checkpoint_interval=60)
        assert run.fit().draws().tobytes() == expected


def test_paired_native_batch_benchmark(hmc_model, tmp_path):
    from benchmarks.substeps import benchmark

    report = benchmark(
        hmc_model,
        _DATA,
        tmp_path,
        options=dict(
            chains=2, parallel_chains=2, initial=[0.1, -0.2], seed=7, max_depth=3, stepsize=0.1
        ),
        warmup=5,
        draws=4,
        repeats=1,
        block_sizes=(2,),
        journal_optimizations=True,
        checkpoint_interval=0.1,
    )
    entries = {entry["variant"]: entry for entry in report["runs"]}
    assert len(entries) == 8
    assert report["all_equivalence_checks_passed"]
    assert (
        entries["journal-coalesced"]["identity"] == entries["journal-coalesced-python"]["identity"]
    )
