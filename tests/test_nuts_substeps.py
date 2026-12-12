"""Real Stan comparisons of suspendable multinomial NUTS trees."""

import os

import numpy as np
import pytest

from pystan.compatibility import EvaluationKind, StanModel

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]
_CODE = """data { real bound; }
parameters { vector[2] x; }
model { if (x[1] > bound) reject("domain");
  x[1] ~ normal(0,0.5); x[2] ~ normal(0.7*x[1],2); }
generated quantities { real y = normal_rng(x[1],1); }"""


@pytest.fixture(scope="module")
def model():
    return StanModel(model_code=_CODE, build_jobs=1, services="lazy")


@pytest.mark.parametrize("metric", ["unit_e", "diag_e", "dense_e"])
@pytest.mark.parametrize("jitter", [0.0, 0.15])
def test_nuts_every_leaf(model, tmp_path, metric, jitter):
    options = dict(
        initial=[0.1, -0.2],
        metric=metric,
        seed=42,
        stepsize=0.15,
        stepsize_jitter=jitter,
        max_depth=5,
        num_warmup=0,
    )
    data = {"bound": 100.0}
    with model.sampler(data, **options) as ordinary, model.sampler(data, **options) as session:
        for iteration in range(10):
            fit, expected_trace = ordinary.advance_traced(1)
            pieces = []
            for k in range(31):
                before = session.state
                partial, first = session.advance_leapfrogs_traced(1)
                pieces.append(first.values)
                assert partial.iteration == iteration == before.iteration
                assert partial.leapfrogs_completed == k + 1
                np.testing.assert_array_equal(partial.position, before.position)
                path = session.save(tmp_path / "nuts.zip", overwrite=True)
                raw = session._native.checkpoint()
                with model.load_checkpoint(path) as restored:
                    assert restored._native.checkpoint() == raw
                    resumed, rest = restored.advance_traced(1)
                    assert resumed.draws().tobytes() == fit.draws().tobytes()
                    assert restored._native.checkpoint() == ordinary._native.checkpoint()
                    np.testing.assert_array_equal(
                        np.concatenate([*pieces, rest.values]), expected_trace.values
                    )
                if partial.trajectory_ready:
                    break
            else:
                pytest.fail("NUTS exceeded maximum tree depth")
            resumed, rest = session.advance_traced(1)
            assert resumed.draws().tobytes() == fit.draws().tobytes()
            assert session._native.checkpoint() == ordinary._native.checkpoint()
            assert len(rest.values) == 0
            assert not session.state.trajectory_in_flight


@pytest.mark.parametrize("metric", ["unit_e", "diag_e", "dense_e"])
def test_nuts_adaptation(model, tmp_path, metric):
    options = dict(
        initial=[0.1, -0.2],
        metric=metric,
        seed=42,
        stepsize=0.15,
        stepsize_jitter=0.15,
        max_depth=5,
        num_warmup=40,
        adapt_init_buffer=5,
        adapt_term_buffer=5,
        adapt_window=5,
    )
    data = {"bound": 0.8}
    with model.sampler(data, **options) as ordinary, model.sampler(data, **options) as session:
        divergences = 0
        for i in range(45):
            warmup = i < 40

            def draw(s, warmup=warmup):
                return (
                    s._warmup(1, raw_fit=True, trace_limit=100000)
                    if warmup
                    else s.advance_traced(1, max_events=100000)
                )

            fit, trace = draw(ordinary)
            partial, first = session.advance_leapfrogs_traced(1)
            path = session.save(tmp_path / "warmup.zip", overwrite=True)
            with model.load_checkpoint(path) as restored:
                actual, rest = draw(restored)
                assert actual.draws().tobytes() == fit.draws().tobytes()
                assert restored._native.checkpoint() == ordinary._native.checkpoint()
                np.testing.assert_array_equal(
                    np.concatenate([first.values, rest.values]), trace.values
                )
            actual, rest = draw(session)
            assert actual.draws().tobytes() == fit.draws().tobytes()
            assert session._native.checkpoint() == ordinary._native.checkpoint()
            divergences += np.count_nonzero(
                (trace.values[:, 1] == EvaluationKind.LEAPFROG) & (trace.values[:, 3] == 1)
            )
        assert divergences > 0


@pytest.mark.parametrize("algorithm", ["static", "nuts"])
@pytest.mark.parametrize("warmup", [0, 12])
def test_multichain_substeps(model, tmp_path, algorithm, warmup):
    from pystan._checkpoint import read_checkpoint
    from pystan._sampler_collection import _pack
    from pystan.compatibility import CheckpointRetention

    data = {"bound": 10.0}
    options = dict(
        algorithm=algorithm,
        chains=3,
        chain_ids=[2, 5, 9],
        parallel_chains=2,
        initial=[0.1, -0.2],
        seed=42,
        stepsize=[0.05, 0.15, 0.4],
        num_warmup=warmup,
        metric="diag_e",
        stepsize_jitter=0.15,
    )
    if algorithm == "static":
        options["int_time"] = 0.7
    else:
        options["max_depth"] = 4
    with model.samplers(data, **options) as ordinary:
        warm, warm_events = (
            ordinary._warmup(warmup, raw_fit=True, trace_limit=100000) if warmup else (None, ())
        )
        expected, events = ordinary.advance_traced(4, max_events=100000)
        final = _pack(ordinary._sessions)

    path = tmp_path / "run"
    with model.checkpoint_run(
        path, data, **options, retention=CheckpointRetention(keep_last=2, keep_initial=False)
    ) as run:
        if warmup:
            run.warmup(leapfrog_block_size=2, native_trace_limit=100000)
        first = run.advance_leapfrogs(1, native_trace_limit=100000)
        assert all(s.iteration == warmup for s in first)
        assert all(s.leapfrogs_completed == 1 for s in first)
        saved = read_checkpoint(run.checkpoint_path)[1]
        assert run.diagnostics_at(run.status.committed_blocks) == ()
    with model.resume_run(path) as run:
        assert read_checkpoint(run.checkpoint_path)[1] == saved
        waited = []

        def observe(event):
            if event.phase == "leapfrog":
                assert not event.traces
                ready = [t.metrics["trajectory_ready"] for t in event.tasks]
                waited.append(0 < sum(ready) < len(ready))

        status = run.advance(
            4, leapfrog_block_size=1, native_trace_limit=100000, on_progress=observe
        )
        assert status.committed_budget == 4
        assert any(waited)
        assert read_checkpoint(run.checkpoint_path)[1] == final
        fit = run.fit()
        assert fit.chain_ids == expected.chain_ids
        assert fit.draws().tobytes() == expected.draws().tobytes()
        if warmup:
            assert (
                fit.draws(inc_warmup=True).tobytes()
                == np.concatenate([warm.draws(), expected.draws()]).tobytes()
            )
        for i, chain_id in enumerate(fit.chain_ids):
            actual_events = [t.values for t in run.iter_evaluations() if t.task_id == chain_id]
            reference = [warm_events[i].values, events[i].values] if warmup else [events[i].values]
            np.testing.assert_array_equal(np.concatenate(actual_events), np.concatenate(reference))
        assert len(run.retained_checkpoints) == 2
        run.verify()


def test_multichain_standalone_ready_and_restore(model, tmp_path):
    from pystan._sampler_collection import _pack

    data = {"bound": 100.0}
    options = dict(
        algorithm="static",
        num_warmup=0,
        chains=2,
        stepsize=[0.1, 0.4],
        int_time=0.7,
        seed=3,
        initial=[0.1, -0.2],
    )
    with model.samplers(data, **options) as session, model.samplers(data, **options) as ordinary:
        first = session.advance_leapfrogs(2)
        assert not first[0].trajectory_ready and first[1].trajectory_ready
        second, traces = session.advance_leapfrogs_traced(1)
        assert second[1].leapfrogs_completed == first[1].leapfrogs_completed
        assert traces[1].seen == 0
        raw = _pack(session._sessions)
        path = session.save(tmp_path / "partial.zip")
        with model.load_checkpoint(path) as resumed:
            assert _pack(resumed._sessions) == raw
            actual = resumed.advance(3)
            expected = ordinary.advance(3)
            assert actual.draws().tobytes() == expected.draws().tobytes()
            assert _pack(resumed._sessions) == _pack(ordinary._sessions)
