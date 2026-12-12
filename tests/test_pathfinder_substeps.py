"""Real Stan comparisons of partial Pathfinder candidates."""

import os

import numpy as np
import pytest

from pystan.compatibility import StanModel
from tests.test_notebook import widget_stub as widget_stub

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]


@pytest.fixture(scope="module")
def model():
    return StanModel(
        model_code="""data { int<lower=2> N; real bound; }
        parameters { vector[N] x; }
        model { if (x[1] > bound) reject("domain");
          for (i in 1:N) x[i] ~ normal(0, 0.3+i*0.2); }
        generated quantities { real z = normal_rng(x[1],1); }""",
        build_jobs=1,
        services="pathfinder",
    )


@pytest.mark.parametrize("dimension", [2, 12])
@pytest.mark.parametrize("bound", [100.0, 0.4])
def test_pathfinder_every_evaluation(model, tmp_path, dimension, bound):
    data = {"N": dimension, "bound": bound}
    options = dict(initial=[-1.0] * dimension, num_elbo_draws=7, seed=42, init_alpha=0.01)
    with (
        model.pathfinder_session(data, **options) as ordinary,
        model.pathfinder_session(data, **options) as session,
    ):
        phases = set()
        for _ in range(5):
            before = session.state
            expected, trace = ordinary.advance_traced(1)
            pieces = []
            for _ in range(200):
                state, events = session.advance_evaluations_traced(1)
                pieces.append(events.values)
                if not state.update_in_flight:
                    break
                phases.add(state.evaluation_phase)
                assert state.iteration == before.iteration
                assert state.best_iteration == before.best_iteration
                np.testing.assert_array_equal(state.position, before.position)
                raw = session._native.checkpoint()
                path = session.save(tmp_path / "pf.zip", overwrite=True)
                with model.load_checkpoint(path) as restored:
                    assert restored._native.checkpoint() == raw
                    restored.advance(1)
                    assert restored._native.checkpoint() == ordinary._native.checkpoint()
            else:
                pytest.fail("Pathfinder update did not finish")
            assert state.iteration == expected.iteration
            np.testing.assert_array_equal(np.concatenate(pieces), trace.values)
            assert session._native.checkpoint() == ordinary._native.checkpoint()
            if state.has_approximation:
                assert (
                    session.result(10, seed=3).draws().tobytes()
                    == ordinary.result(10, seed=3).draws().tobytes()
                )
            if state.termination_code:
                break
        assert phases == {"line_search", "proposal"}


def test_pathfinder_proposal_journal_and_notebook(model, tmp_path, widget_stub):
    import asyncio

    from pystan._checkpoint import read_checkpoint
    from pystan.compatibility import CheckpointNotebookInference, CheckpointRetention

    data = {"N": 2, "bound": 0.4}
    options = dict(initial=[-1.0] * 2, num_elbo_draws=7, seed=42, init_alpha=0.01)
    with model.pathfinder_session(data, **options) as ordinary:
        ordinary.advance(5)
        final = ordinary._native.checkpoint()
        expected = ordinary.result(10, seed=3).draws()
    path = tmp_path / "run"
    with model.checkpoint_run(
        path,
        data,
        method="pathfinder",
        **options,
        retention=CheckpointRetention(keep_last=2, keep_initial=False),
    ) as run:
        while run.state.evaluation_phase != "proposal":
            run.advance_evaluations(1, native_trace_limit=1000)
        assert run.state.iteration == 0
        assert run.state.update_in_flight
        assert run.diagnostics_at(run.status.committed_blocks) == ()
        saved = read_checkpoint(run.checkpoint_path)[1]
    with model.resume_run(path) as run:
        assert read_checkpoint(run.checkpoint_path)[1] == saved
        assert run.state.evaluation_phase == "proposal"

    async def exercise():
        dashboard = CheckpointNotebookInference(
            model,
            path,
            resume=True,
            steps=5,
            evaluation_block_size=2,
            native_trace_limit=1000,
            auto_result=False,
        )
        try:
            dashboard.start()
            await dashboard.wait()
            assert dashboard.state == "completed"
            assert dashboard.remaining_steps == 0
            assert dashboard.monitor_error is None
            assert read_checkpoint(dashboard.run.checkpoint_path)[1] == final
            assert dashboard.run.result(draws=10, seed=3).draws().tobytes() == expected.tobytes()
            dashboard.run.verify()
        finally:
            await dashboard.aclose()

    asyncio.run(exercise())
