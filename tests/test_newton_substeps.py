"""Real Stan Newton backtracking checkpoints, including rejected trials."""

import os

import numpy as np
import pytest

from pystan._checkpoint import read_checkpoint
from tests.test_wolfe_substeps import model as model

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]


@pytest.mark.parametrize("jacobian", [False, True])
@pytest.mark.parametrize("initial", [[-1.2, 1.0], [-2.0, 1.0]])
def test_newton_every_trial(model, tmp_path, jacobian, initial):
    options = dict(initial=initial, algorithm="Newton", seed=7, jacobian=jacobian)
    session = model.optimizer(**options)
    rejected = 0
    try:
        with model.optimizer(**options) as ordinary:
            for _ in range(12):
                previous = session.state
                expected, reference = ordinary.advance_traced(1)
                pieces = []
                for _ in range(200):
                    state, trace = session.advance_evaluations_traced(1)
                    pieces.append(trace.values)
                    rejected += int(np.sum(trace.values[:, 4] == 0))
                    if not state.update_in_flight:
                        break
                    assert state.iteration == previous.iteration
                    np.testing.assert_array_equal(state.position, previous.position)
                    np.testing.assert_array_equal(state.gradient, previous.gradient)
                    raw = session._native.checkpoint()
                    path = session.save(tmp_path / "newton.zip", overwrite=True)
                    session.close()
                    session = model.load_checkpoint(path)
                    assert session._native.checkpoint() == raw
                else:
                    pytest.fail("Newton step did not complete")
                assert state.iteration == expected.iteration
                np.testing.assert_array_equal(np.concatenate(pieces), reference.values)
                assert session._native.checkpoint() == ordinary._native.checkpoint()
                if expected.termination_code:
                    break
        assert rejected > 0
    finally:
        session.close()


def test_newton_journal(model, tmp_path):
    options = dict(initial=[-1.2, 1.0], algorithm="Newton", seed=7)
    with model.optimizer(**options) as ordinary:
        _, reference = ordinary.advance_traced(5)
        final = ordinary._native.checkpoint()
    root = tmp_path / "run"
    with model.checkpoint_run(root, method="optimizer", **options) as run:
        run.advance_evaluations(1, native_trace_limit=10000)
        assert run.state.update_in_flight
        assert run.state.iteration == 0
    with model.resume_run(root) as run:
        run.advance(5, evaluation_block_size=1, native_trace_limit=10000)
        assert read_checkpoint(run.checkpoint_path)[1] == final
        np.testing.assert_array_equal(
            np.concatenate([t.values for t in run.iter_evaluations()]), reference.values
        )
        run.verify()
