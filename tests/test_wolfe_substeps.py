"""Real Stan comparisons of suspendable BFGS/LBFGS Wolfe searches."""

import os

import numpy as np
import pytest

from pystan.compatibility import StanModel

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]


@pytest.fixture(scope="module")
def model():
    return StanModel(
        model_code="""parameters { vector[2] x; }
        model { if (x[1] > 4) reject("domain");
          target += -square(1-x[1])-100*square(x[2]-square(x[1])); }""",
        build_jobs=1,
        services="optimize",
    )


@pytest.mark.parametrize("algorithm", ["BFGS", "LBFGS"])
@pytest.mark.parametrize("alpha", [1e-5, 0.001, 10.0])
def test_wolfe_every_trial(model, tmp_path, algorithm, alpha):
    options = dict(initial=[-1.2, 1.0], algorithm=algorithm, init_alpha=alpha, seed=7)
    with model.optimizer(**options) as ordinary, model.optimizer(**options) as session:
        partials = 0
        for _ in range(12):
            previous = session.state
            expected, trace = ordinary.advance_traced(1)
            pieces = []
            for _ in range(1000):
                state, events = session.advance_evaluations_traced(1)
                pieces.append(events.values)
                if not state.update_in_flight:
                    break
                partials += 1
                assert state.iteration == previous.iteration
                np.testing.assert_array_equal(state.position, previous.position)
                assert state.evaluation_attempts == sum(len(p) for p in pieces)
                raw = session._native.checkpoint()
                path = session.save(tmp_path / "search.zip", overwrite=True)
                with model.load_checkpoint(path) as restored:
                    assert restored._native.checkpoint() == raw
                    restored.advance(1)
                    assert restored._native.checkpoint() == ordinary._native.checkpoint()
            else:
                pytest.fail("Wolfe search did not complete")
            assert state.iteration == expected.iteration
            np.testing.assert_array_equal(np.concatenate(pieces), trace.values)
            assert session._native.checkpoint() == ordinary._native.checkpoint()
            if expected.termination_code:
                break
        assert partials > 0


def test_wolfe_journal_recovery(model, tmp_path):
    import json
    import subprocess
    import sys

    from pystan._checkpoint import canonical_json, digest, read_checkpoint
    from pystan.compatibility import CheckpointRetention

    options = dict(initial=[-1.2, 1.0], algorithm="LBFGS", init_alpha=10.0, seed=7)
    with model.optimizer(**options) as ordinary:
        _, expected_trace = ordinary.advance_traced(5, max_events=100000)
        final = ordinary._native.checkpoint()
    path = tmp_path / "run"
    with model.checkpoint_run(
        path,
        method="optimizer",
        **options,
        retention=CheckpointRetention(keep_last=2, keep_initial=False),
    ) as run:
        run.advance_evaluations(1, native_trace_limit=100000)
        assert run.state.update_in_flight and run.state.iteration == 0
        saved = read_checkpoint(run.checkpoint_path)[1]
        assert run.diagnostics_at(1) == ()
    script = """
import os, sys
from pystan.compatibility import StanModel
from pystan import _checkpoint_run
model = StanModel(model_code=sys.argv[1], build_jobs=1, services="optimize")
with model.resume_run(sys.argv[2]) as run:
    write = _checkpoint_run._write_file
    def fail(path, payload):
        if path.name == "commit.json": os._exit(79)
        write(path, payload)
    _checkpoint_run._write_file = fail
    run.advance_evaluations(1)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, model.model_code, str(path)], check=False
    )
    assert result.returncode == 79
    with model.resume_run(path) as run:
        assert read_checkpoint(run.checkpoint_path)[1] == saved
        events = []
        status = run.advance(
            5, evaluation_block_size=1, native_trace_limit=100000, on_progress=events.append
        )
        assert status.committed_budget == 5
        assert any(e.phase == "evaluation_advance" and not e.traces for e in events)
        assert read_checkpoint(run.checkpoint_path)[1] == final
        np.testing.assert_array_equal(
            np.concatenate([t.values for t in run.iter_evaluations()]), expected_trace.values
        )
        assert len(run.retained_checkpoints) == 2
        run.verify()

    with model.checkpoint_run(tmp_path / "bad", method="optimizer", **options) as run:
        run.advance_evaluations(1)
    record = tmp_path / "bad" / "000000000001" / "commit.json"
    value = json.loads(record.read_text())
    value.pop("sha256")
    value["evaluation_cursor"] += 1
    value["sha256"] = digest(canonical_json(value))
    record.write_bytes(canonical_json(value))
    with pytest.raises(ValueError, match="cursor does not match"):
        model.resume_run(tmp_path / "bad")
