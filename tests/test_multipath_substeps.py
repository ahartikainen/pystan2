"""Real Stan comparisons of coordinated partial Pathfinder rounds."""

import json
import os

import numpy as np
import pytest

from pystan._checkpoint import canonical_json, digest, read_checkpoint
from pystan._sampler_collection import _pack
from pystan.compatibility import CheckpointRetention
from tests.test_pathfinder_substeps import model as model

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]
_DATA = {"N": 2, "bound": 0.4}
_OPTIONS = dict(
    num_paths=3,
    parallel_paths=2,
    path_ids=[2, 5, 9],
    initials=[[-1.0, -1.0], [-0.3, 0.25], [-2.0, 0.3]],
    num_elbo_draws=7,
    seed=42,
    init_alpha=10.0,
)


def _payload(collection):
    return _pack(collection._sessions, magic=b"PSPATHS1")


@pytest.mark.parametrize("finish_bulk", [False, True])
def test_coordinated_rounds(model, tmp_path, finish_bulk):
    session = model.pathfinders(_DATA, **_OPTIONS)
    waited = 0
    try:
        with model.pathfinders(_DATA, **_OPTIONS) as ordinary:
            for round_number in range(5):
                expected, reference = ordinary.advance_traced(1)
                pieces = []
                for _ in range(200):
                    states, traces = session.advance_evaluations_traced(1)
                    pieces.append(traces)
                    partial = any(s.update_in_flight for s in states)
                    if not partial:
                        break
                    waited += sum(s.iteration == round_number + 1 for s in states)
                    raw = _payload(session)
                    path = session.save(tmp_path / "multi.zip", overwrite=True)
                    session.close()
                    session = model.load_checkpoint(path)
                    assert _payload(session) == raw
                    if finish_bulk and waited:
                        states, traces = session.advance_traced(1)
                        pieces.append(traces)
                        break
                else:
                    pytest.fail("Pathfinder round did not finish")
                assert not any(s.update_in_flight for s in states)
                assert _payload(session) == _payload(ordinary)
                for i, trace in enumerate(reference):
                    assert sum(p[i].seen for p in pieces) == trace.seen
                    np.testing.assert_array_equal(
                        np.concatenate([p[i].values for p in pieces]), trace.values
                    )
                assert [s.iteration for s in states] == [s.iteration for s in expected]
                if all(s.has_approximation for s in states):
                    assert (
                        session.result(10, seed=3).draws().tobytes()
                        == ordinary.result(10, seed=3).draws().tobytes()
                    )
                    assert (
                        session.result(10, seed=3, psis_resample=True).draws().tobytes()
                        == ordinary.result(10, seed=3, psis_resample=True).draws().tobytes()
                    )
                if all(s.termination_code for s in states):
                    break
        assert waited > 0
    finally:
        session.close()


def test_multipath_journal(model, tmp_path, monkeypatch):
    from pystan import _checkpoint_run

    with model.pathfinders(_DATA, **_OPTIONS) as ordinary:
        _, reference = ordinary.advance_traced(5)
        final = _payload(ordinary)
        expected = ordinary.result(10, seed=3).draws().tobytes()
    root = tmp_path / "run"
    with model.checkpoint_run(
        root,
        _DATA,
        method="pathfinders",
        **_OPTIONS,
        retention=CheckpointRetention(keep_last=2, keep_initial=False),
    ) as run:
        run.advance_evaluations(1, native_trace_limit=10000)
        assert any(s.update_in_flight for s in run.state)
        saved = read_checkpoint(run.checkpoint_path)[1]
        write = _checkpoint_run._write_file

        def fail(path, payload):
            if path.name == "commit.json":
                raise OSError("injected publication failure")
            write(path, payload)

        with monkeypatch.context() as m:
            m.setattr(_checkpoint_run, "_write_file", fail)
            with pytest.raises(OSError, match="injected"):
                run.advance_evaluations(1)
        run.recover()
        assert read_checkpoint(run.checkpoint_path)[1] == saved
    with model.resume_run(root) as run:
        events = []
        status = run.advance(
            5, evaluation_block_size=2, native_trace_limit=10000, on_progress=events.append
        )
        assert status.committed_budget == 5
        assert any(e.phase == "evaluation_advance" and not e.traces for e in events)
        assert read_checkpoint(run.checkpoint_path)[1] == final
        assert run.result(draws=10, seed=3).draws().tobytes() == expected
        for trace in reference:
            rows = [t.values for t in run.iter_evaluations() if t.task_id == trace.task_id]
            np.testing.assert_array_equal(np.concatenate(rows), trace.values)
        assert len(run.retained_checkpoints) == 2
        run.verify()


def test_multipath_malformed_cursor(model, tmp_path):
    root = tmp_path / "bad"
    with model.checkpoint_run(root, _DATA, method="pathfinders", **_OPTIONS) as run:
        run.advance_evaluations(1)
    path = root / "000000000001" / "commit.json"
    value = json.loads(path.read_text())
    value.pop("sha256")
    value["evaluation_cursors"][0][1] += 1
    value["sha256"] = digest(canonical_json(value))
    path.write_bytes(canonical_json(value))
    with pytest.raises(ValueError, match="cursor does not match"):
        model.resume_run(root)
