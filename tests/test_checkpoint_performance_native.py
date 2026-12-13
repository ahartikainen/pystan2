"""Real-Stan comparisons for compact journals and time-coalesced substeps."""

import os

import numpy as np
import pytest

from pystan._checkpoint import read_checkpoint
from pystan.compatibility import CheckpointRetention
from tests import (
    test_advi_mc_substeps,
    test_multipath_substeps,
    test_nuts_substeps,
    test_stepsize_substeps,
    test_wolfe_substeps,
)

hmc_model = test_nuts_substeps.model
optimizer_model = test_wolfe_substeps.model
advi_model = test_advi_mc_substeps.model
pathfinder_model = test_multipath_substeps.model

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]
_LIMIT = 100000


def _events(run):
    traces = list(run.iter_evaluations())
    result = {}
    for task in {t.task_id for t in traces}:
        pieces = [t for t in traces if t.task_id == task]
        assert not any(t.truncated for t in pieces)
        result[task] = np.concatenate([t.values for t in pieces])
    return result


def _compare_events(actual, expected):
    assert actual.keys() == expected.keys()
    for task in actual:
        np.testing.assert_array_equal(actual[task], expected[task])


@pytest.mark.parametrize("algorithm,chains", [("static", 1), ("nuts", 2)])
def test_grouped_hmc(hmc_model, tmp_path, algorithm, chains):
    options = dict(
        test_stepsize_substeps._options(algorithm, "diag_e"),
        defer_stepsize_search=True,
        retention=CheckpointRetention(keep_last=2),
    )
    if chains == 2:
        options.update(chains=chains, parallel_chains=chains)
    method = "sampler" if chains == 1 else "sample"
    data = test_stepsize_substeps._DATA
    with hmc_model.checkpoint_run(tmp_path / "strict", data, method=method, **options) as run:
        run.warmup(leapfrog_block_size=1, native_trace_limit=_LIMIT)
        run.advance(5, leapfrog_block_size=1, native_trace_limit=_LIMIT)
        expected = run.fit()
        payload = read_checkpoint(run.checkpoint_path)
        events = _events(run)
        generations = run.status.committed_blocks
    root = tmp_path / "grouped"
    with hmc_model.checkpoint_run(root, data, method=method, compact_draws=True, **options) as run:
        run.warmup(17, leapfrog_block_size=1, checkpoint_interval=60, native_trace_limit=_LIMIT)
    with hmc_model.resume_run(root) as run:
        run.warmup(leapfrog_block_size=1, checkpoint_interval=60, native_trace_limit=_LIMIT)
        run.advance(5, leapfrog_block_size=1, checkpoint_interval=60, native_trace_limit=_LIMIT)
        assert run.status.committed_blocks < generations
        assert run.verify() == run.status.committed_blocks + 1
        assert read_checkpoint(run.checkpoint_path) == payload
        actual = run.fit()
        np.testing.assert_array_equal(
            actual.draws(inc_warmup=True), expected.draws(inc_warmup=True)
        )
        assert actual.metadata == expected.metadata
        _compare_events(_events(run), events)


@pytest.mark.parametrize("algorithm", ["BFGS", "LBFGS", "Newton"])
def test_grouped_optimizer(optimizer_model, tmp_path, algorithm):
    options = dict(algorithm=algorithm, initial=[-1.2, 1.0], seed=7)
    if algorithm != "Newton":
        options["init_alpha"] = 10.0
    with optimizer_model.checkpoint_run(tmp_path / "strict", method="optimizer", **options) as run:
        run.advance(5, evaluation_block_size=1, native_trace_limit=_LIMIT)
        reference, events = read_checkpoint(run.checkpoint_path), _events(run)
        generations = run.status.committed_blocks
    with optimizer_model.checkpoint_run(tmp_path / "grouped", method="optimizer", **options) as run:
        run.advance(5, evaluation_block_size=1, checkpoint_interval=60, native_trace_limit=_LIMIT)
        assert read_checkpoint(run.checkpoint_path) == reference
        _compare_events(_events(run), events)
        assert run.status.committed_blocks < generations
        run.verify()


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_grouped_advi(advi_model, tmp_path, algorithm):
    options = dict(test_advi_mc_substeps._OPTIONS, algorithm=algorithm)
    data = test_advi_mc_substeps._DATA
    with advi_model.checkpoint_run(tmp_path / "strict", data, method="vi", **options) as run:
        run.advance(3, evaluation_block_size=1, native_trace_limit=_LIMIT)
        reference, events = read_checkpoint(run.checkpoint_path), _events(run)
        draws = run.result(draws=5, seed=3).draws()
        generations = run.status.committed_blocks
    with advi_model.checkpoint_run(tmp_path / "grouped", data, method="vi", **options) as run:
        run.advance(3, evaluation_block_size=1, checkpoint_interval=60, native_trace_limit=_LIMIT)
        assert read_checkpoint(run.checkpoint_path) == reference
        _compare_events(_events(run), events)
        np.testing.assert_array_equal(run.result(draws=5, seed=3).draws(), draws)
        assert run.status.committed_blocks == 3 < generations
        run.verify()


def test_grouped_pathfinder(pathfinder_model, tmp_path):
    data, options = test_multipath_substeps._DATA, test_multipath_substeps._OPTIONS
    with pathfinder_model.checkpoint_run(
        tmp_path / "strict", data, method="pathfinders", **options
    ) as run:
        run.advance(5, evaluation_block_size=1, native_trace_limit=_LIMIT)
        reference, events = read_checkpoint(run.checkpoint_path), _events(run)
        draws = run.result(draws=5, seed=3, psis_resample=True).draws()
        generations = run.status.committed_blocks
    with pathfinder_model.checkpoint_run(
        tmp_path / "grouped", data, method="pathfinders", **options
    ) as run:
        run.advance(5, evaluation_block_size=1, checkpoint_interval=60, native_trace_limit=_LIMIT)
        assert read_checkpoint(run.checkpoint_path) == reference
        _compare_events(_events(run), events)
        np.testing.assert_array_equal(
            run.result(draws=5, seed=3, psis_resample=True).draws(), draws
        )
        assert run.status.committed_blocks < generations
        run.verify()


def test_grouped_pause_commits_partial(hmc_model, tmp_path, monkeypatch):
    data = {"bound": 10.0}
    options = dict(
        algorithm="static",
        num_warmup=0,
        stepsize=0.1,
        int_time=1.0,
        initial=[0.1, -0.2],
        seed=42,
        metric="unit_e",
    )
    with hmc_model.sampler(data, **options) as ordinary:
        expected = ordinary.advance(4).draws()
        final = ordinary._native.checkpoint()
    root = tmp_path / "run"
    with hmc_model.checkpoint_run(
        root, data, method="sampler", compact_draws=True, **options
    ) as run:
        original = run._leapfrog_block

        def pause_after_first(size, limit):
            result = original(size, limit)
            run.pause()
            return result

        with monkeypatch.context() as m:
            m.setattr(run, "_leapfrog_block", pause_after_first)
            status = run.advance(
                4, leapfrog_block_size=1, checkpoint_interval=60, native_batch=False
            )
        assert status.committed_budget == 0
        assert run.state.leapfrogs_completed == 1
        assert run.verify() == 2
    with hmc_model.resume_run(root) as run:
        run.advance(4, leapfrog_block_size=1, checkpoint_interval=60)
        assert read_checkpoint(run.checkpoint_path)[1] == final
        np.testing.assert_array_equal(run.fit().draws(), expected)
        run.verify()
