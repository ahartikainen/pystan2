"""Checkpoint and output contracts for explicit Pathfinder searches."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pystan._checkpoint import read_checkpoint
from pystan.compatibility import StanPathfinder, load_checkpoint
from tests.test_bridge import fake_model  # noqa: F401


@pytest.mark.bridge
@pytest.mark.parametrize("split", [0, 1, 7])
def test_pathfinder_checkpoint(fake_model, tmp_path, split):  # noqa: F811
    options = dict(initial=[2.5], seed=42, path_id=3)
    with fake_model.pathfinder_session(**options) as baseline:
        assert not baseline.state.has_approximation
        with pytest.raises(ValueError, match="No successful"):
            baseline.result()
        state = baseline.advance(20)
        expected = baseline._native.checkpoint()
        assert state.has_approximation and state.path_id == 3
        assert state.best_iteration <= state.iteration
        assert state.best_elbo >= state.last_elbo
        assert not state.best_factor.flags.writeable
        np.testing.assert_array_equal(state.covariance(), [[0.25]])
        assert state.to_xarray().best_factor.shape == (1, 1)
        fit = baseline.result(draws=7, seed=123)
        assert baseline._native.checkpoint() == expected
    with fake_model.pathfinder_session(**options) as session:
        if split:
            session.advance(split)
        saved = session._native.checkpoint()
        path = session.save(tmp_path / "path.zip")
    with load_checkpoint(path, model=fake_model) as restored:
        assert restored._native.checkpoint() == saved
        state = restored.advance(20 - split)
        assert state.iteration == 20
        assert restored._native.checkpoint() == expected
        draws_path = tmp_path / "draws.npy"
        actual = restored.result(draws=7, seed=123, draws_path=draws_path)
        assert isinstance(actual, StanPathfinder)
        np.testing.assert_array_equal(actual.draws(), fit.draws())
        np.testing.assert_array_equal(actual.draw_path_ids, np.full(7, 3))
        assert actual.to_datatree().posterior.x.shape == (7,)
        assert draws_path.exists() and not draws_path.with_name("draws.npy.incomplete").exists()


@pytest.mark.bridge
def test_pathfinder_collection(fake_model, tmp_path):  # noqa: F811
    opts = dict(num_paths=3, path_ids=[3, 5, 7], initials=[[2.5], [1.0], [-1.0]], seed=42)
    with fake_model.pathfinders(**opts, parallel_paths=1) as baseline:
        baseline.advance(20)
        expected = [s._native.checkpoint() for s in baseline._sessions]
        fit = baseline.result(draws=7, seed=123)
    with fake_model.pathfinders(**opts, parallel_paths=3) as group:
        group.advance(7)
        path = group.save(tmp_path / "paths.zip")
        saved = read_checkpoint(path)[1]
        group.result(draws=2, seed=3)
        group.save(path, overwrite=True)
        assert read_checkpoint(path)[1] == saved
    with load_checkpoint(path, model=fake_model) as restored:
        restored.advance(13)
        assert [s._native.checkpoint() for s in restored._sessions] == expected
        actual = restored.result(draws=7, seed=123, draws_path=tmp_path / "raw.npy")
        assert actual.is_raw_proposals
        np.testing.assert_array_equal(actual.draws(), fit.draws())
        np.testing.assert_array_equal(actual.draw_path_ids, np.repeat([3, 5, 7], 7))
        assert actual.to_datatree().pathfinder_proposals.x.shape == (21,)
        with pytest.raises(ValueError, match="[Pp]roposal"):
            actual.to_arviz()


@pytest.mark.bridge
def test_pathfinder_collection_new_process(fake_model, tmp_path):  # noqa: F811
    path, output = tmp_path / "paths.zip", tmp_path / "output.zip"
    with fake_model.pathfinders(num_paths=2, seed=4) as group:
        group.advance(4)
        group.save(path)
        group.advance(7)
        group.save(output)
        expected = read_checkpoint(output)[1]
    script = """
import sys
from pystan.compatibility import StanModel
from pystan import _native
model = object.__new__(StanModel)
model.model_code = model.model_name = 'fixture'
model._library = _native.Library(sys.argv[1])
with model.load_checkpoint(sys.argv[2]) as group:
    group.advance(7)
    group.save(sys.argv[3], overwrite=True)
"""
    subprocess.run(
        [sys.executable, "-c", script, fake_model._library.path, str(path), str(output)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    assert read_checkpoint(output)[1] == expected


@pytest.mark.bridge
def test_pathfinder_bad_options(fake_model):  # noqa: F811
    for kw in ({"path_id": 0}, {"history_size": 0}, {"num_elbo_draws": 0}):
        with pytest.raises(ValueError):
            fake_model.pathfinder_session(**kw)
    with pytest.raises(ValueError, match="distinct"):
        fake_model.pathfinders(num_paths=2, path_ids=[2, 2])


@pytest.mark.bridge
def test_pathfinder_collection_resample(fake_model, tmp_path):  # noqa: F811
    with fake_model.pathfinders(num_paths=2, seed=4) as group:
        group.advance(7)
        state = [s._native.checkpoint() for s in group._sessions]
        proposals = group.result(draws=31, seed=42)
        fit = group.result(
            draws=31,
            seed=42,
            psis_resample=True,
            num_multi_draws=40,
            proposal_path=tmp_path / "proposals.npy",
            draws_path=tmp_path / "fit.npy",
        )
        assert not fit.is_raw_proposals
        assert fit.to_datatree().posterior.x.shape == (40,)
        assert "Fixture resampling" in fit.messages[0]
        assert np.isin(fit.draws()[:, 0, 3], proposals.draws()[:, 0, 3]).all()
        assert set(fit.draw_path_ids) <= {1, 2}
        again = group.result(draws=31, seed=42, psis_resample=True, num_multi_draws=40)
        np.testing.assert_array_equal(fit.draws(), again.draws())
        assert [s._native.checkpoint() for s in group._sessions] == state
        with pytest.raises(ValueError, match="require"):
            group.result(num_multi_draws=10)
