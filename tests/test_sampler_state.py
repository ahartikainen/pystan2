"""Check transport and exact continuation through the synthetic bridge."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pystan import StanMCMC, load_checkpoint
from pystan._checkpoint import read_checkpoint
from tests.test_bridge import fake_model  # noqa: F401


@pytest.mark.bridge
@pytest.mark.parametrize("metric", ["diag_e", "unit_e", "dense_e"])
@pytest.mark.parametrize("split", [0, 7])
def test_sampler_checkpoint(fake_model, tmp_path, metric, split):  # noqa: F811
    kw = dict(metric=metric, seed=92, initial=[2.5], chain_id=4)
    with fake_model.sampler(**kw) as baseline:
        expected = baseline.advance(20)
        state = baseline._native.checkpoint()
    with fake_model.sampler(**kw) as session:
        first = session.advance(split) if split else None
        path = session.save(tmp_path / "nuts.zip")
        assert session.state.iteration == split
    with load_checkpoint(path, model=fake_model) as restored:
        second = restored.advance(20 - split)
        assert restored._native.checkpoint() == state
        assert isinstance(second, StanMCMC)
        assert second.chain_ids == (4,)
        assert second.tuning.metric == metric
        actual = np.concatenate([first.draws(), second.draws()]) if split else second.draws()
        np.testing.assert_array_equal(actual, expected.draws())
        assert restored.state.iteration == 20
        assert restored.state.to_xarray().inverse_metric.ndim == (2 if metric == "dense_e" else 1)
        assert second.to_datatree().posterior.x.shape == (1, 20 - split)


@pytest.mark.bridge
def test_sampler_new_process(fake_model, tmp_path):  # noqa: F811
    path, output = tmp_path / "nuts.zip", tmp_path / "output.zip"
    with fake_model.sampler(seed=3) as session:
        session.advance(4)
        session.save(path)
        session.advance(7)
        expected = session._native.checkpoint()
    script = """
import sys
from pystan import StanModel, _native
model = object.__new__(StanModel)
model.model_code = model.model_name = 'fixture'
model._library = _native.Library(sys.argv[1])
with model.load_checkpoint(sys.argv[2]) as session:
    session.advance(7)
    session.save(sys.argv[3])
"""
    subprocess.run(
        [sys.executable, "-c", script, fake_model._library.path, str(path), str(output)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    assert read_checkpoint(output)[1] == expected


@pytest.mark.bridge
def test_sampler_settings(fake_model):  # noqa: F811
    for kwargs in (
        {"stepsize": 0},
        {"stepsize_jitter": 1},
        {"chain_id": 0},
        {"metric": "unit_e", "inverse_metric": [2]},
        {"inverse_metric": [-1]},
    ):
        with pytest.raises(ValueError):
            fake_model.sampler(**kwargs)
