"""Stateful ADVI bridge, checkpoint and result interoperability tests."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pystan import StanVariational, load_checkpoint
from pystan._checkpoint import read_checkpoint
from tests.test_bridge import fake_model  # noqa: F401


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
@pytest.mark.parametrize("split", [0, 7])
def test_advi_exact_checkpoint(fake_model, tmp_path, algorithm, split):  # noqa: F811
    kw = dict(algorithm=algorithm, seed=92, initial=[2.5], eval_elbo=3, adapt_engaged=False)
    with fake_model.variational_session(**kw) as baseline:
        expected = baseline.advance(20)
        state = baseline._native.checkpoint()
        fit = baseline.result(draws=12, seed=123)
        assert baseline._native.checkpoint() == state
    with fake_model.variational_session(**kw) as session:
        assert session.state.elbo is None
        if split:
            session.advance(split)
        original = session._native.checkpoint()
        path = session.save(tmp_path / "vi.zip")
        session.result(draws=5, seed=22)
        assert session._native.checkpoint() == original
    with load_checkpoint(path, model=fake_model) as restored:
        assert restored._native.checkpoint() == original
        after = restored.advance(20 - split)
        assert restored._native.checkpoint() == state
        assert after.iteration == 20 and after.elbo_iteration == 18
        assert after.elbo == expected.elbo
        for name in (
            "mean",
            "scale",
            "mean_gradient",
            "scale_gradient",
            "mean_squared_gradient",
            "scale_squared_gradient",
        ):
            np.testing.assert_array_equal(getattr(after, name), getattr(expected, name))
            assert not getattr(after, name).flags.writeable
        np.testing.assert_array_equal(after.covariance(), expected.covariance())
        assert after.to_xarray().scale.ndim == (1 if algorithm == "meanfield" else 2)
        actual = restored.result(draws=12, seed=123)
        assert isinstance(actual, StanVariational)
        np.testing.assert_array_equal(actual.draws(), fit.draws())
        assert actual.variational_mean["x"] == after.mean[0]
        assert actual.to_datatree().posterior.x.shape == (12,)


@pytest.mark.bridge
def test_advi_new_process(fake_model, tmp_path):  # noqa: F811
    path, output = tmp_path / "vi.zip", tmp_path / "output.zip"
    with fake_model.variational_session(algorithm="fullrank", seed=4) as session:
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
def test_advi_invalid_options(fake_model):  # noqa: F811
    for kwargs in (
        {"algorithm": "bad"},
        {"eta": 0},
        {"grad_samples": 0},
        {"adapt_engaged": "false"},
    ):
        with pytest.raises(ValueError):
            fake_model.variational_session(**kwargs)
