"""Check transport and exact continuation through the synthetic bridge."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pystan._checkpoint import read_checkpoint
from pystan.compatibility import StanMCMC, load_checkpoint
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
from pystan.compatibility import StanModel
from pystan import _native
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


@pytest.mark.bridge
@pytest.mark.parametrize("metric", ["diag_e", "unit_e", "dense_e"])
@pytest.mark.parametrize("split", [0, 4, 5, 6, 19, 20])
def test_adaptive_sampler_checkpoint(fake_model, tmp_path, metric, split):  # noqa: F811
    import xarray as xr

    kw = dict(metric=metric, seed=92, initial=[2.5], chain_id=4, num_warmup=20)
    with fake_model.sampler(**kw) as baseline:
        warmup = baseline.warmup()
        final_tuning = baseline.state
        expected = baseline.advance(7)
        state = baseline._native.checkpoint()
    with fake_model.sampler(**kw) as session:
        original = session._native.checkpoint()
        with pytest.raises(ValueError, match="Complete adaptive warmup"):
            session.advance(1)
        with pytest.raises(ValueError, match="exceeds"):
            session.warmup(21)
        assert session._native.checkpoint() == original
        first = session.warmup(split) if split else None
        path = session.save(tmp_path / "warmup.zip")
        saved = session._native.checkpoint()
        assert session.state.warmup_completed == split
        assert session.state.adapting == (split < 20)
    with load_checkpoint(path, model=fake_model) as restored:
        assert restored._native.checkpoint() == saved
        second = restored.warmup() if split < 20 else None
        for block in (first, second):
            if block is not None:
                assert set(block.children) == {"warmup_posterior", "warmup_sample_stats"}
                assert block.attrs["phase"] == "warmup"
        for group in warmup.children:
            pieces = [block[group].to_dataset() for block in (first, second) if block is not None]
            combined = xr.concat(pieces, dim="draw")
            xr.testing.assert_identical(combined, warmup[group].to_dataset())
        with pytest.raises(ValueError, match="No adaptive warmup"):
            restored.warmup(1)
        assert restored.state.step_size == final_tuning.step_size
        np.testing.assert_array_equal(restored.state.inverse_metric, final_tuning.inverse_metric)
        actual = restored.advance(7)
        assert restored._native.checkpoint() == state
        np.testing.assert_array_equal(actual.draws(), expected.draws())
        assert actual.tuning.step_size[0] == final_tuning.step_size
        assert actual.metadata["settings"]["stateful_warmup"] == 20
        assert restored.state.sampling_iteration == 7
        assert restored.state.iteration == 27
        assert not restored.state.adapting
        assert restored.state.to_xarray().warmup_remaining.item() == 0


@pytest.mark.bridge
def test_adaptive_sampler_new_process(fake_model, tmp_path):  # noqa: F811
    path, output = tmp_path / "warmup.zip", tmp_path / "output.zip"
    with fake_model.sampler(seed=3, num_warmup=20) as session:
        session.warmup(7)
        session.save(path)
        session.warmup()
        session.advance(7)
        expected = session._native.checkpoint()
    script = """
import sys
from pystan.compatibility import StanModel
from pystan import _native
model = object.__new__(StanModel)
model.model_code = model.model_name = 'fixture'
model._library = _native.Library(sys.argv[1])
with model.load_checkpoint(sys.argv[2]) as session:
    session.warmup()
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
@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_warmup": -1},
        {"num_warmup": True},
        {"adapt_delta": 1},
        {"adapt_gamma": 0},
        {"adapt_kappa": 2},
        {"adapt_window": 0},
        {"adapt_t0": 0},
        {"adapt_init_buffer": -1},
    ],
)
def test_adaptive_settings(fake_model, kwargs):  # noqa: F811
    with pytest.raises(ValueError):
        fake_model.sampler(**kwargs)


@pytest.mark.bridge
def test_adaptive_sampler_rejects_changed_schedule(fake_model, tmp_path):  # noqa: F811
    from pystan._checkpoint import write_checkpoint

    with fake_model.sampler(seed=3, num_warmup=20) as session:
        session.warmup(7)
        metadata = session.metadata
        native = session._native.checkpoint()
    metadata["settings"]["warmup"] += 1
    path = write_checkpoint(tmp_path / "changed.zip", metadata, native)
    with pytest.raises(RuntimeError, match="adaptation settings mismatch"):
        load_checkpoint(path, model=fake_model)
