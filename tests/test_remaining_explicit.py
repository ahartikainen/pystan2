"""Synthetic ABI tests for new explicit algorithms, not Stan numerical tests."""

import numpy as np
import pytest

from pystan._checkpoint import write_checkpoint
from pystan.compatibility import load_checkpoint
from tests.test_bridge import fake_model  # noqa: F401


@pytest.mark.bridge
@pytest.mark.parametrize("metric", ["diag_e", "dense_e", "unit_e"])
@pytest.mark.parametrize("split", [0, 7, 20, 23])
def test_static_checkpoint(fake_model, tmp_path, metric, split):  # noqa: F811
    kw = dict(algorithm="hmc", int_time=1.3, num_warmup=20, metric=metric, seed=92)
    with fake_model.sampler(**kw) as baseline:
        baseline.warmup()
        fit = baseline.advance(10)
        state = baseline._native.checkpoint()
        steps = baseline.state.leapfrog_steps
    with fake_model.sampler(**kw) as session:
        if split:
            session.warmup(min(split, 20))
        first = session.advance(split - 20) if split > 20 else None
        path = session.save(tmp_path / "hmc.zip")
        saved = session._native.checkpoint()
    with load_checkpoint(path, model=fake_model) as restored:
        assert restored._native.checkpoint() == saved
        if split < 20:
            warm = restored.warmup()
            assert set(warm.children) == {"warmup_posterior", "warmup_sample_stats"}
        second = restored.advance(10 - max(0, split - 20))
        assert restored._native.checkpoint() == state
        assert restored.state.leapfrog_steps == steps
        assert restored.state.algorithm == "static"
        assert restored.state.to_xarray().integration_time == 1.3
        assert "int_time__" in second.column_names
        assert "treedepth__" not in second.column_names
        assert "divergent__" not in second.column_names
        actual = np.concatenate([first.draws(), second.draws()]) if first else second.draws()
        np.testing.assert_array_equal(actual, fit.draws())


@pytest.mark.bridge
@pytest.mark.parametrize(
    "options",
    [
        {"algorithm": "hmc", "int_time": 0},
        {"algorithm": "hmc", "int_time": 1e20},
        {"algorithm": "hmc", "max_depth": 5},
        {"algorithm": "nuts", "int_time": 1},
    ],
)
def test_invalid_static_settings(fake_model, options):  # noqa: F811
    with pytest.raises(ValueError):
        fake_model.sampler(**options)


@pytest.mark.bridge
def test_fixed_static_and_tampered_checkpoint(fake_model, tmp_path):  # noqa: F811
    with fake_model.sampler(algorithm="static", seed=11, int_time=1.5) as session:
        assert session.state.leapfrog_steps == 15
        session.advance(3)
        metadata = session.metadata
        native = session._native.checkpoint()
        path = session.save(tmp_path / "fixed.zip")
        expected = session.advance(7)
    with load_checkpoint(path, model=fake_model) as session:
        np.testing.assert_array_equal(session.advance(7).draws(), expected.draws())
    metadata["settings"]["int_time"] = 2.5
    path = write_checkpoint(tmp_path / "bad.zip", metadata, native)
    with pytest.raises(RuntimeError, match="integration time"):
        load_checkpoint(path, model=fake_model)


@pytest.mark.bridge
@pytest.mark.parametrize("split", [0, 3])
def test_newton_checkpoint(fake_model, tmp_path, split):  # noqa: F811
    opts = dict(algorithm="Newton", initial=[2.5], seed=2)
    with fake_model.optimizer(**opts) as session:
        session.advance(9)
        final = session._native.checkpoint()
        expected = session.state
    with fake_model.optimizer(**opts) as session:
        if split:
            session.advance(split)
        path = session.save(tmp_path / "newton.zip")
        assert session.metadata["settings"]["tol_obj"] == 1e-8
    with load_checkpoint(path, model=fake_model) as session:
        session.advance(9 - split)
        assert session._native.checkpoint() == final
        np.testing.assert_array_equal(session.state.gradient, expected.gradient)
        assert session.result().metadata["settings"]["algorithm"] == "NEWTON"


@pytest.mark.bridge
def test_newton_rejects_ignored_settings(fake_model):  # noqa: F811
    with pytest.raises(ValueError, match="quasi-Newton options"):
        fake_model.optimizer(algorithm="Newton", history_size=10)


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["nuts", "hmc"])
def test_collection_checkpoint_and_disk(fake_model, tmp_path, algorithm):  # noqa: F811
    from pystan.compatibility import SamplerCollection

    kw = dict(
        algorithm=algorithm,
        num_warmup=20,
        seed=92,
        chain_ids=[5, 2, 9],
        initials=[[0.2], [0.3], [0.4]],
        stepsize=[0.1, 0.2, 0.3],
        inverse_metric=[[1.0], [1.5], [2.0]],
    )
    with fake_model.samplers(**kw, parallel_chains=1) as baseline:
        warm = baseline.warmup()
        fit = baseline.advance(10)
        expected = [s._native.checkpoint() for s in baseline._sessions]
    with fake_model.samplers(**kw, parallel_chains=3) as group:
        warm1 = group.warmup(7, draws_path=tmp_path / "warm.npy")
        path = group.save(tmp_path / "group.zip")
        assert not (tmp_path / "warm.npy.incomplete").exists()
    with load_checkpoint(path, model=fake_model) as restored:
        assert isinstance(restored, SamplerCollection)
        assert restored.chain_ids == (5, 2, 9)
        import xarray as xr

        warm2 = restored.warmup()
        for name in warm.children:
            xr.testing.assert_identical(
                xr.concat([warm1[name].to_dataset(), warm2[name].to_dataset()], dim="draw"),
                warm[name].to_dataset(),
            )
        parts = list(restored.iter_draws(10, block_size=4, draws_directory=tmp_path / "draws"))
        np.testing.assert_array_equal(np.concatenate([part.draws() for part in parts]), fit.draws())
        assert [s._native.checkpoint() for s in restored._sessions] == expected
        assert [part.num_draws_sampling for part in parts] == [4, 4, 2]
        for part, start, stop in zip(parts, [0, 4, 8], [4, 8, 10], strict=True):
            assert part.chain_ids == (5, 2, 9)
            assert part.tuning.inverse_metric.shape == (3, 1)
            assert part.to_datatree().posterior.draw.values.tolist() == list(range(start, stop))
            mapped = np.load(tmp_path / "draws" / f"posterior-{start}-{stop}.npy", mmap_mode="r")
            np.testing.assert_array_equal(mapped, part.draws())
            assert mapped.flags.f_contiguous
            assert not part.draws().flags.writeable
        assert not np.array_equal(fit.draws()[:, 0], fit.draws()[:, 1])


@pytest.mark.bridge
def test_collection_restore_new_process(fake_model, tmp_path):  # noqa: F811
    import subprocess
    import sys
    from pathlib import Path

    from pystan._checkpoint import read_checkpoint

    path, output = tmp_path / "group.zip", tmp_path / "final.zip"
    with fake_model.samplers(chains=3, seed=12, num_warmup=20, parallel_chains=2) as group:
        group.warmup(6)
        group.save(path)
        group.warmup()
        group.advance(9)
        expected = group.save(tmp_path / "expected.zip")
    script = """
import sys
from pystan.compatibility import StanModel
from pystan import _native
model = object.__new__(StanModel)
model.model_code = model.model_name = 'fixture'
model._library = _native.Library(sys.argv[1])
with model.load_checkpoint(sys.argv[2]) as group:
    group.warmup()
    group.advance(9)
    group.save(sys.argv[3])
"""
    subprocess.run(
        [sys.executable, "-c", script, fake_model._library.path, str(path), str(output)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    assert read_checkpoint(expected) == read_checkpoint(output)


@pytest.mark.bridge
def test_collection_validation_and_failure(fake_model, tmp_path):  # noqa: F811
    from pystan._checkpoint import read_checkpoint

    with pytest.raises(ValueError):
        fake_model.samplers(chain_ids=[1, 1])
    with pytest.raises(ValueError):
        fake_model.samplers(chains=2, initials=[[0]])
    with fake_model.samplers(chains=2, num_warmup=10, seed=13) as group:
        before = group.save(tmp_path / "state.zip")
        with pytest.raises(ValueError, match="Complete adaptive warmup"):
            group.advance(1)
        with pytest.raises(ValueError, match="exceeds"):
            group.warmup(11)
        path = tmp_path / "existing.npy"
        path.touch()
        with pytest.raises(FileExistsError):
            group.warmup(1, draws_path=path)
        assert all(state.iteration == 0 for state in group.state)
        meta, raw = read_checkpoint(before)
        for payload in (raw[:-1], raw + b"extra"):
            bad = write_checkpoint(tmp_path / "bad.zip", meta, payload, overwrite=True)
            with pytest.raises(ValueError):
                load_checkpoint(bad, model=fake_model)
        # A bad labeled result after a completed native block must not allow
        # retrying the block or saving a misleading collection checkpoint.
        with pytest.raises(ValueError):
            group.warmup(1, coords={"bad": [[1]]}, draws_path=tmp_path / "failed.npy")
        assert (tmp_path / "failed.npy.incomplete").exists()
        with pytest.raises(RuntimeError, match="failed during a block"):
            group.save(tmp_path / "cannot-save.zip")


@pytest.mark.bridge
def test_single_disk_and_state_iterators(fake_model, tmp_path):  # noqa: F811
    with fake_model.sampler(seed=3, num_warmup=7) as sampler:
        warm = list(sampler.iter_warmup(block_size=3, draws_directory=tmp_path / "warm"))
        assert [len(block.warmup_posterior.draw) for block in warm] == [3, 3, 1]
        first = sampler.advance(4, draws_path=tmp_path / "draw.npy")
        assert first.to_datatree().posterior.draw.values.tolist() == [0, 1, 2, 3]
        assert sampler.advance(3).to_datatree().posterior.draw.values.tolist() == [4, 5, 6]
        with pytest.raises(FileExistsError):
            sampler.advance(1, draws_path=tmp_path / "draw.npy")
        assert sampler.state.sampling_iteration == 7
        np.testing.assert_array_equal(np.load(tmp_path / "draw.npy"), first.draws())
        raw = np.empty((1, 1, len(first.column_names)), dtype=np.float32)
        with pytest.raises(ValueError, match="Fortran-order"):
            sampler._native.draw_into(raw, 0, 0)
        assert sampler.state.sampling_iteration == 7
    with fake_model.optimizer(algorithm="Newton", seed=4) as opt:
        assert [s.iteration for s in opt.iter_states(8, block_size=3)] == [3, 6, 8]
    with fake_model.variational_session(seed=4) as vi:
        assert [s.iteration for s in vi.iter_states(8, block_size=3)] == [3, 6, 8]
        before = vi._native.checkpoint()
        expected = vi.result(draws=7, seed=1)
        actual = vi.result(draws=7, seed=1, draws_path=tmp_path / "vi.npy")
        assert vi._native.checkpoint() == before
        np.testing.assert_array_equal(expected.draws(), actual.draws())
        np.testing.assert_array_equal(np.load(tmp_path / "vi.npy")[1:], actual.draws())
        assert actual.draws().strides[2] == 8 * 8  # separate center row, no copy
        assert not (tmp_path / "vi.npy.incomplete").exists()
