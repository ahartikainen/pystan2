"""Transactional inference runs tested with the synthetic compiled ABI."""

import asyncio
import subprocess
import sys
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from filelock import Timeout

from pystan import StanMCMC, _checkpoint_run
from pystan._checkpoint import read_checkpoint
from tests.test_bridge import fake_model  # noqa: F401


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,options",
    [("sampler", {"chain_id": 3}), ("sample", {"chain_ids": [3, 5], "parallel_chains": 2})],
)
@pytest.mark.parametrize("algorithm", ["nuts", "hmc"])
def test_sampling_run_exact_resume(fake_model, tmp_path, method, options, algorithm):  # noqa: F811
    kw = dict(options, seed=21, num_warmup=20, algorithm=algorithm)
    if algorithm == "hmc":
        kw["int_time"] = 1.3
    factory = fake_model.sampler if method == "sampler" else fake_model.samplers
    with factory(**kw) as baseline:
        warmup = baseline._warmup(20, raw_fit=True).draws()
        expected = baseline.advance(13)
        baseline.save(tmp_path / "baseline.zip")
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method=method, **kw) as run:
        assert run.status.committed_blocks == 0
        with pytest.raises(ValueError, match="warmup"):
            run.advance(1)
        assert run.status.lifecycle == "paused"
        run.warmup(7, block_size=3)
        assert run.status.committed_blocks == 3
        assert run.status.committed_budget == 7
        with pytest.raises(ValueError, match="No committed posterior"):
            run.fit()
        with pytest.raises(Timeout):
            fake_model.resume_run(path)
        blocks = list(run.iter_blocks())
        assert sum(t.warmup_posterior.sizes["draw"] for t in blocks) == 7
    with fake_model.resume_run(path) as run:
        run.warmup(block_size=4)
        run.advance(5, block_size=2)
    with fake_model.resume_run(path) as run:
        run.advance(8, block_size=3)
        out = run.fit(draws_path=tmp_path / "combined.npy")
        assert isinstance(out, StanMCMC)
        assert out.chain_ids == expected.chain_ids
        assert out.num_draws_warmup == 20
        assert out.num_draws_sampling == 13
        np.testing.assert_array_equal(
            out.draws(inc_warmup=True), np.concatenate((warmup, expected.draws()))
        )
        np.testing.assert_array_equal(out.draws(), expected.draws())
        assert out.metadata["settings"]["iter_sampling"] == 13
        assert out.metadata["settings"]["transition_stop"] == 33
        assert out.metadata["settings"]["stateful_phase"] == "combined"
        assert out.to_datatree().warmup_posterior.sizes["draw"] == 20
        assert not (tmp_path / "combined.npy.incomplete").exists()
        assert run.fit(include_warmup=False).num_draws_warmup == 0
        np.testing.assert_array_equal(run.result(include_warmup=False).draws(), expected.draws())
        assert run.verify() == run.status.committed_blocks + 1
        expected_state = read_checkpoint(tmp_path / "baseline.zip")[1]
        assert read_checkpoint(run.checkpoint_path)[1] == expected_state
    np.testing.assert_array_equal(run.fit().draws(), expected.draws())


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,options,result_options",
    [
        ("optimizer", {}, {}),
        ("vi", {"adapt_engaged": False}, {"draws": 5, "seed": 13}),
        ("vi", {"defer_adaptation": True, "adapt_iter": 5}, {"draws": 5, "seed": 13}),
        ("pathfinder", {}, {"draws": 5, "seed": 13}),
        ("pathfinders", {"num_paths": 2}, {"draws": 5, "seed": 13}),
    ],
)
def test_other_run_exact_resume(fake_model, tmp_path, method, options, result_options):  # noqa: F811
    factory = {
        "optimizer": fake_model.optimizer,
        "vi": fake_model.variational_session,
        "pathfinder": fake_model.pathfinder_session,
        "pathfinders": fake_model.pathfinders,
    }[method]
    kw = dict(options, seed=42, initial=[2.5])
    with factory(**kw) as baseline:
        if options.get("defer_adaptation"):
            baseline.adapt()
        baseline.advance(20)
        baseline.save(tmp_path / "baseline.zip")
        expected = baseline.result(**result_options)
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method=method, **kw) as run:
        if options.get("defer_adaptation"):
            with pytest.raises(ValueError, match="adaptation"):
                run.advance(1)
            run.adapt(7, block_size=3)
        else:
            run.advance(7, block_size=3)
    with fake_model.resume_run(path) as run:
        if options.get("defer_adaptation"):
            run.adapt(block_size=3)
            assert not run.state.adapting
            assert run.state.iteration == 0
            run.advance(20, block_size=4)
        else:
            run.advance(13, block_size=4)
        assert run.verify() == run.status.committed_blocks + 1
        expected_state = read_checkpoint(tmp_path / "baseline.zip")[1]
        assert read_checkpoint(run.checkpoint_path)[1] == expected_state
        snapshots = list(run.iter_states(include_initial=True))
        first = snapshots[0][0] if isinstance(snapshots[0], tuple) else snapshots[0]
        last = snapshots[-1][0] if isinstance(snapshots[-1], tuple) else snapshots[-1]
        assert first.iteration == 0
        assert last.iteration == 20
        actual = run.result(**result_options)
        if method == "optimizer":
            np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
        else:
            np.testing.assert_array_equal(actual.draws(), expected.draws())


@pytest.mark.bridge
def test_async_pause_and_single_writer(fake_model, tmp_path, monkeypatch):  # noqa: F811
    started, release = Event(), Event()
    with fake_model.checkpoint_run(tmp_path / "run", method="sampler", seed=3) as run:
        original = run._session.advance

        def held(n):
            started.set()
            assert release.wait(5)
            return original(n)

        monkeypatch.setattr(run._session, "advance", held)
        future = run.submit(10, block_size=2)
        try:
            assert started.wait(5)
            assert run.status.lifecycle == "running"
            assert run.state.iteration == 0
            assert not future.cancel()
            with pytest.raises(RuntimeError, match="active job"):
                run.submit(1)
            run.pause()
        finally:
            release.set()
        status = future.result(timeout=5)
        assert status.committed_budget == 2
        assert run.status.lifecycle == "paused"
        assert run.state.iteration == 2

        async def continue_run():
            return await asyncio.wrap_future(run.submit(8, block_size=3))

        assert asyncio.run(continue_run()).committed_budget == 8
        assert run.fit().num_draws_sampling == 10


@pytest.mark.bridge
def test_failed_block_recovers_without_duplicates(fake_model, tmp_path, monkeypatch):  # noqa: F811
    kw = dict(seed=17, chains=2)
    with fake_model.samplers(**kw) as baseline:
        expected = baseline.advance(10)
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, **kw) as run:
        run.advance(3)
        with monkeypatch.context() as m:

            def fail(*args):
                raise OSError("simulated output failure")

            m.setattr(_checkpoint_run, "_write_fit", fail)
            with pytest.raises(OSError, match="simulated"):
                run.advance(4)
        assert run.status.lifecycle == "failed"
        assert run.state[0].iteration == 3
        assert run.fit().num_draws_sampling == 3
        assert not list(path.glob(".pending-*"))
        with pytest.raises(RuntimeError, match="recover"):
            run.advance(1)
        run.recover()
        assert run.status.lifecycle == "paused"
        run.advance(7, block_size=3)
        np.testing.assert_array_equal(run.fit().draws(), expected.draws())


@pytest.mark.bridge
def test_process_crash_during_output_commit(fake_model, tmp_path):  # noqa: F811
    path = tmp_path / "run"
    code = """
import os, sys
from pystan import StanModel, _native, _checkpoint_run
model = object.__new__(StanModel)
model.model_code = model.model_name = 'fixture'
model._library = _native.Library(sys.argv[1])
run = model.checkpoint_run(sys.argv[2], method='sampler', seed=9)
run.advance(3)
_checkpoint_run._write_fit = lambda *a: os._exit(17)
run.advance(4)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, fake_model._library.path, str(path)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert result.returncode == 17
    assert list(path.glob(".pending-*"))
    with fake_model.resume_run(path) as run:
        assert run.state.iteration == 3
        run.advance(7)
        with fake_model.sampler(seed=9) as baseline:
            np.testing.assert_array_equal(run.fit().draws(), baseline.advance(10).draws())


@pytest.mark.bridge
@pytest.mark.parametrize("filename", ["state.zip", "draws.npz", "commit.json"])
def test_corruption_detected(fake_model, tmp_path, filename):  # noqa: F811
    path = tmp_path / "run"
    with fake_model.checkpoint_run(path, method="sampler", seed=9) as run:
        run.advance(3)
    damaged = path / "000000000001" / filename
    if filename == "commit.json":
        content = damaged.read_text()
        damaged.write_text(content.replace('"budget":3', '"budget":4'))
    else:
        with damaged.open("ab") as stream:
            stream.write(b"damage")
    if filename == "draws.npz":
        with fake_model.resume_run(path) as run:
            with pytest.raises(ValueError, match="checksum"):
                run.fit()
            with pytest.raises(ValueError, match="checksum"):
                run.verify()
    else:
        with pytest.raises(ValueError, match="checksum"):
            fake_model.resume_run(path)


@pytest.mark.bridge
def test_posterior_tail_and_export(fake_model, tmp_path, monkeypatch):  # noqa: F811
    with fake_model.checkpoint_run(
        tmp_path / "run", chain_ids=[7, 9], seed=2, num_warmup=4
    ) as run:
        run.warmup(block_size=2)
        assert run.posterior_tail("x", 3) == {}
        run.advance(9, block_size=3)
        fit = run.fit()
        original = _checkpoint_run._read_fit
        files = []

        def observed(path, record):
            files.append(path)
            return original(path, record)

        monkeypatch.setattr(_checkpoint_run, "_read_fit", observed)
        tail = run.posterior_tail("x", 4)
        assert len(files) == 2  # Does not read warmup or the full posterior history.
        for i, chain in enumerate(fit.chain_ids):
            assert tail[chain] == tuple(zip(range(6, 10), fit["x"][-4:, i], strict=True))
        with pytest.raises(KeyError):
            run.posterior_tail("not_a_column", 3)
        with pytest.raises(ValueError):
            run.posterior_tail("x", 0)
        exported = run.export_checkpoint(tmp_path / "export.zip")
        assert read_checkpoint(exported) == read_checkpoint(run.checkpoint_path)
        with pytest.raises(FileExistsError):
            run.export_checkpoint(exported)
        assert exported.is_file()
    assert run.posterior_tail("x", 4) == tail
