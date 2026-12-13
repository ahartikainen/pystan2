"""Modern execution, streaming and lossless persistence contract."""

import asyncio
import gc
import subprocess
import sys
import zipfile
from concurrent.futures import TimeoutError
from threading import Event

import numpy as np
import pytest
from test_bridge import fake_model  # noqa: F401
from test_modern_api import _draw_fit, _mock_model, _point_fit

import pystan
from pystan._modern_execution import InferenceRun
from pystan._modern_results import _wrap_result
from pystan._progress import ProgressEvent
from pystan.compatibility import StanLaplace, StanPathfinder, StanVariational


def test_background_success_snapshot_and_await(monkeypatch):
    model, calls = _mock_model(monkeypatch)
    posterior = model.bind({})
    native = model.native_model
    original = native.sample
    started, release = Event(), Event()
    events = []

    def held(data, **options):
        started.set()
        assert release.wait(5)
        options["cancel_token"].check()
        options["progress"](ProgressEvent(1, "done", 5, 5, 5))
        return original(data, **options)

    monkeypatch.setattr(native, "sample", held)
    init = {"mu": 0.1}
    with posterior.sample(
        chains=2, warmup=0, draws=5, background=True, init=init, progress=events.append
    ) as run:
        try:
            assert isinstance(run, pystan.InferenceRun)
            assert started.wait(5)
            assert run.status == "running"
            assert not run.done
            with pytest.raises(TimeoutError):
                run.result(timeout=0.001)
            with pytest.raises(RuntimeError, match="cannot be checkpointed"):
                run.checkpoint()
            init["mu"] = 999
        finally:
            release.set()

        async def collect():
            assert await run is run
            return await run.result_async()

        fit = asyncio.run(collect())
        assert isinstance(fit, pystan.SampleResult)
        assert run.status == "completed" and run.done
        assert run.result() is fit
        assert not run.cancel()
        assert run.progress == tuple(events)
        assert calls[-1][2]["inits"] == {"mu": 0.1}


def test_background_cancellation_failure_and_cancelled_waiter():
    started, release = Event(), Event()

    def held(run):
        started.set()
        assert release.wait(5)
        run._token.check()
        return 42

    with InferenceRun("fixture", held) as run:
        try:
            assert started.wait(5)

            async def interrupt_waiter():
                async def wait_for_run():
                    return await run

                waiter = asyncio.create_task(wait_for_run())
                await asyncio.sleep(0)
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter

            asyncio.run(interrupt_waiter())
            assert run.status == "running"
            assert run.cancel()
            assert run.status == "cancelling"
        finally:
            release.set()
        with pytest.raises(pystan.InferenceCancelled):
            run.result(5)
        assert run.status == "cancelled"

    def failed(run):
        raise ValueError("original native error")

    with InferenceRun("fixture", failed) as run:
        with pytest.raises(ValueError, match="original native error"):
            run.result(5)
        assert run.status == "failed"


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,kwargs,expected",
    [
        (
            "sample",
            dict(chains=2, warmup=2, draws=5, chain_ids=3, save_warmup=True, save_history=True),
            pystan.SampleResult,
        ),
        ("optimize", dict(max_iterations=20, save_history=True), pystan.OptimizeResult),
        (
            "variational",
            dict(draws=5, max_iterations=20, eval_elbo=5, save_history=True),
            pystan.VariationalResult,
        ),
        (
            "pathfinder",
            dict(paths=1, draws=5, num_elbo_draws=5, save_history=True),
            pystan.PathfinderResult,
        ),
        ("laplace", dict(draws=5, save_history=True), pystan.LaplaceResult),
    ],
)
def test_async_services_identical(fake_model, method, kwargs, expected):  # noqa: F811
    with pystan.CompiledModel(fake_model).bind({}, seed=1) as posterior:
        if method == "laplace":
            kwargs = dict(kwargs, mode=posterior.optimize(seed=9, jacobian_adjustment=True))
        call = getattr(posterior, method)
        baseline = call(seed=17, **kwargs)
        with call(seed=17, background=True, **kwargs) as run:
            fit = run.result(10)
            assert isinstance(fit, expected)
            assert run.status == "completed"
            assert run.progress and all(e.phase == "done" for e in run.progress)
            for name in baseline:
                np.testing.assert_array_equal(fit[name], baseline[name])
            if method == "sample":
                assert run.history
                assert {b.phase for b in run.history} == {"warmup", "posterior"}
                assert all(isinstance(b, pystan.RunHistoryBatch) for b in run.history)
                assert all(not b.values.flags.writeable for b in run.history)
            if fit.history_array is not None:
                assert run.history
                np.testing.assert_array_equal(fit.history_array, baseline.history_array)


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,options,result_options",
    [
        ("sample", dict(chains=2, warmup=6, parallel_chains=1), {}),
        ("optimize", {}, {}),
        ("variational", {"adapt_engaged": False}, {"draws": 5, "seed": 13}),
        ("pathfinder", {"paths": 1}, {"draws": 5, "seed": 13}),
        ("pathfinder", {"paths": 2}, {"draws": 5, "seed": 13}),
    ],
)
def test_modern_journal_resume(fake_model, tmp_path, method, options, result_options):  # noqa: F811
    model = pystan.CompiledModel(fake_model)
    with model.bind({}, seed=7) as posterior:
        args = dict(method=method, init=[2.5], seed=21, **options)
        with posterior.checkpoint_run(tmp_path / "whole", **args) as run:
            if method == "sample":
                run.warmup()
            run.advance(20)
            baseline = run.result(**result_options)
        with posterior.checkpoint_run(tmp_path / "split", **args) as run:
            assert isinstance(run, pystan.ResumableRun)
            if method == "sample":
                run.warmup(2, block_size=1)
            else:
                run.advance(7, block_size=3)
            path = run.checkpoint()
            assert path.is_dir()
            assert run.verify() >= 2
        with posterior.resume(path) as run:
            if method == "sample":
                run.warmup(block_size=2)
                run.advance(20, background=True, block_size=3)
            else:
                run.advance(13, background=True, block_size=4)

            async def wait_for_run():
                return await run

            assert asyncio.run(wait_for_run()) is run
            assert run.status == "paused"
            assert run.progress and run.history
            history = tuple(run.iter_history())
            assert history and all(isinstance(b, pystan.RunHistoryBatch) for b in history)
            fit = run.result(**result_options)
            for name in baseline:
                np.testing.assert_array_equal(fit[name], baseline[name])
            assert run.verify() >= 2
        # A binding with different data must not silently resume saved data.
        with model.bind({"different": 1}, seed=7) as different:
            with pytest.raises(ValueError, match="Checkpoint data"):
                different.resume(path)
        # The failed mismatch released the journal writer lock.
        with posterior.resume(path):
            pass


@pytest.mark.parametrize(
    "factory",
    [
        _draw_fit,
        _point_fit,
        lambda: _draw_fit(StanVariational, "advi_meanfield", warmup=0, chains=1),
        lambda: _draw_fit(StanPathfinder, "pathfinder", warmup=0, chains=1),
        lambda: _draw_fit(StanLaplace, "laplace", warmup=0, chains=1),
    ],
)
def test_result_zip_roundtrip(factory, tmp_path):
    native = factory()
    if native.method == "optimize":
        native._set_history(native._output[0].copy())
    fit = _wrap_result(native)
    path = tmp_path / "result.zip"
    assert fit.save(path) == path
    restored = pystan.load_result(path)
    assert type(restored) is type(fit)
    for key in fit:
        np.testing.assert_array_equal(restored[key], fit[key])
    assert restored.metadata == fit.metadata
    if fit.history_array is not None:
        np.testing.assert_array_equal(restored.history_array, fit.history_array)
    with pytest.raises(FileExistsError):
        fit.save(path)
    fit.save(path, overwrite=True)
    assert path.is_file()
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        members = {name: archive.read(name) for name in archive.namelist()}
    raw = bytearray(members["native.npy"])
    raw[-1] ^= 1
    members["native.npy"] = bytes(raw)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="checksum"):
        pystan.load_result(bad)


def test_zip_without_optional_dependencies(tmp_path):
    path = tmp_path / "fit.zip"
    _wrap_result(_draw_fit()).save(path)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for name in ('xarray', 'arviz', 'pandas', 'h5netcdf', 'zarr'):
    sys.modules[name] = None
import pystan
fit = pystan.load_result(sys.argv[1])
assert fit['mu'].shape == (2, 4)
fit.save(sys.argv[2])
""",
            str(path),
            str(tmp_path / "copy.zip"),
        ],
        check=True,
    )


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,options",
    [
        ("value", {}),
        ("gradient", {}),
        ("jacobian", {}),
        ("hessian", {"derivative_method": "numerical"}),
        ("hvp", {"derivative_method": "numerical", "direction": [2.0]}),
        ("jvp", {"direction": [2.0]}),
        ("vjp", {"cotangent": [2.0]}),
    ],
)
def test_model_chunking_and_borrowing(fake_model, method, options):  # noqa: F811
    with pystan.CompiledModel(fake_model).bind({}, seed=3, batch_workers=2) as posterior:
        f = posterior.log_density
        x = np.arange(14, dtype=np.float64).reshape(7, 2)[:, ::2]
        baseline = f.batch(x, method=method, **options)
        result = f.batch(x, method=method, copy=False, chunk_rows=2, **options)
        chunks = list(f.iter_batch(x, method=method, copy=False, chunk_rows=2, **options))
        assert [(c.start, c.stop) for c in chunks] == [(0, 2), (2, 4), (4, 6), (6, 7)]

        def parts(value):
            return value if isinstance(value, tuple) else (value,)

        for expected, actual, *blocks in zip(
            parts(baseline), parts(result), *(parts(c.result) for c in chunks), strict=True
        ):
            np.testing.assert_array_equal(expected, actual)
            np.testing.assert_array_equal(actual, np.concatenate(blocks))
            assert not actual.flags.writeable
        for actual in parts(f.batch(np.empty((0, 1)), method=method, **options)):
            assert actual.shape[0] == 0
        assert list(f.iter_batch(np.empty((0, 1)), method=method, **options)) == []
        assert len(list(f.batch(x, method=method, stream=True, chunk_rows=2, **options))) == 4
        assert len(list(f.iter_batch(x, method=method, chunk_bytes=1, **options))) == len(x)
        assert x.flags.writeable
        del f, chunks
    gc.collect()
    for actual in parts(result):
        assert np.isfinite(actual).all()


@pytest.mark.bridge
def test_unconstrained_results_and_bridge(fake_model, tmp_path):  # noqa: F811
    with pystan.CompiledModel(fake_model).bind({}, seed=7) as posterior:
        fit = posterior.sample(chains=2, warmup=3, draws=5, save_warmup=True, seed=9)
        native = posterior.native_bound
        name = native.constrained_param_names[0]
        assert native._native.unconstrain_batch(np.empty((0, 1))).shape == (0, 1)
        expected = np.asarray(
            [[native.unconstrain_array([row]) for row in chain] for chain in fit[name]]
        )
        actual = fit.to_unconstrained(posterior, chunk_rows=2)
        np.testing.assert_array_equal(actual, expected)
        assert actual.shape == (2, 5, 1) and not actual.flags.writeable
        assert fit.to_unconstrained(posterior, include_warmup=True).shape == (2, 8, 1)
        ds = fit.to_unconstrained(posterior, labeled=True)
        assert ds.dims == ("chain", "draw", "unconstrained_parameter")
        path = tmp_path / "fit.zip"
        fit.save(path)
        restored = pystan.load_result(path)
        np.testing.assert_array_equal(restored.to_unconstrained(posterior), expected)
        with pytest.raises(RuntimeError, match="compiled model"):
            restored.to_unconstrained()
