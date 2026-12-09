import asyncio
import threading

import numpy as np
import pytest

from pystan import CancellationToken, diagnostics, misc, pystan3api
from pystan.fit import NUTS_COLUMNS, StanMCMC, _Layout


def test_rdump(tmp_path):
    data = {
        "n": 3,
        "y": np.arange(6).reshape(2, 3),
        "z": np.array([0.2, -1e-10]),
        "empty": np.empty((0, 2)),
    }
    path = tmp_path / "data.R"
    misc.stan_rdump(data, path)
    restored = misc.read_rdump(path)
    for name, value in data.items():
        np.testing.assert_array_equal(restored[name], value)
    path.write_text('x <- system("whoami")\n')
    with pytest.raises(ValueError):
        misc.read_rdump(path)


def test_diagnostics():
    layout = _Layout(["mu"], [()], ["mu"], NUTS_COLUMNS)
    raw = np.zeros((20, 2, len(layout.columns)), order="F")
    raw[:, :, layout.lookup["energy__"]] = np.arange(20)[:, None] % 2
    raw[0, :, layout.lookup["divergent__"]] = 1  # warmup only
    raw[5, 0, layout.lookup["treedepth__"]] = 4
    fit = StanMCMC(raw, layout, warmup=2)
    assert diagnostics.check_div(fit, verbose=False)
    assert diagnostics.check_energy(fit, verbose=False)
    with pytest.raises(ValueError, match="not recorded"):
        diagnostics.check_treedepth(fit)
    assert not diagnostics.check_treedepth(fit, max_treedepth=4, verbose=False)
    fit._inference_settings = {"max_depth": 5}
    assert diagnostics.check_treedepth(fit)
    pytest.importorskip("pandas")
    table = misc.to_dataframe(fit, diagnostics=True)
    assert table.chain.min() == 0
    assert table.draw.min() == 0
    assert "chain" not in misc.to_dataframe(fit, header=False).columns


def test_async_cancel_and_result():
    async def run():
        token = CancellationToken()
        assert await pystan3api._run_async(lambda cancel_token: cancel_token.requested, {}) is False
        started = threading.Event()
        stopped = threading.Event()

        def native(cancel_token):
            started.set()
            try:
                while not cancel_token.requested:
                    stopped.wait(0.001)
                cancel_token.check()
            finally:
                stopped.set()

        task = asyncio.create_task(pystan3api._run_async(native, {"cancel_token": token}))
        try:
            for _ in range(1000):
                if started.is_set():
                    break
                await asyncio.sleep(0.001)
            assert started.is_set()
        finally:
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert token.requested
        assert stopped.is_set()

    asyncio.run(run())


def test_async_wrappers(monkeypatch):
    model = object.__new__(pystan3api.Model)
    monkeypatch.setattr(model, "sample", lambda **kw: kw)
    kw = asyncio.run(model.sample_async(num_chains=2))
    assert kw["num_chains"] == 2
    assert isinstance(kw["cancel_token"], CancellationToken)
    monkeypatch.setattr(pystan3api, "build", lambda *a, **kw: (a, kw))
    assert asyncio.run(pystan3api.build_async("code", {}, 12))[0] == ("code", {}, 12)


def test_adapter_csv_loading(tmp_path):
    from pystan import pystan2api

    layout = _Layout(["mu"], [()], ["mu"], NUTS_COLUMNS)
    raw = np.asfortranarray(np.zeros((5, 2, len(layout.columns))))
    raw[:, :, -1] = np.arange(10).reshape(5, 2)
    fit = StanMCMC(raw, layout)
    paths = fit.to_csv(tmp_path / "chains")
    legacy = pystan2api.load_csv(paths)
    modern = pystan3api.load_csv(paths)
    assert legacy["mu"].shape == (10,)
    assert modern["mu"].shape == (1, 10)
    np.testing.assert_array_equal(modern.native_fit.draws(), fit.draws())
    pytest.importorskip("xarray")
    np.testing.assert_array_equal(pystan3api.inference_tree(modern).posterior.mu, fit["mu"].T)
    np.testing.assert_array_equal(pystan2api.inference_tree(legacy).posterior.mu, fit["mu"].T)
