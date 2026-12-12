"""Thread budgets for explicit inference, including checkpoint round trips."""

import os

import numpy as np
import pytest

from pystan._sampler_collection import _workers
from pystan.compatibility import StanModel
from tests.test_bridge import fake_model as fake_model


@pytest.mark.parametrize(
    "method, key",
    [
        ("sampler", "threads_per_chain"),
        ("samplers", "threads_per_chain"),
        ("optimizer", "threads"),
        ("variational_session", "threads"),
        ("pathfinder_session", "threads"),
        ("pathfinders", "threads"),
    ],
)
@pytest.mark.bridge
def test_old_library_thread_request(fake_model, method, key):
    factory = getattr(fake_model, method)
    assert not fake_model._library.supports_state_threads
    for value in (False, 0, -1, 1.5, 2**31):
        with pytest.raises(ValueError):
            factory(**{key: value})
    with pytest.raises(ValueError, match="explicit-state threading"):
        factory(**{key: 2})


def test_default_parallel_budget(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12, raising=False)
    assert _workers(None, 8, 4) == 3
    assert _workers(None, 8, 24) == 1
    assert _workers(None, 2, 1) == 2
    assert _workers(8, 8, 4) == 8


@pytest.fixture(scope="module")
def model():
    return StanModel(
        model_code="""
functions {
  real partial_sum(array[] real ys, int start, int end, real mu) {
    return normal_lpdf(ys | mu, 1);
  }
}
data { int<lower=1> N; array[N] real y; }
parameters { real mu; }
model { mu ~ normal(0, 1); target += reduce_sum_static(partial_sum, y, 4, mu); }
""",
        services="lazy",
        build_jobs=1,
    )


_DATA = {"N": 256, "y": np.linspace(-1, 1, 256).tolist()}
_NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
)


@pytest.mark.native
@_NATIVE
def test_threaded_nuts_checkpoint(model, tmp_path):
    kw = dict(threads_per_chain=2, seed=42, initial=[0.1], stepsize=0.07, max_depth=5)
    with model.sampler(_DATA, **kw) as baseline:
        assert baseline._library.supports_state_threads
        expected = baseline.advance(8)
        state = baseline._native.checkpoint()
    with model.sampler(_DATA, **kw) as session:
        session.advance_leapfrogs(1)
        path = session.save(tmp_path / "partial.zip")
    with model.load_checkpoint(path) as restored:
        assert restored.metadata["settings"]["threads_per_chain"] == 2
        actual = restored.advance(8)
        np.testing.assert_array_equal(actual.draws(), expected.draws())
        assert restored._native.checkpoint() == state
        assert actual.metadata["settings"]["threads_per_chain"] == 2
    with model.sampler(_DATA, seed=42, threads_per_chain=1) as session:
        assert "threads_per_chain" not in session.metadata["settings"]


@pytest.mark.native
@_NATIVE
def test_threaded_checkpoint_collection(model, tmp_path):
    opts = dict(
        chains=2,
        parallel_chains=2,
        threads_per_chain=2,
        seed=51,
        initial=[0.1],
        stepsize=0.07,
        max_depth=5,
    )
    with model.samplers(_DATA, **opts) as session:
        expected = session.advance(4)
    with model.checkpoint_run(tmp_path / "run", _DATA, **opts) as run:
        run.advance(2, leapfrog_block_size=1, checkpoint_interval=0.01)
    with model.resume_run(tmp_path / "run") as run:
        run.advance(2, leapfrog_block_size=1, checkpoint_interval=0.01)
        np.testing.assert_array_equal(run.fit().draws(), expected.draws())
        run.verify()


@pytest.mark.native
@_NATIVE
@pytest.mark.parametrize("method", ["optimizer", "variational_session", "pathfinder_session"])
def test_threaded_approximation_checkpoint(model, tmp_path, method):
    options = dict(threads=2, seed=42, initial=[0.1])
    if method == "variational_session":
        options.update(adapt_engaged=False, eta=0.01, grad_samples=2, elbo_samples=5, eval_elbo=2)
    factory = getattr(model, method)
    with factory(_DATA, **options) as baseline:
        baseline.advance(3)
        expected = baseline._native.checkpoint()
    with factory(_DATA, **options) as session:
        session.advance(1)
        path = session.save(tmp_path / "state.zip")
    with model.load_checkpoint(path) as restored:
        assert restored.metadata["settings"]["threads_per_chain"] == 2
        restored.advance(2)
        assert restored._native.checkpoint() == expected
