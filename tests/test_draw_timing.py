"""Per-draw timestamps must not change sampler output or count warmup rows."""

import os

import numpy as np
import pytest
from test_rmhmc import AnalyticBound

from pystan._draw_timing import DrawTiming
from pystan.compatibility import StanModel


def test_timing_prefix_denominators_and_validation():
    t = DrawTiming([10, 20], [12, 21], [[13, 14, 16], [22, 24, 25]])
    np.testing.assert_array_equal(t.elapsed_per_chain, [[1, 2, 4], [1, 3, 4]])
    np.testing.assert_array_equal(t.chain_seconds, [2, 5, 8])
    np.testing.assert_array_equal(t.wall_seconds, [10, 12, 13])
    np.testing.assert_array_equal(t.warmup_inclusive_seconds, [12, 14, 15])
    assert not t.completed.flags.writeable
    for bad in ([[13, 11], [22, 24]], [[13, 14], [20, 24]], [[13, np.nan], [22, 24]]):
        with pytest.raises(ValueError, match="timestamps"):
            DrawTiming([10, 20], [12, 21], bad)


def test_timed_rmhmc_exact_draws_and_requests():
    b = AnalyticBound([[1.0, 0.1], [0.1, 1.2]], quartic=0.1)
    opts = dict(chains=2, iter_warmup=4, iter_sampling=8, seed=12, n_steps=1, step_size=0.1)
    plain = b.sample_rmhmc(**opts)
    timed = b.sample_rmhmc(**opts, draw_timing=True)
    np.testing.assert_array_equal(plain.unconstrained, timed.unconstrained)
    for name in plain.posterior:
        np.testing.assert_array_equal(plain.posterior[name], timed.posterior[name])
    assert plain.draw_timing is None and plain.evaluation_counts is None
    assert timed.draw_timing.completed.shape == (2, 8)
    assert np.all(timed.draw_timing.elapsed_per_chain > 0)
    for name in ("hessian_requests", "force_requests", "third_product_requests"):
        counts = timed.evaluation_counts[name]
        assert counts.shape == (2, 8) and np.all(counts >= 0) and counts.sum() > 0


@pytest.fixture(scope="module")
def native_model():
    return StanModel(
        model_code="""parameters { real x; }
        transformed parameters { real y = exp(x); }
        model { x ~ normal(0,1); }
        generated quantities { real z = normal_rng(x,1); }""",
        derivatives="third",
        services="lazy",
        build_profile="fast-build",
        build_jobs=1,
    )


@pytest.mark.native
@pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan toolchain not enabled"
)
@pytest.mark.parametrize("warmup,thin,save_warmup", [(0, 1, False), (8, 1, False), (8, 3, True)])
def test_native_nuts_draw_timing(native_model, warmup, thin, save_warmup):
    opts = dict(
        chains=2,
        iter_warmup=warmup,
        iter_sampling=8,
        thin=thin,
        parallel_chains=2,
        seed=12,
        save_warmup=save_warmup,
        save_generated=False,
        refresh=0,
    )
    timed = native_model.sample({}, **opts, draw_timing=True)
    plain = native_model.sample({}, **opts)
    np.testing.assert_array_equal(timed.draws(inc_warmup=True), plain.draws(inc_warmup=True))
    assert timed.draw_timing.completed.shape == (2, (8 + thin - 1) // thin)
    assert np.all(timed.draw_timing.elapsed_per_chain > 0)
    assert set(timed.variable_names) == {"x", "y"}
    if warmup == 0:
        np.testing.assert_array_equal(
            timed.draw_timing.first_transition, timed.draw_timing.sampling_start
        )


@pytest.mark.native
@pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan toolchain not enabled"
)
def test_native_rmhmc_draw_timing_and_transformed(native_model, tmp_path):
    bound = native_model.bind({}, seed=1)
    try:
        assert set(bound.constrain_params([0.1])) == {"x"}
        assert set(bound.constrain_params([0.1], include_transformed=True)) == {"x", "y"}
        assert set(bound.constrain_params([0.1], include_generated=True)) == {"x", "y", "z"}
    finally:
        bound.close()
    opts = dict(
        chains=2,
        parallel_chains=2,
        iter_warmup=8,
        iter_sampling=8,
        step_size=0.1,
        n_steps=(1, 2),
        seed=22,
        include_transformed=True,
    )
    timed = native_model.sample_rmhmc({}, **opts, draw_timing=True)
    plain = native_model.sample_rmhmc({}, **opts)
    np.testing.assert_array_equal(timed.unconstrained, plain.unconstrained)
    for name in timed.posterior:
        np.testing.assert_array_equal(timed[name], plain[name])
    assert set(timed.posterior) == {"x", "y"}
    np.testing.assert_allclose(timed["y"], np.exp(timed["x"]))
    assert timed.draw_timing.completed.shape == (2, 8)
    assert timed.evaluation_counts["third_product_requests"].sum() > 0
    with pytest.raises(ValueError, match="checkpoints"):
        native_model.sample_rmhmc({}, **opts, draw_timing=True, checkpoint_path=tmp_path / "x.zip")
