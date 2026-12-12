"""Real-Stan draws and continuation across physical journal consolidation."""

import os

import numpy as np
import pytest

from pystan._checkpoint import read_checkpoint
from pystan.compatibility import CheckpointRetention
from tests.test_nuts_substeps import model as model

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]


@pytest.mark.parametrize("compact", [False, True])
def test_consolidated_nuts(model, tmp_path, compact):
    data = {"bound": 10.0}
    options = dict(
        chains=2,
        parallel_chains=2,
        metric="diag_e",
        initial=[0.1, -0.2],
        num_warmup=8,
        max_depth=4,
        stepsize=0.15,
        seed=42,
    )
    with model.samplers(data, **options) as ordinary:
        warmup = ordinary._warmup(8, raw_fit=True).draws()
        posterior = ordinary.advance(12).draws()
        checkpoint = ordinary.save(tmp_path / "reference.zip")
    root = tmp_path / "run"
    with model.checkpoint_run(
        root, data, compact_draws=compact, retention=CheckpointRetention(keep_last=2), **options
    ) as run:
        run.warmup(leapfrog_block_size=2, native_trace_limit=100)
        run.advance(6, leapfrog_block_size=2, native_trace_limit=100)
        before = run.storage()
        expected = run.fit()
        traces = [t.values.copy() for t in run.iter_evaluations()]
        after = run.consolidate_draws(max_blocks=4)
        assert after.draw_files < before.draw_files
        assert after.draw_bytes == before.draw_bytes
        np.testing.assert_array_equal(
            run.fit().draws(inc_warmup=True), expected.draws(inc_warmup=True)
        )
        assert run.verify() == run.verify(incremental=True)
    with model.resume_run(root) as run:
        assert len(traces) == len(list(run.iter_evaluations()))
        for actual, expected_trace in zip(run.iter_evaluations(), traces, strict=True):
            np.testing.assert_array_equal(actual.values, expected_trace)
        run.advance(6, leapfrog_block_size=2)
        run.consolidate_draws(max_blocks=4)
        assert run.verify(incremental=True) == run.verify()
        actual = run.fit(draws_path=tmp_path / "mapped.npy")
        np.testing.assert_array_equal(
            actual.draws(inc_warmup=True), np.concatenate((warmup, posterior))
        )
        assert read_checkpoint(run.checkpoint_path) == read_checkpoint(checkpoint)
