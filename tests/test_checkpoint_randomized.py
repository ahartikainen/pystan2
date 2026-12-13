"""Deterministic randomized schedules against independent ordinary Stan paths.

Every restored session becomes the *next* executing session, rather than a
throwaway branch of an uninterrupted resumable run. Scheduling randomness is
independent of Stan's RNG. Exactness is scoped to the same compiled model.
"""

import os
import struct

import numpy as np
import pytest

from pystan._checkpoint import read_checkpoint, write_checkpoint
from pystan._sampler_collection import _pack
from pystan.compatibility import StanModel
from tests import test_pathfinder_substeps, test_wolfe_substeps
from tests.test_advi_mc_substeps import _CODE as ADVI_CODE
from tests.test_nuts_substeps import _CODE as HMC_CODE

pathfinder_model = test_pathfinder_substeps.model
optimizer_model = test_wolfe_substeps.model

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
    ),
]

_LIMIT = 100_000


@pytest.fixture(scope="module")
def hmc_model():
    return StanModel(model_code=HMC_CODE, build_jobs=1, services="lazy")


@pytest.fixture(scope="module")
def advi_model():
    return StanModel(model_code=ADVI_CODE, build_jobs=1, services="variational")


def _payload(session):
    if hasattr(session, "_sessions"):
        return _pack(session._sessions)
    return session._native.checkpoint()


def _restore(model, session, path):
    raw = _payload(session)
    session.save(path, overwrite=True)
    session.close()
    result = model.load_checkpoint(path)
    assert _payload(result) == raw
    return result


def _tasks(trace):
    return trace if isinstance(trace, tuple) else (trace,)


def _check_trace(parts, reference):
    for i, expected in enumerate(_tasks(reference)):
        traces = [_tasks(p)[i] for p in parts]
        assert not expected.truncated
        assert all(not trace.truncated for trace in traces)
        assert sum(trace.seen for trace in traces) == expected.seen
        np.testing.assert_array_equal(
            np.concatenate([trace.values for trace in traces]), expected.values
        )


@pytest.mark.parametrize("algorithm", ["static", "nuts"])
@pytest.mark.parametrize(
    "schedule_seed,metric,chains", [(17, "unit_e", 1), (991, "diag_e", 3), (718, "dense_e", 2)]
)
def test_randomized_hamiltonian(hmc_model, tmp_path, algorithm, schedule_seed, metric, chains):
    rng = np.random.default_rng(schedule_seed)
    options = dict(
        algorithm=algorithm,
        metric=metric,
        initial=[0.1, -0.2],
        seed=schedule_seed,
        num_warmup=24,
        adapt_init_buffer=4,
        adapt_term_buffer=4,
        adapt_window=4,
        stepsize=0.12,
        stepsize_jitter=0.2,
    )
    if algorithm == "static":
        options["int_time"] = 0.9
    else:
        options["max_depth"] = 5
    if chains > 1:
        options.update(
            chains=chains,
            parallel_chains=2,
            chain_ids=[3, 7, 11][:chains],
            stepsize=[0.08, 0.15, 0.27][:chains],
        )
    factory = hmc_model.sampler if chains == 1 else hmc_model.samplers
    data = {"bound": 0.8}
    session = factory(data, **options)
    restored_count = 0
    try:
        with factory(data, **options) as ordinary:
            for i in range(32):

                def finish(s, i=i):
                    if i < 24:
                        return s._warmup(1, raw_fit=True, trace_limit=_LIMIT)
                    return s.advance_traced(1, max_events=_LIMIT)

                expected, reference = finish(ordinary)
                pieces = []
                # Force at least one substep; then randomly switch to ordinary
                # finishing or take another bounded internal block.
                for block in range(40):
                    state, trace = session.advance_leapfrogs_traced(
                        int(rng.integers(1, 5)), max_events=_LIMIT
                    )
                    pieces.append(trace)
                    states = state if isinstance(state, tuple) else (state,)
                    assert all(s.iteration == i and s.trajectory_in_flight for s in states)
                    if block == 0 or rng.random() < 0.65:
                        session = _restore(hmc_model, session, tmp_path / "hmc.zip")
                        restored_count += 1
                    if all(s.trajectory_ready for s in states) or rng.random() < 0.25:
                        break
                actual, rest = finish(session)
                assert actual.draws().tobytes() == expected.draws().tobytes()
                _check_trace([*pieces, rest], reference)
                assert _payload(session) == _payload(ordinary)
        assert restored_count >= 32
    finally:
        session.close()


@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank", "BFGS", "LBFGS", "pathfinder"])
@pytest.mark.parametrize("schedule_seed", [71, 139])
def test_randomized_evaluation_sessions(
    advi_model,
    optimizer_model,
    pathfinder_model,
    tmp_path,
    algorithm,
    schedule_seed,
):
    rng = np.random.default_rng(schedule_seed)
    if algorithm in {"meanfield", "fullrank"}:
        model = advi_model
        factory = model.variational_session
        data = {"N": 3, "y": [0.2, 0.4, -0.3]}
        options = dict(
            algorithm=algorithm,
            initial=[0.0, 0.0],
            eta=0.05,
            adapt_engaged=False,
            grad_samples=7,
            elbo_samples=13,
            eval_elbo=2,
        )
    elif algorithm == "pathfinder":
        model = pathfinder_model
        factory = model.pathfinder_session
        data = {"N": 12, "bound": 0.4}
        options = dict(initial=[-1.0] * 12, num_elbo_draws=11, init_alpha=0.01)
    else:
        model = optimizer_model
        factory = model.optimizer
        data = {}
        options = dict(algorithm=algorithm, initial=[-1.2, 1.0], init_alpha=10.0)
    options["seed"] = schedule_seed
    session = factory(data, **options)
    restored_count = 0
    try:
        with factory(data, **options) as ordinary:
            for _ in range(12):
                expected, reference = ordinary.advance_traced(1, max_events=_LIMIT)
                pieces = []
                for block in range(500):
                    state, trace = session.advance_evaluations_traced(
                        1 if block == 0 else int(rng.integers(1, 8)), max_events=_LIMIT
                    )
                    pieces.append(trace)
                    if not state.update_in_flight:
                        break
                    if block == 0 or rng.random() < 0.7:
                        session = _restore(model, session, tmp_path / "evaluation.zip")
                        restored_count += 1
                    if rng.random() < 0.2:
                        state, rest = session.advance_traced(1, max_events=_LIMIT)
                        pieces.append(rest)
                        break
                else:
                    pytest.fail("Evaluation did not complete within the test budget")
                assert state.iteration == expected.iteration
                assert _payload(session) == _payload(ordinary)
                _check_trace(pieces, reference)
                if getattr(state, "termination_code", 0):
                    break
            if algorithm == "pathfinder":
                assert session.state.has_approximation == ordinary.state.has_approximation
                if not ordinary.state.has_approximation:
                    # Rejecting all candidates is itself a valid outcome.
                    for owner in (ordinary, session):
                        with pytest.raises(ValueError, match="No successful Pathfinder"):
                            owner.result(draws=12, seed=3)
            if algorithm in {"meanfield", "fullrank"} or (
                algorithm == "pathfinder" and ordinary.state.has_approximation
            ):
                assert (
                    session.result(draws=12, seed=3).draws().tobytes()
                    == ordinary.result(draws=12, seed=3).draws().tobytes()
                )
        assert restored_count > 0
    finally:
        session.close()


# Recompute the outer envelope checksums deliberately, to exercise the native
# structural decoder rather than just the archive checksum. These are known
# invalid structures, not arbitrary bit flips to legal floating-point values.
@pytest.mark.parametrize(
    "kind,marker,field",
    [
        ("static", 0x5053484D43464C54, 2),
        ("nuts", 0x50534E555453464C, 2),
        ("advi", 0x5053414456494D43, 2),
        ("wolfe", 0x5053574F4C464531, 2),
        ("candidate", 0x5053504643414E44, 2),
    ],
)
def test_native_structural_corruption(
    hmc_model,
    advi_model,
    optimizer_model,
    pathfinder_model,
    tmp_path,
    kind,
    marker,
    field,
):
    if kind in {"static", "nuts"}:
        model = hmc_model
        options = dict(algorithm=kind, num_warmup=0, stepsize=0.05, seed=42, initial=[0.1, -0.2])
        options.update({"int_time": 0.9} if kind == "static" else {"max_depth": 5})
        session = model.sampler({"bound": 100.0}, **options)
        step = session.advance_leapfrogs
    elif kind == "advi":
        model = advi_model
        session = model.variational_session(
            {"N": 3, "y": [0.2, 0.4, -0.3]},
            initial=[0.0, 0.0],
            adapt_engaged=False,
            eta=0.1,
            grad_samples=5,
            seed=42,
        )
        step = session.advance_evaluations
    elif kind == "wolfe":
        model = optimizer_model
        session = model.optimizer(initial=[-1.2, 1.0], algorithm="LBFGS", init_alpha=10.0, seed=7)
        step = session.advance_evaluations
    else:
        model = pathfinder_model
        session = model.pathfinder_session(
            {"N": 12, "bound": 0.4},
            initial=[-1.0] * 12,
            num_elbo_draws=11,
            init_alpha=0.01,
            seed=42,
        )
        step = session.advance_evaluations
    with session:
        for _ in range(100):
            step(1)
            if struct.pack("<Q", marker) in _payload(session):
                break
        else:
            pytest.fail("Expected a partial native checkpoint")
        good = session.save(tmp_path / "good.zip")
    meta, raw = read_checkpoint(good)
    offset = raw.rindex(struct.pack("<Q", marker))
    assert raw.count(struct.pack("<Q", marker)) == 1
    mutations = [raw[:-1], raw + b"\x00", raw[: offset + 7], raw[: offset + 15]]
    for word in (0, 1, field):
        payload = bytearray(raw)
        struct.pack_into("<Q", payload, offset + 8 * word, 2**64 - 1)
        mutations.append(bytes(payload))
    for i, malformed in enumerate(mutations):
        bad = write_checkpoint(tmp_path / f"bad-{i}.zip", meta, malformed)
        with pytest.raises((RuntimeError, ValueError)):
            model.load_checkpoint(bad)
    # Rejecting malformed archives must not poison the valid library/session.
    with model.load_checkpoint(good) as restored:
        assert _payload(restored) == raw


def test_substep_benchmark_equivalence(hmc_model, tmp_path):
    from benchmarks.substeps import benchmark

    report = benchmark(
        hmc_model,
        {"bound": 100.0},
        tmp_path,
        options=dict(
            chains=2, parallel_chains=1, initial=[0.1, -0.2], seed=7, max_depth=3, stepsize=0.1
        ),
        warmup=5,
        draws=4,
        repeats=1,
        block_sizes=(2,),
    )
    assert report["all_equivalence_checks_passed"]
    assert len(report["runs"]) == 5
    assert report["probe"]["partial_max_bytes"] > report["probe"]["completed_bytes_before"]
    assert all(r["equivalence_passed"] for r in report["runs"])
    journals = [r for r in report["runs"] if r["variant"].startswith("journal")]
    assert all(r["storage"]["retained_states"] == 2 for r in journals)


def _commit_with_fault(run, action, monkeypatch):
    """Inject a pre-publication I/O failure, then repeat from the same state."""
    from pystan import _checkpoint_run

    before = read_checkpoint(run.checkpoint_path)[1]
    generation = run.status.committed_blocks
    original = _checkpoint_run._write_file

    def fail(path, value):
        if path.name == "commit.json":
            raise OSError("randomized commit failure")
        original(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(_checkpoint_run, "_write_file", fail)
        with pytest.raises(OSError, match="randomized commit failure"):
            action()
    assert run.status.lifecycle == "failed"
    assert run.status.committed_blocks == generation
    assert read_checkpoint(run.checkpoint_path)[1] == before
    run.recover()
    assert run.status.lifecycle == "paused"
    assert read_checkpoint(run.checkpoint_path)[1] == before
    return action()


@pytest.mark.parametrize("algorithm", ["static", "nuts"])
def test_randomized_journal_recovery(hmc_model, tmp_path, monkeypatch, algorithm):
    from pystan.compatibility import CheckpointRetention

    rng = np.random.default_rng(907)
    data = {"bound": 0.8}
    options = dict(
        algorithm=algorithm,
        chains=2,
        parallel_chains=2,
        num_warmup=8,
        chain_ids=[4, 9],
        initial=[0.1, -0.2],
        seed=32,
        stepsize=[0.08, 0.22],
        stepsize_jitter=0.15,
    )
    options.update({"int_time": 0.8} if algorithm == "static" else {"max_depth": 4})
    with hmc_model.samplers(data, **options) as ordinary:
        warm, warm_trace = ordinary._warmup(8, raw_fit=True, trace_limit=_LIMIT)
        posterior, posterior_trace = ordinary.advance_traced(6, max_events=_LIMIT)
        final = _payload(ordinary)
    path = tmp_path / "journal"
    run = hmc_model.checkpoint_run(
        path, data, **options, retention=CheckpointRetention(keep_last=2, keep_initial=False)
    )
    failures = 0
    reopened = 0
    try:
        for iteration in range(14):
            # At least one partial commit per draw; randomly mix continued
            # partial blocks and ordinary completion. Inject both partial and
            # completed-publication failures (including generated quantities).
            for round_ in range(3):
                size = int(rng.integers(1, 4))

                def partial(size=size, run=run):
                    return run.advance_leapfrogs(size, native_trace_limit=_LIMIT)

                state = (
                    _commit_with_fault(run, partial, monkeypatch)
                    if round_ == 0 and iteration % 4 == 0
                    else partial()
                )
                failures += int(round_ == 0 and iteration % 4 == 0)
                if all(s.trajectory_ready for s in state) or rng.random() < 0.35:
                    break
            if iteration % 3 == 0 or rng.random() < 0.2:
                before = read_checkpoint(run.checkpoint_path)[1]
                run.close()
                run = hmc_model.resume_run(path)
                assert read_checkpoint(run.checkpoint_path)[1] == before
                reopened += 1

            def finish(iteration=iteration, run=run):
                return (
                    run.warmup(1, native_trace_limit=_LIMIT)
                    if iteration < 8
                    else run.advance(1, native_trace_limit=_LIMIT)
                )

            if iteration in {1, 10}:
                _commit_with_fault(run, finish, monkeypatch)
                failures += 1
            else:
                finish()
            assert all(s.iteration == iteration + 1 for s in run.state)
        assert failures == 6 and reopened >= 5
        assert read_checkpoint(run.checkpoint_path)[1] == final
        fit = run.fit()
        assert fit.num_draws_sampling == 6 and fit.num_draws_warmup == 8
        assert (
            fit.draws(inc_warmup=True).tobytes()
            == np.concatenate([warm.draws(), posterior.draws()]).tobytes()
        )
        for i, chain_id in enumerate(fit.chain_ids):
            observed = [
                trace.values for trace in run.iter_evaluations() if trace.task_id == chain_id
            ]
            np.testing.assert_array_equal(
                np.concatenate(observed),
                np.concatenate([warm_trace[i].values, posterior_trace[i].values]),
            )
        assert len(run.retained_checkpoints) == 2
        run.verify()
    finally:
        run.close()
