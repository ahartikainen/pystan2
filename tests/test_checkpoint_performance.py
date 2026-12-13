"""Checkpoint storage optimizations: exact metadata, bounded grouping and recovery."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest

from pystan import _checkpoint, _checkpoint_run
from pystan._sampler_collection import _TaskPool
from pystan.compatibility import CheckpointRetention, EvaluationTrace
from tests.test_bridge import fake_model as fake_model


@pytest.mark.bridge
def test_prepared_checkpoint_envelope(fake_model, tmp_path, monkeypatch):
    with fake_model.samplers({"x": [-0.0, 0.0]}, chains=3, seed=7) as session:
        detached = session.metadata
        path = session.save(tmp_path / "first.zip")
        expected = _checkpoint.read_checkpoint(path)
        assert expected[0] == detached
        detached["members"][0]["data"]["x"][0] = 4
        calls = []
        original = _checkpoint.library_digest

        def counted(library):
            calls.append(library.path)
            return original(library)

        monkeypatch.setattr(_checkpoint, "library_digest", counted)
        session.advance(1)
        path = session.save(tmp_path / "second.zip")
        assert len(calls) == 1  # Same library for all three chains, every save.
        metadata, raw = _checkpoint.read_checkpoint(path)
        assert metadata == expected[0]
        envelope = dict(
            format=_checkpoint._FORMAT,
            schema=_checkpoint._SCHEMA,
            metadata=metadata,
            state_sha256=_checkpoint.digest(raw),
        )
        envelope["manifest_sha256"] = _checkpoint.digest(_checkpoint.canonical_json(envelope))
        with ZipFile(path) as archive:
            assert archive.read("manifest.json") == _checkpoint.canonical_json(envelope)
        monkeypatch.setattr(_checkpoint, "library_digest", lambda _: "changed")
        with pytest.raises(RuntimeError, match="Compiled model file changed"):
            session.save(tmp_path / "bad.zip")


@pytest.mark.bridge
@pytest.mark.parametrize("trace_limit", [None, 100])
def test_compact_draws_roundtrip(fake_model, tmp_path, trace_limit):
    data = {"x": [-0.0, 0.0, *np.linspace(0, 1, 2000).tolist()]}
    options = dict(
        chain_ids=[3, 5],
        seed=7,
        num_warmup=4,
        retention=CheckpointRetention(keep_last=1, keep_initial=False),
    )
    with fake_model.checkpoint_run(tmp_path / "legacy", data, **options) as run:
        run.warmup(block_size=2, native_trace_limit=trace_limit)
        run.advance(8, block_size=1, native_trace_limit=trace_limit)
        expected = run.fit()
        payload = _checkpoint.read_checkpoint(run.checkpoint_path)
        stats = run.storage()
    root = tmp_path / "compact"
    with fake_model.checkpoint_run(root, data, compact_draws=True, **options):
        pass  # The format choice must survive reopening before any output.
    with fake_model.resume_run(root) as run:
        assert run.compact_draws
        run.warmup(block_size=2, native_trace_limit=trace_limit)
        run.advance(4, block_size=1, native_trace_limit=trace_limit)
    with fake_model.resume_run(root) as run:
        run.advance(4, block_size=1, native_trace_limit=trace_limit)
        assert run.verify() == 11
        actual = run.fit(draws_path=tmp_path / "combined.npy")
        np.testing.assert_array_equal(
            actual.draws(inc_warmup=True), expected.draws(inc_warmup=True)
        )
        np.testing.assert_array_equal(actual.inverse_metric, expected.inverse_metric)
        assert actual.metadata == expected.metadata
        assert actual.data == expected.data and np.signbit(actual.data["x"][0])
        assert _checkpoint.read_checkpoint(run.checkpoint_path) == payload
        assert run.posterior_tail("x", 3)[3][-1][0] == 8
        assert run.diagnostic_tail("lp__", 3)
        blocks = run.iter_blocks()
        next(blocks)
        next(blocks)
        first = next(blocks)
        first.data["x"][0] = 99
        assert np.signbit(next(blocks).data["x"][0])
        compact = run.storage()
        assert compact.draw_bytes < stats.draw_bytes
        assert compact.total_bytes < stats.total_bytes
        assert compact.shared_manifest_bytes == sum(
            p.stat().st_size for p in (root / "manifests").glob("*.json")
        )
        assert len(list((root / "manifests").glob("*.json"))) == 2  # base + tuning
        assert bool(list(run.iter_evaluations())) == (trace_limit is not None)
    assert run.fit().num_draws_sampling == 8


@pytest.mark.bridge
@pytest.mark.parametrize("corruption", ["missing", "payload", "reference"])
def test_compact_draw_corruption(fake_model, tmp_path, corruption):
    root = tmp_path / "compact"
    with fake_model.checkpoint_run(root, compact_draws=True, seed=4) as run:
        run.advance(3)
        commit = root / "000000000001" / "commit.json"
        record = json.loads(commit.read_bytes())
    shared = root / "manifests" / (record["output_shared"]["base"] + ".json")
    if corruption == "missing":
        shared.unlink()
    elif corruption == "payload":
        with shared.open("ab") as stream:
            stream.write(b"corrupt")
    else:
        record["output_shared"]["base"] = "../" + "0" * 61
        record.pop("sha256")
        record["sha256"] = _checkpoint.digest(_checkpoint.canonical_json(record))
        commit.write_bytes(_checkpoint.canonical_json(record))
    if corruption == "payload":
        with fake_model.resume_run(root) as run:
            with pytest.raises(ValueError, match="checksum"):
                run.fit()
            with pytest.raises(ValueError, match="checksum"):
                run.verify()
    else:
        with pytest.raises(ValueError, match="generation contents|manifest digest"):
            fake_model.resume_run(root)


@pytest.mark.bridge
def test_compact_blob_before_commit_recovery(fake_model, tmp_path, monkeypatch):
    root = tmp_path / "compact"
    with fake_model.checkpoint_run(root, compact_draws=True, seed=3) as run:
        original = _checkpoint_run._write_file

        def fail(path, payload):
            if path.name == "commit.json":
                raise OSError("after blob publication")
            original(path, payload)

        with monkeypatch.context() as m:
            m.setattr(_checkpoint_run, "_write_file", fail)
            with pytest.raises(OSError, match="blob publication"):
                run.advance(2)
        assert run.state[0].iteration == 0
        assert list((root / "manifests").glob("*.json"))
        run.recover()
        run.advance(4, block_size=1)
        with fake_model.samplers(seed=3) as baseline:
            np.testing.assert_array_equal(run.fit().draws(), baseline.advance(4).draws())
        assert run.verify() == 5


def test_time_group_exact_prefix_and_pause(monkeypatch):
    run = object.__new__(_checkpoint_run.CheckpointRun)
    run._stop = Event()
    calls = []

    def operation(size, limit):
        assert size == 1
        i = len(calls) + 1
        calls.append(i)
        rows = np.zeros((2, len(EvaluationTrace.columns)), dtype=np.float64)
        rows[:, 0] = i
        rows[:, 1] = 8
        if i == 3:
            run._stop.set()
        return i, (EvaluationTrace(1, "leapfrog", rows, 2, limit),)

    monkeypatch.setattr(_checkpoint_run, "monotonic", lambda: 0.0)
    state, (trace,) = run._substep_group(operation, lambda _: False, 1, 3, 100)
    assert state == 3 and trace.seen == 6 and trace.truncated
    assert trace.values[:, 0].tolist() == [1, 1, 2]
    run._stop.clear()
    calls.clear()
    clock = iter([0.0, 0.2, 1.1])
    monkeypatch.setattr(_checkpoint_run, "monotonic", lambda: next(clock))
    state, (trace,) = run._substep_group(operation, lambda _: False, 1, 3, 1.0)
    assert state == 2 and trace.seen == 4


def test_worker_pool_reuse_and_failure_barrier():
    pool = _TaskPool(2)
    try:
        assert pool.map(lambda x: x + 1, range(3)) == (1, 2, 3)
        original = pool._pool
        assert pool.map(lambda x: x * 2, range(3)) == (0, 2, 4)
        assert pool._pool is original
        started, release, failed = Event(), Event(), Event()

        def task(i):
            if i == 0:
                assert started.wait(5)
                failed.set()
                raise RuntimeError("failed task")
            started.set()
            assert release.wait(5)

        with ThreadPoolExecutor(max_workers=1) as outer:
            future = outer.submit(pool.map, task, (0, 1))
            try:
                assert failed.wait(5)
                assert not future.done()
            finally:
                release.set()
            with pytest.raises(RuntimeError, match="failed task"):
                future.result(timeout=5)
        assert pool._pool is None
    finally:
        pool.close()


@pytest.mark.bridge
def test_shared_manifest_cache_is_operation_local(fake_model, tmp_path):
    root = tmp_path / "compact"
    with fake_model.checkpoint_run(root, compact_draws=True, seed=7) as run:
        run.advance(3, block_size=1)
        assert run.fit().num_draws_sampling == 3
        assert run.verify() == 4
        record = json.loads((root / "000000000001" / "commit.json").read_bytes())
        shared = root / "manifests" / (record["output_shared"]["base"] + ".json")
        with shared.open("ab") as stream:
            stream.write(b"corrupt")
        with pytest.raises(ValueError, match="checksum"):
            run.fit()
        with pytest.raises(ValueError, match="checksum"):
            run.verify()


@pytest.mark.bridge
def test_older_binary_falls_back_to_python_grouping(fake_model, tmp_path, monkeypatch):
    from pystan._continuation import supports_batch
    from tests.test_static_hmc_substeps import _OPTIONS

    with fake_model.sampler(**_OPTIONS) as ordinary:
        reference = ordinary.advance(3).draws()
        final = ordinary._native.checkpoint()
    with fake_model.checkpoint_run(tmp_path / "old", method="sampler", **_OPTIONS) as run:
        assert not supports_batch(run._session)
        with pytest.raises(RuntimeError, match="rebuilt"):
            _ = run._session.cursor

        def unsupported(*args):
            pytest.fail("Old binary must not call native batch")

        monkeypatch.setattr(_checkpoint_run, "batch_group", unsupported)
        run.advance(3, leapfrog_block_size=1, checkpoint_interval=60)
        np.testing.assert_array_equal(run.fit().draws(), reference)
        assert run._session._native.checkpoint() == final
        assert run.cursor.iteration == 3 and not run.cursor.in_flight
