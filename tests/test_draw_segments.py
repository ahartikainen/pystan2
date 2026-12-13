"""Draw relocation and incremental verification preserve the commit history."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pystan import _checkpoint, _checkpoint_run, _draw_segments, _verification
from pystan.compatibility import CheckpointRetention
from tests.test_bridge import fake_model as fake_model

pytestmark = pytest.mark.bridge


def _archives(root):
    return {int(p.parent.name): p.read_bytes() for p in root.glob("*/draws.npz")}


def _commits(root):
    return {p: p.read_bytes() for p in root.glob("*/commit.json")}


def _flip(path, offset=0):
    with path.open("r+b") as stream:
        stream.seek(offset)
        byte = stream.read(1)
        stream.seek(offset)
        stream.write(bytes([byte[0] ^ 1]))
    # Ensure a changed signature even on filesystems with coarse timestamps.
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))


def _rewrite_index(root, change):
    path = root / _draw_segments._INDEX
    data = json.loads(path.read_bytes())
    data.pop("sha256")
    change(data["segments"])
    data["sha256"] = _checkpoint.digest(_checkpoint.canonical_json(data))
    path.write_bytes(_checkpoint.canonical_json(data))


@pytest.mark.parametrize("compact", [False, True])
def test_consolidation_roundtrip(fake_model, tmp_path, compact):
    root = tmp_path / "run"
    options = dict(seed=42, chain_ids=[3, 5], num_warmup=4)
    data = {"x": [-0.0, 0.0, 2.0]}
    with fake_model.samplers(data, **options) as ordinary:
        warmup = ordinary._warmup(4, raw_fit=True).draws()
        expected = ordinary.advance(12).draws()
        final = ordinary.save(tmp_path / "reference.zip")
    with fake_model.checkpoint_run(
        root,
        data,
        compact_draws=compact,
        retention=CheckpointRetention(keep_last=2, keep_initial=False),
        **options,
    ) as run:
        run.warmup(block_size=2, native_trace_limit=20)
        run.advance(6, block_size=1, native_trace_limit=20)
        before = run.storage()
        raw = _archives(root)
        commits = _commits(root)
        fit = run.fit()
        posterior_tail = run.posterior_tail("x", 4)
        diagnostics = run.diagnostic_tail("lp__", 4)
        evaluations = [t.values.copy() for t in run.iter_evaluations()]
        native = run.checkpoint_path.read_bytes()
        after = run.consolidate_draws(max_blocks=3)
        assert before.draw_files == 8
        assert after.draw_files == after.draw_segments == 3
        assert after.packed_blocks == 8
        assert after.draw_bytes == before.draw_bytes
        assert not _archives(root)
        assert _commits(root) == commits
        assert run.checkpoint_path.read_bytes() == native
        assert run.consolidate_draws(max_blocks=3) == after
        for index, block in _draw_segments._load_index(root).items():
            with _draw_segments._open_packed(block, block.digest) as stream:
                assert stream.read() == raw[index]
                assert stream.read(1) == b""
                assert stream.seek(-5, os.SEEK_END) == len(raw[index]) - 5
                assert stream.read() == raw[index][-5:]
        actual = run.fit(draws_path=tmp_path / "fit.npy")
        assert actual.metadata == fit.metadata
        np.testing.assert_array_equal(actual.draws(inc_warmup=True), fit.draws(inc_warmup=True))
        assert run.posterior_tail("x", 4) == posterior_tail
        assert run.diagnostic_tail("lp__", 4) == diagnostics
        assert len(list(run.iter_blocks())) == 8
        for actual, expected_trace in zip(run.iter_evaluations(), evaluations, strict=True):
            np.testing.assert_array_equal(actual.values, expected_trace)
        assert run.verify() == run.verify(incremental=True) == 9
    # An existing detached reader still sees its original snapshot after a
    # newer writer appends and consolidates more generations.
    old = run
    with fake_model.resume_run(root) as run:
        run.advance(6, block_size=2)
        assert run.storage().draw_files == 6
        run.consolidate_draws(max_blocks=3)
        assert run.storage().draw_segments == 4
        assert run.storage().packed_blocks == 11
        assert run.verify() == 12
        np.testing.assert_array_equal(run.fit().draws(), expected)
        np.testing.assert_array_equal(
            run.fit().draws(inc_warmup=True), np.concatenate((warmup, expected))
        )
        assert _checkpoint.read_checkpoint(run.checkpoint_path) == _checkpoint.read_checkpoint(
            final
        )
        assert all(p.read_bytes() == value for p, value in commits.items())
    np.testing.assert_array_equal(old.fit().draws(), expected[:6])


def test_limits_and_singletons(fake_model, tmp_path):
    root = tmp_path / "run"
    with fake_model.checkpoint_run(root, seed=2) as run:
        run.advance(5, block_size=1)
        sizes = [len(v) for v in _archives(root).values()]
        assert run.consolidate_draws(max_bytes=min(sizes) - 1).draw_files == 5
        assert not (root / _draw_segments._INDEX).exists()
        assert run.consolidate_draws(max_blocks=2, max_bytes=2 * max(sizes)).draw_files == 3
        assert run.storage().packed_blocks == 4
        run.advance(1, block_size=1)
        assert run.consolidate_draws(max_blocks=2).packed_blocks == 6
        for kwargs in ({"max_blocks": 1}, {"max_bytes": 0}, {"max_blocks": True}):
            with pytest.raises(ValueError):
                run.consolidate_draws(**kwargs)
    with pytest.raises(RuntimeError, match="closed"):
        run.consolidate_draws()
    with fake_model.checkpoint_run(tmp_path / "opt", method="optimizer", seed=2) as run:
        with pytest.raises(ValueError, match="sampler"):
            run.consolidate_draws()


@pytest.mark.parametrize("boundary", ["before", "after", "unlink"])
def test_consolidation_process_exit(fake_model, tmp_path, boundary):
    root = tmp_path / "run"
    with fake_model.checkpoint_run(root, seed=9, method="sampler") as run:
        run.advance(4, block_size=1)
        draws = run.fit().draws().copy()
        commits = _commits(root)
    code = """
import os, sys
from pathlib import Path
from pystan.compatibility import StanModel
from pystan import _native, _draw_segments
model = object.__new__(StanModel)
model.model_code = model.model_name = 'fixture'
model._library = _native.Library(sys.argv[1])
run = model.resume_run(sys.argv[2])
boundary = sys.argv[3]
if boundary in ('before', 'after'):
    original = _draw_segments._publish_index
    def interrupted(*args):
        if boundary == 'after':
            original(*args)
        os._exit(37)
    _draw_segments._publish_index = interrupted
else:
    original = Path.unlink
    def interrupted(path, *args, **kwargs):
        original(path, *args, **kwargs)
        if path.name == 'draws.npz':
            os._exit(37)
    Path.unlink = interrupted
run.consolidate_draws(max_blocks=4)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, fake_model._library.path, str(root), boundary],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        timeout=30,
    )
    assert result.returncode == 37
    assert len(list((root / _draw_segments._DIRECTORY).glob("pack-*.bin"))) == 1
    assert len(_archives(root)) == (3 if boundary == "unlink" else 4)
    with fake_model.resume_run(root) as run:
        if boundary == "before":
            assert not list((root / _draw_segments._DIRECTORY).glob("pack-*.bin"))
            assert len(_archives(root)) == 4
        else:
            assert not _archives(root)
        assert run.verify() == 5
        assert _commits(root) == commits
        np.testing.assert_array_equal(run.fit().draws(), draws)
        run.consolidate_draws(max_blocks=4)
        run.advance(3)
        with fake_model.sampler(seed=9) as baseline:
            np.testing.assert_array_equal(run.fit().draws(), baseline.advance(7).draws())


def test_corrupt_pack_never_deletes_redundant_source(fake_model, tmp_path, monkeypatch):
    root = tmp_path / "run"
    with fake_model.checkpoint_run(root, seed=4) as run:
        run.advance(4, block_size=1)
        files = _archives(root)
        original = _draw_segments._publish_index

        def fail(*args):
            original(*args)
            raise OSError("after publication")

        with monkeypatch.context() as m:
            m.setattr(_draw_segments, "_publish_index", fail)
            with pytest.raises(OSError, match="after publication"):
                run.consolidate_draws()
        assert _archives(root) == files
        pack = next(iter(_draw_segments._load_index(root).values())).path
        _flip(pack)
        with pytest.raises(ValueError, match="checksum"):
            run.verify()
        with pytest.raises(ValueError, match="checksum"):
            run.fit()
    with pytest.raises(ValueError, match="checksum"):
        fake_model.resume_run(root)
    assert _archives(root) == files


def test_consolidation_rejects_bad_source(fake_model, tmp_path):
    root = tmp_path / "run"
    with fake_model.checkpoint_run(root, seed=4) as run:
        run.advance(4, block_size=1)
        path = _draw_segments._loose_path(root, 2)
        _flip(path)
        files = _archives(root)
        with pytest.raises(ValueError, match="checksum"):
            run.consolidate_draws()
        assert not (root / _draw_segments._INDEX).exists()
        assert _archives(root) == files


@pytest.mark.parametrize(
    "damage", ["offset", "digest", "duplicate", "name", "unknown", "missing", "size"]
)
def test_index_validation(fake_model, tmp_path, damage):
    root = tmp_path / "run"
    with fake_model.checkpoint_run(root, seed=5) as run:
        run.advance(4, block_size=1)
        run.consolidate_draws()
        run.verify(incremental=True)
        index = _draw_segments._load_index(root)
        if damage == "missing":
            index[1].path.unlink()
        elif damage == "size":
            with index[1].path.open("ab") as stream:
                stream.write(b"extra")
        else:

            def change(segments):
                blocks = segments[0]["blocks"]
                if damage == "offset":
                    blocks[1][1] -= 1
                elif damage == "digest":
                    blocks[0][3] = "0" * 64
                elif damage == "duplicate":
                    blocks[1][0] = blocks[0][0]
                elif damage == "name":
                    segments[0]["file"] = "../draws.npz"
                else:
                    blocks[-1][0] = 100

            _rewrite_index(root, change)
        with pytest.raises(ValueError, match="segment|generation"):
            run.verify(incremental=True)
    with pytest.raises(ValueError, match="segment|generation"):
        fake_model.resume_run(root)


def test_incremental_reuses_only_successful_checks(fake_model, tmp_path, monkeypatch):
    root = tmp_path / "run"
    hashed, packed = [], []
    original_hash = _checkpoint_run._hash_file
    original_pack = _draw_segments._verify_segment

    def count_hash(path):
        hashed.append(path)
        return original_hash(path)

    def count_pack(path, blocks):
        packed.append(path)
        return original_pack(path, blocks)

    monkeypatch.setattr(_checkpoint_run, "_hash_file", count_hash)
    monkeypatch.setattr(_draw_segments, "_verify_segment", count_pack)
    with fake_model.checkpoint_run(root, seed=6, compact_draws=True) as run:
        run.advance(6, block_size=1, native_trace_limit=10)
        run.consolidate_draws(max_blocks=3)
        hashed.clear()
        packed.clear()
        assert run.verify(incremental=True) == 7
        assert len(packed) == 2 and hashed
        first_count = len(hashed)
        hashed.clear()
        packed.clear()
        assert run.verify(incremental=True) == 7
        assert not hashed and not packed
        run.advance(2, block_size=1, native_trace_limit=10)
        hashed.clear()
        assert run.verify(incremental=True) == 9
        assert 0 < len(hashed) < first_count and not packed
        hashed.clear()
        assert run.verify() == 9
        assert len(hashed) > first_count and len(packed) == 2
        segment = _draw_segments._load_index(root)[1]
        _flip(segment.path, segment.offset)
        with pytest.raises(ValueError, match="checksum"):
            run.verify(incremental=True)
        assert not run._verification_cache
        _flip(segment.path, segment.offset)
        hashed.clear()
        packed.clear()
        assert run.verify(incremental=True) == 9
        assert len(hashed) > first_count and len(packed) == 2


def test_full_verification_ignores_cache_even_if_stat_is_unchanged(
    fake_model, tmp_path, monkeypatch
):
    with fake_model.checkpoint_run(tmp_path / "run", seed=8) as run:
        run.advance(3, block_size=1)
        run.consolidate_draws()
        run.verify()
        path = _draw_segments._load_index(run.directory)[1].path
        signature = _verification._signature(path)
        original = _verification._signature
        monkeypatch.setattr(
            _verification, "_signature", lambda p: signature if p == path else original(p)
        )
        _flip(path)
        # Simulate a filesystem unable to report the mutation. Incremental is
        # expressly not a substitute for a full content integrity check.
        assert run.verify(incremental=True) == 4
        with pytest.raises(ValueError, match="checksum"):
            run.verify()
        with pytest.raises(ValueError, match="checksum"):
            run.fit()


def test_incremental_non_sampler_diagnostics(fake_model, tmp_path):
    with fake_model.checkpoint_run(tmp_path / "run", method="optimizer", seed=6) as run:
        run.advance(4, block_size=1)
        assert run.verify(incremental=True) == 5
        assert run.verify(incremental=True) == 5
        path = run.directory / "000000000001" / "diagnostics.json"
        _flip(path)
        with pytest.raises(ValueError, match="checksum"):
            run.verify(incremental=True)


def test_packed_range_is_bounded(tmp_path):
    source = tmp_path / "pack.bin"
    source.write_bytes(b"first" + b"middle" + b"last")
    digest = hashlib.sha256(b"middle").hexdigest()
    block = _draw_segments.PackedDraw(source, 5, 6, digest)
    with _draw_segments._open_packed(block, digest) as stream:
        assert stream.read(100) == b"middle"
        assert stream.seek(0) == 0
        assert stream.read(2) == b"mi"
        assert stream.seek(-1, os.SEEK_CUR) == 1
        assert stream.read(1) == b"i"
        assert stream.seek(-2, os.SEEK_END) == 4
        assert stream.read() == b"le"
        with pytest.raises(OSError):
            stream.seek(-7, os.SEEK_END)
        assert stream.seek(20) == 20
        assert stream.read() == b""


def test_history_benchmark(fake_model, tmp_path):
    from benchmarks.journal_history import measure

    case = measure(
        fake_model,
        {},
        tmp_path,
        dict(chains=2, seed=42, num_warmup=4),
        blocks=6,
        draws_per_block=2,
        max_blocks=4,
        repeats=1,
    )
    assert case["equivalence_passed"]
    assert case["before"]["storage"]["draw_files"] == 8
    assert case["after"]["storage"]["draw_segments"] == 2
    assert case["after"]["storage"]["packed_blocks"] == 8
    assert case["before"]["storage"]["draw_bytes"] == case["after"]["storage"]["draw_bytes"]
