"""Checkpoint envelope and compiled-bridge state lifecycle tests."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from pystan._checkpoint import canonical_json, digest, read_checkpoint, write_checkpoint
from pystan.compatibility import StanModel, load_checkpoint
from tests.test_bridge import fake_model  # noqa: F401


def test_checkpoint_archive(tmp_path):
    path = tmp_path / "state.zip"
    metadata = {"kind": "fixture", "data": [1, 2]}
    state = b"state\x00\x01"
    assert write_checkpoint(path, metadata, state) == path
    assert read_checkpoint(path) == (metadata, state)
    with pytest.raises(FileExistsError):
        write_checkpoint(path, metadata, b"other")
    assert read_checkpoint(path)[1] == state
    write_checkpoint(path, metadata, b"other", overwrite=True)
    assert read_checkpoint(path)[1] == b"other"
    with zipfile.ZipFile(path, "r") as archive:
        manifest = archive.read("manifest.json")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", manifest)
        archive.writestr("state.bin", b"wrong")
    with pytest.raises(ValueError, match="state|checkpoint"):
        read_checkpoint(path)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", manifest)
        archive.writestr("state.bin", b"other")
        archive.writestr("../escape", b"bad")
    with pytest.raises(ValueError, match="entries"):
        read_checkpoint(path)
    assert not (tmp_path.parent / "escape").exists()


def test_checkpoint_manifest_corruption(tmp_path):
    path = write_checkpoint(tmp_path / "state.zip", {"kind": "test"}, b"payload")
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["metadata"]["kind"] = "changed"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", canonical_json(manifest))
        archive.writestr("state.bin", b"payload")
    with pytest.raises(ValueError, match="manifest checksum"):
        read_checkpoint(path)


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["LBFGS", "BFGS"])
@pytest.mark.parametrize("split", [0, 7])
def test_exact_state_roundtrip(fake_model, tmp_path, algorithm, split):  # noqa: F811
    kw = dict(initial=[2.5], algorithm=algorithm, seed=7, jacobian=True)
    with fake_model.optimizer(**kw) as baseline:
        before = baseline.advance(20)
        expected = baseline._native.checkpoint()
    path = tmp_path / "checkpoint.zip"
    with fake_model.optimizer(**kw) as stateful:
        if split:
            stateful.advance(split)
        saved = stateful.state
        old_position = saved.position.copy()
        original = stateful._native.checkpoint()
        stateful.save(path)
        fit = stateful.result()
        assert fit.termination_code == 0 and not fit.converged
        assert fit["x"] == saved.position[0]
        assert stateful.state.evaluations == saved.evaluations
        assert stateful._native.checkpoint() == original
        assert not saved.position.flags.writeable
        assert not saved.gradient.flags.writeable
        assert saved.to_xarray().position.shape == (1,)
        stateful.advance(1)
        np.testing.assert_array_equal(saved.position, old_position)
    with pytest.raises(RuntimeError, match="closed"):
        stateful.step()
    with load_checkpoint(path, model=fake_model) as restored:
        assert restored._native.checkpoint() == original
        assert restored.state.iteration == split
        assert restored.state.evaluations == split + 1
        after = restored.advance(20 - split)
        assert restored._native.checkpoint() == expected
        assert after.iteration == before.iteration == 20
        assert after.evaluations == before.evaluations == 21
        assert after.lp == before.lp
        np.testing.assert_array_equal(after.position, before.position)
        np.testing.assert_array_equal(after.gradient, before.gradient)


@pytest.mark.bridge
def test_new_process_checkpoint(fake_model, tmp_path):  # noqa: F811
    path = tmp_path / "checkpoint.zip"
    output = tmp_path / "output.zip"
    with fake_model.optimizer(initial={"x": 3.0}, seed=2) as session:
        session.advance(4)
        session.save(path)
        session.advance(9)
        expected = session._native.checkpoint()
    script = """
import sys
from pystan.compatibility import StanModel
from pystan import _native
model = object.__new__(StanModel)
model.model_code = model.model_name = 'fixture'
model._library = _native.Library(sys.argv[1])
with model.load_checkpoint(sys.argv[2]) as session:
    session.advance(9)
    session.save(sys.argv[3])
"""
    subprocess.run(
        [sys.executable, "-c", script, fake_model._library.path, str(path), str(output)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    assert read_checkpoint(output)[1] == expected


@pytest.mark.bridge
def test_checkpoint_rejects_mismatch_and_invalid_payload(fake_model, tmp_path):  # noqa: F811
    path = tmp_path / "checkpoint.zip"
    with fake_model.optimizer(initial=[1.0], seed=2) as session:
        session.save(path)
    metadata, state = read_checkpoint(path)
    with pytest.raises(ValueError, match="Initial"):
        fake_model.optimizer(initial=[1, 2])
    with pytest.raises(ValueError, match="Initial"):
        fake_model.optimizer(initial=[float("inf")])
    with pytest.raises(ValueError, match="LBFGS"):
        fake_model.optimizer(algorithm="SGD")
    with pytest.raises(ValueError, match="init_alpha"):
        fake_model.optimizer(init_alpha=0)
    model = object.__new__(StanModel)
    model.model_code = model.model_name = "different model"
    model._library = fake_model._library
    with pytest.raises(ValueError, match="model fingerprint"):
        model.load_checkpoint(path)
    for key, value, message in (
        ("library_sha256", digest(b"another binary"), "compiled model binary"),
        ("data", {"unrelated": 1}, "data fingerprint"),
        ("layout_sha256", digest(b"wrong layout"), "parameter layout"),
        ("environment", {}, "runtime environment"),
    ):
        write_checkpoint(path, {**metadata, key: value}, state, overwrite=True)
        with pytest.raises(ValueError, match=message):
            fake_model.load_checkpoint(path)
    for broken in (state[:-1], state + b"unexpected"):
        write_checkpoint(path, metadata, broken, overwrite=True)
        with pytest.raises(RuntimeError, match="checkpoint"):
            fake_model.load_checkpoint(path)
    # Valid checksums alone do not authorize a mismatched algorithm.
    settings = {**metadata["settings"], "algorithm": 3}
    write_checkpoint(path, {**metadata, "settings": settings}, state, overwrite=True)
    with pytest.raises(RuntimeError, match="schema mismatch"):
        fake_model.load_checkpoint(path)


@pytest.mark.bridge
def test_distinct_parallel_sessions(fake_model):  # noqa: F811
    from concurrent.futures import ThreadPoolExecutor

    def run(initial):
        with fake_model.optimizer(initial=[initial], seed=3) as session:
            session.advance(15)
            return session._native.checkpoint()

    serial = [run(initial) for initial in (1, 2, 3)]
    with ThreadPoolExecutor(3) as executor:
        assert list(executor.map(run, (1, 2, 3))) == serial
    assert len(set(serial)) == 3
