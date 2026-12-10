"""Memory benchmark correctness; no host-dependent RSS or timing assertions."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from benchmarks import memory_stress
from pystan import _build


def test_mapping_detects_backing_array(tmp_path):
    path = tmp_path / "draws.npy"
    mapped = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(8, 2))
    view = np.asarray(mapped)[1:]
    assert type(view) is np.ndarray
    assert memory_stress._mapped_path(view) == path.resolve()
    assert memory_stress._mapped_path(view.copy()) is None


@pytest.mark.parametrize("problem", ["mismatch", "missing", "failed", "no-baseline"])
def test_memory_report_requires_equivalence(problem):
    expected = {"state_sha256": "reference"}
    baseline = {"variant": "ordinary", "identity": expected}
    entry = {"variant": "substeps", "identity": expected}
    assert memory_stress._compare([baseline, entry])
    if problem == "mismatch":
        entry["identity"] = {"state_sha256": "other"}
    elif problem == "missing":
        del entry["identity"]
    elif problem == "failed":
        entry["status"] = "failed"
    else:
        del baseline["identity"]
    assert not memory_stress._compare([baseline, entry])


@pytest.mark.parametrize("guard", ["memory", "timeout"])
def test_memory_stress_guard(tmp_path, monkeypatch, guard):
    pytest.importorskip("psutil")
    # Exercise the actual parent monitor, independently of native compilation.
    launch = subprocess.Popen

    def child(_args, **kwargs):
        return launch(
            [sys.executable, "-c", "import time; buf = bytearray(16 * 1024**2); time.sleep(20)"],
            **kwargs,
        )

    monkeypatch.setattr(memory_stress.subprocess, "Popen", child)
    result = memory_stress._isolated(
        dict(root=str(tmp_path), variant="ordinary", interval=0.005),
        timeout=10 if guard == "memory" else 0.1,
        rss_limit_mib=8 if guard == "memory" else 0,
    )
    assert result["status"] == "failed"
    assert result["returncode"] != 0
    assert result["reason"] == (
        "sampled RSS ceiling exceeded" if guard == "memory" else "worker timeout"
    )
    assert not (tmp_path / "worker-result.json").exists()


@pytest.mark.native
@pytest.mark.skipif(os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled")
def test_isolated_native_memory_stress(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    output = tmp_path / "report.json"
    report = memory_stress.benchmark(
        _build._root_path(),
        tmp_path,
        output,
        profile="smoke",
        block_size=2,
        draw_block=4,
        timeout=120,
    )
    assert report["status"] == "ok"
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "ok"
    trajectory, assembly = report["cases"]
    assert trajectory["equivalence_passed"] and assembly["equivalence_passed"]
    resumed = trajectory["runs"][1]
    assert resumed["restores"] > 0
    assert resumed["observed_partial_max_bytes"] > resumed["initial_native_bytes"]
    assert trajectory["runs"][2]["storage"]["retained_states"] == 2
    assert [r["memory_mapped"] for r in assembly["runs"][-2:]] == [False, True]
    assert all(r["equivalence_passed"] for r in assembly["runs"] if "identity" in r)
    for case in report["cases"]:
        for entry in case["runs"]:
            assert entry["status"] == "ok"
            assert entry["pid"] != os.getpid()
            assert entry["process_highwater_rss_bytes"] > 0
            assert all(
                t["sampled_peak"]["rss_bytes"] >= t["start"]["rss_bytes"]
                for t in entry["timings"].values()
            )
