"""PosteriorDB campaign planning, prefix diagnostics and paired reporting."""

import io
import json
import subprocess
import sys
import zipfile
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from benchmarks import posteriordb_compare as bench


def test_manifest_and_same_runner_plan():
    m = bench.manifest()
    assert m["revision"] == "91027f9cdd13b7e76283fec3f2898f59d4b83ec4"
    assert [len(m["selection"][k]) for k in ("pilot", "ten", "reference50", "all")] == [
        3,
        10,
        50,
        58,
    ]
    p = bench.plan("both", "pilot", 100)
    assert len(p["include"]) == 6
    assert all(j["start"] == 0 and j["count"] == 100 for j in p["include"])
    for runner in ("ubuntu-latest", "windows-2022"):
        for case in m["selection"]["pilot"]:
            reps = [
                i
                for j in p["include"]
                if (j["runner"], j["case"]) == (runner, case)
                for i in range(j["start"], j["start"] + j["count"])
            ]
            assert reps == list(range(100))
    assert len(bench.plan("both", "reference50", 10)["include"]) == 100
    assert len(bench.plan("both", "all", 100)["include"]) == 116
    with pytest.raises(ValueError, match="positive"):
        bench.plan("both", "all", 0)
    with pytest.raises(ValueError):
        bench.alpha_values("0,1")


def test_archive_hashes_and_reference_alignment(tmp_path, monkeypatch):
    def zipped(value):
        f = io.BytesIO()
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("file.json", json.dumps(value))
        return f.getvalue()

    files = {
        "models/stan/m.stan": b"parameters { real x; }\nmodel { x ~ normal(0,1); }\n",
        "data/data/d.json.zip": zipped({"N": 1}),
        "reference_posteriors/draws/draws/r.json.zip": zipped(
            [{"x": [1, 2, 3, 4]}, {"x": [4, 3, 2, 1]}]
        ),
    }
    spec = {
        "model": "m",
        "dataset": "d",
        "reference": "r",
        "sha256": {k: sha256(v).hexdigest() for k, v in files.items()},
    }
    monkeypatch.setattr(bench, "manifest", lambda: {"cases": {"case": spec}})
    path = tmp_path / "pdb.zip"
    with zipfile.ZipFile(path, "w") as z:
        for k, v in files.items():
            z.writestr("repo/posterior_database/" + k, v)
    db = bench.Database(path)
    try:
        code, data, names, ref, _ = bench.load_case(db, "case")
        assert code.startswith("parameters") and data == {"N": 1} and names == ("x",)
        np.testing.assert_array_equal(ref[:, :, 0], [[1, 2, 3, 4], [4, 3, 2, 1]])
        spec["sha256"]["models/stan/m.stan"] = "0" * 64
        with pytest.raises(ValueError, match="revision mismatch"):
            bench.load_case(db, "case")
    finally:
        db.close()
    x = np.arange(2 * 5 * 2 * 3).reshape(2, 5, 2, 3)
    y = np.arange(10).reshape(2, 5)
    got = bench.aligned_draws({"x": x, "y": y}, ["x[2,3]", "y", "x[1,2]"], (2, 5))
    np.testing.assert_array_equal(got[:, :, 0], x[:, :, 1, 2])
    np.testing.assert_array_equal(got[:, :, 1], y)
    np.testing.assert_array_equal(got[:, :, 2], x[:, :, 0, 1])


def test_every_prefix_matches_arviz_and_keeps_stuck_missing():
    pytest.importorskip("arviz_stats")
    from arviz_stats.base import array_stats as az

    x = np.random.default_rng(42).normal(size=(4, 20, 3))
    prefixes, bulk, tail = bench.prefix_diagnostics(x)
    np.testing.assert_array_equal(prefixes, np.arange(1, 21))
    assert np.isnan(bulk[:3]).all() and np.isnan(tail[:3]).all()
    for k in (4, 9, 20):
        np.testing.assert_allclose(
            bulk[k - 1], az.ess(x[:, :k], method="bulk", chain_axis=0, draw_axis=1)
        )
        np.testing.assert_allclose(
            tail[k - 1],
            az.ess(x[:, :k], method="tail", prob=(0.05, 0.95), chain_axis=0, draw_axis=1),
        )
    x[:, :, 0] = 0
    _, bulk, tail = bench.prefix_diagnostics(x)
    assert np.isnan(bulk[:, 0]).all() and np.isnan(tail[:, 0]).all()
    p, _, _ = bench.prefix_diagnostics(x, stride=7)
    assert p[-1] == 20


def test_prefix_denominators():
    record = dict(
        case="x",
        runner="Linux",
        runner_instance="host-a",
        method="NUTS",
        repetition=0,
        settings={"chains": 4},
    )
    arrays = dict(
        prefixes=np.array([1, 4]),
        primary_seconds=np.array([1.0, 2.0, 3.0, 4.0]),
        chain_seconds=np.array([1.0, 2.0, 3.0, 4.0]),
        wall_seconds=np.array([2.0, 3.0, 4.0, 5.0]),
        warmup_inclusive_seconds=np.array([3.0, 4.0, 5.0, 6.0]),
        bulk=np.array([[np.nan, np.nan], [8.0, 12.0]]),
        tail=np.array([[np.nan, np.nan], [4.0, 6.0]]),
    )
    early, last = list(bench.curve_rows(record, arrays))
    assert early["bulk_min"] is None
    assert last["total_draws"] == 16 and last["bulk_min"] == 8
    assert last["bulk_min_per_second"] == 2 and last["bulk_min_per_draw"] == 0.5
    assert last["tail_min_per_draw"] == 0.25 and last["bulk_median"] == 10


def test_report_rejects_mixed_runner_instances(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    job = dict(case="case", environment={"os": "Linux"}, runner_instance="a")
    bench.json_write(a / "job.json", job)
    bench.json_write(b / "job.json", {**job, "runner_instance": "b"})
    with pytest.raises(ValueError, match="Multiple jobs"):
        bench.report(tmp_path, tmp_path / "output")
    (b / "job.json").unlink()
    record = dict(case="case", runner="Linux", runner_instance="b", method="NUTS", repetition=0)
    bench.json_write(a / "run-00000-nuts.json", record)
    with pytest.raises(ValueError, match="Runner instance mismatch"):
        bench.report(tmp_path, tmp_path / "output")


def test_report_rejects_mismatched_pair_initialization(tmp_path):
    bench.json_write(
        tmp_path / "job.json", dict(case="case", environment={"os": "Linux"}, runner_instance="a")
    )
    common = dict(
        case="case",
        runner="Linux",
        runner_instance="a",
        repetition=0,
        seed=123,
        initial_sha256="hash",
        revision="rev",
        settings={},
        coverage={},
        status="error",
    )
    bench.json_write(tmp_path / "run-00000-nuts.json", {**common, "method": "NUTS"})
    bench.json_write(
        tmp_path / "run-00000-softabs.json",
        {**common, "method": "SoftAbs alpha=1.0", "initial_sha256": "other"},
    )
    with pytest.raises(ValueError, match="Paired seed/initialization mismatch"):
        bench.report(tmp_path, tmp_path / "output")


def test_diagnostics_without_optional_xarray_dependencies():
    pytest.importorskip("arviz_stats")
    # Model the clean benchmark installation in a fresh interpreter, even
    # when the developer or general CI environment has ArviZ's extras.
    script = r"""
import importlib.abc
import json
import sys

class NoOptionalArviZ(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"xarray", "arviz_base", "xarray_einstats"}:
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, NoOptionalArviZ())
sys.path.insert(0, sys.argv[1])
import numpy as np
from benchmarks import posteriordb_compare as bench

x = np.random.default_rng(42).normal(size=(4, 20, 3))
prefixes, bulk, tail = bench.prefix_diagnostics(x)
final = bench.final_diagnostics(x, x, ("a", "b", "c"), bulk[-1], tail[-1])
assert prefixes.tolist() == list(range(1, 21))
assert np.isnan(bulk[:3]).all() and np.isnan(tail[:3]).all()
assert np.isfinite(bulk[3:]).all() and np.isfinite(tail[3:]).all()
assert all(item["rhat"] is not None for item in final)
assert not {"xarray", "arviz_base", "xarray_einstats"}.intersection(sys.modules)
print(json.dumps({"bulk": bulk[3:].tolist(), "tail": tail[3:].tolist(), "final": final}))
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(root)],
        check=True,
        capture_output=True,
        text=True,
    )
    isolated = json.loads(result.stdout)
    x = np.random.default_rng(42).normal(size=(4, 20, 3))
    _, bulk, tail = bench.prefix_diagnostics(x)
    np.testing.assert_array_equal(isolated["bulk"], bulk[3:])
    np.testing.assert_array_equal(isolated["tail"], tail[3:])
    assert isolated["final"] == bench.final_diagnostics(x, x, ("a", "b", "c"), bulk[-1], tail[-1])


def test_numpy_backend_matches_optional_public_api():
    az = pytest.importorskip("arviz_stats")
    if not hasattr(az, "ess") or not hasattr(az, "rhat"):
        pytest.skip("Optional public xarray diagnostics API is unavailable")
    x = np.random.default_rng(17).normal(size=(4, 21, 3))
    _, bulk, tail = bench.prefix_diagnostics(x)
    for k in (4, 9, 21):
        np.testing.assert_allclose(
            bulk[k - 1], az.ess(x[:, :k], method="bulk", chain_axis=0, draw_axis=1)
        )
        np.testing.assert_allclose(
            tail[k - 1],
            az.ess(x[:, :k], method="tail", prob=(0.05, 0.95), chain_axis=0, draw_axis=1),
        )
    final = bench.final_diagnostics(x, x, ("a", "b", "c"), bulk[-1], tail[-1])
    np.testing.assert_allclose(
        [v["rhat"] for v in final], az.rhat(x, method="rank", chain_axis=0, draw_axis=1)
    )


def test_incomplete_report_is_written_but_exits_nonzero(tmp_path):
    input_dir = tmp_path / "artifacts"
    plan = bench.plan("both", "pilot", 10)
    bench.json_write(input_dir / "pdb-plan" / "plan.json", plan)
    output = tmp_path / "comparison"
    assert bench.main(["report", "--input", str(input_dir), "--output", str(output)]) == 1
    result = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert result["status"] == "incomplete"
    assert result["missing_jobs"] == plan["include"]
    assert result["runs"] == []
