import json
import os
import venv
from pathlib import Path

import numpy as np
import pytest

from benchmarks import bound_density as bench


def test_reference_and_benchmark_validation():
    data, theta, u, v = bench.make_case(12, 4, 3, 42)
    lp, g, h, hv, t = bench.references(data, theta, u, v)
    eps = 1e-5
    plus = bench.references(data, theta + eps * v, u, v)
    minus = bench.references(data, theta - eps * v, u, v)
    np.testing.assert_allclose(g @ v, (plus[0] - minus[0]) / (2 * eps), atol=1e-8)
    np.testing.assert_allclose(t, (plus[3] - minus[3]) / (2 * eps), atol=1e-8)
    np.testing.assert_allclose(hv, np.einsum("bij,bj->bi", h, u), atol=1e-12)
    timings = bench.measure({"ref": (lambda: (lp, g), (lp, g))}, 3, 42)
    assert timings["ref"]["equivalence"] == "passed"
    assert len(timings["ref"]["seconds"]) == 3
    with pytest.raises(AssertionError):
        bench.measure({"incorrect": (lambda: lp + 1, lp)}, 1, 42)
    with pytest.raises(AssertionError, match="Shape mismatch"):
        bench.check(g[:1], g)


def test_upstream_api_adapter():
    class Mock:
        def log_prob(self, p, adjust_transform):
            assert adjust_transform is True
            return -0.5 * sum(x * x for x in p)

        def grad_log_prob(self, p):
            return [-x for x in p]

    gradients, both = bench._upstream_calls(Mock(), [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(gradients(), [[-1.0, -2.0], [-3.0, -4.0]])
    lp, g = both()
    np.testing.assert_array_equal(lp, [-2.5, -12.5])
    np.testing.assert_array_equal(g, gradients())


def test_pystan3_worker_preserves_virtual_environment(tmp_path, monkeypatch):
    env_dir = tmp_path / "external"
    venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(env_dir)
    executable = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if os.name != "nt":
        assert executable.resolve() != executable.absolute()

    worker = tmp_path / "worker.py"
    worker.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[-1]).write_text(json.dumps({"
        "'prefix': sys.prefix, 'isolated': sys.flags.isolated"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    request = tmp_path / "request.json"
    request.write_text("{}", encoding="utf-8")
    response = tmp_path / "response.json"
    monkeypatch.setattr(bench, "__file__", str(worker))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    bench._run_pystan3_worker(executable.relative_to(tmp_path), request, response)
    result = json.loads(response.read_text(encoding="utf-8"))
    assert Path(result["prefix"]).resolve() == env_dir.resolve()
    assert result["isolated"] == 1
