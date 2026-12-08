"""Optional standalone C++ test with real Eigen and a small AD test double."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("nested", [False, True])
def test_analytic_gaussian_kernel(tmp_path, nested):
    if os.name == "nt":
        pytest.skip("Standalone POSIX compiler fixture; real Stan tests cover Windows")
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    eigen = Path(os.environ.get("PYSTAN_TEST_EIGEN", "/usr/include/eigen3"))
    if not compiler or not (eigen / "Eigen/Core").is_file():
        pytest.skip("Set PYSTAN_TEST_EIGEN to an Eigen include directory")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "analytic"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I" + str(eigen),
            "-I" + str(root / "benchmarks"),
            *(["-DSTAN_MODEL_FVAR_VAR"] if nested else []),
            str(root / "tests/fixtures/gaussian_curvature.cpp"),
            "-o",
            str(output),
        ],
        check=True,
    )
    subprocess.run([str(output)], check=True)
