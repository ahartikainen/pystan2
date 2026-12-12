"""Compile the production continuation against a small Euclidean stand-in."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_static_trajectory_codec(compiler, tmp_path):
    tool = shutil.which(compiler)
    if not tool:
        pytest.skip(f"{compiler} is unavailable")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "static-trajectory"
    subprocess.run(
        [
            tool,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-I",
            str(root / "pystan/_cpp"),
            str(root / "tests/fixtures/static_trajectory.cpp"),
            "-o",
            str(output),
        ],
        check=True,
    )
    subprocess.run([str(output)], check=True)
