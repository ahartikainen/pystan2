"""Compile the actual boundary-state wrappers against small C++ stand-ins."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_explicit_remaining_codec(compiler, tmp_path):
    tool = shutil.which(compiler)
    if not tool:
        pytest.skip(f"{compiler} is unavailable")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "explicit-remaining-codec"
    subprocess.run(
        [
            tool,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-I",
            str(root / "tests/fixtures/explicit_stubs"),
            "-I",
            str(root / "pystan/_cpp"),
            str(root / "tests/fixtures/explicit_remaining_codec.cpp"),
            "-o",
            str(output),
        ],
        check=True,
    )
    subprocess.run([str(output)], check=True)
