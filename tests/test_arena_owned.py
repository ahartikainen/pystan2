"""Exercise the legacy TBB state-factory boundary without a Stan installation."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_arena_owned(compiler, tmp_path):
    tool = shutil.which(compiler)
    if not tool:
        pytest.skip(f"{compiler} is unavailable")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "arena-owned"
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
            str(root / "tests/fixtures/arena_owned.cpp"),
            "-o",
            str(output),
        ],
        check=True,
    )
    subprocess.run([str(output)], check=True)
