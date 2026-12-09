"""Exercise the codec with actual Boost MIXMAX when available locally."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_mixmax_checkpoint_codec(tmp_path, compiler):
    tool = shutil.which(compiler)
    if tool is None:
        pytest.skip(f"{compiler} is unavailable")
    header = subprocess.run(
        [tool, "-std=c++17", "-x", "c++", "-E", "-"],
        input="#include <boost/random/mixmax.hpp>\n",
        text=True,
        capture_output=True,
    )
    if header.returncode:
        pytest.skip("Boost MIXMAX headers unavailable")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "rng-checkpoint"
    subprocess.run(
        [
            tool,
            "-std=c++17",
            "-O2",
            "-I",
            str(root / "pystan/_cpp"),
            str(root / "tests/fixtures/rng_checkpoint.cpp"),
            "-o",
            str(output),
        ],
        check=True,
    )
    subprocess.run([str(output)], check=True)
