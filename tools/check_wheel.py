"""Install exactly one built wheel in an isolated environment, outside the source tree."""

import argparse
import os
import subprocess
import tempfile
import venv
from pathlib import Path

SMOKE = """
import importlib.util
import pathlib
import sys
import pystan
from pystan import _native
from pystan.compatibility import StanModel
assert not hasattr(pystan, "StanModel")
assert StanModel is not None

root = pathlib.Path(sys.prefix).resolve()
assert pathlib.Path(pystan.__file__).resolve().is_relative_to(root)
assert pathlib.Path(_native.__file__).resolve().is_relative_to(root)
assert importlib.util.find_spec("arviz") is None
assert importlib.util.find_spec("cmdstanpy") is None
assert (pathlib.Path(pystan.__file__).parent / "_cpp" / "bridge.mk").is_file()
assert (pathlib.Path(pystan.__file__).parent / "_cpp" / "stan.mk").is_file()
assert (pathlib.Path(pystan.__file__).parent / "_function_cpp" / "standalone.hpp").is_file()
print(pystan.__version__, pystan.__file__)
if sys.argv[1] == "native":
    model = pystan.compile_model("parameters { real mu; } model { mu ~ normal(0, 1); }", build_jobs=2)
    fit = model.bind().sample(chains=1, warmup=40, draws=20, seed=18)
    assert fit["mu"].shape == (1, 20)
    import numpy as np
    assert np.isfinite(fit["mu"]).all()
    functions = pystan.compile_functions("functions { real twice(real x) { return 2*x; } }")
    assert functions.twice(3) == 6.0
"""


def check_wheel(wheel: Path, *, native=False):
    wheel = wheel.resolve(strict=True)
    if wheel.is_dir():
        matches = sorted(wheel.glob("*.whl"))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one wheel in {wheel}")
        wheel = matches[0]
    if wheel.suffix != ".whl":
        raise ValueError("Expected a wheel")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    with tempfile.TemporaryDirectory(prefix="pystan-wheel-") as temp:
        temp = Path(temp)
        location = temp / "venv"
        venv.EnvBuilder(with_pip=True).create(location)
        python = location / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            [str(python), "-I", "-m", "pip", "install", str(wheel)], cwd=temp, env=env, check=True
        )
        subprocess.run(
            [str(python), "-I", "-c", SMOKE, "native" if native else "import"],
            cwd=temp,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument(
        "--native", action="store_true", help="Require native sampling as well as importing"
    )
    args = parser.parse_args()
    check_wheel(args.wheel, native=args.native)
