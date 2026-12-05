import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pystan import StanModel


@pytest.fixture(scope="module")
def fake_model(tmp_path_factory):
    native = pytest.importorskip("pystan._native")
    compiler = shutil.which(
        os.environ.get("PYSTAN_CXX", "clang++" if sys.platform == "darwin" else "g++")
    )
    if not compiler:
        pytest.skip("No C++ fixture compiler")
    base = Path(__file__).resolve().parents[1]
    root = tmp_path_factory.mktemp("native_fixture")
    library = root / (
        "model.dll"
        if os.name == "nt"
        else "model.dylib"
        if sys.platform == "darwin"
        else "model.so"
    )
    flags = (
        ["-shared"]
        if os.name == "nt"
        else ["-dynamiclib", "-fPIC"]
        if sys.platform == "darwin"
        else ["-shared", "-fPIC"]
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            *flags,
            "-I",
            str(base / "pystan/_cpp"),
            str(base / "tests/fake_plugin.cpp"),
            "-o",
            str(library),
        ],
        check=True,
    )
    if os.name == "nt":
        # Fixture may link to the same MinGW runtime as the real models.
        from pystan import _build

        lib = _build.load_library(library, root)
    else:
        lib = native.Library(str(library))
    model = object.__new__(StanModel)
    model.model_code = "fixture"
    model.model_name = "fixture"
    model._library = lib
    return model


@pytest.mark.bridge
def test_parallel_bridge(fake_model):
    fit = fake_model.sample(
        chains=3,
        iter_warmup=7,
        iter_sampling=13,
        thin=3,
        save_warmup=True,
        parallel_chains=3,
        seed=21,
    )
    assert fit.draws().shape == (5, 3, 8)
    assert fit.draws(inc_warmup=True).shape == (8, 3, 8)
    for chain in range(3):
        np.testing.assert_array_equal(
            fit.draws()[:, chain, -1], (chain + 1) * 10000 + 700 + np.arange(3, 8)
        )
    assert fit.get_adaptation_info() == ["Step size = 1\n"] * 3
    serial = fake_model.sample(
        chains=3,
        iter_warmup=7,
        iter_sampling=13,
        thin=3,
        save_warmup=True,
        parallel_chains=1,
        seed=21,
    )
    np.testing.assert_array_equal(fit.draws(), serial.draws())


@pytest.mark.bridge
def test_legacy_bridge(fake_model):
    fit = fake_model.sampling(chains=2, iter=20, warmup=8, thin=3, n_jobs=2, seed=1)
    assert fit.num_draws_warmup == 3
    assert fit.num_draws_sampling == 4
    assert fit["x"].shape == (8,)
    assert fake_model.optimizing()["x"] == 10200
    with pytest.raises(NotImplementedError):
        fake_model.sampling(control={"metric": "dense_e"})
    with pytest.raises(ValueError):
        fake_model.sample(chains=0)
