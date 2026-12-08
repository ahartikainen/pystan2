"""Scalar native callback ABI tests, independent of the Stan toolchain."""

import ctypes
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from pystan import ExternalFunction, StanModel, _external


def compile_library(root, name, source):
    src = root / (name + ".cpp")
    src.write_text(source, encoding="utf-8")
    suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    lib = root / (name + suffix)
    if os.name == "nt":
        from pystan import _toolchain as tc

        env = tc.toolchain_environment()
        compiler = tc.tool(tc.family(tc.profile()), env)
        obj = root / (name + ".obj")
        subprocess.run(
            [compiler, "/nologo", "/std:c++17", "/EHsc", "/MD", "/c", str(src), "/Fo" + str(obj)],
            env=env,
            cwd=root,
            check=True,
        )
        subprocess.run(
            [tc.tool("link", env), "/NOLOGO", "/DLL", "/OUT:" + str(lib), str(obj)],
            env=env,
            cwd=root,
            check=True,
        )
    else:
        compiler = shutil.which(
            os.environ.get("PYSTAN_CXX", "clang++" if sys.platform == "darwin" else "g++")
        )
        if not compiler:
            pytest.skip("No fixture compiler")
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(lib),
            ],
            check=True,
        )
    return lib


EXPORT = """
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
"""


def scalar(library, name):
    fn = getattr(library, name)
    fn.argtypes = [ctypes.c_double]
    fn.restype = ctypes.c_double
    return fn


@pytest.fixture
def callbacks(tmp_path):
    lib = ctypes.CDLL(
        str(
            compile_library(
                tmp_path,
                "scalar",
                EXPORT
                + """
extern "C" EXPORT double value(double x) { return -0.5*x*x; }
extern "C" EXPORT double gradient(double x) { return -x; }
extern "C" EXPORT double hessian(double) { return -1; }
""",
            )
        )
    )
    return ExternalFunction(*(scalar(lib, name) for name in ("value", "gradient", "hessian")))


def test_signature(callbacks):
    _, addresses = _external.validate({"custom": callbacks}, "second")
    assert len(set(addresses)) == 3
    with pytest.raises(ValueError, match="hessian"):
        _external.validate(
            {"custom": ExternalFunction(callbacks.value, callbacks.gradient)}, "second"
        )
    with pytest.raises(ValueError, match="identifiers"):
        _external.validate({"bad-name": callbacks}, "first")
    with pytest.raises(TypeError, match="native"):
        _external.validate({"custom": ExternalFunction(lambda x: x, callbacks.gradient)}, "first")


def test_native_registration(tmp_path, callbacks):
    # Tiny stand-in types let us compile the wrapper and exercise its primitive
    # C ABI without claiming that the fixture tests real Stan autodiff.
    stub = """
namespace stan { namespace math {
struct var { double v, a; double val() const { return v; } double& adj() { return a; } };
template<class F> var make_callback_var(double x, F) { return {x, 0}; }
}}
"""
    path = compile_library(
        tmp_path,
        "adapter",
        stub
        + _external.header(["custom"])
        + EXPORT
        + """
extern "C" EXPORT double evaluate(double x) { return pystan_model_namespace::custom(x, nullptr); }
""",
    )
    entries, addresses = _external.validate({"custom": callbacks}, "first")
    _external.register(path, entries, addresses)
    lib = ctypes.CDLL(str(path))
    assert scalar(lib, "evaluate")(3) == -4.5
    _external.register(path, entries, addresses)
    with pytest.raises(ValueError, match="different callbacks"):
        _external.register(path, entries, addresses[::-1])


@pytest.mark.native
@pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan toolchain not enabled"
)
def test_stan_external_scalar(tmp_path, callbacks):
    entries = {"custom": callbacks}
    model = StanModel(
        model_code="functions { real custom(real x); } parameters { real x; } model { target += custom(x); }",
        external_functions=entries,
        derivatives="second",
    )
    bound = model.bind()
    assert bound.log_prob([3.0], propto=False) == -4.5
    lp, g, h = bound.log_density_hessian([3.0], method="autodiff")
    assert lp == -4.5
    np.testing.assert_allclose(g, [-3])
    np.testing.assert_allclose(h, [[-1]])
    path = model.save(tmp_path / "model.zip")
    with pytest.raises(ValueError, match="callbacks"):
        StanModel.load(path)
    reloaded = StanModel.load(path, external_functions=entries)
    assert reloaded.bind().log_prob([3.0]) == -4.5

    lazy = StanModel.load(path, external_functions=entries, services="lazy")
    lazy_bound = lazy.bind()
    fit = lazy.sample(chains=1, iter_warmup=20, iter_sampling=10, seed=3)
    assert np.isfinite(fit.draws()).all()
    assert lazy_bound.log_prob([3.0]) == -4.5
    assert lazy.build_info["service_builds"]["nuts"]["model_object_reused"]
