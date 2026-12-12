"""OpenCL discovery, cache routing and fail-closed optional inference support."""

import ctypes as ct
import os
import pickle
import shutil
from dataclasses import replace

import numpy as np
import pytest

from pystan import OpenCLDevice, _build, _opencl, opencl_devices
from pystan.compatibility import StanModel

DEVICE = OpenCLDevice(
    0, 1, "Test platform", "FP64 device", "test", "OpenCL 3.0 test", "1.0", 4, True, True, True, 3
)


@pytest.mark.parametrize("value", [(-1, 0), (0, 2**31), (True, 1), (0, 1.0), (1,), "0,0"])
def test_invalid_ids(value):
    with pytest.raises(ValueError, match="opencl_device"):
        _opencl.settings(True, value)


@pytest.mark.parametrize(
    "changes",
    [
        {"fp64": False},
        {"available": False},
        {"compiler_available": False},
        {"work_item_dimensions": 2},
        {"version": "OpenCL 1.1"},
    ],
)
def test_unsupported_devices(changes):
    assert DEVICE.supported
    assert not replace(DEVICE, **changes).supported


def test_loader_missing(monkeypatch):
    monkeypatch.setattr(_opencl, "_loader", lambda: None)
    assert opencl_devices() == ()
    with pytest.raises(_build.BuildError, match="unavailable"):
        StanModel(model_code="parameters {real x;}", opencl=True)
    with pytest.raises(ValueError, match="requires opencl=True"):
        StanModel(model_code="parameters {real x;}", opencl=False, opencl_device=(0, 1))
    with pytest.raises(ValueError, match="first-order"):
        StanModel(model_code="parameters {real x;}", opencl=True, derivatives="second")


def test_device_selection(monkeypatch):
    probes = []
    monkeypatch.setattr(_opencl, "_loader", lambda: object())

    class API:
        def __init__(self, _):
            pass

        def devices(self):
            yield replace(DEVICE, device_id=0, fp64=False), 10
            yield DEVICE, 11

        def probe(self, handle):
            probes.append(handle)

    monkeypatch.setattr(_opencl, "_API", API)
    assert len(opencl_devices()) == 2
    with pytest.raises(_build.BuildError, match="FP64"):
        _opencl.require_device((0, 0))
    with pytest.raises(_build.BuildError, match="unavailable"):
        _opencl.require_device((1, 1))
    assert _opencl.require_device((0, 1)) == DEVICE
    assert probes == [11]


def test_opencl_c_api(monkeypatch):
    """Use a mock ICD with the C buffer/size contract, including an empty platform."""

    class Loader:
        @staticmethod
        def clGetPlatformIDs(n, values, count):
            if count:
                count._obj.value = 2
            else:
                assert n == 2
                values[:] = (1, 2)
            return 0

        @staticmethod
        def clGetDeviceIDs(platform, flags, n, values, count):
            assert flags == 0xFFFFFFFF
            if platform == 1:
                return -1
            if count:
                count._obj.value = 1
            else:
                assert n == 1
                values[0] = 3
            return 0

        @staticmethod
        def clGetPlatformInfo(handle, prop, n, value, size):
            assert handle in (1, 2) and prop == 0x0902
            data = b"Test platform\0"
            if size:
                size._obj.value = len(data)
            else:
                ct.memmove(value, data, n)
            return 0

        @staticmethod
        def clGetDeviceInfo(handle, prop, n, value, size):
            assert handle == 3
            strings = {
                0x102B: b"FP64 device\0",
                0x102C: b"test\0",
                0x102F: b"OpenCL 3.0 test\0",
                0x102D: b"1.0\0",
            }
            if prop in strings:
                data = strings[prop]
                if size:
                    size._obj.value = len(data)
                else:
                    ct.memmove(value, data, n)
            else:
                value._obj.value = {
                    0x1000: 4,
                    0x1032: 1,
                    0x1027: 1,
                    0x1028: 1,
                    0x1003: 3,
                    0x102A: 1,
                }[prop]
            return 0

        @staticmethod
        def clCreateContext(props, n, devices, callback, user, error):
            assert n == 1 and devices[0] == 3
            return 4

        @staticmethod
        def clReleaseContext(handle):
            assert handle == 4
            return 0

        @staticmethod
        def clCreateCommandQueue(context, device, props, error):
            assert (context, device, props) == (4, 3, 1)
            return 5

        @staticmethod
        def clReleaseCommandQueue(handle):
            assert handle == 5
            return 0

    monkeypatch.setattr(_opencl, "_loader", Loader)
    expected = replace(DEVICE, platform_id=1, device_id=0)
    assert opencl_devices() == (expected,)
    assert _opencl.require_device((1, 0)) == expected
    releases = []

    def fail_queue(context, device, props, error):
        error._obj.value = -6
        return None

    def release_context(context):
        releases.append(context)
        return 0

    monkeypatch.setattr(Loader, "clCreateCommandQueue", staticmethod(fail_queue))
    monkeypatch.setattr(Loader, "clReleaseContext", staticmethod(release_context))
    with pytest.raises(_build.BuildError, match="clCreateCommandQueue"):
        _opencl.require_device((1, 0))
    assert releases == [4]


def test_bundle_and_lazy_routing(tmp_path, monkeypatch):
    root = tmp_path / "stan"
    root.mkdir()
    (root / _build._CACHE).mkdir()
    translator = root / "stanc"
    translator.write_bytes(b"mock translator binary")
    monkeypatch.setattr(_build, "_source_check", lambda p: p)
    monkeypatch.setattr(_build, "_ensure_stanc", lambda p, jobs: translator)
    monkeypatch.setattr(
        _opencl, "require_device", lambda ids: replace(DEVICE, platform_id=ids[0], device_id=ids[1])
    )
    translations, builds = [], []

    def translate(cmd, cwd):
        enabled = "--use-opencl" in cmd
        translations.append(enabled)
        (cwd / "model.hpp").write_text(f"// mock opencl {enabled}", encoding="utf-8")
        return ""

    def build(cpp, root, **kw):
        builds.append((cpp, kw["opencl_device"], kw["services"]))
        return root / "model.so"

    monkeypatch.setattr(_build, "_run", translate)
    monkeypatch.setattr(_build, "build_model", build)
    monkeypatch.setattr(_build, "load_library", lambda path, root: None)
    model = StanModel(
        model_code="parameters {real x;}",
        stan_home=root,
        opencl=True,
        opencl_device=(0, 1),
        services="lazy",
    )
    assert model.opencl_device == DEVICE
    model._service_library("nuts")
    assert builds[-1][1:] == ((0, 1), "nuts")
    bundle = model.save(tmp_path / "model.zip")
    restored = StanModel.load(bundle, stan_home=root)
    assert restored.opencl_device == DEVICE
    assert restored.fingerprint == model.fingerprint
    relocated = StanModel.load(bundle, stan_home=root, opencl_device=(2, 0))
    assert relocated.opencl_device.ids == (2, 0)
    cpu = StanModel.load(bundle, stan_home=root, opencl=False)
    assert cpu.opencl_device is None
    assert cpu.fingerprint != model.fingerprint
    assert translations == [True, False]
    assert pickle.loads(pickle.dumps(model)).opencl_device == DEVICE
    with pytest.raises(ValueError, match="does not match"):
        StanModel(
            stanc_ret=_build.stanc(model_code="parameters {real x;}", stan_home=root, opencl=True),
            opencl=False,
        )
    with pytest.raises(ValueError, match="explicit-state"):
        model.sampler()
    with pytest.raises(ValueError, match="cooperative sessions"):
        model.session()
    with pytest.raises(ValueError, match="serial chains"):
        model.sample(chains=2, parallel_chains=2)
    with pytest.raises(ValueError, match="batch_workers"):
        model.bind(batch_workers=2)


def test_build_configuration(tmp_path, monkeypatch):
    root = tmp_path
    headers = root / "math/lib/opencl_v2025.07.22/CL"
    headers.mkdir(parents=True)
    (headers / "opencl.hpp").touch()
    for windows in (False, True):
        flags = _opencl.compile_flags(root, (2, 3), windows=windows)
        prefix = "/D" if windows else "-D"
        assert prefix + "STAN_OPENCL" in flags
        assert prefix + "OPENCL_PLATFORM_ID=2" in flags
        assert prefix + "OPENCL_DEVICE_ID=3" in flags
    lib = tmp_path / "OpenCL.lib"
    monkeypatch.setenv("PYSTAN_OPENCL_LIBRARY", str(lib))
    with pytest.raises(_build.BuildError, match="import library"):
        _opencl.windows_library()
    lib.touch()
    assert _opencl.windows_library() == lib
    if os.name == "nt" or not shutil.which("clang++") or not shutil.which("make"):
        return
    monkeypatch.setenv("PYSTAN_CXX", "clang++")
    monkeypatch.setenv("PYSTAN_BUILD_BACKEND", "make")
    cpu = _build._config(root)
    gpu = _build._config(root, opencl_device=(0, 1))
    gpu2 = _build._config(root, opencl_device=(0, 2))
    assert len({_build._common_directory(c, {}) for c in (cpu, gpu, gpu2)}) == 3
    args = _build._make_args(root, "common", gpu, 1)
    assert "STAN_OPENCL=true" in args and "OPENCL_DEVICE_ID=1" in args
    monkeypatch.setenv("STAN_OPENCL", "true")
    assert "STAN_OPENCL=" in _build._make_args(root, "common", cpu, 1)


@pytest.mark.native
@pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_OPENCL") != "1", reason="OpenCL validation not enabled"
)
def test_real_opencl_glm(tmp_path):
    """Run on a real device or POCL; enabling the test requires a usable ICD."""
    ids = next((d.ids for d in opencl_devices() if d.supported), None)
    assert ids is not None, "No FP64 OpenCL device; install an ICD before enabling GPU tests"
    source = """data { int<lower=1> N; vector[N] y; matrix[N, 2] X; }
    parameters { vector[2] beta; }
    model { beta ~ normal(0, 1); y ~ normal_id_glm(X, 0, beta, 1); }"""
    data = {
        "N": 512,
        "y": np.linspace(-1, 1, 512),
        "X": np.column_stack((np.ones(512), np.linspace(-1, 1, 512))),
    }
    cpu = StanModel(model_code=source, services="lazy", build_jobs=1)
    gpu = StanModel(
        model_code=source, services="lazy", build_jobs=1, opencl=True, opencl_device=ids
    )
    assert "matrix_cl<double> X_opencl__" in gpu.get_cppcode()
    assert cpu.library_path != gpu.library_path
    cpu_bound, gpu_bound = cpu.bind(data), gpu.bind(data)
    for theta in (np.array([0.3, -0.5]), np.array([-0.5, 0.9]), np.zeros(2)):
        lp, grad = cpu_bound.log_density_gradient(theta, propto=False)
        glp, ggrad = gpu_bound.log_density_gradient(theta, propto=False)
        residual = data["y"] - data["X"] @ theta
        expected_lp = -0.5 * (
            residual @ residual + theta @ theta + (data["N"] + 2) * np.log(2 * np.pi)
        )
        expected_grad = data["X"].T @ residual - theta
        np.testing.assert_allclose(lp, expected_lp, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(grad, expected_grad, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(glp, expected_lp, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ggrad, expected_grad, rtol=1e-10, atol=1e-10)
    fit = gpu.sample(
        data, chains=2, iter_warmup=10, iter_sampling=5, seed=42, control={"max_treedepth": 4}
    )
    assert np.isfinite(fit.draws()).all()
    assert fit.draws().shape[:2] == (5, 2)
    restored = StanModel.load(gpu.save(tmp_path / "model.zip"), services="lazy")
    assert restored.library_path == gpu.library_path
    np.testing.assert_allclose(
        restored.bind(data).log_prob(np.zeros(2)), gpu_bound.log_prob(np.zeros(2))
    )
