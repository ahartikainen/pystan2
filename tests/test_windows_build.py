"""Test portable compiler discovery and native MSVC-ABI PCH commands."""

import ctypes
import hashlib
import io
import os
import shutil
import sys
import tarfile

import pytest

from pystan import _toolchain as tc
from pystan import _windows_build as wb
from pystan._build import BuildError


def test_profile_discovery(monkeypatch, tmp_path):
    monkeypatch.delenv("PYSTAN_WINDOWS_PROFILE", raising=False)
    monkeypatch.setenv("HTTPSTAN_TOOLCHAIN_DIR", str(tmp_path))
    monkeypatch.delenv("PYSTAN_TOOLCHAIN_DIR", raising=False)
    assert tc.toolchain_directory() == tmp_path.resolve()
    assert tc.profile() == "official-clang-cl"
    (tmp_path / "msvc").mkdir()
    (tmp_path / "msvc/setup_x64.bat").touch()
    (tmp_path / "llvm/bin").mkdir(parents=True)
    (tmp_path / "llvm/bin/clang-cl.exe").touch()
    assert tc.profile() == "portable-clang-cl"
    monkeypatch.setenv("PYSTAN_WINDOWS_PROFILE", "portable-msvc")
    assert tc.profile() == "portable-msvc"
    assert tc.family(tc.profile()) == "cl"
    monkeypatch.setenv("PYSTAN_WINDOWS_PROFILE", "mingw")
    with pytest.raises(ValueError, match="Unknown Windows profile"):
        tc.profile()


def test_download_digest(tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_bytes(b"toolchain fixture")
    tc.download(source.as_uri(), target, hashlib.sha256(source.read_bytes()).hexdigest())
    assert source.read_bytes() == target.read_bytes()
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        tc.download(source.as_uri(), target, "0" * 64)
    assert not target.exists()


def test_portable_installer_reuses_files(monkeypatch, tmp_path):
    calls = []

    def fake_download(url, target, sha256):
        calls.append(url)
        if target.name == tc.LLVM_ARCHIVE:
            with tarfile.open(target, "w:xz") as tar:
                member = tarfile.TarInfo("llvm-dist/bin/clang-cl.exe")
                member.size = 1
                tar.addfile(member, io.BytesIO(b"x"))
        else:
            target.write_text("# portable installer")

    def fake_run(args, cwd, check):
        (cwd / "msvc").mkdir()
        (cwd / "msvc/setup_x64.bat").touch()
        assert "--accept-license" in args

    root = tmp_path / "tools"
    # Restore the platform value before pytest's own filesystem machinery runs.
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        patch.setattr(tc, "download", fake_download)
        patch.setattr(tc.subprocess, "run", fake_run)
        with pytest.raises(RuntimeError, match="license terms"):
            tc.install_portable(root, "cl")
        tc.install_portable(root, "clang-cl", accept_license=True)
        tc.install_portable(root, "clang-cl")
    assert len(calls) == 2
    assert (root / "msvc/setup_x64.bat").is_file()
    assert (root / "llvm/bin/clang-cl.exe").is_file()


def test_target_cache_and_cleanup(tmp_path, monkeypatch):
    target = tmp_path / "out.obj"
    calls = []

    def success(command, cwd, **kwargs):
        calls.append(command)
        target.touch()

    monkeypatch.setattr(wb, "_run", success)
    wb._target(["compiler"], target, {})
    wb._target(["compiler"], target, {})
    assert len(calls) == 1
    target.unlink()

    def failure(command, cwd, **kwargs):
        target.touch()
        raise BuildError("compiler failed")

    monkeypatch.setattr(wb, "_run", failure)
    with pytest.raises(BuildError, match="compiler failed"):
        wb._target(["compiler"], target, {})
    assert not target.exists()


def test_native_windows_pch_commands(tmp_path):
    # Use the actual clang-cl driver on Linux if available: it can emit Windows
    # COFF/PCH files without Windows headers for this deliberately tiny fixture.
    # On Windows the selected real profile builds and loads the fixture DLL.
    if os.name == "nt":
        env = tc.toolchain_environment()
        family = tc.family(tc.profile())
        cxx = tc.tool(family, env)
        linker = tc.tool("link", env)
        extra = []
        link_extra = []
    else:
        cxx = shutil.which("clang-cl")
        linker = shutil.which("lld-link")
        if not cxx or not linker:
            pytest.skip("clang-cl and lld-link required for Windows-target fixture")
        env = os.environ.copy()
        family = "clang-cl"
        extra = ["--target=x86_64-pc-windows-msvc"]
        link_extra = ["/noentry", "/nodefaultlib"]
    common = tmp_path / "common headers"
    common.mkdir()
    model = tmp_path / "generated model"
    model.mkdir()
    (common / "model_pch.hpp").write_text("#pragma once\nconstexpr int answer_base = 40;\n")
    args = [*extra, *wb.flags("2", family), "/I" + str(common)]
    command, pch, obj, use = wb._pch_command(cxx, args, common)
    wb._target(command, pch, env, outputs=(obj,))
    previous = pch.stat().st_mtime_ns
    source = model / "model.cpp"
    source.write_text('extern "C" __declspec(dllexport) int answer() { return answer_base + 2; }\n')
    wrapper = model / "model_pch.cpp"
    wrapper.write_text('#include "model_pch.hpp"\n#include "model.cpp"\n')
    model_obj = model / "model.obj"
    wb._target([cxx, *args, *use, "/c", str(wrapper), "/Fo" + str(model_obj)], model_obj, env)
    dll = model / "model.dll"
    wb._target(
        [linker, "/NOLOGO", "/DLL", *link_extra, "/OUT:" + str(dll), str(obj), str(model_obj)],
        dll,
        env,
    )
    assert dll.read_bytes()[:2] == b"MZ"
    if os.name == "nt":
        assert ctypes.CDLL(str(dll)).answer() == 42
    wb._target(command, pch, env, outputs=(obj,))
    assert previous == pch.stat().st_mtime_ns


def test_stan_math_from_chars_overlay(tmp_path):
    from pystan import _windows_build

    math = tmp_path / "math"
    source = math / "stan/math/prim/core/init_threadpool_tbb.hpp"
    source.parent.mkdir(parents=True)
    old = "auto [end, ec] = std::from_chars(value.begin(), value.end(), num_threads);\nif (end != value.end()) {}\n"
    source.write_text(old, encoding="utf-8")
    overlay = _windows_build._patch_stan_math(math, tmp_path / "cache")
    changed = (overlay / source.relative_to(math)).read_text(encoding="utf-8")
    assert "std::from_chars(value.data(), value.data() + value.size(), num_threads)" in changed
    assert "end != value.data() + value.size()" in changed
    assert source.read_text(encoding="utf-8") == old
