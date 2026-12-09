"""Test portable compiler discovery and native MSVC-ABI PCH commands."""

import ctypes
import hashlib
import io
import os
import shutil
import sys
import tarfile

import pytest

from pystan import _native_tasks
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

    monkeypatch.setattr(_native_tasks, "_run", success)
    timings = {}
    wb._target(["compiler"], target, {}, timings=timings)
    assert timings[str(target)] >= 0
    timings.clear()
    wb._target(["compiler"], target, {}, timings=timings)
    assert timings == {}
    assert len(calls) == 1
    target.unlink()

    def failure(command, cwd, **kwargs):
        target.touch()
        raise BuildError("compiler failed")

    monkeypatch.setattr(_native_tasks, "_run", failure)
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


@pytest.fixture
def fvar_limits_header(tmp_path):
    """Minimal version of the out-of-class fvar numeric_limits layout."""
    math = tmp_path / "math"
    source = math / "stan/math/fwd/core/std_numeric_limits.hpp"
    source.parent.mkdir(parents=True)
    fields = {
        "is_specialized": "bool",
        "is_integer": "bool",
        "is_signed": "bool",
        "digits": "int",
        "has_denorm": "float_denorm_style",
        "round_style": "float_round_style",
    }
    declarations = "\n".join(f"  static const {kind} {name};" for name, kind in fields.items())
    definitions = "\n".join(
        f"template <typename T>\nconst {kind} numeric_limits<stan::math::fvar<T> >::{name}\n"
        f"    = {'true' if name == 'is_specialized' else 'numeric_limits<double>::' + name};"
        for name, kind in fields.items()
    )
    source.write_text(
        "#pragma once\n#include <limits>\n"
        "namespace stan { namespace math { template <typename T> struct fvar {}; }}\n"
        "namespace std {\n"
        "template <typename T> struct numeric_limits<stan::math::fvar<T>> {\n"
        f"{declarations}\n"
        "  static constexpr int max_digits10{numeric_limits<T>::max_digits10};\n"
        f"}};\n{definitions}\n}}\n",
        encoding="utf-8",
    )
    return math, source, tmp_path / "overlay"


def test_fvar_numeric_limits_overlay(fvar_limits_header):
    math, source, overlay = fvar_limits_header
    original = source.read_bytes()
    wb._patch_fvar_numeric_limits(math, overlay)
    target = overlay / source.relative_to(math)
    changed = target.read_text(encoding="utf-8")
    assert "static constexpr bool is_specialized = true;" in changed
    assert "static constexpr bool is_integer = numeric_limits<double>::is_integer;" in changed
    assert "static constexpr bool is_signed = numeric_limits<double>::is_signed;" in changed
    assert "static constexpr int max_digits10{numeric_limits<T>::max_digits10};" in changed
    assert "numeric_limits<stan::math::fvar<T> >::" not in changed
    assert source.read_bytes() == original
    # Applying to a previously patched source also preserves its contents.
    wb._patch_fvar_numeric_limits(overlay, overlay)
    assert target.read_text(encoding="utf-8") == changed


def test_fvar_numeric_limits_overlay_rejects_missing_definition(fvar_limits_header):
    math, source, overlay = fvar_limits_header
    source.write_text(
        source.read_text(encoding="utf-8").replace("::is_integer\n", "::other\n"),
        encoding="utf-8",
    )
    with pytest.raises(BuildError, match="numeric_limits definition: is_integer"):
        wb._patch_fvar_numeric_limits(math, overlay)
    assert not (overlay / source.relative_to(math)).exists()


def test_fvar_numeric_limits_constant_expressions(fvar_limits_header):
    math, source, overlay = fvar_limits_header
    wb._patch_fvar_numeric_limits(math, overlay)
    # Exercise the same enum/trait pattern used by Eigen, with nested fvar.
    cpp = overlay.parent / "traits.cpp"
    cpp.write_text(
        f"#include <{source.relative_to(math).as_posix()}>\n"
        "template <typename T> struct GenericTraits {\n"
        "  enum { IsInteger = std::numeric_limits<T>::is_integer,\n"
        "         IsSigned = std::numeric_limits<T>::is_signed };\n"
        "};\n"
        "using Scalar = stan::math::fvar<stan::math::fvar<double>>;\n"
        "using Limits = std::numeric_limits<Scalar>;\n"
        "static_assert(!GenericTraits<Scalar>::IsInteger);\n"
        "static_assert(GenericTraits<Scalar>::IsSigned);\n"
        "static_assert(Limits::is_specialized);\n"
        "static_assert(Limits::digits == std::numeric_limits<double>::digits);\n"
        "static_assert(Limits::has_denorm == std::numeric_limits<double>::has_denorm);\n"
        "static_assert(Limits::round_style == std::numeric_limits<double>::round_style);\n"
        "static_assert(Limits::max_digits10 == std::numeric_limits<double>::max_digits10);\n"
        "const bool* address = &Limits::is_signed;\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        env = tc.toolchain_environment()
        family = tc.family(tc.profile())
        cxx = tc.tool(family, env)
        target = cpp.with_suffix(".obj")
        command = [
            cxx,
            *wb.flags("2", family),
            "/I" + str(overlay),
            "/c",
            str(cpp),
            "/Fo" + str(target),
        ]
        wb._target(command, target, env)
    else:
        compilers = [path for name in ("g++", "clang++") if (path := shutil.which(name))]
        if not compilers:
            pytest.skip("C++17 compiler required")
        for i, cxx in enumerate(compilers):
            target = cpp.with_name(f"traits-{i}.o")
            wb._target(
                [cxx, "-std=c++17", "-I", str(overlay), "-c", str(cpp), "-o", str(target)],
                target,
                os.environ.copy(),
            )


@pytest.fixture
def glm_header(tmp_path):
    """Model the reported CRT/AD overload collision in a small header."""
    math = tmp_path / "math"
    fun = math / "stan/math/prim/fun"
    fun.mkdir(parents=True)
    (fun / "value_of.hpp").write_text(
        "#pragma once\n#include <cmath>\n#include <utility>\n"
        "namespace stan::math {\n"
        "struct Var { double value; };\n"
        "template<class T> struct Fvar { T value; };\n"
        "template<class T, class = decltype(std::declval<T>().value)>\n"
        "bool isfinite(T&& v) { return std::isfinite(v.value); }\n"
        "}\n"
        "namespace mock_crt {\n"
        "template<class T> bool isfinite(T v) { return true; }\n"
        "}\n",
        encoding="utf-8",
    )
    (fun / "value_of_rec.hpp").write_text(
        "#pragma once\n#include <stan/math/prim/fun/value_of.hpp>\n"
        "namespace stan::math {\n"
        "inline double value_of_rec(double x) { return x; }\n"
        "inline double value_of_rec(Var x) { return x.value; }\n"
        "template<class T> double value_of_rec(Fvar<T> x) { return value_of_rec(x.value); }\n"
        "}\n",
        encoding="utf-8",
    )
    source = math / "stan/math/prim/prob/normal_id_glm_lpdf.hpp"
    source.parent.mkdir(parents=True)
    source.write_text(
        "#pragma once\n#include <stan/math/prim/fun/value_of.hpp>\n"
        "namespace stan::math {\n"
        "template<class T> bool glm_check(T y_scaled_sq_sum) {\n"
        "  using std::isfinite;\n"
        "  using mock_crt::isfinite;\n"
        "  if (!isfinite(y_scaled_sq_sum)) { return false; }\n"
        "  return true;\n}\n}\n",
        encoding="utf-8",
    )
    return math, source, tmp_path / "overlay"


def test_glm_isfinite_overlay(glm_header):
    math, source, overlay = glm_header
    original = source.read_bytes()
    wb._patch_glm_isfinite(math, overlay)
    target = overlay / source.relative_to(math)
    changed = target.read_text(encoding="utf-8")
    assert "std::isfinite(stan::math::value_of_rec(y_scaled_sq_sum))" in changed
    assert changed.count("#include <stan/math/prim/fun/value_of_rec.hpp>") == 1
    assert source.read_bytes() == original
    wb._patch_glm_isfinite(overlay, overlay)
    assert target.read_text(encoding="utf-8") == changed


def test_glm_isfinite_overlay_rejects_unexpected_source(glm_header):
    math, source, overlay = glm_header
    source.write_text(source.read_text().replace("!isfinite", "!other"), encoding="utf-8")
    with pytest.raises(BuildError, match="normal_id_glm isfinite check"):
        wb._patch_glm_isfinite(math, overlay)
    assert not (overlay / source.relative_to(math)).exists()


def test_glm_isfinite_overload_resolution(glm_header):
    import subprocess

    math, source, overlay = glm_header
    wb._patch_glm_isfinite(math, overlay)
    cpp = overlay.parent / "glm.cpp"
    cpp.write_text(
        f"#include <{source.relative_to(math).as_posix()}>\n"
        "#include <limits>\n"
        "int main() {\n"
        "  using namespace stan::math;\n"
        "  const double inf = std::numeric_limits<double>::infinity();\n"
        "  const double nan = std::numeric_limits<double>::quiet_NaN();\n"
        "  return !(glm_check(1.0) && glm_check(Var{1.0}) && "
        "glm_check(Fvar<Var>{{1.0}}) && !glm_check(inf) && "
        "!glm_check(Var{nan}) && !glm_check(Fvar<Var>{{inf}}));\n}\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        env = tc.toolchain_environment()
        family = tc.family(tc.profile())
        cxx = tc.tool(family, env)
        target = cpp.with_suffix(".obj")
        wb._target(
            [
                cxx,
                *wb.flags("2", family),
                "/I" + str(overlay),
                "/I" + str(math),
                "/c",
                str(cpp),
                "/Fo" + str(target),
            ],
            target,
            env,
        )
    else:
        compilers = [path for name in ("g++", "clang++") if (path := shutil.which(name))]
        if not compilers:
            pytest.skip("C++17 compiler required")
        for i, cxx in enumerate(compilers):
            exe = cpp.with_name(f"glm-{i}")
            original = subprocess.run(
                [cxx, "-std=c++17", "-I", str(math), str(cpp), "-o", str(exe)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert original.returncode != 0
            assert "ambiguous" in original.stderr.lower()
            wb._target(
                [cxx, "-std=c++17", "-I", str(overlay), "-I", str(math), str(cpp), "-o", str(exe)],
                exe,
                os.environ.copy(),
            )
            subprocess.run([str(exe)], check=True)
