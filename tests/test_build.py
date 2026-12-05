"""Exercise the actual Make graph and PCH cache without a full Stan download."""

import ctypes
import os
import shutil
import subprocess

import pytest

from pystan import _build


@pytest.mark.parametrize("compiler_name", ["g++", "clang++"])
@pytest.mark.parametrize("use_pch", [True, False])
@pytest.mark.skipif(
    os.name == "nt", reason="POSIX fixture; real Windows build is covered by native CI"
)
def test_single_model_make_graph(tmp_path, monkeypatch, compiler_name, use_pch):
    compiler = shutil.which(compiler_name)
    make = shutil.which("make")
    if not compiler or not make:
        pytest.skip("GNU Make and the requested compiler are required")
    version = subprocess.check_output([compiler, "--version"], text=True)
    if compiler_name == "g++" and "clang" in version.lower():
        pytest.skip("g++ is a Clang alias; the clang++ case tests this compiler")
    root = tmp_path / "stan"
    root.mkdir()
    sources = tmp_path / "bridge"
    sources.mkdir()
    shutil.copyfile(_build._CPP / "bridge.mk", sources / "bridge.mk")
    shutil.copyfile(_build._CPP / "model_pch.hpp", sources / "model_pch.hpp")
    header = root / "include/stan/model/model_header.hpp"
    header.parent.mkdir(parents=True)
    header.write_text("#pragma once\n#include <vector>\n", encoding="utf-8")
    (sources / "abi.h").write_text("#pragma once\n", encoding="utf-8")
    (sources / "service_common.hpp").write_text(
        "#pragma once\n#include <stan/model/model_header.hpp>\n", encoding="utf-8"
    )
    for i, name in enumerate(
        (
            "services",
            "sample_nuts",
            "sample_fixed",
            "optimize",
            "variational",
            "laplace",
            "pathfinder",
        )
    ):
        (sources / f"{name}.cpp").write_text(
            f'#include "service_common.hpp"\nint {name}() {{return {i};}}\n', encoding="utf-8"
        )
    (root / "makefile").write_text(
        "OS := $(shell uname -s)\n"
        f"CXX_TYPE := {'clang' if 'clang' in compiler_name else 'gcc'}\n"
        "CXXFLAGS += -std=c++17 -Iinclude\n"
        ".PHONY: clean-sundials clean-tbb\n"
        "clean-sundials clean-tbb:\n\t@true\n"
        "bin/stanc:\n\t@mkdir -p bin\n"
        "\t@printf '#!/bin/sh\\necho stanc3 v2.40.0\\n' > $@\n\t@chmod +x $@\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(_build, "_CPP", sources)
    monkeypatch.setattr(_build, "_source_check", lambda path: path)
    monkeypatch.setenv("PYSTAN_CXX", compiler)
    monkeypatch.setenv("PYSTAN_MAKE", make)
    monkeypatch.setenv("PYSTAN_OPT_LEVEL", "0")
    monkeypatch.setenv("PYSTAN_PCH", str(int(use_pch)))
    if compiler_name == "g++":
        # GCC prints '!' for a successfully used precompiled header.
        monkeypatch.setenv("CXXFLAGS", "-H")
    else:
        monkeypatch.delenv("CXXFLAGS", raising=False)

    calls = []
    run = _build._run

    def record(command, cwd, **kwargs):
        calls.append(command)
        return run(command, cwd, **kwargs)

    monkeypatch.setattr(_build, "_run", record)
    _build._ensure_stanc(root, 3)
    assert any("-j3" in call and "bin/stanc" in call for call in calls)
    assert not list((root / _build._CACHE).glob("common-*"))
    cpp = """#include <stan/model/model_header.hpp>
int services(); int sample_nuts(); int sample_fixed(); int optimize();
extern "C" __attribute__((visibility("default"))) int answer() {
    std::vector<int> v{services(),sample_nuts(),sample_fixed(),optimize()};
    return v[0]+v[1]+v[2]+v[3]+36;
}
"""
    library = _build.build_model(cpp, root, jobs=3)
    assert ctypes.CDLL(str(library)).answer() == 42
    assert any("-j3" in call and "ps_model" in call for call in calls)
    assert not any("ps_prepare" in call for call in calls)
    common = next((root / _build._CACHE).glob("common-*"))
    objects = list(common.glob("*.o"))
    assert len(objects) == 7
    headers = list(common.glob("*.gch")) + list(common.glob("*.pch"))
    assert len(headers) == int(use_pch)
    if use_pch and compiler_name == "g++":
        assert any(
            line.startswith("! ") and "model_pch.hpp.gch" in line
            for line in (library.parent / "build.log").read_text().splitlines()
        )
    if use_pch and compiler_name == "clang++":
        assert "-include-pch" in (library.parent / "build.log").read_text()
    cached = {p: p.stat().st_mtime_ns for p in objects + headers}
    # New single-model build: reuse the precompiled parts and link the new model.
    second = _build.build_model(cpp.replace("+36", "+37"), root, jobs=3)
    assert second != library
    assert ctypes.CDLL(str(second)).answer() == 43
    assert cached == {p: p.stat().st_mtime_ns for p in cached}
    calls.clear()
    assert _build.build_model(cpp, root, jobs=1) == library
    assert not any("ps_model" in call for call in calls)
    # Explicit preparation is also incremental.
    _build.prepare_stan(root, jobs=3)
    assert cached == {p: p.stat().st_mtime_ns for p in cached}
