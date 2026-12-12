"""Compile/link actual spaced-path model fixtures and exercise TBB staging."""

import ctypes
import os
import shutil
import sys
from pathlib import Path

import pytest

from pystan import _build as b

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux direct backend")


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("compiler_name", ["g++", "clang++"])
@pytest.mark.parametrize("pch", [True, False])
def test_spaced_native_build(tmp_path, monkeypatch, compiler_name, pch):
    compiler = shutil.which(compiler_name)
    if not compiler or not shutil.which("make") or not shutil.which("ar"):
        pytest.skip("Compiler, Make and ar are required")
    # Both the compiler executable and all source/cache paths contain spaces.
    root = tmp_path / "Stan source with spaces"
    compiler_dir = tmp_path / "C++ toolchain"
    compiler_dir.mkdir()
    launcher = compiler_dir / compiler_name
    launcher.symlink_to(compiler)
    cc_name = "clang" if compiler_name == "clang++" else "gcc"
    cc = shutil.which(cc_name)
    if cc is None:
        pytest.skip("Matching C compiler required")
    (compiler_dir / cc_name).symlink_to(cc)
    make = compiler_dir / "GNU Make"
    make.symlink_to(shutil.which("make"))
    monkeypatch.setenv("PYSTAN_MAKE", str(make))
    monkeypatch.setenv("PYSTAN_BUILD_BACKEND", "auto")
    monkeypatch.setenv("PYSTAN_CXX", str(launcher))
    monkeypatch.setenv("PYSTAN_PCH", str(int(pch)))
    monkeypatch.setenv("PYSTAN_OPT_LEVEL", "0")
    monkeypatch.setenv("PYSTAN_LTO", "0")
    monkeypatch.delenv("CXXFLAGS", raising=False)
    monkeypatch.delenv("CPPFLAGS", raising=False)
    assert b._build_backend(root, launcher) == "direct"
    monkeypatch.setattr(b, "_source_check", lambda path: path)

    # Small headers/services, using the real model PCH header and real
    # production compiler commands. TBB and SUNDIALS are fixtures, not Stan.
    _write(root / "stan/src/stan/model/model_header.hpp", "#pragma once\n#include <vector>\n")
    bridge = tmp_path / "Bridge sources"
    bridge.mkdir()
    shutil.copyfile(b._CPP / "model_pch.hpp", bridge / "model_pch.hpp")
    shutil.copyfile(b._CPP / "stan.mk", bridge / "stan.mk")
    _write(bridge / "abi.h", "#pragma once\n")
    _write(bridge / "service_common.hpp", "#pragma once\n#include <stan/model/model_header.hpp>\n")
    _write(bridge / "services.cpp", '#include "service_common.hpp"\nint services() {return 1;}\n')
    for i, name in enumerate(b._SERVICE_GROUPS.values(), start=2):
        _write(
            bridge / f"{name}.cpp", f'#include "service_common.hpp"\nint {name}() {{return {i};}}\n'
        )
    _write(
        bridge / "unavailable.hpp",
        "\n".join(
            f"#ifndef PS_HAVE_{group.upper()}\nint {name}() {{return -100;}}\n#endif"
            for group, name in b._SERVICE_GROUPS.items()
        ),
    )
    monkeypatch.setattr(b, "_CPP", bridge)
    _write(root / "math/make/compiler_flags", "# fixture\n")
    _write(
        root / "math/make/libraries",
        "math/lib/tbb/libtbb.so.2:\n\tmkdir -p math/lib/tbb\n\t$(CXX) -shared -fPIC -Wl,-soname,libtbb.so.2 math/lib/tbb_2020.3/tbb.cpp -o $@\n",
    )
    _write(root / "math/lib/tbb_2020.3/tbb.cpp", 'extern "C" int tbb_fixture() {return 20;}\n')
    sundials = root / "math/lib/sundials_6.1.1"
    _write(sundials / "include/stan_sundials_printf_override.hpp", "#pragma once\n")
    for folder, name, value in [
        ("cvodes", "cvodes", 1),
        ("idas", "idas", 2),
        ("kinsol", "kinsol", 3),
        ("nvector/serial", "nvector_serial", 4),
        ("sundials", "sundials_math", 5),
    ]:
        _write(
            sundials / f"src/{folder}/{name}.c", f"int {name}_fixture(void) {{return {value};}}\n"
        )
    stanc = root / "bin/stanc"
    _write(stanc, "#!/bin/sh\necho stanc3 v2.40.0\n")
    stanc.chmod(0o755)
    b._ensure_stanc(root, 2)
    cpp = """#include <stan/model/model_header.hpp>
#include "external header.hpp"
int services(); int sample_nuts();
extern "C" int tbb_fixture();
extern "C" int cvodes_fixture();
extern "C" int idas_fixture();
extern "C" int kinsol_fixture();
extern "C" int nvector_serial_fixture();
extern "C" int sundials_math_fixture();
extern "C" __attribute__((visibility("default"))) int answer() {
    std::vector<int> v{services(),sample_nuts()};
    return v[0]+v[1]+tbb_fixture()+cvodes_fixture()+idas_fixture()+kinsol_fixture()+nvector_serial_fixture()+sundials_math_fixture()+extra;
}"""
    info = {}
    headers = {"external header.hpp": b"constexpr int extra=4;\n"}
    lib = b.build_model(cpp, root, jobs=3, headers=headers, services="lazy", info=info)
    assert ctypes.CDLL(str(lib)).answer() == -60
    assert info["build_backend"] == "direct"
    common = Path(info["common_directory"])
    assert (common / "libtbb.so.2").exists()
    assert len(list(common.glob("*.pch")) + list(common.glob("*.gch"))) == int(pch)
    assert "sundials" in info["native_task_seconds_by_kind"]
    cached = {
        p: p.stat().st_mtime_ns
        for p in (common / "services.o", common / "libtbb.so.2", lib.parent / "model.o")
    }
    nuts = b.build_model(cpp, root, jobs=3, headers=headers, services="nuts", info=info)
    assert ctypes.CDLL(str(nuts)).answer() == 42
    assert info["model_object_reused"]
    assert cached == {p: p.stat().st_mtime_ns for p in cached}
    assert b.build_model(cpp, root, headers=headers, services="nuts", info=info) == nuts
    assert info["model_cache_hit"] and not info["native_tasks"]
    b.prepare_stan(root, services="nuts", jobs=2)
    assert cached == {p: p.stat().st_mtime_ns for p in cached}
    # Check runtime resolution in a fresh process, with no inherited TBB.
    os_env = {**os.environ, "LD_LIBRARY_PATH": ""}
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import ctypes,sys; assert ctypes.CDLL(sys.argv[1]).answer()==42",
            str(nuts),
        ],
        check=True,
        env=os_env,
    )


def test_backend_choices(tmp_path, monkeypatch):
    monkeypatch.setenv("PYSTAN_BUILD_BACKEND", "auto")
    assert b._build_backend(tmp_path / "spaced path") == "direct"
    assert b._build_backend(tmp_path / "plain") == (
        "direct" if b._unsafe_make_path(tmp_path) else "make"
    )
    make = tmp_path / "GNU Make"
    make.write_text("#!/bin/sh\n")
    make.chmod(0o700)
    monkeypatch.setenv("PYSTAN_MAKE", str(make))
    assert b._build_backend(tmp_path / "plain") == "direct"
    monkeypatch.setenv("PYSTAN_BUILD_BACKEND", "direct")
    assert b._build_backend(tmp_path / "plain") == "direct"
    monkeypatch.setenv("PYSTAN_BUILD_BACKEND", "make")
    with pytest.raises(b.BuildError, match="GNU Make requires"):
        b._build_backend(tmp_path / "spaced path")
