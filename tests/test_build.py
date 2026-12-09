"""Exercise the actual Make graph and PCH cache without a full Stan download."""

import ctypes
import os
import shutil
import subprocess
import sys

import pytest

from pystan import _build


@pytest.mark.parametrize("compiler_name", ["g++", "clang++"])
@pytest.mark.parametrize("use_pch", [True, False])
@pytest.mark.parametrize("lto", [False, True])
@pytest.mark.skipif(
    os.name == "nt", reason="POSIX fixture; real Windows build is covered by native CI"
)
def test_single_model_make_graph(tmp_path, monkeypatch, compiler_name, use_pch, lto):
    compiler = shutil.which(compiler_name)
    make = shutil.which("make")
    if not compiler or not make:
        pytest.skip("GNU Make and the requested compiler are required")
    version = subprocess.check_output([compiler, "--version"], text=True)
    if compiler_name == "g++" and "clang" in version.lower():
        pytest.skip("g++ is a Clang alias; the clang++ case tests this compiler")
    if (
        lto
        and compiler_name == "clang++"
        and sys.platform != "darwin"
        and not shutil.which("ld.lld")
    ):
        pytest.skip("Clang LTO requires LLD")
    monkeypatch.setenv("PYSTAN_BUILD_BACKEND", "make")
    monkeypatch.setenv("PYSTAN_LTO", str(int(lto)))
    root = tmp_path / "stan"
    root.mkdir()
    sources = tmp_path / "bridge"
    sources.mkdir()
    shutil.copyfile(_build._CPP / "bridge.mk", sources / "bridge.mk")
    shutil.copyfile(_build._CPP / "stan.mk", sources / "stan.mk")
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
            "sample_nuts_unit",
            "sample_nuts_dense",
            "sample_static",
            "pathfinder_multi",
        )
    ):
        (sources / f"{name}.cpp").write_text(
            f'#include "service_common.hpp"\nint {name}() {{return {i};}}\n', encoding="utf-8"
        )
    # Lightweight stubs with the same symbol-selection contract as the real bridge.
    (sources / "unavailable.hpp").write_text(
        "\n".join(
            f"#ifndef PS_HAVE_{group.upper()}\nint {name}() {{return -100;}}\n#endif"
            for group, name in _build._SERVICE_GROUPS.items()
        ),
        encoding="utf-8",
    )
    math_make = root / "math/make"
    math_make.mkdir(parents=True)
    (math_make / "compiler_flags").write_text(
        "OS := $(shell uname -s)\n"
        f"CXX_TYPE := {'clang' if 'clang' in compiler_name else 'gcc'}\n"
        "CXXFLAGS += -std=c++17 -Iinclude $(INC_FIRST)\n",
        encoding="utf-8",
    )
    (math_make / "libraries").write_text(
        ".PHONY: clean-sundials clean-tbb\nclean-sundials clean-tbb:\n\t@true\n",
        encoding="utf-8",
    )
    stanc = root / "bin/stanc"
    stanc.parent.mkdir()
    stanc.write_text("#!/bin/sh\necho stanc3 v2.40.0\n", encoding="utf-8")
    stanc.chmod(0o755)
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
    assert calls == [[str(stanc), "--version"]]
    assert not (root / "makefile").exists()
    assert not list((root / _build._CACHE).glob("common-*"))
    cpp = """#include <stan/model/model_header.hpp>
int services(); int sample_nuts(); int sample_fixed(); int optimize();
extern "C" __attribute__((visibility("default"))) int answer() {
    std::vector<int> v{services(),sample_nuts(),sample_fixed(),optimize()};
    return v[0]+v[1]+v[2]+v[3]+36;
}
"""
    info = {}
    density = _build.build_model(cpp, root, jobs=3, services="lazy", info=info)
    assert ctypes.CDLL(str(density)).answer() == -264
    assert info["service_variant"] == "density" and not info["model_object_present"]
    assert info["lto"] == lto
    assert {task["kind"] for task in info["native_tasks"]} == (
        {"model", "service", "link", "pch"} if use_pch else {"model", "service", "link"}
    )
    assert all(task["seconds"] >= 0 for task in info["native_tasks"])
    if lto:
        assert any("-flto" in flag for flag in info["compiler_flags"])
        assert any("-flto" in flag for flag in info["link_flags"])
    common = next((root / _build._CACHE).glob("common-*"))
    assert {p.stem for p in common.glob("*.o")} == {"services", "unavailable_density"}
    model_object = density.parent / "model.o"
    object_time = model_object.stat().st_mtime_ns
    nuts = _build.build_model(cpp, root, jobs=3, services="nuts", info=info)
    assert ctypes.CDLL(str(nuts)).answer() == -163
    assert info["model_object_present"] and not info["model_cache_hit"]
    assert info["model_object_reused"]
    assert {task["kind"] for task in info["native_tasks"]} == {"service", "link"}
    assert "sample_nuts.o" in info["common_artifacts_rebuilt"]
    assert "services.o" in info["common_artifacts_reused"]
    assert density.parent == nuts.parent and density != nuts
    assert model_object.stat().st_mtime_ns == object_time
    with pytest.raises(_build.BuildError, match="configuration changed"):
        _build.build_model(
            cpp, root, jobs=3, services="optimize", expected_model_directory=root / "other"
        )
    assert not (common / "pathfinder.o").exists()
    assert _build.build_model(cpp, root, jobs=3, services="density", info=info) == density
    assert info["model_cache_hit"]
    assert info["native_tasks"] == []
    assert info["native_task_seconds_by_kind"] == {}
    # The public default now selects NUTS. A complete library cache hit is
    # different from a fresh link that reuses the existing model object.
    monkeypatch.delenv("PYSTAN_SERVICES", raising=False)
    calls.clear()
    assert _build.build_model(cpp, root, jobs=3, info=info) == nuts
    assert info["model_cache_hit"] is True
    assert info["model_object_present"]
    assert info["model_object_reused"] is None
    assert info["native_tasks"] == []
    assert info["native_command_seconds"] == 0.0
    assert model_object.stat().st_mtime_ns == object_time
    assert not any("ps_model" in call for call in calls)
    library = _build.build_model(cpp, root, jobs=3, services="all")
    assert ctypes.CDLL(str(library)).answer() == 42
    assert any("-j3" in call and "ps_model" in call for call in calls)
    assert not any("ps_prepare" in call for call in calls)
    common = next((root / _build._CACHE).glob("common-*"))
    objects = list(common.glob("*.o"))
    assert len(objects) == 13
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
    second = _build.build_model(cpp.replace("+36", "+37"), root, jobs=3, services="all")
    assert second != library
    assert ctypes.CDLL(str(second)).answer() == 43
    assert cached == {p: p.stat().st_mtime_ns for p in cached}
    calls.clear()
    assert _build.build_model(cpp, root, jobs=1, services="all") == library
    assert not any("ps_model" in call for call in calls)
    # Explicit preparation is also incremental.
    _build.prepare_stan(root, jobs=3, services="all")
    assert cached == {p: p.stat().st_mtime_ns for p in cached}


@pytest.mark.parametrize("compiler_name", ["g++", "clang++"])
@pytest.mark.skipif(
    os.name == "nt", reason="POSIX compiler fixture; native Windows tests run in CI"
)
def test_pathfinder_diagnostic_overloads(tmp_path, compiler_name):
    """Compile and execute the real adapters with small structured-writer stand-ins."""
    compiler = shutil.which(compiler_name)
    if compiler is None:
        pytest.skip(f"{compiler_name} is unavailable")
    headers = {
        "stan/model/model_header.hpp": """
#pragma once
#include <cstddef>
namespace Eigen { struct VectorXd; }
namespace stan::model {
struct model_base {
  size_t num_params_r() { return 2; }
  template<class C> void transform_inits(C&, Eigen::VectorXd&, void*) {}
};
}
""",
        "stan/io/var_context.hpp": "#pragma once\nnamespace stan::io {struct var_context {};}",
        **{
            f"stan/callbacks/{name}.hpp": f"#pragma once\nnamespace stan::callbacks {{struct {name} {{}};}}"
            for name in ("interrupt", "logger", "writer")
        },
        "stan/callbacks/structured_writer.hpp": """
#pragma once
#include <string>
#include <vector>
#include <cstdint>
namespace Eigen {
struct VectorXd {
  std::vector<double> v;
  explicit VectorXd(size_t n) : v(n, 2.) {}
  size_t size() const { return v.size(); }
  const double* data() const { return v.data(); }
};
struct MatrixXd {
  size_t rows() const { return 2; }
  size_t cols() const { return 2; }
  double operator()(size_t i, size_t j) const { return 10*i+j; }
};
}
namespace stan::callbacks {
struct structured_writer {
  virtual ~structured_writer() = default;
  virtual void begin_record() {}
  virtual void begin_record(const std::string&) {}
  virtual void end_record() {}
  virtual void write(const std::string&, bool) {}
  virtual void write(const std::string&, int) {}
  virtual void write(const std::string&, uint32_t) {}
  virtual void write(const std::string&, uint64_t) {}
  virtual void write(const std::string&, long long) {}
  virtual void write(const std::string&, double) {}
  virtual void write(const std::string&, const std::string&) {}
  virtual void write(const std::string&, const Eigen::VectorXd&) {}
  virtual void write(const std::string&, const Eigen::MatrixXd&) {}
};
}
""",
        "stan/services/pathfinder/single.hpp": """
#pragma once
#include <stan/callbacks/structured_writer.hpp>
namespace stan::services::pathfinder {
template <class M, class C, class I, class L, class W, class D>
int pathfinder_lbfgs_single(M&, C&, unsigned, unsigned, double, int,
    double, double, double, double, double, double, int, int, int,
    bool save, int, I&, L&, W&, W&, D& diagnostics, bool) {
  if (!save) return 0;
  Eigen::VectorXd v(2);
  diagnostics.begin_record();
  diagnostics.begin_record("0");
  diagnostics.write("iter", 0L);
  diagnostics.write("unconstrained_parameters", v);
  diagnostics.write("grads", v);
  diagnostics.end_record();
  diagnostics.begin_record("1");
  diagnostics.write("iter", 1U);
  diagnostics.write("history_size", 5UL);
  diagnostics.write("lbfgs_success", true);
  diagnostics.write("pathfinder_success", true);
  diagnostics.write("pystan_elbo", -1.25);
  diagnostics.write("pystan_best_elbo", -2.0);
  diagnostics.write("pystan_fn_calls", 10UL);
  diagnostics.write("pystan_selected", true);
  diagnostics.write("logDetCholHk", 0.125);
  diagnostics.write("full", false);
  diagnostics.write("x_center", v);
  diagnostics.write("alpha", v);
  diagnostics.write("L_approx", Eigen::MatrixXd{});
  diagnostics.write("message", std::string("test"));
  diagnostics.end_record();
  diagnostics.end_record();
  return 0;
}
}
""",
        "stan/services/optimize/laplace_sample.hpp": """
#pragma once
#include <stan/callbacks/structured_writer.hpp>
namespace stan::services {
template <bool J, class M, class I, class L, class W>
int laplace_sample(M&, const Eigen::VectorXd& theta, int, bool, unsigned,
  int, I&, L&, W&, stan::callbacks::structured_writer& d) {
  d.begin_record();
  d.write("lp_mode", -1.25);
  d.write("gradient", theta);
  d.write("Hessian", Eigen::MatrixXd{});
  d.end_record();
  return 0;
}
}
""",
    }
    for name, content in headers.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    main = tmp_path / "main.cpp"
    main.write_text(
        """
#include "service_common.hpp"
#include <cmath>
#include <cassert>
#include <vector>
using Rows = std::vector<std::vector<double>>;
int append(void* arg, const double* values, size_t n) {
  static_cast<Rows*>(arg)->emplace_back(values, values+n);
  return 0;
}
int main() {
  ps::Model m; ps::Context ctx; ps::Interrupt i; ps::Logger l; ps::Writer w;
  Rows rows; ps_options o{};
  o.history = append; o.history_arg = &rows;
  assert(ps::pathfinder(m, ctx, o, i, l, w, w) == 0);
  assert(rows.size() == 2 && rows[0].size() == 14);
  assert(rows[0][0] == 0 && std::isnan(rows[0][1]) && rows[0][6] == 2);
  assert(rows[1][0] == 1 && rows[1][1] == 5 && rows[1][2] == 1 && rows[1][4] == 0.125);
  assert(rows[1][5] == 0 && std::isnan(rows[1][6]) && rows[1][10] == 2);
  rows.clear();
  Rows detail;
  size_t seen = 0;
  o.chain = 1; o.history_size = 1; o.trace_matrices = 1;
  o.trace = append; o.trace_arg = &detail; o.trace_seen = &seen;
  assert(ps::pathfinder(m, ctx, o, i, l, w, w) == 0);
  assert(rows.size() == 2 && seen == 2 && detail.size() == 2);
  assert(detail[1].size() == 21 && detail[1][2] == -1.25 && detail[1][3] == -2);
  assert(detail[1][5] == 1 && detail[1][7] == 2 && detail[1][13] == 0 && detail[1][16] == 11);
  o.trace = nullptr; o.trace_seen = nullptr;
  rows.clear();
  assert(ps::laplace(m, ctx, o, i, l, w) == 0);
  assert(rows.size() == 1 && rows[0] == std::vector<double>({-1.25,2,2,2,2,0,1,10,11}));
  o.history = nullptr;
  rows.clear();
  assert(ps::pathfinder(m, ctx, o, i, l, w, w) == 0);
  assert(ps::laplace(m, ctx, o, i, l, w) == 0);
  assert(rows.empty());
}
""",
        encoding="utf-8",
    )
    executable = tmp_path / "diagnostics"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-DPS_TEST_DIAGNOSTIC_ADAPTER_ONLY",
            "-I",
            str(tmp_path),
            "-I",
            str(_build._CPP),
            str(main),
            str(_build._CPP / "pathfinder.cpp"),
            str(_build._CPP / "laplace.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)


def test_job_budget_and_profiles(monkeypatch, tmp_path):
    monkeypatch.delenv("PYSTAN_BUILD_JOBS", raising=False)
    monkeypatch.setattr(_build, "_available_memory", lambda: 10 * 2**30)
    assert 1 <= _build._jobs("auto") <= 2
    assert _build._jobs(12) == 12
    monkeypatch.setenv("PYSTAN_BUILD_JOBS", "3")
    assert _build._jobs(None) == 3
    with pytest.raises(ValueError):
        _build._jobs(0)
    assert _build._build_settings("balanced", "portable", "second") == (
        "balanced",
        "portable",
        "second",
    )
    flags, _ = _build._model_flags(tmp_path, "unused", "balanced", "portable", "second")
    assert any("STAN_MODEL_FVAR_VAR" in flag for flag in flags)
    assert any(flag in {"-O2", "/O2"} for flag in flags)
    with pytest.raises(ValueError):
        _build._build_settings("fast", "portable", "first")


def test_lto_setting(monkeypatch):
    monkeypatch.setenv("PYSTAN_LTO", "1")
    assert _build._lto_setting() is True
    assert _build._lto_setting(False) is False
    monkeypatch.setenv("PYSTAN_LTO", "bad")
    with pytest.raises(ValueError, match="PYSTAN_LTO"):
        _build._lto_setting()
    with pytest.raises(ValueError, match="boolean"):
        _build._lto_setting("false")


@pytest.mark.parametrize("compiler_name", ["g++", "clang++"])
@pytest.mark.skipif(
    os.name == "nt", reason="POSIX C++ fixture; real Windows services are tested in CI"
)
def test_actual_service_stubs(tmp_path, compiler_name):
    compiler = shutil.which(compiler_name)
    if compiler is None:
        pytest.skip(f"{compiler_name} is unavailable")
    for name in ("abi.h", "service_common.hpp", "unavailable.hpp"):
        shutil.copyfile(_build._CPP / name, tmp_path / name)
    headers = {
        "stan/model/model_header.hpp": "#pragma once\nnamespace stan::model {struct model_base {};}",
        "stan/io/var_context.hpp": "#pragma once\nnamespace stan::io {struct var_context {};}",
        **{
            f"stan/callbacks/{name}.hpp": f"#pragma once\nnamespace stan::callbacks {{struct {name} {{}};}}"
            for name in ("interrupt", "logger", "writer")
        },
    }
    for name, content in headers.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    source = tmp_path / "test.cpp"
    source.write_text(
        r"""
#define PS_HAVE_NUTS 1
#include "unavailable.hpp"
int ps::nuts(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&) {
  return 7;
}
int main() {
  ps::Model m; ps::Context c; ps_options o{}; ps::Interrupt i; ps::Logger l; ps::Writer w;
  if (ps::nuts(m,c,o,i,l,w,w,w) != 7) return 1;
  try { ps::fixed(m,c,o,i,l,w,w,w); } catch (const std::runtime_error&) { return 0; }
  return 2;
}
""",
        encoding="utf-8",
    )
    program = tmp_path / "test-stubs"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(tmp_path), str(source), "-o", str(program)], check=True
    )
    subprocess.run([str(program)], check=True)


def test_service_default_and_cli_jobs(monkeypatch):
    from pystan import __main__ as cli

    monkeypatch.delenv("PYSTAN_SERVICES", raising=False)
    assert _build._service_mode() == "nuts"
    monkeypatch.setenv("PYSTAN_SERVICES", "all")
    assert _build._service_mode() == "all"
    assert _build._service_mode("lazy") == "lazy"
    calls = []
    monkeypatch.setattr(cli, "install_stan", lambda *a, **kw: calls.append(kw))
    for args, expected in (([], None), (["--jobs", "auto"], "auto"), (["--jobs", "3"], 3)):
        monkeypatch.setattr(sys, "argv", ["pystan", "install", *args])
        cli.main()
        assert calls[-1]["jobs"] == expected
    monkeypatch.setattr(sys, "argv", ["pystan", "install", "--jobs", "0"])
    with pytest.raises(SystemExit):
        cli.main()


@pytest.mark.parametrize("compiler_name", ["g++", "clang++"])
@pytest.mark.skipif(os.name == "nt", reason="POSIX compiler fixture")
def test_advi_diagnostic_cancellation(tmp_path, compiler_name):
    compiler = shutil.which(compiler_name)
    if compiler is None:
        pytest.skip(f"{compiler_name} is unavailable")
    header = tmp_path / "stan/callbacks/writer.hpp"
    header.parent.mkdir(parents=True)
    header.write_text(
        """
#pragma once
#include <string>
#include <vector>
namespace stan::callbacks {
struct writer {
  virtual ~writer() = default;
  virtual void operator()(const std::string&) {}
  virtual void operator()(const std::vector<std::string>&) {}
  virtual void operator()(const std::vector<double>&) {}
  virtual bool is_valid() const noexcept { return false; }
};
}
""",
        encoding="utf-8",
    )
    source = tmp_path / "main.cpp"
    source.write_text(
        """
#include "variational_history.hpp"
#include <cassert>
int cancelled(void* p) { return *static_cast<bool*>(p); }
int append(void* p, const double* values, size_t n) {
  assert(n == 3 && values[2] == -0.123456789012345);
  ++*static_cast<int*>(p);
  return 0;
}
int main() {
  bool stop = false;
  int rows = 0;
  ps_options o{};
  o.history = append; o.history_arg = &rows;
  for (int capture : {1, 0}) {
    if (!capture) o.history = nullptr;
    ps::VariationalHistory d(o, cancelled, &stop);
    d(std::string("iter,time_in_seconds,ELBO"));
    std::vector<double> row{10, 0.1, -0.123456789012345};
    d(row);
    assert(rows == 1);
    stop = true;
    try { d(row); assert(false); }
    catch (const std::runtime_error& e) {
      assert(std::string(e.what()) == "Sampling cancelled");
    }
    assert(rows == 1);
    stop = false;
  }
}
""",
        encoding="utf-8",
    )
    executable = tmp_path / "advi"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(tmp_path),
            "-I",
            str(_build._CPP),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)
