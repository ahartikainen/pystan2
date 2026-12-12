"""Portable source snapshots and translation cache tests without Stan installed."""

import json
import shutil
import zipfile

import pytest

from pystan import _build
from pystan._bundle import _snapshot, read_bundle, write_bundle
from pystan.compatibility import StanModel


def test_portable_bundle(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    (src / "stanfn.stan").write_text('#include "nested.stan"\n', encoding="utf-8")
    (src / "nested.stan").write_text("real f(real x) { return x; }\n", encoding="utf-8")
    (src / "helper.hpp").write_text("#pragma once\n", encoding="utf-8")
    (src / "external.hpp").write_text('#include "helper.hpp"\n#include <cmath>\n', encoding="utf-8")
    source = "// #include missing.stan\nfunctions {\n#include stanfn.stan\n}\n"
    files, header = _snapshot(source, [src], user_header=src / "external.hpp")
    assert len(files) == 6
    assert b"stan_00000_stanfn.stan" in files["model.stan"]
    assert b"<cmath>" in files[header]
    path = write_bundle(tmp_path / "model.zip", files, header, ["--O0"], "saved")
    shutil.rmtree(src)
    info, restored = read_bundle(path)
    assert restored == files
    assert info["user_header"] == header
    assert info["stanc_options"] == ["--O0"]
    assert info["model_name"] == "saved"
    with zipfile.ZipFile(path) as archive:
        members = {n: archive.read(n) for n in archive.namelist()}
    members["sources/model.stan"] += b"\n// tampered\n"
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="checksum"):
        read_bundle(bad)
    info["stan_version"] = "0.0.0"
    members["manifest.json"] = json.dumps(info).encode()
    with zipfile.ZipFile(bad, "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="different Stan"):
        read_bundle(bad)


def test_translation_cache_and_load(tmp_path, monkeypatch):
    root = tmp_path / "stan"
    root.mkdir()
    (root / _build._CACHE).mkdir()
    translator = root / "stanc"
    translator.write_bytes(b"mock translator binary")
    calls = []
    monkeypatch.setattr(_build, "_source_check", lambda p: p)
    monkeypatch.setattr(_build, "_ensure_stanc", lambda p, jobs: translator)

    def translate(cmd, cwd):
        calls.append(cmd)
        (cwd / "model.hpp").write_text("// mock generated model", encoding="utf-8")
        return ""

    monkeypatch.setattr(_build, "_run", translate)
    monkeypatch.setattr(_build, "build_model", lambda cpp, root, **kw: root / "model.so")
    monkeypatch.setattr(_build, "load_library", lambda path, root: None)
    source = tmp_path / "model.stan"
    inc = tmp_path / "body.stan"
    inc.write_text("parameters { real x; }", encoding="utf-8")
    source.write_text('#include "body.stan"\nmodel { x ~ normal(0, 1); }', encoding="utf-8")
    model = StanModel(
        file=source, stan_home=root, build_profile="balanced", services="lazy", lto=True
    )
    bundle = model.save(tmp_path / "saved.zip")
    source.unlink()
    inc.unlink()
    restored = StanModel.load(bundle, stan_home=root)
    assert restored.model_code == model.model_code
    assert restored.get_cppcode() == model.get_cppcode()
    assert restored._build_profile == "balanced"
    assert restored._services == "lazy"
    assert restored._lto is True
    assert len(calls) == 1
    assert "--name=pystan_model" in calls[0]
    assert model.build_info["translation"]["translation_cache_hit"] is False
    assert restored.build_info["translation"]["translation_cache_hit"] is True
    # A different installation has no translation cache, but still has all sources.
    second_root = tmp_path / "second"
    second_root.mkdir()
    (second_root / _build._CACHE).mkdir()
    second = StanModel.load(bundle, stan_home=second_root)
    assert second.model_code == model.model_code
    assert len(calls) == 2
