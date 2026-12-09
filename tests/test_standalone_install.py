"""Offline installer tests with miniature, independently downloaded source tags."""

import hashlib
import io
import json
import tarfile

import pytest

from pystan import _build, _windows_build


def _version(prefix, version, suffix=""):
    return "\n".join(
        f"#define {prefix}_{field}{suffix} {value}"
        for field, value in zip(("MAJOR", "MINOR", "PATCH"), version.split("."), strict=True)
    )


def _archives():
    return {
        "stan": {
            "src/stan/version.hpp": _version("STAN", _build.STAN_VERSION),
            "src/stan/model/model_header.hpp": "",
        },
        "math": {
            "stan/math/version.hpp": _version("STAN_MATH", _build.MATH_VERSION),
            "stan/math.hpp": "",
            "make/compiler_flags": "",
            "make/libraries": "",
            "lib/boost_1.87.0/boost/version.hpp": "",
            "lib/eigen_5.0.1/Eigen/Core": "",
            "lib/tbb_2020.3/include/tbb/tbb.h": "",
            "lib/sundials_6.1.1/include/sundials/sundials_types.h": "",
        },
        "rapidjson": {
            "include/rapidjson/rapidjson.h": _version("RAPIDJSON", "1.1.0", "_VERSION"),
            "include/rapidjson/document.h": "",
        },
    }


def _mock_archives(monkeypatch, *, archives=None, fail=None):
    archives = _archives() if archives is None else archives
    calls = []
    urls = {
        f"https://github.com/{repo}/archive/refs/tags/v{version}.tar.gz": (
            name,
            f"{prefix}-{version}",
        )
        for name, repo, prefix, version in _build._SOURCE_ARCHIVES
    }

    def download(url, target):
        calls.append(url)
        name, prefix = urls[url]
        if name == fail:
            raise OSError("network failure")
        with tarfile.open(target, "w:gz") as tar:
            for path, text in archives[name].items():
                data = text.encode()
                member = tarfile.TarInfo(f"{prefix}/{path}")
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
        return hashlib.sha256(target.read_bytes()).hexdigest()

    monkeypatch.setattr(_build, "_download", download)
    return calls


def test_install_direct_and_reuse(tmp_path, monkeypatch):
    calls = _mock_archives(monkeypatch)
    root = tmp_path / "direct"
    assert _build.install_stan(root, prepare=False) == root
    assert len(calls) == 3
    assert all("/cmdstan/" not in url for url in calls)
    assert not (root / "makefile").exists()
    manifest = json.loads((root / "source-manifest.json").read_text())
    assert set(manifest) == {"stan", "math", "rapidjson"}
    assert all(len(value["archive_sha256"]) == 64 for value in manifest.values())
    paths = _windows_build.dependency_paths(root)
    assert paths[0] == root / "stan/src"
    assert paths[1] == root / "math"
    assert paths[5] == root / "rapidjson/include"
    assert _build.install_stan(root, prepare=False) == root
    assert len(calls) == 3
    assert not list(tmp_path.rglob("*.tar.gz"))


def test_failed_download_leaves_no_source_tree(tmp_path, monkeypatch):
    _mock_archives(monkeypatch, fail="math")
    root = tmp_path / "direct"
    with pytest.raises(_build.BuildError, match="Cannot install stan-dev/math"):
        _build.install_stan(root, prepare=False)
    assert not root.exists()
    _mock_archives(monkeypatch)
    assert _build.install_stan(root, prepare=False) == root


def test_wrong_version_rejected(tmp_path, monkeypatch):
    archives = _archives()
    archives["math"]["stan/math/version.hpp"] = _version("STAN_MATH", "5.3.0")
    _mock_archives(monkeypatch, archives=archives)
    root = tmp_path / "direct"
    with pytest.raises(_build.BuildError, match="Version mismatch"):
        _build.install_stan(root, prepare=False)
    assert not root.exists()


def test_old_tree_not_overwritten(tmp_path, monkeypatch):
    calls = _mock_archives(monkeypatch)
    root = tmp_path / "old"
    root.mkdir()
    (root / "makefile").write_text("CMDSTAN_VERSION := 2.40.0")
    with pytest.raises(_build.BuildError, match="Old CmdStan-based trees are not reused"):
        _build.install_stan(root, prepare=False)
    assert calls == []
    assert (root / "makefile").read_text() == "CMDSTAN_VERSION := 2.40.0"


@pytest.mark.parametrize("valid", [True, False])
def test_stanc_download_verified_before_install(tmp_path, monkeypatch, valid):
    target = tmp_path / "bin" / f"stanc{_build._EXE}"
    asset, checksum = _build._stanc_asset("Linux", "x86_64")
    monkeypatch.setattr(_build, "_stanc_asset", lambda: (asset, checksum))
    calls = []

    def download(url, path):
        calls.append(url)
        path.write_bytes(b"mock translator")
        return checksum if valid else "0" * 64

    def check(root):
        assert root == tmp_path
        assert target.is_file()
        return target

    monkeypatch.setattr(_build, "_download", download)
    monkeypatch.setattr(_build, "_check_stanc", check)
    if valid:
        assert _build._ensure_stanc(tmp_path, 2) == target
        assert _build._ensure_stanc(tmp_path, 2) == target
    else:
        with pytest.raises(_build.BuildError, match="SHA-256 mismatch"):
            _build._ensure_stanc(tmp_path, 2)
        assert not target.exists()
    assert calls == [
        f"https://github.com/stan-dev/stanc3/releases/download/v{_build.STAN_VERSION}/{asset}"
    ]


def test_stanc_platform_assets():
    assert _build._stanc_asset("Windows", "AMD64")[0] == "windows-stanc"
    assert _build._stanc_asset("Linux", "aarch64")[0] == "linux-arm64-stanc"
    assert _build._stanc_asset("Darwin", "arm64")[0] == "mac-arm64-stanc"
    with pytest.raises(_build.BuildError, match="No pinned stanc3"):
        _build._stanc_asset("Windows", "arm64")


def test_download_records_actual_sha256(tmp_path, monkeypatch):
    contents = b"test bytes" * 200000
    monkeypatch.setattr(_build.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(contents))
    target = tmp_path / "download"
    assert (
        _build._download("https://example.invalid/mock", target)
        == hashlib.sha256(contents).hexdigest()
    )
    assert target.read_bytes() == contents
