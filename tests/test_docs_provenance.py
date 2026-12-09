"""Documentation provenance is based on the checked-out revision."""

import json
import shutil
import subprocess

import pytest

from tools.docs_provenance import collect, render_footer, render_page


def test_provenance_local_and_ci(tmp_path):
    if not shutil.which("git"):
        pytest.skip("git required")
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nversion = "2.2026.12.5"\n')
    subprocess.run(["git", "init", "-b", "update/restucture2", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "pyproject.toml"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-m",
            "test",
        ],
        check=True,
    )
    info = collect(root, env={})
    assert info["ref"] == "refs/heads/update/restucture2"
    assert not info["dirty"]
    assert len(info["commit"]) == 40
    env = {
        "GITHUB_ACTIONS": "true",
        "GITHUB_SHA": info["commit"],
        "GITHUB_REF": info["ref"],
        "GITHUB_REPOSITORY": "ahartikainen/pystan2",
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
    }
    ci = collect(root, env=env)
    assert ci["commit"] in render_page(ci)
    assert ci["commit"] in render_footer(ci)
    assert "runs/123/attempts/2" in render_page(ci)
    with pytest.raises(RuntimeError, match="GITHUB_SHA"):
        collect(root, env={**env, "GITHUB_SHA": "0" * 40})
    (root / "pyproject.toml").write_text('[project]\nversion = "2.2026.12.6"\n')
    assert collect(root, env={})["dirty"]


def test_source_archive_has_unknown_revision(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "2.2026.12.5"\n')
    info = collect(tmp_path, env={})
    assert info["commit"] is None
    assert info["dirty"] is None
    assert "Unknown" in render_page(info)
    assert json.loads(json.dumps(info)) == info
