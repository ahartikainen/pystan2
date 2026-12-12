"""Collect documentation source provenance without importing PyStan."""

import json
import os
import re
import subprocess
import tomllib
from datetime import UTC, datetime
from html import escape
from pathlib import Path

REPOSITORY = "ahartikainen/pystan2"


def _git(root, *args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collect(root, *, env=None):
    """Use Git HEAD, not the configured publishing branch or a moving ref."""
    root = Path(root).resolve()
    env = os.environ if env is None else env
    ci = env.get("GITHUB_ACTIONS") == "true"
    top = _git(root, "rev-parse", "--show-toplevel")
    checkout = top is not None and Path(top).resolve() == root
    commit = _git(root, "rev-parse", "HEAD") if checkout else None
    if commit is not None and not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise ValueError("Invalid Git commit ID")
    if ci and (commit is None or env.get("GITHUB_SHA") != commit):
        raise RuntimeError("Documentation checkout does not match GITHUB_SHA")
    ref = env.get("GITHUB_REF") if ci else None
    if not ref and commit:
        ref = _git(root, "symbolic-ref", "--quiet", "HEAD") or "detached HEAD"
    status = _git(root, "status", "--porcelain", "--untracked-files=normal") if commit else None
    dirty = bool(status) if status is not None else None
    repository = env.get("GITHUB_REPOSITORY", REPOSITORY) if ci else REPOSITORY
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid GitHub repository name")
    base = f"https://github.com/{repository}"
    run = env.get("GITHUB_RUN_ID", "") if ci else ""
    attempt = env.get("GITHUB_RUN_ATTEMPT", "") if ci else ""
    run_url = f"{base}/actions/runs/{run}" if run.isdecimal() else None
    if run_url and attempt.isdecimal():
        run_url += f"/attempts/{attempt}"
    with (root / "pyproject.toml").open("rb") as file:
        version = tomllib.load(file)["project"]["version"]
    return {
        "version": version,
        "commit": commit,
        "ref": ref,
        "dirty": dirty,
        "staged_at_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "commit_url": f"{base}/commit/{commit}" if commit else None,
        "workflow_url": run_url,
        "event": env.get("GITHUB_EVENT_NAME") if ci else None,
    }


def _code(value):
    return f"<code>{escape(str(value))}</code>" if value is not None else "Unknown"


def _tree_status(info):
    if info["dirty"] is None:
        return "Unknown"
    return "Modified (not an exact committed tree)" if info["dirty"] else "Clean"


def render_page(info):
    """Render safe HTML inline values in the generated Markdown page."""
    commit = _code(info["commit"])
    if info["commit_url"]:
        commit = f'<a href="{escape(info["commit_url"], quote=True)}">{commit}</a>'
    lines = [
        "# Build information",
        "",
        "This metadata identifies the checkout used to stage the documentation.",
        "It does not assert that native inference tests or example runs passed.",
        "",
        f"- Package version: {_code(info['version'])}",
        f"- Source commit: {commit}",
        f"- Source ref: {_code(info['ref'])}",
        f"- Working tree: {escape(_tree_status(info))}",
        f"- Documentation staged (UTC): {_code(info['staged_at_utc'])}",
        f"- GitHub Actions event: {_code(info['event'])}",
    ]
    if info["workflow_url"]:
        lines.append(f"- [Exact GitHub Actions run]({info['workflow_url']})")
    if info["event"] == "pull_request":
        lines.append("\nThis preview identifies the actual checked-out PR merge commit.")
    if info["workflow_url"] is None:
        lines.append("\nLocal commits may not have been published to GitHub.")
    return "\n".join(lines) + "\n"


def render_footer(info):
    commit = info["commit"]
    label = escape(commit[:12]) if commit else "unknown"
    if info["commit_url"]:
        label = f'<a href="{escape(info["commit_url"], quote=True)}" title="{escape(commit)}">{label}</a>'
    ref = info["ref"] or "unknown ref"
    ref = ref.removeprefix("refs/heads/").removeprefix("refs/tags/")
    suffix = " · modified working tree" if info["dirty"] else ""
    return f"Docs source: {escape(ref)} · {label}{suffix} · Staged {escape(info['staged_at_utc'])}"


def write_provenance(root, destination):
    info = collect(root)
    (destination / "build-info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "docs" / "build-info.md").write_text(render_page(info), encoding="utf-8")
