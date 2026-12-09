"""Stage public documentation and its linked source files for MkDocs.

Preserve repository-relative links and use a dedicated website homepage.
Only explicitly selected public content and static assets are staged.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "build" / "docs-source"


def stage_docs():
    """Recreate the dedicated documentation staging directory."""
    sources = [
        ROOT / name for name in ("docs-home.md", "API_COMPATIBILITY.md", "VALIDATION.md", "LICENSE")
    ]
    sources.extend(sorted((ROOT / "docs").glob("*.md")))
    sources.extend(
        [
            ROOT / "docs/assets/brand/pystan-mark.svg",
            ROOT / "docs/assets/stylesheets/pystan.css",
        ]
    )
    sources.extend(sorted((ROOT / "examples").glob("*.py")))
    sources.extend(sorted((ROOT / "examples" / "models").glob("*.stan")))
    sources.append(ROOT / "benchmarks" / "paired-windows-2026-12-08.md")
    # Check before deleting the previous stage. Do not silently omit a required file.
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    if DESTINATION.exists():
        shutil.rmtree(DESTINATION)
    for source in sources:
        relative = source.relative_to(ROOT)
        if relative == Path("docs-home.md"):
            relative = Path("README.md")  # Keep existing links to the site root.
        elif relative.parts[:2] == ("docs", "assets"):
            relative = Path(*relative.parts[1:])
        target = DESTINATION / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    print(f"Staged {len(sources)} public files in {DESTINATION}")


if __name__ == "__main__":
    stage_docs()
