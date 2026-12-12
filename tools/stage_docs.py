"""Stage public documentation and its linked source files for MkDocs.

Preserve repository-relative links and use a dedicated website homepage.
Only explicitly selected public content and static assets are staged.
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "build" / "docs-source"


def stage_docs(example_output=None):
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
    sources.extend(sorted((ROOT / "examples" / "notebooks").glob("*.ipynb")))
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
    if __package__:
        from .docs_provenance import write_provenance
        from .generate_reference import generate
    else:
        from docs_provenance import write_provenance
        from generate_reference import generate

    (DESTINATION / "docs" / "api-index.md").write_text(generate(ROOT), encoding="utf-8")
    lines = [
        "# Rendered tutorial results",
        "",
        "Numerical outputs are produced by real native example runs, not by the HTML builder.",
        "",
    ]
    if example_output is None:
        lines.append(
            "No executed outputs were supplied for this site build. Run the Documentation workflow with **include example outputs** enabled to generate them."
        )
    else:
        root = Path(example_output).resolve(strict=True)
        for name in ("normal", "eight-schools", "regression"):
            folder = root / name
            files = sorted(
                f
                for f in folder.iterdir()
                if f.is_file() and not f.is_symlink() and f.suffix in {".png", ".csv", ".txt"}
            )
            if not files:
                raise ValueError(f"Missing actual tutorial outputs: {name}")
            target = DESTINATION / "example-output" / name
            target.mkdir(parents=True, exist_ok=True)
            lines.extend([f"## {name}", ""])
            for source in files:
                shutil.copyfile(source, target / source.name)
                path = f"../example-output/{name}/{source.name}"
                lines.extend(
                    [
                        f"![{source.stem}]({path})"
                        if source.suffix == ".png"
                        else f"[{source.name}]({path})",
                        "",
                    ]
                )
    (DESTINATION / "docs" / "example-results.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    write_provenance(ROOT, DESTINATION)
    print(f"Staged {len(sources)} public files in {DESTINATION}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example-output", type=Path)
    stage_docs(parser.parse_args().example_output)
