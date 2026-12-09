"""Expose staged source metadata in the Material footer on every page."""

import json
import sys
from pathlib import Path

# MkDocs loads hooks directly from their file path, not as package modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from docs_provenance import render_footer
finally:
    sys.path.pop(0)


def on_config(config, **kwargs):
    metadata = Path(config.docs_dir) / "build-info.json"
    if not metadata.is_file():
        raise RuntimeError("Run python tools/stage_docs.py before building documentation")
    info = json.loads(metadata.read_text(encoding="utf-8"))
    config.copyright = render_footer(info)
    return config
