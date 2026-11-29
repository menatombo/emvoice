"""Project paths and local data directories."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
LIBROSA_DATA_DIR = MODELS_DIR / "librosa"
RESAMPY_DATA_DIR = MODELS_DIR / "resampy"
INDEX_PATH = MODELS_DIR / "index.json"

os.environ.setdefault("LIBROSA_DATA_DIR", str(LIBROSA_DATA_DIR))


def load_example_index() -> dict[str, str]:
    """Return example name -> filename mapping from models/index.json."""
    if not INDEX_PATH.is_file():
        return {}
    data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    examples = data.get("examples", {})
    return {str(k): str(v) for k, v in examples.items()}


def example_path(name: str) -> Path | None:
    mapping = load_example_index()
    filename = mapping.get(name)
    if not filename:
        return None
    path = LIBROSA_DATA_DIR / filename
    return path if path.is_file() else None
