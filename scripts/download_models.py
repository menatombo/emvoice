"""Download local audio/data files used by emvoice and librosa.

Stores files under models/ as audio (.ogg) and filter tables (.npz).
Does not download Hugging Face weights, safetensors, or pickle files.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
LIBROSA_DIR = MODELS_DIR / "librosa"
RESAMPY_DIR = MODELS_DIR / "resampy"

# Must be set before importing librosa.
os.environ["LIBROSA_DATA_DIR"] = str(LIBROSA_DIR)
LIBROSA_DIR.mkdir(parents=True, exist_ok=True)
RESAMPY_DIR.mkdir(parents=True, exist_ok=True)

import json as _json  # noqa: E402
from pkg_resources import resource_filename  # noqa: E402
import pooch  # noqa: E402


def copy_resampy_filters() -> list[str]:
    """Copy kaiser filter tables that librosa uses for resampling."""
    import resampy

    src_dir = Path(resampy.__file__).resolve().parent / "data"
    copied = []
    for name in ("kaiser_best.npz", "kaiser_fast.npz"):
        src = src_dir / name
        dst = RESAMPY_DIR / name
        if src.is_file():
            shutil.copy2(src, dst)
            copied.append(dst.relative_to(ROOT).as_posix())
    return copied


def download_librosa_examples() -> dict[str, str]:
    """Fetch standard (non-HQ) librosa example recordings into models/librosa."""
    registry_path = resource_filename("librosa.util", str(Path("example_data") / "registry.txt"))
    index_path = resource_filename("librosa.util", str(Path("example_data") / "index.json"))
    trackmap = _json.loads(Path(index_path).read_text(encoding="utf-8"))

    puppy = pooch.create(
        str(LIBROSA_DIR),
        base_url="https://librosa.org/data/audio/",
        registry=None,
    )
    puppy.load_registry(registry_path)

    for fname in list(puppy.registry):
        if fname.endswith(".ogg") and ".hq." not in fname:
            path = Path(puppy.fetch(fname))
            print(f"downloaded {path.name}")

    local_files = {path.name: path.name for path in LIBROSA_DIR.glob("*.ogg")}

    def _norm(name: str) -> str:
        return name.replace("'", "").replace("’", "")

    normalized = {_norm(name): name for name in local_files}

    mapping = {}
    for key, meta in trackmap.items():
        filename = meta["path"] + ".ogg"
        if filename in local_files:
            mapping[key] = filename
        elif _norm(filename) in normalized:
            mapping[key] = normalized[_norm(filename)]
        else:
            print(f"skip missing example {key}: {filename}")
    return mapping


def write_index(examples: dict[str, str], resampy_files: list[str]) -> Path:
    index = {
        "librosa_data_dir": "models/librosa",
        "resampy_data_dir": "models/resampy",
        "examples": examples,
        "resampy_filters": resampy_files,
        "notes": (
            "Local audio examples and resampling filter tables. "
            "No Hugging Face, safetensors, or pickle files."
        ),
    }
    index_path = MODELS_DIR / "index.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index_path


def main() -> None:
    print(f"LIBROSA_DATA_DIR={LIBROSA_DIR}")
    examples = download_librosa_examples()
    resampy_files = copy_resampy_filters()
    index_path = write_index(examples, resampy_files)
    print(f"wrote {index_path}")
    print("done")


if __name__ == "__main__":
    main()
