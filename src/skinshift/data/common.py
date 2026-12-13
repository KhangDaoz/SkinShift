"""Shared label space, body-site groups and dataset discovery for both domains."""

from pathlib import Path

CLASSES: tuple[str, ...] = ("AK/SCC", "BCC", "BKL/SEK", "MEL", "NEV")
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}

SITE_GROUPS: tuple[str, ...] = ("head_neck", "trunk", "upper_limb", "lower_limb", "other")
MISSING_SITE = "missing"

SYMPTOMS: tuple[str, ...] = ("itch", "grew", "hurt", "changed", "bleed", "elevation")

DOMAINS = ("ham10000", "pad_ufes20")
SPLITS = {"ham10000": ("train", "val", "test"), "pad_ufes20": ("train", "calib", "test")}


def find_file(root: Path, name: str, must_contain: str | None = None) -> Path:
    """Find one file by name below root, e.g. a metadata CSV inside a Kaggle input mount."""
    matches = sorted(root.rglob(name))
    if must_contain is not None:
        matches = [p for p in matches if must_contain in p.read_text(errors="ignore")[:4096]]
    if not matches:
        raise FileNotFoundError(f"No {name} found below {root}.")
    return matches[0]


def index_images(root: Path, suffix: str) -> dict[str, Path]:
    """Map image stem to path. Duplicated folders (Kaggle HAM10000 copy) keep the first path."""
    index: dict[str, Path] = {}
    for path in sorted(root.rglob(f"*{suffix}")):
        index.setdefault(path.stem, path)
    return index


def sample_ids(frame) -> list[str]:
    """Identifier used in every feature and prediction file: `<domain>/<image_id>`."""
    return [f"{d}/{i}" for d, i in zip(frame["domain"], frame["image_id"], strict=True)]
