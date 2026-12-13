"""Load the split files written by prepare_splits.py."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from skinshift.runtime import find_input


def load_splits(inputs: Sequence[Path]) -> dict[str, pd.DataFrame]:
    """Split tables of both domains, keyed by domain name."""
    frames = {}
    for domain in ("ham10000", "pad_ufes20"):
        path = find_input(inputs, f"splits/{domain}.csv")
        frames[domain] = pd.read_csv(path, dtype={"group": str, "image_id": str})
    return frames


def split_files(inputs: Sequence[Path]) -> list[Path]:
    return [find_input(inputs, f"splits/{d}.csv") for d in ("ham10000", "pad_ufes20")]
