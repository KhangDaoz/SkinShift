"""Read the split files written by scripts/prepare_splits.py."""

from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.runtime import find_input

SPLIT_FILES = {"ham10000": "splits/ham10000.csv", "pad_ufes20": "splits/pad_ufes20.csv"}


def load_splits(inputs: list[Path]) -> pd.DataFrame:
    """Both domains in one frame, indexed by sample id."""
    frames = [
        pd.read_csv(find_input(inputs, rel), dtype={"group": str, "image_id": str})
        for rel in SPLIT_FILES.values()
    ]
    return pd.concat(frames, ignore_index=True).set_index("id", drop=False)


def split_files(inputs: list[Path]) -> list[Path]:
    return [find_input(inputs, rel) for rel in SPLIT_FILES.values()]


def load_features(inputs: list[Path], backbone: str, ids: pd.Index) -> np.ndarray:
    """Feature matrix of `backbone` with rows in the order of `ids`."""
    with np.load(find_input(inputs, f"features/{backbone}.npz")) as npz:
        order = pd.Series(np.arange(len(npz["ids"])), index=npz["ids"])
        missing = ids.difference(order.index)
        if len(missing):
            raise KeyError(f"{len(missing)} ids have no {backbone} features, e.g. {missing[0]}")
        return npz["X"][order[ids].to_numpy()]
