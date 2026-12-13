"""Read the outputs of train_* scripts and pick the best classifier per job."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.data.common import CLASSES
from skinshift.runtime import find_inputs

PROBA_COLUMNS = [f"p/{c}" for c in CLASSES]


def load_results(inputs: Sequence[Path], jobs: Sequence[str] | None = None) -> pd.DataFrame:
    """One row per (backbone, job, classifier) with its best.json and result directory."""
    rows = []
    for path in find_inputs(inputs, "best.json"):
        best = json.loads(path.read_text())
        if jobs is not None and best["job"] not in jobs:
            continue
        rows.append({**best, "dir": path.parent})
    if not rows:
        raise FileNotFoundError(f"No best.json for jobs {jobs} below {list(map(str, inputs))}.")
    table = pd.DataFrame(rows)
    dupes = table.duplicated(["backbone", "job", "classifier"])
    if dupes.any():
        raise ValueError(f"Duplicate results: {table[dupes][['backbone', 'job', 'classifier']]}")
    return table


def pick_best(table: pd.DataFrame) -> pd.DataFrame:
    """Classifier with the highest selection score for each (backbone, job)."""
    idx = table.groupby(["backbone", "job"])["selection_score"].idxmax()
    return table.loc[idx].reset_index(drop=True)


def predictions(result_dir: Path) -> pd.DataFrame:
    return pd.read_csv(Path(result_dir) / "predictions.csv", dtype={"group": str})


def proba(frame: pd.DataFrame) -> np.ndarray:
    return frame[PROBA_COLUMNS].to_numpy()


def align(frames: dict[str, pd.DataFrame], split: str, domain: str) -> dict[str, pd.DataFrame]:
    """Rows of one split and domain, in the same order for every model."""
    out = {}
    order = None
    for name, frame in frames.items():
        part = frame[(frame["split"] == split) & frame["id"].str.startswith(f"{domain}/")]
        part = part.sort_values("id").reset_index(drop=True)
        if order is None:
            order = part["id"].tolist()
        elif part["id"].tolist() != order:
            raise ValueError(f"{name}: rows differ from the other models on {domain} {split}.")
        out[name] = part
    return out
