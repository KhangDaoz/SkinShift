"""Read best.json and predictions.csv written by the training scripts."""

from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.data.common import CLASSES
from skinshift.runtime import read_json

PROBA_COLUMNS = [f"p_{c}" for c in CLASSES]


def model_dirs(inputs: list[Path], relative: str) -> list[Path]:
    """Every `<input>/<relative>/<clf>/` directory that has a best.json."""
    found = []
    for directory in inputs:
        base = Path(directory) / relative
        if base.is_dir():
            found.extend(sorted(p.parent for p in base.glob("*/best.json")))
    return found


def load_best(model_dir: Path) -> dict:
    return read_json(Path(model_dir) / "best.json")


def load_predictions(path: Path) -> pd.DataFrame:
    """predictions.csv of a model directory, or a predictions file given directly."""
    path = Path(path)
    file = path if path.suffix == ".csv" else path / "predictions.csv"
    return pd.read_csv(file, dtype={"group": str})


def choose(model_dirs_: list[Path]) -> Path:
    """The classifier with the best selection score (validation or CV on the train domain)."""
    if not model_dirs_:
        raise FileNotFoundError("No finished classifier directories to choose from")
    return max(model_dirs_, key=lambda d: load_best(d)["score"])


def part(predictions: pd.DataFrame, domain: str, split: str) -> pd.DataFrame:
    rows = predictions[(predictions["domain"] == domain) & (predictions["split"] == split)]
    if rows.empty:
        raise ValueError(f"No predictions for {domain}/{split}; was --evaluate-test given?")
    return rows.reset_index(drop=True)


def proba(rows: pd.DataFrame) -> np.ndarray:
    return rows[PROBA_COLUMNS].to_numpy()
