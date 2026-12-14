"""Shared prediction alignment, paired bootstrap and logistic regression selection."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from skinshift.data.common import CLASSES
from skinshift.data.loading import load_features
from skinshift.evaluation.metrics import group_bootstrap_weights
from skinshift.evaluation.results import load_predictions
from skinshift.models.search import feature_pipeline, model_inputs
from skinshift.runtime import Run, find_input


def read_aligned(inputs: list[Path], path: str, frame: pd.DataFrame) -> pd.DataFrame:
    rows = load_predictions(find_input(inputs, path)).set_index("id")
    if not rows.index.is_unique:
        raise ValueError(f"Duplicate IDs in {path}")
    rows = rows.loc[frame.index]
    if not (rows.y_true.equals(frame.label) and rows.group.equals(frame.group)):
        raise ValueError(f"Misaligned labels or groups in {path}")
    return rows


def weights(frame: pd.DataFrame, cfg: dict, seed: int | np.random.SeedSequence) -> np.ndarray:
    return np.vstack(
        [
            np.ones(len(frame)),
            *group_bootstrap_weights(frame.group.to_numpy(), cfg["n_bootstrap"], seed),
        ]
    )


def rate(weights: np.ndarray, mask: np.ndarray, hit: np.ndarray) -> np.ndarray:
    denom = weights @ mask.astype(float)
    return np.divide(
        weights @ (mask & hit).astype(float),
        denom,
        out=np.full(len(weights), np.nan),
        where=denom > 0,
    )


def ba(weights: np.ndarray, frame: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    y = frame.label.to_numpy()
    return np.nanmean([rate(weights, y == i, y == pred) for i in range(len(CLASSES))], axis=0)


def ci(values: np.ndarray) -> dict:
    draws = values[1:]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return dict(value=values[0], ci_low=lo, ci_high=hi, n_boot=np.isfinite(draws).sum())


def contrast(first: dict, second: dict, key: tuple[str, str, str]) -> dict:
    delta = {b: first[b] - second[b] for b in first}
    return {
        "backbones": {
            b: {key[0]: ci(first[b]), key[1]: ci(second[b]), key[2]: ci(delta[b])} for b in first
        },
        "pairs": {f"{a} - {b}": ci(delta[a] - delta[b]) for a, b in combinations(first, 2)},
    }


def load_inputs(inputs: list[Path], frame: pd.DataFrame, b: str) -> tuple[pd.DataFrame, int]:
    image = load_features(inputs, b, frame.index)
    return model_inputs(frame, image), image.shape[1]


def matrices(
    features: tuple[pd.DataFrame, int],
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    dim: int,
    seed: int,
    fields: str | None = "common",
) -> tuple[np.ndarray, np.ndarray]:
    x, width = features
    pipe = feature_pipeline(dim, width, fields, seed)
    return (
        pipe.fit_transform(x.loc[train.index]).astype(np.float32),
        pipe.transform(x.loc[evaluation.index]).astype(np.float32),
    )


def fit_lr(cfg: dict, c: float, x: np.ndarray, train: pd.DataFrame) -> LogisticRegression:
    return LogisticRegression(
        C=c, class_weight="balanced", max_iter=cfg["max_iter"], random_state=cfg["seed"]
    ).fit(x, train.label)


def select_lr(
    run: Run,
    frame: pd.DataFrame,
    train: pd.DataFrame,
    val: pd.DataFrame,
    fields: str | None = "common",
) -> dict:
    cfg = run.config
    scores = []
    for b in cfg["backbones"]:
        features = load_inputs(run.args.inputs, frame, b)
        for dim in cfg["pca_dims"]:
            x, z = matrices(features, train, val, dim, run.seed, fields)
            for c in cfg["C"]:
                pred = fit_lr(cfg, c, x, train).predict(z)
                scores.append(
                    dict(backbone=b, pca_dim=dim, C=c, ba=balanced_accuracy_score(val.label, pred))
                )
    means = pd.DataFrame(scores).groupby(["pca_dim", "C"]).ba.mean()
    dim, c = means.idxmax()
    run.log.info("HAM validation selection PCA=%s C=%s mean BA=%.5f", dim, c, means.max())
    return dict(pca_dim=dim, C=c, mean_ba=means.max(), scores=scores)
