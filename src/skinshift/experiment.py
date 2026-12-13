"""Steps shared by the experiment scripts: splits, smoke subsets, selection and refit."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from skinshift.data.splits import group_folds
from skinshift.evaluation.metrics import bootstrap_difference, bootstrap_metrics
from skinshift.models.selection import (
    build_model,
    candidate_from_row,
    evaluate_candidates,
    expand_grid,
    fit_model,
)

PARTS = {
    "ham_train": ("HAM10000", "train"),
    "ham_val": ("HAM10000", "val"),
    "ham_test": ("HAM10000", "test"),
    "pad_train": ("PAD-UFES-20", "train"),
    "pad_calib": ("PAD-UFES-20", "calib"),
    "pad_test": ("PAD-UFES-20", "test"),
}


def split_indices(samples: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row positions of every dataset part."""
    return {
        name: np.flatnonzero((samples["dataset"] == dataset) & (samples["split"] == split))
        for name, (dataset, split) in PARTS.items()
    }


def smoke_subset(samples: pd.DataFrame, rows_per_class: int, seed: int) -> np.ndarray:
    """Row positions of a tiny subset that still has every class in every part."""
    keep = (
        samples.reset_index(drop=True)
        .groupby(["dataset", "split", "label"], group_keys=False)
        .apply(lambda g: g.sample(min(len(g), rows_per_class), random_state=seed))
        .index
    )
    return np.sort(keep.to_numpy())


def with_smoke(config: dict, smoke: bool) -> dict:
    """Config with the values under "smoke" overriding the top level when --smoke is set."""
    if not smoke:
        return config
    merged = {**config, **config.get("smoke", {})}
    if "backbones" in config and isinstance(merged.get("backbones"), int):
        merged["backbones"] = config["backbones"][: merged["backbones"]]
    return merged


def select_and_fit(
    x: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    parts: dict[str, np.ndarray],
    domain: str,
    fields: tuple[str, ...],
    config: dict,
    pca_dims: list[int | None],
) -> tuple[pd.DataFrame, Pipeline]:
    """Pick a configuration on the training domain only, then refit it on that domain's train.

    domain "source": train on HAM10000 train, score on HAM10000 validation.
    domain "target": group k-fold cross-validation inside PAD-UFES-20 train.
    TabPFN, when enabled, is tried at the PCA size that suited the other classifiers best.
    """
    seed = config["seed"]
    if domain == "source":
        train = parts["ham_train"]
        splits = [(train, parts["ham_val"])]
    elif domain == "target":
        train = parts["pad_train"]
        folds = group_folds(y[train], groups[train], config["cv_folds"], seed)
        splits = [(train[a], train[b]) for a, b in folds]
    else:
        raise ValueError(f"Unknown domain: {domain!r}")

    candidates = expand_grid(config["classifiers"], pca_dims)
    table = evaluate_candidates(
        candidates, x, y, splits, fields, seed, config["n_jobs"], tabpfn=config.get("tabpfn")
    )
    if config.get("use_tabpfn"):
        best_dim = table.iloc[0]["pca_dim"]
        best_dim = None if pd.isna(best_dim) else int(best_dim)
        tabpfn = expand_grid({"tabpfn": [{}]}, [best_dim])
        extra = evaluate_candidates(
            tabpfn, x, y, splits, fields, seed, config["n_jobs"], tabpfn=config["tabpfn"]
        )
        table = pd.concat([table, extra]).sort_values("balanced_accuracy", ascending=False)
    best = candidate_from_row(table.iloc[0])
    model = build_model(best, x.columns, fields, seed, tabpfn=config.get("tabpfn"))
    fit_model(model, x.iloc[train], y[train])
    return table.reset_index(drop=True), model


def selection_summary(table: pd.DataFrame) -> dict:
    """The selected configuration and the best score reached by each classifier."""
    best = table.iloc[0]
    pca_dim = best["pca_dim"]
    return {
        "classifier": best["classifier"],
        "params": best["params"],
        "pca_dim": None if pca_dim is None or pd.isna(pca_dim) else int(pca_dim),
        "balanced_accuracy": float(best["balanced_accuracy"]),
        "balanced_accuracy_std": float(best["balanced_accuracy_std"]),
        "best_per_classifier": table.groupby("classifier")["balanced_accuracy"]
        .max()
        .round(4)
        .to_dict(),
    }


def test_report(
    y: np.ndarray,
    groups: np.ndarray,
    predictions: dict[str, np.ndarray],
    differences: list[tuple[str, str]],
    n_boot: int,
    seed: int,
) -> dict:
    """Bootstrap metrics for each named prediction and paired differences a - b."""
    report = {
        "n_images": int(len(y)),
        "n_groups": int(len(np.unique(groups))),
        "models": {
            name: bootstrap_metrics(y, pred, groups, n_boot, seed)
            for name, pred in predictions.items()
        },
        "differences": {},
    }
    for a, b in differences:
        report["differences"][f"{a} - {b}"] = bootstrap_difference(
            y, predictions[a], predictions[b], groups, n_boot, seed
        )
    return report


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, default=float) + "\n")
