"""Per-split feature pipelines, random search and learning curves (ADR 0004)."""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from skinshift.data.splits import group_subsample
from skinshift.features.clinical import RAW_COLUMNS, ClinicalEncoder
from skinshift.models.classifiers import (
    GPU_CLASSIFIERS,
    fit_classifier,
    make_classifier,
    predict_labels,
)


def model_inputs(frame: pd.DataFrame, image: np.ndarray | None) -> pd.DataFrame:
    """Pipeline input: image feature columns `img_*` and the raw clinical columns."""
    parts = []
    if image is not None:
        parts.append(
            pd.DataFrame(
                image, index=frame.index, columns=[f"img_{i}" for i in range(image.shape[1])]
            )
        )
    parts.append(frame[[c for c in RAW_COLUMNS if c in frame.columns]])
    return pd.concat(parts, axis=1)


def feature_pipeline(
    pca_dim: int | None, image_dim: int | None, fields: str | None, seed: int
) -> Pipeline:
    """PCA on image columns and/or the clinical encoder, then standard scaling."""
    blocks = []
    if image_dim:
        blocks.append(
            (
                "image",
                PCA(n_components=pca_dim, svd_solver="full", random_state=seed),
                [f"img_{i}" for i in range(image_dim)],
            )
        )
    if fields:
        blocks.append(("clinical", ClinicalEncoder(fields), RAW_COLUMNS_FOR[fields]))
    if not blocks:
        raise ValueError("A setting needs image features, clinical fields or both.")
    return Pipeline(
        [
            ("features", ColumnTransformer(blocks, remainder="drop")),
            ("scale", StandardScaler()),
        ]
    )


RAW_COLUMNS_FOR = {"common": ["age", "location"], "pad": RAW_COLUMNS}


@dataclass
class Setting:
    """What one model learns from: domain, image features and clinical field set."""

    name: str
    train_domain: str
    use_image: bool
    fields: str | None


@dataclass
class Split:
    """One selection split: fit rows and evaluation rows (positions in the train frame)."""

    fit_idx: np.ndarray
    eval_idx: np.ndarray
    cache: dict = field(default_factory=dict)


def effective_dim(pca_dim: int, n_rows: int, image_dim: int) -> int:
    return int(min(pca_dim, n_rows - 1, image_dim))


class SearchData:
    """Inputs and labels of the selection data, with fitted feature pipelines cached per split."""

    def __init__(
        self,
        inputs: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray,
        splits: list[Split],
        setting: Setting,
        image_dim: int | None,
        seed: int,
    ) -> None:
        self.inputs, self.y, self.groups = inputs, y, groups
        self.splits, self.setting, self.image_dim, self.seed = splits, setting, image_dim, seed

    def matrices(self, split: Split, pca_dim: int) -> tuple[np.ndarray, np.ndarray]:
        dim = effective_dim(pca_dim, len(split.fit_idx), self.image_dim) if self.image_dim else 0
        if dim not in split.cache:
            pipe = feature_pipeline(
                dim,
                self.image_dim if self.setting.use_image else None,
                self.setting.fields,
                self.seed,
            )
            x_fit = pipe.fit_transform(self.inputs.iloc[split.fit_idx]).astype(np.float32)
            x_eval = pipe.transform(self.inputs.iloc[split.eval_idx]).astype(np.float32)
            split.cache[dim] = (x_fit, x_eval)
        return split.cache[dim]


def _fit_score(name, params, x_fit, y_fit, g_fit, x_eval, y_eval, cfg, device, seed):
    start = time.time()
    est = make_classifier(name, params, cfg, device, seed, len(y_fit), final=False)
    est = fit_classifier(name, est, x_fit, y_fit, g_fit, cfg, seed, final=False)
    pred_eval = predict_labels(est, x_eval)
    pred_fit = predict_labels(est, x_fit)
    extra = {"best_iteration": est.best_iteration_} if hasattr(est, "best_iteration_") else {}
    return {
        "eval_ba": balanced_accuracy_score(y_eval, pred_eval),
        "fit_ba": balanced_accuracy_score(y_fit, pred_fit),
        "seconds": time.time() - start,
        **extra,
    }


def _run_tasks(name: str, tasks: list[tuple], cfg: dict, device: str, seed: int) -> list[dict]:
    """Run (params, x_fit, y_fit, g_fit, x_eval, y_eval) tasks; CPU models in parallel."""
    if name in GPU_CLASSIFIERS and device == "cuda":
        return [_fit_score(name, *task, cfg, device, seed) for task in tasks]
    return Parallel(n_jobs=cfg["n_jobs"])(
        delayed(_fit_score)(name, *task, cfg, device, seed) for task in tasks
    )


def random_search(
    name: str, trials: list[dict], data: SearchData, cfg: dict, device: str
) -> pd.DataFrame:
    """Score every trial on every split. The trial score is the mean over splits."""
    tasks, keys = [], []
    for trial in trials:
        for s, split in enumerate(data.splits):
            x_fit, x_eval = data.matrices(split, trial["pca_dim"])
            tasks.append(
                (
                    trial["params"],
                    x_fit,
                    data.y[split.fit_idx],
                    data.groups[split.fit_idx],
                    x_eval,
                    data.y[split.eval_idx],
                )
            )
            keys.append((trial, s))
    results = _run_tasks(name, tasks, cfg, device, data.seed)
    rows = []
    for (trial, s), result in zip(keys, results, strict=True):
        dim = effective_dim(trial["pca_dim"], len(data.splits[s].fit_idx), data.image_dim or 1)
        rows.append(
            {
                "classifier": name,
                "trial": trial["trial"],
                "pca_dim": trial["pca_dim"] if data.setting.use_image else None,
                "pca_dim_effective": dim if data.setting.use_image else None,
                "split": s,
                **{f"param_{k}": v for k, v in trial["params"].items()},
                **result,
            }
        )
    per_split = pd.DataFrame(rows)
    return per_split


def summarise_trials(per_split: pd.DataFrame) -> pd.DataFrame:
    """One row per trial: mean and std of the evaluation balanced accuracy over splits."""
    keys = [
        c
        for c in per_split.columns
        if c in ("classifier", "trial", "pca_dim") or c.startswith("param_")
    ]
    grouped = per_split.groupby(keys, dropna=False)
    summary = grouped.agg(
        score=("eval_ba", "mean"),
        score_std=("eval_ba", "std"),
        fit_ba=("fit_ba", "mean"),
        seconds=("seconds", "sum"),
    ).reset_index()
    return summary.sort_values("trial").reset_index(drop=True)


def learning_curve(
    name: str,
    params: dict,
    pca_dim: int,
    data: SearchData,
    fractions: list[float],
    cfg: dict,
    device: str,
) -> pd.DataFrame:
    """Balanced accuracy of the chosen configuration when fitted on a fraction of each split."""
    tasks, keys = [], []
    for fraction in fractions:
        for s, split in enumerate(data.splits):
            keep = split.fit_idx[
                group_subsample(
                    data.y[split.fit_idx], data.groups[split.fit_idx], fraction, data.seed + s
                )
            ]
            sub = Split(keep, split.eval_idx)
            x_fit, x_eval = data.matrices(sub, pca_dim)
            tasks.append(
                (params, x_fit, data.y[keep], data.groups[keep], x_eval, data.y[split.eval_idx])
            )
            keys.append((fraction, s, len(keep)))
    results = _run_tasks(name, tasks, cfg, device, data.seed)
    rows = [
        {"fraction": f, "split": s, "n_fit": n, **r}
        for (f, s, n), r in zip(keys, results, strict=True)
    ]
    return pd.DataFrame(rows)
