"""PCA + clinical + classifier pipeline, random search and refit (ADR 0004).

A configuration is a classifier, a PCA dimension and classifier hyper-parameters. It is scored
on the training domain only: HAM10000 validation, or grouped cross-validation on PAD-UFES-20
train. The best configuration per classifier is then refit on the whole training split.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from skinshift.data.common import CLASS_INDEX, CLASSES
from skinshift.data.splits import group_folds
from skinshift.features.clinical import ClinicalEncoder
from skinshift.models import classifiers as clf

INPUTS = ("image", "clinical", "both")


@dataclass(frozen=True)
class Task:
    """What a model learns from: its training domain, input kind and clinical field set."""

    domain: str  # "ham10000" (domain shift) or "pad_ufes20" (in-domain baseline)
    inputs: str = "both"
    fields: str = "common"

    def __post_init__(self) -> None:
        if self.inputs not in INPUTS:
            raise ValueError(f"Unknown input kind {self.inputs!r}.")


@dataclass
class Prepared:
    """Train-fitted PCA scores and clinical columns for one train part and its eval rows."""

    z_train: np.ndarray | None
    z_eval: np.ndarray | None
    c_train: np.ndarray | None
    c_eval: np.ndarray | None
    y_train: np.ndarray
    groups_train: np.ndarray
    y_eval: np.ndarray | None = None
    max_dim: int = 0

    def matrices(self, dim: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Train and eval matrices for a PCA dimension, standardised on train."""
        train, evals = [], []
        if self.z_train is not None:
            d = min(dim or self.max_dim, self.max_dim)
            train.append(self.z_train[:, :d])
            evals.append(self.z_eval[:, :d])
        if self.c_train is not None:
            train.append(self.c_train)
            evals.append(self.c_eval)
        scaler = StandardScaler().fit(np.hstack(train))
        return (
            scaler.transform(np.hstack(train)).astype(np.float32),
            scaler.transform(np.hstack(evals)).astype(np.float32),
        )


def labels(frame: pd.DataFrame) -> np.ndarray:
    return frame["label"].map(CLASS_INDEX).to_numpy()


def prepare(
    task: Task,
    train: pd.DataFrame,
    x_train: np.ndarray | None,
    evals: pd.DataFrame,
    x_eval: np.ndarray | None,
    max_dim: int,
) -> Prepared:
    """Fit PCA (full SVD, so the first d components equal PCA(d)) and clinical imputation."""
    z_train = z_eval = c_train = c_eval = None
    dim = 0
    if task.inputs in ("image", "both"):
        dim = int(min(max_dim, len(train) - 1, x_train.shape[1]))
        pca = PCA(n_components=dim, svd_solver="full").fit(x_train)
        z_train, z_eval = pca.transform(x_train), pca.transform(x_eval)
    if task.inputs in ("clinical", "both"):
        encoder = ClinicalEncoder(task.fields).fit(train)
        c_train, c_eval = encoder.transform(train), encoder.transform(evals)
    return Prepared(
        z_train,
        z_eval,
        c_train,
        c_eval,
        labels(train),
        train["group"].to_numpy(),
        labels(evals) if "label" in evals else None,
        dim,
    )


def selection_folds(task: Task, frame: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Index pairs into `frame` (one domain): HAM train/val, or the 5 PAD train CV folds."""
    if task.domain == "ham10000":
        return [
            (np.flatnonzero(frame["split"] == "train"), np.flatnonzero(frame["split"] == "val"))
        ]
    train = frame["split"] == "train"
    folds = frame["cv_fold"].to_numpy()
    return [
        (np.flatnonzero(train & (folds != f)), np.flatnonzero(train & (folds == f)))
        for f in sorted(set(folds[train]))
    ]


@dataclass
class FitContext:
    device: str = "cpu"
    seed: int = 2026
    tabpfn_path: Path | None = None
    es_fraction: float = 0.1
    calibration_folds: int = 5
    timings: dict = field(default_factory=dict)


def fit_predict(
    name: str,
    params: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    x_eval: np.ndarray,
    ctx: FitContext,
    proba: bool,
):
    """Fit one configuration and return eval labels (proba=False) or probabilities."""
    n_classes = len(CLASSES)
    weights = clf.balanced_weights(y_train)
    if name == "xgboost":
        split = GroupShuffleSplit(n_splits=1, test_size=ctx.es_fraction, random_state=ctx.seed)
        fit_idx, es_idx = next(split.split(x_train, y_train, groups))
        es_idx = es_idx[np.isin(y_train[es_idx], np.unique(y_train[fit_idx]))]
        model = clf.LabelCompacted(
            clf.build(name, params, len(fit_idx), ctx.device, ctx.seed), n_classes
        )
        present = {c: i for i, c in enumerate(np.unique(y_train[fit_idx]))}
        model.fit(
            x_train[fit_idx],
            y_train[fit_idx],
            sample_weight=weights[fit_idx],
            eval_set=[(x_train[es_idx], np.array([present[c] for c in y_train[es_idx]]))],
            sample_weight_eval_set=[weights[es_idx]],
            verbose=False,
        )
    elif name == "svm" and proba:
        cv = [
            (np.flatnonzero(f != k), np.flatnonzero(f == k))
            for f in [group_folds(_frame(y_train, groups), ctx.calibration_folds, ctx.seed)]
            for k in range(ctx.calibration_folds)
        ]
        model = clf.LabelCompacted(clf.calibrated_svm(params, cv), n_classes)
        model.fit(x_train, y_train, sample_weight=weights)
    else:
        estimator = clf.build(name, params, len(x_train), ctx.device, ctx.seed, ctx.tabpfn_path)
        model = clf.LabelCompacted(estimator, n_classes).fit(x_train, y_train)
    if not proba:
        if name == "svm":
            return model.present_[model.estimator.predict(x_eval)], model
        return model.predict(x_eval), model
    return model.predict_proba(x_eval), model


def _frame(y: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"label": y, "group": groups})


def sample_trials(name: str, n_trials: int, pca_dims: list[int], seed: int) -> list[dict]:
    """Trials drawn with a seed that depends only on the classifier, so every backbone,
    domain and input kind gets the same configurations."""
    rng = np.random.default_rng([seed, clf.CLASSIFIERS.index(name)])
    if name == "tabpfn":
        return [{"pca_dim": None, "params": {}}]
    return [
        {"pca_dim": int(rng.choice(pca_dims)), "params": clf.sample_params(name, rng)}
        for _ in range(n_trials)
    ]


def score_trial(
    name: str,
    trial: dict,
    folds: list[Prepared],
    ctx: FitContext,
) -> dict:
    """Balanced accuracy of one trial on the selection data (pooled over CV folds)."""
    start = time.perf_counter()
    preds, truth = [], []
    for prep in folds:
        x_tr, x_ev = prep.matrices(trial["pca_dim"])
        pred, _ = fit_predict(
            name, trial["params"], x_tr, prep.y_train, prep.groups_train, x_ev, ctx, proba=False
        )
        preds.append(pred)
        truth.append(prep.y_eval)
    score = balanced_accuracy_score(np.concatenate(truth), np.concatenate(preds))
    return {**trial, "score": float(score), "seconds": time.perf_counter() - start}


def learning_curve(
    name: str,
    trial: dict,
    folds: list[Prepared],
    fractions: list[float],
    ctx: FitContext,
) -> list[dict]:
    """Selection score when the train part keeps only a fraction of its groups.

    PCA and imputation stay fitted on the whole train part of each fold.
    """
    rng = np.random.default_rng(ctx.seed)
    rows = []
    for frac in fractions:
        preds, truth, used = [], [], 0
        for prep in folds:
            groups = np.unique(prep.groups_train)
            keep = rng.choice(groups, size=max(2, round(frac * len(groups))), replace=False)
            mask = np.isin(prep.groups_train, keep)
            used += int(mask.sum())
            x_tr, x_ev = prep.matrices(trial["pca_dim"])
            pred, _ = fit_predict(
                name,
                trial["params"],
                x_tr[mask],
                prep.y_train[mask],
                prep.groups_train[mask],
                x_ev,
                ctx,
                proba=False,
            )
            preds.append(pred)
            truth.append(prep.y_eval)
        score = balanced_accuracy_score(np.concatenate(truth), np.concatenate(preds))
        rows.append({"fraction": frac, "train_images": used // len(folds), "score": float(score)})
    return rows
