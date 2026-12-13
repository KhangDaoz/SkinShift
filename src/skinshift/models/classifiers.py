"""Classifiers, their random-search spaces and class weighting (ADR 0004)."""

import math
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

CLASSIFIERS = ("lr", "knn", "svm", "xgboost", "tabpfn")
CPU_CLASSIFIERS = ("lr", "knn", "svm")
GPU_CLASSIFIERS = ("xgboost", "tabpfn")


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def sample_params(name: str, rng: np.random.Generator) -> dict:
    """One random draw from the search space of a classifier."""
    if name == "lr":
        return {"C": _log_uniform(rng, 1e-4, 1e2)}
    if name == "knn":
        return {
            "n_neighbors": int(rng.integers(1, 102)),
            "weights": str(rng.choice(["uniform", "distance"])),
            "metric": str(rng.choice(["euclidean", "cosine"])),
        }
    if name == "svm":
        return {"C": _log_uniform(rng, 1e-2, 1e3), "gamma": _log_uniform(rng, 1e-4, 1e1)}
    if name == "xgboost":
        return {
            "learning_rate": _log_uniform(rng, 0.01, 0.3),
            "max_depth": int(rng.integers(3, 11)),
            "min_child_weight": float(rng.uniform(1, 10)),
            "subsample": float(rng.uniform(0.5, 1)),
            "colsample_bytree": float(rng.uniform(0.5, 1)),
            "reg_lambda": _log_uniform(rng, 1e-3, 10),
        }
    if name == "tabpfn":
        return {}
    raise ValueError(f"Unknown classifier {name!r}.")


def uses_class_weights(name: str) -> bool:
    """KNN has no class weights; every other classifier is trained with balanced weights."""
    return name != "knn"


class LabelCompacted:
    """Fit on whichever classes appear in train and expand probabilities to all classes."""

    def __init__(self, estimator, n_classes: int) -> None:
        self.estimator = estimator
        self.n_classes = n_classes

    def fit(self, X: np.ndarray, y: np.ndarray, **fit_kwargs) -> "LabelCompacted":
        self.present_ = np.unique(y)
        lookup = {c: i for i, c in enumerate(self.present_)}
        self.estimator.fit(X, np.array([lookup[c] for c in y]), **fit_kwargs)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = np.zeros((len(X), self.n_classes))
        proba[:, self.present_] = self.estimator.predict_proba(X)
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def build(
    name: str,
    params: dict,
    n_train: int,
    device: str,
    seed: int,
    tabpfn_path: Path | None = None,
):
    """Unfitted estimator. SVM gives labels only; `calibrated_svm` adds probabilities."""
    if name == "lr":
        return LogisticRegression(C=params["C"], class_weight="balanced", max_iter=3000)
    if name == "knn":
        k = min(params["n_neighbors"], n_train)
        return KNeighborsClassifier(
            n_neighbors=k, weights=params["weights"], metric=params["metric"], n_jobs=1
        )
    if name == "svm":
        return SVC(C=params["C"], gamma=params["gamma"], class_weight="balanced", kernel="rbf")
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=1000,
            early_stopping_rounds=50,
            tree_method="hist",
            device=device,
            random_state=seed,
            n_jobs=4,
            eval_metric="mlogloss",
            **params,
        )
    if name == "tabpfn":
        from tabpfn import TabPFNClassifier

        kwargs = {"model_path": str(tabpfn_path)} if tabpfn_path else {}
        return TabPFNClassifier(
            device=device,
            balance_probabilities=True,
            random_state=seed,
            ignore_pretraining_limits=True,
            **kwargs,
        )
    raise ValueError(f"Unknown classifier {name!r}.")


def calibrated_svm(params: dict, cv_splits: list) -> CalibratedClassifierCV:
    """SVM with Platt-scaled probabilities, calibrated on grouped folds of train.

    Fit it with balanced sample weights: they reach both the SVM and the calibration step.
    """
    base = SVC(C=params["C"], gamma=params["gamma"], kernel="rbf")
    return CalibratedClassifierCV(base, method="sigmoid", cv=cv_splits)


def balanced_weights(y: np.ndarray) -> np.ndarray:
    return compute_sample_weight("balanced", y)
