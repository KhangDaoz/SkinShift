"""Classifiers, their search spaces and class-imbalance handling (ADR 0004)."""

import zlib
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from skinshift.data.common import CLASSES
from skinshift.data.splits import group_holdout

SEARCHED = ("lr", "knn", "svm", "xgboost")
ALL_CLASSIFIERS = (*SEARCHED, "tabpfn")
GPU_CLASSIFIERS = {"xgboost", "tabpfn"}
N_CLASSES = len(CLASSES)


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def sample_params(name: str, rng: np.random.Generator) -> dict:
    """One draw from the search space of classifier `name`."""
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
    raise ValueError(f"Unknown classifier {name!r}")


def sample_trials(name: str, n_trials: int, pca_dims: list[int], seed: int) -> list[dict]:
    """The same `n_trials` configurations for every backbone, domain and input type."""
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    trials = []
    for trial in range(n_trials):
        pca_dim = int(rng.choice(pca_dims))
        trials.append({"trial": trial, "pca_dim": pca_dim, "params": sample_params(name, rng)})
    return trials


def source_prior(name: str, y_train: np.ndarray) -> np.ndarray:
    """Class prior the fitted model implicitly uses (ADR 0004, 0005)."""
    if name == "knn":
        counts = np.bincount(y_train, minlength=N_CLASSES).astype(float)
        return counts / counts.sum()
    return np.full(N_CLASSES, 1.0 / N_CLASSES)


class XGBoostES(ClassifierMixin, BaseEstimator):
    """XGBoost with class-balanced weights and early stopping on a 10% group holdout."""

    def __init__(
        self,
        params: dict | None = None,
        n_estimators: int = 1000,
        early_stopping_rounds: int = 50,
        holdout: float = 0.1,
        device: str = "cpu",
        n_jobs: int = 1,
        random_state: int = 0,
    ) -> None:
        self.params = params
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.holdout = holdout
        self.device = device
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> "XGBoostES":
        from xgboost import XGBClassifier

        fit_idx, hold_idx = group_holdout(groups, self.holdout, self.random_state)
        self.model_ = XGBClassifier(
            **(self.params or {}),
            n_estimators=self.n_estimators,
            early_stopping_rounds=self.early_stopping_rounds,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            device=self.device,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        # XGBoost needs consecutive labels; a small fit part may miss a class.
        self.classes_ = np.unique(y[fit_idx])
        hold_idx = hold_idx[np.isin(y[hold_idx], self.classes_)]
        encoded = np.searchsorted(self.classes_, y)
        weights = compute_sample_weight("balanced", y)
        self.model_.fit(
            X[fit_idx],
            encoded[fit_idx],
            sample_weight=weights[fit_idx],
            eval_set=[(X[hold_idx], encoded[hold_idx])],
            sample_weight_eval_set=[weights[hold_idx]],
            verbose=False,
        )
        self.best_iteration_ = int(self.model_.best_iteration)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]


def make_classifier(
    name: str, params: dict, cfg: dict, device: str, seed: int, n_train: int, final: bool
):
    """Unfitted estimator. `final` is unused here: fit_classifier wraps the final SVM."""
    if name == "lr":
        return LogisticRegression(C=params["C"], max_iter=cfg.get("lr_max_iter", 3000))
    if name == "knn":
        return KNeighborsClassifier(
            n_neighbors=min(params["n_neighbors"], n_train),
            weights=params["weights"],
            metric=params["metric"],
            algorithm="brute",
        )
    if name == "svm":
        svc = SVC(C=params["C"], gamma=params["gamma"], kernel="rbf", cache_size=1000)
        return svc
    if name == "xgboost":
        xgb = cfg["xgboost"]
        return XGBoostES(
            params=params,
            n_estimators=xgb["n_estimators"],
            early_stopping_rounds=xgb["early_stopping_rounds"],
            holdout=xgb["holdout"],
            device=device,
            n_jobs=cfg["n_jobs"],
            random_state=seed,
        )
    if name == "tabpfn":
        from tabpfn import TabPFNClassifier

        return TabPFNClassifier(
            model_path=str(Path(cfg["tabpfn_model_path"]).expanduser()),
            device=device,
            balance_probabilities=True,
            ignore_pretraining_limits=True,
            random_state=seed,
            n_preprocessing_jobs=1,
        )
    raise ValueError(f"Unknown classifier {name!r}")


def fit_classifier(
    name: str,
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cfg: dict,
    seed: int,
    final: bool,
):
    """Fit with the class-imbalance handling of ADR 0004 and return the fitted estimator."""
    if name in ("lr", "svm"):
        weights = compute_sample_weight("balanced", y)
        if name == "svm" and final:
            folds = StratifiedGroupKFold(
                n_splits=cfg["svm_calibration_folds"], shuffle=True, random_state=seed
            )
            splits = list(folds.split(X, y, groups))
            estimator = CalibratedClassifierCV(
                estimator, method="sigmoid", cv=splits, ensemble=False, n_jobs=cfg["n_jobs"]
            )
        return estimator.fit(X, y, sample_weight=weights)
    if name == "xgboost":
        return estimator.fit(X, y, groups=groups)
    return estimator.fit(X, y)


def predict_proba5(estimator, X: np.ndarray) -> np.ndarray:
    """Probabilities over all five classes, even if a class was absent at fit time."""
    proba = estimator.predict_proba(X)
    full = np.zeros((len(X), N_CLASSES))
    full[:, np.asarray(estimator.classes_, dtype=int)] = proba
    return full


def predict_labels(estimator, X: np.ndarray) -> np.ndarray:
    return np.asarray(estimator.predict(X), dtype=int)
