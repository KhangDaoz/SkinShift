"""Classifier factory: the course classifiers plus TabPFN v2.5."""

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

N_CLASSES = 5

BALANCED = frozenset({"lr", "svm", "rf", "xgb", "tabpfn"})
"""Classifiers trained with class balancing. Their probabilities follow a uniform class
prior rather than the class frequencies of the training set."""


@dataclass(frozen=True)
class Candidate:
    """One point of the search: classifier, its hyperparameters and the PCA size."""

    classifier: str
    params: dict = field(default_factory=dict)
    pca_dim: int | None = None

    def key(self) -> str:
        params = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.classifier}[{params}]|pca={self.pca_dim}"

    def to_dict(self) -> dict:
        return {"classifier": self.classifier, "params": self.params, "pca_dim": self.pca_dim}


def make_classifier(
    name: str,
    params: dict,
    seed: int,
    *,
    n_jobs: int = 1,
    probability: bool = True,
    tabpfn: dict | None = None,
) -> ClassifierMixin:
    """Build a classifier. Imbalance is handled with class weights where the model allows it.

    probability=False skips Platt scaling for SVM, which makes model selection five times
    faster; final models are refitted with probability=True.
    """
    if name == "lr":
        return LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=seed, **params
        )
    if name == "knn":
        return KNeighborsClassifier(weights="distance", n_jobs=n_jobs, **params)
    if name == "gnb":
        return GaussianNB(**params)
    if name == "svm":
        if not probability:
            return SVC(kernel="rbf", class_weight="balanced", random_state=seed, **params)
        # Platt scaling fitted by internal cross-validation (sklearn's replacement for
        # SVC(probability=True)). Balancing moves from class_weight to sample weights so
        # that the calibration step is balanced too (see fit_classifier).
        svm = SVC(kernel="rbf", random_state=seed, **params)
        return CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=seed,
            **params,
        )
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=n_jobs,
            random_state=seed,
            **params,
        )
    if name == "tabpfn":
        from tabpfn import TabPFNClassifier

        from skinshift.hub import hub_file

        settings = tabpfn or {}
        model_path = hub_file(settings["repo"], settings["checkpoint"])
        model = TabPFNClassifier(
            n_estimators=settings.get("n_estimators", 1),
            balance_probabilities=True,
            ignore_pretraining_limits=True,
            model_path=model_path,
            random_state=seed,
            device=settings.get("device", "cpu"),
            **params,
        )
        model.skinshift_max_rows = settings.get("max_rows")
        return model
    raise ValueError(f"Unknown classifier: {name!r}")


def fit_classifier(model: ClassifierMixin, x: np.ndarray, y: np.ndarray) -> ClassifierMixin:
    """Fit with balanced sample weights for models that take weights but no class_weight.

    TabPFN reads the training set as context at prediction time. On CPU a large context is
    slow, so it keeps at most `skinshift_max_rows` rows, sampled per class in proportion.
    """
    max_rows = getattr(model, "skinshift_max_rows", None)
    if max_rows and len(y) > max_rows:
        from sklearn.model_selection import train_test_split

        keep, _ = train_test_split(
            np.arange(len(y)), train_size=max_rows, stratify=y, random_state=0
        )
        x, y = x[keep], y[keep]
    if isinstance(model, CalibratedClassifierCV):
        # Fewer folds when a class is tiny (smoke runs); 5 folds otherwise.
        model.cv = int(max(2, min(5, np.bincount(y)[np.unique(y)].min())))
    if type(model).__name__ in ("XGBClassifier", "CalibratedClassifierCV"):
        # Calibration with unweighted rows would pull probabilities back to the training
        # class frequencies, and argmax would then disagree with the balanced model chosen
        # during selection.
        return model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    return model.fit(x, y)


def predict_proba(model: ClassifierMixin, x: np.ndarray) -> np.ndarray:
    """Probabilities over all five classes, even if a class was absent at fit time."""
    probs = model.predict_proba(x)
    full = np.zeros((len(x), N_CLASSES))
    full[:, np.asarray(model.classes_, dtype=int)] = probs
    return full
