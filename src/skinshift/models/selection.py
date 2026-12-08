"""Model selection on a hold-out validation set or by group cross-validation."""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline

from skinshift.evaluation.metrics import classification_metrics
from skinshift.features.tabular import make_preprocessor
from skinshift.models.classifiers import Candidate, fit_classifier, make_classifier, predict_proba


def expand_grid(config: dict, pca_dims: Iterable[int | None]) -> list[Candidate]:
    """All (classifier, params, pca_dim) combinations from a {name: [params, ...]} config."""
    return [
        Candidate(name, params, pca_dim)
        for pca_dim in pca_dims
        for name, options in config.items()
        for params in options
    ]


def _score(
    candidate: Candidate, z_train, y_train, z_eval, y_eval, seed: int, tabpfn: dict | None
) -> float:
    n_jobs = -1 if candidate.classifier == "tabpfn" else 1
    model = make_classifier(
        candidate.classifier,
        candidate.params,
        seed,
        n_jobs=n_jobs,
        probability=False,
        tabpfn=tabpfn,
    )
    fit_classifier(model, z_train, y_train)
    return classification_metrics(y_eval, model.predict(z_eval))["balanced_accuracy"]


def evaluate_candidates(
    candidates: list[Candidate],
    x: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    fields: tuple[str, ...],
    seed: int,
    n_jobs: int,
    tabpfn: dict | None = None,
) -> pd.DataFrame:
    """Mean and spread of validation balanced accuracy for every candidate.

    The preprocessor (scaling, PCA, imputation) is fitted once per split and PCA size, on
    the training rows of that split only, then shared by all classifiers.
    """
    rows = []
    by_dim: dict[int | None, list[Candidate]] = {}
    for candidate in candidates:
        by_dim.setdefault(candidate.pca_dim, []).append(candidate)
    for pca_dim, group in by_dim.items():
        scores = {c.key(): [] for c in group}
        for train_idx, eval_idx in splits:
            pre = make_preprocessor(x.columns, pca_dim, fields, seed)
            z_train = pre.fit_transform(x.iloc[train_idx])
            z_eval = pre.transform(x.iloc[eval_idx])
            light = [c for c in group if c.classifier != "tabpfn"]
            heavy = [c for c in group if c.classifier == "tabpfn"]
            results = Parallel(n_jobs=n_jobs)(
                delayed(_score)(c, z_train, y[train_idx], z_eval, y[eval_idx], seed, tabpfn)
                for c in light
            )
            results += [
                _score(c, z_train, y[train_idx], z_eval, y[eval_idx], seed, tabpfn) for c in heavy
            ]
            for candidate, score in zip(light + heavy, results, strict=True):
                scores[candidate.key()].append(score)
        for candidate in group:
            values = scores[candidate.key()]
            rows.append(
                {
                    "key": candidate.key(),
                    **candidate.to_dict(),
                    "balanced_accuracy": float(np.mean(values)),
                    "balanced_accuracy_std": float(np.std(values)),
                }
            )
    return pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)


def build_model(
    candidate: Candidate,
    columns: pd.Index,
    fields: tuple[str, ...],
    seed: int,
    n_jobs: int = -1,
    tabpfn: dict | None = None,
) -> Pipeline:
    return Pipeline(
        [
            ("features", make_preprocessor(columns, candidate.pca_dim, fields, seed)),
            (
                "classifier",
                make_classifier(
                    candidate.classifier, candidate.params, seed, n_jobs=n_jobs, tabpfn=tabpfn
                ),
            ),
        ]
    )


def fit_model(model: Pipeline, x: pd.DataFrame, y: np.ndarray) -> Pipeline:
    z = model.named_steps["features"].fit_transform(x)
    fit_classifier(model.named_steps["classifier"], z, y)
    return model


def model_proba(model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    z = model.named_steps["features"].transform(x)
    return predict_proba(model.named_steps["classifier"], z)


def candidate_from_row(row: pd.Series) -> Candidate:
    pca_dim = row["pca_dim"]
    pca_dim = None if pca_dim is None or pd.isna(pca_dim) else int(pca_dim)
    return Candidate(row["classifier"], dict(row["params"]), pca_dim)
