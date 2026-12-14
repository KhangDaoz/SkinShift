"""Select a configuration, refit on the whole train split and write per-sample predictions."""

import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline

from skinshift.data.common import CLASSES
from skinshift.models.classifiers import (
    SEARCHED,
    fit_classifier,
    make_classifier,
    predict_proba5,
    sample_trials,
    source_prior,
)
from skinshift.models.search import (
    SearchData,
    Setting,
    Split,
    effective_dim,
    feature_pipeline,
    learning_curve,
    model_inputs,
    random_search,
    summarise_trials,
)
from skinshift.runtime import read_json, write_json

PROBA_COLUMNS = [f"p_{c}" for c in CLASSES]


def prediction_splits(train_domain: str, evaluate_test: bool) -> list[tuple[str, str]]:
    """(domain, split) pairs a model predicts on. Test splits only with --evaluate-test."""
    if train_domain == "ham10000":
        pairs = [("ham10000", "val"), ("pad_ufes20", "calib")]
        tests = [("ham10000", "test"), ("pad_ufes20", "test")]
    else:
        pairs = [("pad_ufes20", "calib")]
        tests = [("pad_ufes20", "test")]
    return pairs + (tests if evaluate_test else [])


def selection_splits(train: pd.DataFrame, val: pd.DataFrame | None) -> tuple[pd.DataFrame, list]:
    """HAM10000: fit on train, score on val. PAD-UFES-20: 5-fold CV by patient on train."""
    if val is not None:
        data = pd.concat([train, val])
        n = len(train)
        return data, [Split(np.arange(n), np.arange(n, len(data)))]
    folds = train["cv_fold"].to_numpy()
    splits = [
        Split(np.flatnonzero(folds != f), np.flatnonzero(folds == f)) for f in sorted(set(folds))
    ]
    return train, splits


def _fit_final(name, params, pca_dim, setting, inputs, y, groups, image_dim, cfg, device, seed):
    dim = effective_dim(pca_dim, len(y), image_dim) if image_dim else 0
    features = feature_pipeline(dim, image_dim, setting.fields, seed)
    x = features.fit_transform(inputs).astype(np.float32)
    est = make_classifier(name, params, cfg, device, seed, len(y), final=True)
    est = fit_classifier(name, est, x, y, groups, cfg, seed, final=True)
    pipeline = Pipeline([*features.steps, ("clf", est)])
    return pipeline, dim


def predict_frame(
    pipeline: Pipeline, frame: pd.DataFrame, image: np.ndarray | None
) -> pd.DataFrame:
    proba = predict_proba5(pipeline, model_inputs(frame, image))
    out = pd.DataFrame(
        {
            "id": frame["id"].to_numpy(),
            "group": frame["group"].to_numpy(),
            "domain": frame["domain"].to_numpy(),
            "split": frame["split"].to_numpy(),
            "y_true": frame["label"].to_numpy(),
            "y_pred": proba.argmax(1),
        }
    )
    for j, column in enumerate(PROBA_COLUMNS):
        out[column] = proba[:, j]
    return out


def run_setting(
    frame: pd.DataFrame,
    image: np.ndarray | None,
    setting: Setting,
    classifiers: list[str],
    cfg: dict,
    out_dir: Path,
    device: str,
    seed: int,
    evaluate_test: bool,
    resume: bool,
    log: logging.Logger,
) -> dict[str, dict]:
    """Search, select, refit and predict for every classifier of one setting.

    `frame` holds every sample of both domains; `image` is aligned with it (or None).
    A classifier directory counts as done once best.json exists.
    """
    image_dim = image.shape[1] if (image is not None and setting.use_image) else None
    image = image if image_dim else None
    position = pd.Series(np.arange(len(frame)), index=frame.index)

    def rows(domain: str, split: str) -> pd.DataFrame:
        return frame[(frame["domain"] == domain) & (frame["split"] == split)]

    train = rows(setting.train_domain, "train")
    val = rows("ham10000", "val") if setting.train_domain == "ham10000" else None
    select_frame, splits = selection_splits(train, val)

    def image_of(part: pd.DataFrame) -> np.ndarray | None:
        return None if image is None else image[position[part.index].to_numpy()]

    data = SearchData(
        model_inputs(select_frame, image_of(select_frame)),
        select_frame["label"].to_numpy(),
        select_frame["group"].to_numpy(),
        splits,
        setting,
        image_dim,
        seed,
    )
    pca_dims = cfg["pca_dims"] if image_dim else [0]
    results: dict[str, dict] = {}
    order = [c for c in classifiers if c != "tabpfn"] + [c for c in classifiers if c == "tabpfn"]
    for name in order:
        clf_dir = out_dir / name
        if resume and (clf_dir / "best.json").exists():
            results[name] = read_json(clf_dir / "best.json")
            log.info("%s/%s: done, skipped (--resume)", setting.name, name)
            continue
        clf_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        if name in SEARCHED:
            trials = sample_trials(name, cfg["n_trials"], pca_dims, seed)
        else:
            done = [r for c, r in results.items() if c in SEARCHED]
            if not done:
                raise ValueError("TabPFN needs at least one searched classifier first.")
            best_dim = max(done, key=lambda r: r["score"])["pca_dim"] or 0
            trials = [{"trial": 0, "pca_dim": best_dim, "params": {}}]
        per_split = random_search(name, trials, data, cfg, device)
        per_split.to_csv(clf_dir / "trials_per_split.csv", index=False)
        summary = summarise_trials(per_split)
        summary.to_csv(clf_dir / "trials.csv", index=False)
        best_row = summary.loc[summary["score"].idxmax()]
        best = next(t for t in trials if t["trial"] == int(best_row["trial"]))
        log.info(
            "%s/%s: best trial %d, score %.4f, pca %s",
            setting.name,
            name,
            best["trial"],
            best_row["score"],
            best["pca_dim"],
        )

        fractions = cfg["learning_curve"]
        if fractions:
            curve = learning_curve(
                name, best["params"], best["pca_dim"], data, fractions, cfg, device
            )
            curve.to_csv(clf_dir / "learning_curve.csv", index=False)

        pipeline, dim = _fit_final(
            name,
            best["params"],
            best["pca_dim"],
            setting,
            model_inputs(train, image_of(train)),
            train["label"].to_numpy(),
            train["group"].to_numpy(),
            image_dim,
            cfg,
            device,
            seed,
        )
        predictions = pd.concat(
            [
                predict_frame(pipeline, part, image_of(part))
                for part in (
                    rows(d, s) for d, s in prediction_splits(setting.train_domain, evaluate_test)
                )
            ],
            ignore_index=True,
        )
        predictions.to_csv(clf_dir / "predictions.csv", index=False)
        joblib.dump(pipeline, clf_dir / "model.joblib")
        if name == "xgboost":
            pipeline.named_steps["clf"].model_.save_model(clf_dir / "model.json")

        scores = {
            f"{d}/{s}": balanced_accuracy_score(p["y_true"], p["y_pred"])
            for (d, s), p in predictions.groupby(["domain", "split"])
            if s != "test"
        }
        result = {
            "setting": setting.name,
            "train_domain": setting.train_domain,
            "use_image": setting.use_image,
            "fields": setting.fields,
            "classifier": name,
            "trial": best["trial"],
            "params": best["params"],
            "pca_dim": best["pca_dim"] if image_dim else None,
            "pca_dim_final": dim if image_dim else None,
            "score": float(best_row["score"]),
            "score_std": None if pd.isna(best_row["score_std"]) else float(best_row["score_std"]),
            "selection": "ham10000/val"
            if val is not None
            else f"pad_ufes20/train {len(splits)}-fold CV",
            "n_trials": len(trials),
            "n_train": len(train),
            "source_prior": source_prior(name, train["label"].to_numpy()).tolist(),
            "final_scores_non_test": scores,
            "evaluate_test": evaluate_test,
            "on_search_boundary": _on_boundary(name, best["params"]),
            "seconds": time.time() - start,
        }
        write_json(clf_dir / "best.json", result)
        results[name] = result
    return results


BOUNDS = {
    "lr": {"C": (1e-4, 1e2)},
    "knn": {"n_neighbors": (1, 101)},
    "svm": {"C": (1e-2, 1e3), "gamma": (1e-4, 1e1)},
    "xgboost": {"learning_rate": (0.01, 0.3), "max_depth": (3, 10), "reg_lambda": (1e-3, 10)},
}


def _on_boundary(name: str, params: dict, tolerance: float = 0.25) -> list[str]:
    """Parameters whose chosen value lies in the outer `tolerance` of the log range."""
    flagged = []
    for key, (low, high) in BOUNDS.get(name, {}).items():
        value = params[key]
        position = (np.log(value) - np.log(low)) / (np.log(high) - np.log(low))
        if position < tolerance / 2 or position > 1 - tolerance / 2:
            flagged.append(key)
    return flagged
