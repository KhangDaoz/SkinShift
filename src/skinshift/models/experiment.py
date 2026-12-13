"""Run configuration search and refit for one backbone and task; shared by E1 and E2."""

import io
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch.distributed as dist

from skinshift.data.common import CLASSES, sample_ids
from skinshift.evaluation.prior import class_prior
from skinshift.models import classifiers as clf
from skinshift.models.search import (
    FitContext,
    Task,
    fit_predict,
    labels,
    learning_curve,
    prepare,
    sample_trials,
    score_trial,
    selection_folds,
)
from skinshift.runtime import DIST_TIMEOUT, Runtime, find_input, json_default

log = logging.getLogger("skinshift")


def load_features(inputs: Sequence[Path], backbone: str, frames: dict[str, pd.DataFrame]):
    """Feature matrix per domain, rows aligned with the split tables."""
    path = find_input(inputs, f"features/{backbone}.npz")
    data = np.load(path)
    row = {sid: i for i, sid in enumerate(data["ids"])}
    out = {}
    for domain, frame in frames.items():
        ids = sample_ids(frame)
        missing = [s for s in ids if s not in row]
        if missing:
            raise KeyError(f"{backbone}: {len(missing)} rows without features, e.g. {missing[:2]}.")
        out[domain] = data["X"][[row[s] for s in ids]]
    return out, path


@dataclass
class Job:
    backbone: str | None  # None for clinical-only tasks
    name: str  # output folder, e.g. "shift" or "in_domain-both"
    task: Task


def run_job(
    job: Job,
    frames: dict[str, pd.DataFrame],
    features: dict[str, np.ndarray] | None,
    classifiers: Sequence[str],
    config: dict,
    ctx: FitContext,
    evaluate_test: bool,
) -> dict[str, bytes | str]:
    """Search, refit and predict. Returns file name -> content, written by the main process."""
    task = job.task
    frame = frames[task.domain]
    x = features[task.domain] if features is not None else None
    max_dim = max(config["pca_dims"])
    folds = []
    for tr, ev in selection_folds(task, frame):
        folds.append(
            prepare(task, frame.iloc[tr], _rows(x, tr), frame.iloc[ev], _rows(x, ev), max_dim)
        )
    train_mask = (frame["split"] == "train").to_numpy()
    eval_frame = pd.concat(list(frames.values()), ignore_index=True)
    eval_x = np.concatenate([features[d] for d in frames]) if features is not None else None
    keep = eval_frame["split"] != "train"  # train rows of either domain are not evaluated
    if not evaluate_test:
        keep &= eval_frame["split"] != "test"
    keep = keep.to_numpy()
    eval_frame = eval_frame[keep].reset_index(drop=True)
    eval_x = eval_x[keep] if eval_x is not None else None
    final = prepare(
        task, frame[train_mask], _rows(x, np.flatnonzero(train_mask)), eval_frame, eval_x, max_dim
    )
    files: dict[str, bytes | str] = {}
    best_dims: dict[str, int] = {}
    prefix = f"{job.backbone or 'clinical'}/{job.name}"
    for name in classifiers:
        trials = sample_trials(name, int(config["n_trials"]), config["pca_dims"], config["seed"])
        if task.inputs == "clinical":
            trials = _dedupe([{**t, "pca_dim": None} for t in trials])
        elif name == "tabpfn":
            dim = best_dims.get("xgboost") or max(best_dims.values(), default=None)
            trials = [{"pca_dim": dim or int(config["tabpfn_default_dim"]), "params": {}}]
        log.info("%s %s: %d trials", prefix, name, len(trials))
        results = _score_all(name, trials, folds, ctx, int(config["n_jobs"]))
        table = pd.DataFrame(
            [
                {
                    "trial": i,
                    "pca_dim": r["pca_dim"],
                    **r["params"],
                    "score": r["score"],
                    "seconds": r["seconds"],
                }
                for i, r in enumerate(results)
            ]
        )
        best_i = int(np.argmax([r["score"] for r in results]))
        best = results[best_i]
        if best["pca_dim"] is not None:
            best_dims[name] = int(best["pca_dim"])
        x_tr, x_ev = final.matrices(best["pca_dim"])
        proba, model = fit_predict(
            name, best["params"], x_tr, final.y_train, final.groups_train, x_ev, ctx, proba=True
        )
        source_prior = (
            np.full(len(CLASSES), 1 / len(CLASSES))
            if clf.uses_class_weights(name)
            else class_prior(final.y_train, len(CLASSES))
        )
        preds = pd.DataFrame(proba, columns=[f"p/{c}" for c in CLASSES])
        preds.insert(0, "id", sample_ids(eval_frame))
        preds.insert(1, "split", eval_frame["split"].to_numpy())
        preds.insert(2, "label", labels(eval_frame))
        for col in ("group", "original_label", "sharpness_group"):
            preds[col] = eval_frame[col].to_numpy()
        preds["pred"] = proba.argmax(axis=1)
        curve = learning_curve(name, best, folds, config["learning_curve"], ctx)
        summary = {
            "backbone": job.backbone,
            "job": job.name,
            "task": vars(task),
            "classifier": name,
            "best_trial": best_i,
            "pca_dim": best["pca_dim"],
            "params": best["params"],
            "selection_score": best["score"],
            "selection": "ham10000 val" if task.domain == "ham10000" else "pad_ufes20 train CV",
            "n_train": int(len(final.y_train)),
            "train_counts": np.bincount(final.y_train, minlength=len(CLASSES)).tolist(),
            "source_prior": source_prior.tolist(),
            "evaluate_test": evaluate_test,
            "boundary": _at_boundary(name, best, config["pca_dims"]),
        }
        base = f"{prefix}/{name}"
        files[f"{base}/trials.csv"] = table.to_csv(index=False)
        files[f"{base}/predictions.csv"] = preds.to_csv(index=False)
        files[f"{base}/learning_curve.csv"] = pd.DataFrame(curve).to_csv(index=False)
        files[f"{base}/best.json"] = json.dumps(summary, indent=2, default=json_default)
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        files[f"{base}/model.joblib"] = buffer.getvalue()
        log.info("%s %s: best %.4f (pca %s)", prefix, name, best["score"], best["pca_dim"])
    return files


def _rows(x: np.ndarray | None, idx: np.ndarray) -> np.ndarray | None:
    return None if x is None else x[idx]


def _dedupe(trials: list[dict]) -> list[dict]:
    seen, out = set(), []
    for t in trials:
        key = repr(sorted(t["params"].items()))
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def _score_all(name, trials, folds, ctx, n_jobs):
    if name in clf.CPU_CLASSIFIERS and n_jobs != 1:
        return joblib.Parallel(n_jobs=n_jobs)(
            joblib.delayed(score_trial)(name, t, folds, ctx) for t in trials
        )
    return [score_trial(name, t, folds, ctx) for t in trials]


def _at_boundary(name: str, best: dict, pca_dims: list[int]) -> list[str]:
    """Hyper-parameters whose best value sits at the edge of the search space."""
    edges = []
    if best["pca_dim"] in (min(pca_dims), max(pca_dims)):
        edges.append("pca_dim")
    bounds = {
        "lr": {"C": (1e-4, 1e2)},
        "svm": {"C": (1e-2, 1e3), "gamma": (1e-4, 1e1)},
        "knn": {"n_neighbors": (1, 101)},
    }.get(name, {})
    for key, (low, high) in bounds.items():
        value = best["params"][key]
        if value <= low * 1.5 or value >= high / 1.5:
            edges.append(key)
    return edges


def gather_files(files: dict[str, bytes | str], runtime: Runtime) -> dict[str, bytes | str]:
    """Collect every process's files on the main process (gloo, so no GPU memory is used)."""
    if not runtime.distributed:
        return files
    group = dist.new_group(backend="gloo", timeout=DIST_TIMEOUT)
    gathered: list | None = [None] * runtime.world_size if runtime.is_main else None
    dist.gather_object(files, gathered, dst=0, group=group)
    if not runtime.is_main:
        return {}
    merged: dict[str, bytes | str] = {}
    for part in gathered:
        merged.update(part)
    return merged


def write_files(root: Path, files: dict[str, bytes | str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
