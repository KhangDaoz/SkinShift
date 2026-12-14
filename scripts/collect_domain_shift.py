"""S3 (E1): choose a classifier per backbone and domain, pick the main backbone, score H1 and H3."""

import itertools
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skinshift.data.common import CLASSES
from skinshift.data.loading import load_splits
from skinshift.evaluation.metrics import bootstrap, classification_metrics, compare, evaluate
from skinshift.evaluation.plots import SERIES, grouped_bars, save
from skinshift.evaluation.prior import adjust, smoothed_prior
from skinshift.evaluation.results import (
    PROBA_COLUMNS,
    choose,
    load_best,
    load_predictions,
    model_dirs,
    part,
    proba,
)
from skinshift.runtime import base_parser, finish_run, start_run, write_json

SETTINGS = ("shift", "baseline")


def find_backbones(inputs) -> list[str]:
    names = set()
    for directory in inputs:
        for best in directory.glob("*/shift/*/best.json"):
            names.add(best.parts[-4])
    return sorted(names)


def prior_adjusted(predictions: pd.DataFrame, source: np.ndarray, target: np.ndarray):
    adjusted = predictions.copy()
    p = adjust(proba(predictions), source, target)
    adjusted[PROBA_COLUMNS] = p
    adjusted["y_pred"] = p.argmax(1)
    return adjusted


def main() -> None:
    args = base_parser(__doc__).parse_args()
    run = start_run(args)
    cfg, log, out = run.config, run.log, run.output_dir
    n_boot, seed = cfg["n_bootstrap"], run.seed
    frame = load_splits(args.inputs)
    pad_train = frame[(frame["domain"] == "pad_ufes20") & (frame["split"] == "train")]
    target_prior = smoothed_prior(pad_train["label"].to_numpy(), len(CLASSES))
    backbones = find_backbones(args.inputs)
    if not backbones:
        raise FileNotFoundError("No train_domain_shift results in --inputs")
    log.info("Backbones: %s", backbones)

    chosen, selection, metrics = {}, {}, {"target_prior": target_prior, "backbones": {}}
    test_rows = {}
    for backbone in backbones:
        chosen[backbone] = {}
        for setting in SETTINGS:
            dirs = model_dirs(args.inputs, f"{backbone}/{setting}")
            selection[f"{backbone}/{setting}"] = {d.name: load_best(d)["score"] for d in dirs}
            best_dir = choose(dirs)
            best = load_best(best_dir)
            chosen[backbone][setting] = best
            (out / "chosen" / backbone).mkdir(parents=True, exist_ok=True)
            shutil.copy(best_dir / "predictions.csv", out / "chosen" / backbone / f"{setting}.csv")
            log.info("%s/%s: %s (%.4f)", backbone, setting, best["classifier"], best["score"])

        shift = load_predictions(out / "chosen" / backbone / "shift.csv")
        base = load_predictions(out / "chosen" / backbone / "baseline.csv")
        source = np.asarray(chosen[backbone]["shift"]["source_prior"])
        shift_prior = prior_adjusted(shift, source, target_prior)
        shift_prior.to_csv(out / "chosen" / backbone / "shift_prior.csv", index=False)
        entry = {
            "shift_classifier": chosen[backbone]["shift"]["classifier"],
            "baseline_classifier": chosen[backbone]["baseline"]["classifier"],
            "shift_val_ham10000": evaluate(*_ypg(part(shift, "ham10000", "val")), n_boot, seed),
            "baseline_cv_score": chosen[backbone]["baseline"]["score"],
        }
        if args.evaluate_test:
            s = part(shift, "pad_ufes20", "test")
            sp = part(shift_prior, "pad_ufes20", "test")
            b = part(base, "pad_ufes20", "test")
            if not (s["id"].equals(b["id"]) and s["id"].equals(sp["id"])):
                raise ValueError("Shift and baseline predictions are not on the same test rows")
            y, groups = s["y_true"].to_numpy(), s["group"].to_numpy()
            test_rows[backbone] = (
                y,
                groups,
                s["y_pred"].to_numpy(),
                sp["y_pred"].to_numpy(),
                b["y_pred"].to_numpy(),
            )
            entry["test"] = {
                "ham10000_shift": evaluate(*_ypg(part(shift, "ham10000", "test")), n_boot, seed),
                "pad_shift": evaluate(y, s["y_pred"].to_numpy(), groups, n_boot, seed),
                "pad_shift_prior": evaluate(y, sp["y_pred"].to_numpy(), groups, n_boot, seed),
                "pad_baseline": evaluate(y, b["y_pred"].to_numpy(), groups, n_boot, seed),
                "drop_baseline_minus_shift": compare(
                    y, b["y_pred"].to_numpy(), s["y_pred"].to_numpy(), groups, n_boot, seed
                ),
                "drop_baseline_minus_shift_prior": compare(
                    y, b["y_pred"].to_numpy(), sp["y_pred"].to_numpy(), groups, n_boot, seed
                ),
                "prior_gain": compare(
                    y, sp["y_pred"].to_numpy(), s["y_pred"].to_numpy(), groups, n_boot, seed
                ),
                "all_classifiers_pad_test": _all_classifiers(args.inputs, backbone),
            }
        metrics["backbones"][backbone] = entry

    main_backbone = max(backbones, key=lambda bb: chosen[bb]["shift"]["score"])
    write_json(
        out / "main_backbone.json",
        {
            "backbone": main_backbone,
            "classifier": chosen[main_backbone]["shift"]["classifier"],
            "selection": "balanced accuracy on ham10000/val of the chosen shift model",
            "candidates": {bb: chosen[bb]["shift"]["score"] for bb in backbones},
        },
    )
    log.info("Main backbone: %s", main_backbone)
    metrics["main_backbone"] = main_backbone
    metrics["selection_scores"] = selection
    if args.evaluate_test and len(backbones) > 1:
        metrics["h3_drop_differences"] = _drop_differences(test_rows, n_boot, seed)
    write_json(out / "metrics.json", metrics)
    figures(out, args.inputs, backbones, chosen, metrics, args.evaluate_test)
    finish_run(run)


def _ypg(rows: pd.DataFrame):
    return rows["y_true"].to_numpy(), rows["y_pred"].to_numpy(), rows["group"].to_numpy()


def _all_classifiers(inputs, backbone: str) -> dict:
    """Point estimates on PAD-UFES-20 test for every classifier (descriptive only)."""
    out = {}
    for setting in SETTINGS:
        for d in model_dirs(inputs, f"{backbone}/{setting}"):
            rows = part(load_predictions(d), "pad_ufes20", "test")
            out[f"{setting}/{d.name}"] = classification_metrics(
                rows["y_true"].to_numpy(), rows["y_pred"].to_numpy()
            )["balanced_accuracy"]
    return out


def _drop_differences(test_rows: dict, n_boot: int, seed: int) -> dict:
    """H3: paired difference of the balanced-accuracy drop between two backbones."""
    out = {}
    names = sorted(test_rows)
    y, groups = test_rows[names[0]][0], test_rows[names[0]][1]
    for a, b in itertools.combinations(names, 2):

        def stat(w, a=a, b=b):
            drops = {}
            for name in (a, b):
                _, _, s, sp, base = test_rows[name]
                ba = lambda p: classification_metrics(y, p, w)["balanced_accuracy"]  # noqa: E731
                drops[name] = (ba(base) - ba(s), ba(base) - ba(sp))
            return {
                "drop": drops[a][0] - drops[b][0],
                "drop_after_prior": drops[a][1] - drops[b][1],
            }

        out[f"{a} - {b}"] = bootstrap(stat, groups, n_boot, seed)
    return out


def figures(out, inputs, backbones, chosen, metrics, evaluate_test) -> None:
    fig_dir = out / "figures"
    main = metrics["main_backbone"]
    # Sensitivity to PCA dimension: best selection score per dimension, per classifier.
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, setting in zip(axes, SETTINGS, strict=True):
        for i, d in enumerate(model_dirs(inputs, f"{main}/{setting}")):
            trials = pd.read_csv(d / "trials.csv")
            if trials["pca_dim"].isna().all() or len(trials) < 2:
                continue
            best = trials.groupby("pca_dim")["score"].max()
            ax.plot(best.index, best.values, marker="o", color=SERIES[i], label=d.name)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("PCA dimensions")
        ax.set_title(f"{main}, {setting}")
    axes[0].set_ylabel("Best balanced accuracy (selection)")
    axes[1].legend(loc="lower right")
    save(fig, fig_dir / "e1_pca_sensitivity.png")

    # Learning curves of the chosen classifier per backbone.
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, setting in zip(axes, SETTINGS, strict=True):
        for i, bb in enumerate(backbones):
            clf = chosen[bb][setting]["classifier"]
            path = next(
                (
                    d / "learning_curve.csv"
                    for d in model_dirs(inputs, f"{bb}/{setting}")
                    if d.name == clf
                ),
                None,
            )
            if path is None or not path.exists():
                continue
            curve = pd.read_csv(path).groupby("fraction")[["eval_ba", "fit_ba"]].mean()
            ax.plot(
                curve.index, curve["eval_ba"], marker="o", color=SERIES[i], label=f"{bb} ({clf})"
            )
            ax.plot(curve.index, curve["fit_ba"], ls="--", color=SERIES[i], lw=1)
        ax.set_xlabel("Fraction of train groups")
        ax.set_title(f"{setting} (solid: selection, dashed: train)")
    axes[0].set_ylabel("Balanced accuracy")
    axes[1].legend(loc="lower right", fontsize=7)
    save(fig, fig_dir / "e1_learning_curves.png")

    if not evaluate_test:
        return
    rows = {
        "HAM10000 test (shift)": "ham10000_shift",
        "PAD test (shift)": "pad_shift",
        "PAD test (shift + prior)": "pad_shift_prior",
        "PAD test (baseline)": "pad_baseline",
    }
    fig, ax = plt.subplots(figsize=(8, 3.2))
    grouped_bars(
        ax,
        backbones,
        {
            label: [metrics["backbones"][bb]["test"][key]["balanced_accuracy"] for bb in backbones]
            for label, key in rows.items()
        },
        "Balanced accuracy",
    )
    ax.set_ylim(0, 1)
    save(fig, fig_dir / "e1_balanced_accuracy.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    grouped_bars(
        ax,
        list(CLASSES),
        {
            bb: [
                metrics["backbones"][bb]["test"]["drop_baseline_minus_shift"][f"recall_{c}"]
                for c in CLASSES
            ]
            for bb in backbones
        },
        "Recall drop (baseline - shift)",
    )
    ax.axhline(0, color=TEXT_COLOR, lw=0.8)
    save(fig, fig_dir / "e1_recall_drop.png")


TEXT_COLOR = "#191919"


if __name__ == "__main__":
    main()
