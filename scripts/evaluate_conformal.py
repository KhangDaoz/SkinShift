"""S6 (E3): does conformal coverage hold after the domain shift (H4)?"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skinshift.data.common import CLASSES
from skinshift.evaluation.conformal import (
    conformal_quantile,
    mondrian_quantiles,
    prediction_sets,
    set_metrics,
    true_label_scores,
)
from skinshift.evaluation.metrics import bootstrap
from skinshift.evaluation.plots import SERIES, TEXT, grouped_bars, save
from skinshift.evaluation.results import load_predictions, part, proba
from skinshift.runtime import base_parser, find_input, finish_run, read_json, start_run, write_json

# name: (calibration domain/split, test domain/split, mondrian)
SCENARIOS = {
    "ham_val/ham_test": (("ham10000", "val"), ("ham10000", "test"), False),
    "ham_val/pad_test": (("ham10000", "val"), ("pad_ufes20", "test"), False),
    "pad_calib/pad_test": (("pad_ufes20", "calib"), ("pad_ufes20", "test"), False),
    "pad_calib_mondrian/pad_test": (("pad_ufes20", "calib"), ("pad_ufes20", "test"), True),
}


def thresholds(calib: pd.DataFrame, kind: str, alpha: float, mondrian: bool):
    scores = true_label_scores(proba(calib), calib["y_true"].to_numpy(), kind)
    if mondrian:
        return mondrian_quantiles(scores, calib["y_true"].to_numpy(), alpha, len(CLASSES))
    return conformal_quantile(scores, alpha)


def main() -> None:
    args = base_parser(__doc__).parse_args()
    run = start_run(args)
    cfg, log, out = run.config, run.log, run.output_dir
    if not args.evaluate_test:
        raise SystemExit("E3 scores coverage on the test splits; run with --evaluate-test.")
    main_backbone = read_json(find_input(args.inputs, "main_backbone.json"))["backbone"]
    predictions = load_predictions(find_input(args.inputs, f"chosen/{main_backbone}/shift.csv"))
    log.info("Main backbone: %s", main_backbone)
    scenarios = {k: v for k, v in SCENARIOS.items() if cfg["mondrian"] or not v[2]}
    alpha, n_boot, seed = cfg["alpha"], cfg["n_bootstrap"], run.seed
    metrics = {"backbone": main_backbone, "alpha": alpha, "scenarios": {}}
    curve_rows = []
    for name, (cal_key, test_key, mondrian) in scenarios.items():
        calib, test = part(predictions, *cal_key), part(predictions, *test_key)
        y, groups = test["y_true"].to_numpy(), test["group"].to_numpy()
        metrics["scenarios"][name] = {
            "n_calibration": len(calib),
            "n_calibration_per_class": {
                c: int((calib["y_true"] == i).sum()) for i, c in enumerate(CLASSES)
            },
            "n_test": len(test),
        }
        for kind in cfg["scores"]:
            threshold = thresholds(calib, kind, alpha, mondrian)
            sets = prediction_sets(proba(test), threshold, kind)
            result = bootstrap(
                lambda w, sets=sets, y=y: set_metrics(sets, y, w, CLASSES), groups, n_boot, seed
            )
            metrics["scenarios"][name][kind] = {"threshold": threshold, **result}
            log.info(
                "%s %s: coverage %.3f, size %.2f",
                name,
                kind,
                result["coverage"]["value"],
                result["set_size"]["value"],
            )
            for a in cfg["alpha_curve"]:
                t = thresholds(calib, kind, a, mondrian)
                m = set_metrics(prediction_sets(proba(test), t, kind), y, classes=CLASSES)
                curve_rows.append({"scenario": name, "score": kind, "alpha": a, **m})
    curve = pd.DataFrame(curve_rows)
    curve.to_csv(out / "alpha_curve.csv", index=False)
    write_json(out / "metrics.json", metrics)
    figures(metrics, curve, cfg, out / "figures")
    finish_run(run)


def figures(metrics: dict, curve: pd.DataFrame, cfg: dict, fig_dir) -> None:
    names = list(metrics["scenarios"])
    labels = [n.replace("/", "\n→ ") for n in names]
    target = 1 - metrics["alpha"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, ylabel in zip(
        axes, ("coverage", "set_size"), ("Coverage", "Mean set size"), strict=True
    ):
        grouped_bars(
            ax,
            labels,
            {k.upper(): [metrics["scenarios"][n][k][key] for n in names] for k in cfg["scores"]},
            ylabel,
        )
        ax.tick_params(axis="x", labelsize=7)
    axes[0].axhline(target, color=TEXT, lw=1, ls="--")
    axes[0].set_ylim(0, 1.05)
    save(fig, fig_dir / "e3_coverage.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    grouped_bars(
        ax,
        list(CLASSES),
        {n: [metrics["scenarios"][n]["lac"][f"coverage_{c}"] for c in CLASSES] for n in names},
        "Coverage per class (LAC)",
    )
    ax.axhline(target, color=TEXT, lw=1, ls="--")
    ax.set_ylim(0, 1.05)
    save(fig, fig_dir / "e3_class_coverage.png")

    fig, axes = plt.subplots(1, len(cfg["scores"]), figsize=(8, 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, kind in zip(axes, cfg["scores"], strict=True):
        for i, n in enumerate(names):
            rows = curve[(curve["scenario"] == n) & (curve["score"] == kind)]
            ax.plot(1 - rows["alpha"], rows["coverage"], marker="o", color=SERIES[i], label=n)
        lims = [1 - max(cfg["alpha_curve"]), 1 - min(cfg["alpha_curve"])]
        ax.plot(lims, lims, color=TEXT, lw=1, ls="--")
        ax.set_xlabel("Target coverage 1 - α")
        ax.set_title(kind.upper())
    axes[0].set_ylabel("Empirical coverage")
    axes[-1].legend(fontsize=7, loc="lower right")
    save(fig, fig_dir / "e3_alpha_curve.png")


if __name__ == "__main__":
    main()
