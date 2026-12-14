"""S5 (E2): does clinical information help, overall and on sharp versus blurry images (H2)?"""

import shutil

import matplotlib.pyplot as plt
import numpy as np

from skinshift.data.common import CLASSES
from skinshift.data.loading import load_splits
from skinshift.evaluation.metrics import bootstrap, classification_metrics
from skinshift.evaluation.plots import grouped_bars, save
from skinshift.evaluation.results import choose, load_best, load_predictions, model_dirs, part
from skinshift.runtime import base_parser, finish_run, start_run, write_json

CONTEXTS = ("shift", "in_domain")
INPUTS = ("image", "clinical", "both")
SUBGROUPS = ("all", "sharp", "blurry")


def find_setting_dirs(inputs, setting: str) -> list:
    dirs = []
    for prefix in {p.parent.name for d in inputs for p in d.glob(f"*/{setting}")}:
        dirs.extend(model_dirs(inputs, f"{prefix}/{setting}"))
    return dirs


def main() -> None:
    args = base_parser(__doc__).parse_args()
    run = start_run(args)
    cfg, log, out = run.config, run.log, run.output_dir
    n_boot, seed = cfg["n_bootstrap"], run.seed
    frame = load_splits(args.inputs)
    chosen, preds = {}, {}
    (out / "chosen").mkdir()
    for context in CONTEXTS:
        for kind in INPUTS:
            setting = f"{context}-{kind}"
            best_dir = choose(find_setting_dirs(args.inputs, setting))
            chosen[setting] = {**load_best(best_dir), "directory": str(best_dir)}
            shutil.copy(best_dir / "predictions.csv", out / "chosen" / f"{setting}.csv")
            preds[setting] = load_predictions(best_dir)
            log.info(
                "%s: %s (%.4f)", setting, chosen[setting]["classifier"], chosen[setting]["score"]
            )
    write_json(out / "chosen.json", chosen)
    metrics = {
        "selection": {
            s: {"classifier": c["classifier"], "score": c["score"]} for s, c in chosen.items()
        }
    }
    if args.evaluate_test:
        metrics["test"] = test_metrics(frame, preds, n_boot, seed)
        figure(metrics["test"], out / "figures" / "e2_balanced_accuracy.png")
    write_json(out / "metrics.json", metrics)
    finish_run(run)


def test_metrics(frame, preds, n_boot: int, seed: int) -> dict:
    rows = {s: part(p, "pad_ufes20", "test") for s, p in preds.items()}
    ids = next(iter(rows.values()))["id"]
    if any(not r["id"].equals(ids) for r in rows.values()):
        raise ValueError("Settings were not scored on the same test rows")
    y = rows["shift-image"]["y_true"].to_numpy()
    groups = rows["shift-image"]["group"].to_numpy()
    sharp = frame.loc[ids, "sharpness_group"].to_numpy()
    masks = {"all": np.ones(len(y), bool), "sharp": sharp == "sharp", "blurry": sharp == "blurry"}
    pred = {s: r["y_pred"].to_numpy() for s, r in rows.items()}

    def stat(w: np.ndarray) -> dict:
        values = {}
        for setting, p in pred.items():
            for sub, mask in masks.items():
                m = classification_metrics(y, p, w * mask)
                values[f"{setting}|{sub}|balanced_accuracy"] = m["balanced_accuracy"]
                values[f"{setting}|{sub}|macro_f1"] = m["macro_f1"]
        for context in CONTEXTS:
            for other in ("both", "clinical"):
                for metric in ("balanced_accuracy", "macro_f1"):
                    for sub in SUBGROUPS:
                        values[f"gain {context}-{other} - {context}-image|{sub}|{metric}"] = (
                            values[f"{context}-{other}|{sub}|{metric}"]
                            - values[f"{context}-image|{sub}|{metric}"]
                        )
                    values[f"gain {context}-{other} - {context}-image|blurry - sharp|{metric}"] = (
                        values[f"gain {context}-{other} - {context}-image|blurry|{metric}"]
                        - values[f"gain {context}-{other} - {context}-image|sharp|{metric}"]
                    )
        return values

    flat = bootstrap(stat, groups, n_boot, seed)
    nested: dict = {}
    for key, value in flat.items():
        name, sub, metric = key.split("|")
        nested.setdefault(name, {}).setdefault(sub, {})[metric] = value
    nested["class_counts"] = {
        sub: {c: int((y[mask] == i).sum()) for i, c in enumerate(CLASSES)}
        for sub, mask in masks.items()
    }
    nested["per_class_recall_all"] = {
        s: {c: classification_metrics(y, p)[f"recall_{c}"] for c in CLASSES}
        for s, p in pred.items()
    }
    return nested


def figure(test: dict, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, context in zip(axes, CONTEXTS, strict=True):
        grouped_bars(
            ax,
            list(SUBGROUPS),
            {
                kind: [test[f"{context}-{kind}"][sub]["balanced_accuracy"] for sub in SUBGROUPS]
                for kind in INPUTS
            },
            "Balanced accuracy, PAD-UFES-20 test",
        )
        ax.set_title(
            {"shift": "Trained on HAM10000", "in_domain": "Trained on PAD-UFES-20"}[context]
        )
        ax.set_ylim(0, 1)
    axes[1].set_ylabel("")
    save(fig, path)


if __name__ == "__main__":
    main()
