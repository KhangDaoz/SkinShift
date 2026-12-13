"""Collect E1: best classifier per backbone and domain, PAD-UFES-20 test metrics with group
bootstrap CIs, performance drop, prior shift adjustment, backbone comparison and the choice of
the main backbone for E2 and E3 (K1)."""

import itertools
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skinshift.data.common import CLASSES
from skinshift.evaluation.metrics import bootstrap_metrics, point_metrics
from skinshift.evaluation.prior import adjust, class_prior
from skinshift.evaluation.results import align, load_results, pick_best, predictions, proba
from skinshift.features.backbones import PYTORCH_BACKBONES
from skinshift.runtime import base_parser, load_config, start_run, write_json


def main() -> None:
    args = base_parser(__doc__, evaluate_test=True).parse_args()
    config = load_config(args.config, args.smoke)
    log = start_run(args, config, inputs=[])
    out = args.output_dir
    table = load_results(args.inputs, ["shift", "baseline"])
    chosen = pick_best(table)
    write_json(out / "all_classifiers.json", _records(table))
    write_json(out / "chosen.json", _records(chosen))

    # Main backbone: best HAM10000 validation score of the shift model, PyTorch backbones only.
    shift = chosen[chosen["job"] == "shift"].set_index("backbone")
    candidates = shift.loc[[b for b in PYTORCH_BACKBONES if b in shift.index]]
    main_bb = str(candidates["selection_score"].idxmax())
    main = {
        "backbone": main_bb,
        "classifier": shift.loc[main_bb, "classifier"],
        "selection_score": float(shift.loc[main_bb, "selection_score"]),
        "rule": "highest HAM10000 val balanced accuracy of the shift model, PyTorch backbones",
    }
    write_json(out / "main_backbone.json", main)
    log.info("Main backbone %s", main)

    # Copy the chosen predictions so E3 and error analysis need only this output.
    for row in chosen.itertuples():
        dest = out / "chosen" / row.backbone / f"{row.job}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(row.dir / "predictions.csv", dest)
        shutil.copy(row.dir / "best.json", dest.with_suffix(".json"))

    _plot_sensitivity(table, out)
    if not args.evaluate_test:
        log.info("No --evaluate-test: test metrics skipped. Done")
        return

    metrics = {"main_backbone": main, "pad_test": {}, "ham_test": {}, "all_classifiers": {}}
    preds, groups, y = {}, None, None
    target_prior = None
    for row in chosen.itertuples():
        frame = predictions(row.dir)
        part = align({"m": frame}, "test", "pad_ufes20")["m"]
        key = f"{row.backbone}/{row.job}"
        preds[key] = part["pred"].to_numpy()
        if y is None:
            y, groups = part["label"].to_numpy(), part["group"].to_numpy()
        elif not np.array_equal(y, part["label"].to_numpy()):
            raise ValueError("PAD-UFES-20 test rows differ between results.")
        if row.job == "shift":
            if target_prior is None:
                target_prior = _pad_train_prior(table)
            adjusted = adjust(proba(part), np.array(row.source_prior), target_prior)
            preds[f"{row.backbone}/shift_prior_adjusted"] = adjusted.argmax(axis=1)
            ham = align({"m": frame}, "test", "ham10000")["m"]
            metrics["ham_test"][row.backbone] = bootstrap_metrics(
                ham["label"].to_numpy(),
                {"shift": ham["pred"].to_numpy()},
                ham["group"].to_numpy(),
                n_boot=int(config["n_boot"]),
                seed=int(config["seed"]),
            )["models"]["shift"]
    backbones = sorted(chosen["backbone"].unique())
    contrasts = {}
    for b in backbones:
        contrasts[f"drop/{b}"] = {f"{b}/baseline": 1, f"{b}/shift": -1}
        contrasts[f"drop_prior_adjusted/{b}"] = {
            f"{b}/baseline": 1,
            f"{b}/shift_prior_adjusted": -1,
        }
    for a, b in itertools.combinations(backbones, 2):
        contrasts[f"drop/{a} - drop/{b}"] = {
            f"{a}/baseline": 1,
            f"{a}/shift": -1,
            f"{b}/baseline": -1,
            f"{b}/shift": 1,
        }
    metrics["pad_test"] = bootstrap_metrics(
        y, preds, groups, int(config["n_boot"]), int(config["seed"]), contrasts=contrasts
    )
    metrics["target_prior"] = target_prior.tolist()
    for row in table.itertuples():
        part = align({"m": predictions(row.dir)}, "test", "pad_ufes20")["m"]
        metrics["all_classifiers"][f"{row.backbone}/{row.job}/{row.classifier}"] = {
            "selection_score": row.selection_score,
            **point_metrics(part["label"].to_numpy(), part["pred"].to_numpy()),
        }
    write_json(out / "metrics.json", metrics)
    _plot_test(metrics, backbones, out)
    log.info("Done")


def _pad_train_prior(table: pd.DataFrame) -> np.ndarray:
    """Class prior of PAD-UFES-20 train with add-one smoothing (ADR 0005)."""
    counts = np.array(table[table["job"] == "baseline"].iloc[0]["train_counts"], dtype=int)
    return class_prior(np.repeat(np.arange(len(CLASSES)), counts), len(CLASSES), 1.0)


def _records(table: pd.DataFrame) -> list[dict]:
    return [
        {k: (str(v) if k == "dir" else v) for k, v in row.items()}
        for row in table.to_dict(orient="records")
    ]


def _plot_sensitivity(table: pd.DataFrame, out) -> None:
    """Selection score against PCA dimension, best trial per dimension."""
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    for job in ("shift", "baseline"):
        part = table[table["job"] == job]
        classifiers = sorted(part["classifier"].unique())
        fig, axes = plt.subplots(
            1, len(classifiers), figsize=(3.2 * len(classifiers), 3), sharey=True, squeeze=False
        )
        for ax, name in zip(axes[0], classifiers, strict=True):
            for row in part[part["classifier"] == name].itertuples():
                trials = pd.read_csv(row.dir / "trials.csv").dropna(subset=["pca_dim"])
                if trials.empty:
                    continue
                curve = trials.groupby("pca_dim")["score"].max()
                ax.plot(curve.index, curve.values, marker="o", label=row.backbone)
            ax.set_xscale("log", base=2)
            ax.set_title(name)
            ax.set_xlabel("PCA dimension")
        axes[0][0].set_ylabel("Balanced accuracy (selection)")
        axes[0][-1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / f"e1_pca_sensitivity_{job}.png", dpi=150)
        plt.close(fig)


def _plot_test(metrics: dict, backbones: list[str], out) -> None:
    models = metrics["pad_test"]["models"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    width = 0.38
    for i, job in enumerate(("shift", "baseline")):
        vals = [models[f"{b}/{job}"]["balanced_accuracy"] for b in backbones]
        x = np.arange(len(backbones)) + (i - 0.5) * width
        err = [[v["value"] - v["ci_low"] for v in vals], [v["ci_high"] - v["value"] for v in vals]]
        label = "trained on HAM10000" if job == "shift" else "trained on PAD-UFES-20"
        ax.bar(x, [v["value"] for v in vals], width, yerr=err, capsize=3, label=label)
    ax.set_xticks(np.arange(len(backbones)), backbones, rotation=20, fontsize=8)
    ax.set_ylabel("Balanced accuracy, PAD-UFES-20 test")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures" / "e1_balanced_accuracy.png", dpi=150)
    plt.close(fig)
    drops = np.array(
        [
            [metrics["pad_test"]["contrasts"][f"drop/{b}"][f"recall/{c}"]["value"] for c in CLASSES]
            for b in backbones
        ]
    )
    fig, ax = plt.subplots(figsize=(6, 3.5))
    im = ax.imshow(drops, cmap="Reds", vmin=min(0, np.nanmin(drops)))
    ax.set_xticks(range(len(CLASSES)), CLASSES, fontsize=8)
    ax.set_yticks(range(len(backbones)), backbones, fontsize=8)
    for (i, j), v in np.ndenumerate(drops):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="Recall drop (baseline - shift)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "e1_recall_drop.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
