"""Collect E2: best classifier per setting and input kind, PAD-UFES-20 test metrics overall and
on sharp and blurry images, with patient bootstrap CIs of the gain from clinical data (K2)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from skinshift.data.common import CLASSES
from skinshift.evaluation.metrics import bootstrap_metrics, confusion, from_confusion, group_index
from skinshift.evaluation.results import align, load_results, pick_best, predictions
from skinshift.models.search import INPUTS
from skinshift.runtime import base_parser, load_config, start_run, write_json

SETTINGS = ("shift", "in_domain")


def main() -> None:
    args = base_parser(__doc__, evaluate_test=True).parse_args()
    config = load_config(args.config, args.smoke)
    log = start_run(args, config, inputs=[])
    out = args.output_dir
    jobs = [f"{s}-{i}" for s in SETTINGS for i in INPUTS]
    table = load_results(args.inputs, jobs)
    chosen = pick_best(table)
    write_json(
        out / "chosen.json",
        [
            {k: str(v) if k == "dir" else v for k, v in r.items()}
            for r in chosen.to_dict(orient="records")
        ],
    )
    if not args.evaluate_test:
        log.info("No --evaluate-test: test metrics skipped. Done")
        return
    frames = {r.job: predictions(r.dir) for r in chosen.itertuples()}
    parts = align(frames, "test", "pad_ufes20")
    first = next(iter(parts.values()))
    y, groups = first["label"].to_numpy(), first["group"].to_numpy()
    sharpness = first["sharpness_group"].to_numpy()
    preds = {job: p["pred"].to_numpy() for job, p in parts.items()}
    contrasts = {}
    for s in SETTINGS:
        if f"{s}-both" in preds:
            contrasts[f"{s}: both - image"] = {f"{s}-both": 1, f"{s}-image": -1}
            contrasts[f"{s}: both - clinical"] = {f"{s}-both": 1, f"{s}-clinical": -1}
    metrics = {"chosen": {r.job: r.classifier for r in chosen.itertuples()}, "subsets": {}}
    for subset in ("all", "sharp", "blurry"):
        mask = np.ones(len(y), bool) if subset == "all" else sharpness == subset
        metrics["subsets"][subset] = bootstrap_metrics(
            y[mask],
            {k: v[mask] for k, v in preds.items()},
            groups[mask],
            int(config["n_boot"]),
            int(config["seed"]),
            contrasts=contrasts,
        )
        metrics["subsets"][subset]["class_counts"] = dict(
            zip(CLASSES, np.bincount(y[mask], minlength=len(CLASSES)).tolist(), strict=True)
        )
    # H2: gain from clinical data on blurry images minus the gain on sharp images, with a CI
    # from resampling patients of the whole test set (both subsets move together).
    members = group_index(groups)
    rng = np.random.default_rng(int(config["seed"]))
    for s in SETTINGS:
        if f"{s}-both" not in preds:
            continue
        both, image = preds[f"{s}-both"], preds[f"{s}-image"]

        def gain_diff(idx: np.ndarray, both=both, image=image) -> float:
            gains = {}
            for sub in ("sharp", "blurry"):
                m = idx[sharpness[idx] == sub]
                gains[sub] = (
                    from_confusion(confusion(y[m], both[m]))["balanced_accuracy"]
                    - from_confusion(confusion(y[m], image[m]))["balanced_accuracy"]
                )
            return gains["blurry"] - gains["sharp"]

        point = gain_diff(np.arange(len(y)))
        draws = []
        for _ in range(int(config["n_boot"])):
            pick = rng.integers(0, len(members), len(members))
            draws.append(gain_diff(np.concatenate([members[k] for k in pick])))
        low, high = np.nanpercentile(draws, [2.5, 97.5])
        metrics[f"{s}: gain blurry - gain sharp"] = {
            "value": point,
            "ci_low": float(low),
            "ci_high": float(high),
            "metric": "balanced_accuracy",
        }
    write_json(out / "metrics.json", metrics)
    _plot(metrics, out)
    log.info("Done")


def _plot(metrics: dict, out) -> None:
    (out / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, setting in zip(axes, SETTINGS, strict=True):
        width = 0.27
        for i, inputs in enumerate(INPUTS):
            job = f"{setting}-{inputs}"
            vals = [
                metrics["subsets"][sub]["models"].get(job, {}).get("balanced_accuracy")
                for sub in ("all", "sharp", "blurry")
            ]
            if any(v is None for v in vals):
                continue
            x = np.arange(3) + (i - 1) * width
            err = [
                [v["value"] - v["ci_low"] for v in vals],
                [v["ci_high"] - v["value"] for v in vals],
            ]
            ax.bar(x, [v["value"] for v in vals], width, yerr=err, capsize=3, label=inputs)
        ax.set_xticks(range(3), ["all", "sharp", "blurry"])
        ax.set_title(setting)
    axes[0].set_ylabel("Balanced accuracy, PAD-UFES-20 test")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures" / "e2_balanced_accuracy.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
