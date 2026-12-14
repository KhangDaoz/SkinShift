"""S7: error analysis: confusion matrices, subgroups, domain separation, and error cases."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from skinshift.data.common import CLASSES
from skinshift.data.loading import load_features, load_splits
from skinshift.evaluation.metrics import classification_metrics, confusion, subgroup_metrics
from skinshift.evaluation.plots import SERIES, grouped_bars, save
from skinshift.evaluation.results import load_predictions, part
from skinshift.runtime import (
    base_parser,
    find_input,
    find_inputs,
    finish_run,
    read_json,
    start_run,
    write_json,
)


def age_group(age: pd.Series) -> np.ndarray:
    return np.select([age < 50, age < 70, age >= 70], ["<50", "50-69", ">=70"], "missing")


def fitzpatrick_group(value: pd.Series) -> np.ndarray:
    return np.select([value <= 2, value == 3, value >= 4], ["I-II", "III", "IV-VI"], "missing")


def main() -> None:
    args = base_parser(__doc__).parse_args()
    run = start_run(args)
    cfg, log, out = run.config, run.log, run.output_dir
    if not args.evaluate_test:
        raise SystemExit("Error analysis reads the test predictions; run with --evaluate-test.")
    n_boot, seed = cfg["n_bootstrap"], run.seed
    frame = load_splits(args.inputs)
    main_bb = read_json(find_input(args.inputs, "main_backbone.json"))["backbone"]
    backbones = sorted({p.parent.name for p in find_inputs(args.inputs, "chosen/*/shift.csv")})
    log.info("Main backbone %s, all backbones %s", main_bb, backbones)
    models = {}
    for bb in backbones:
        for setting in ("shift", "baseline"):
            preds = load_predictions(find_input(args.inputs, f"chosen/{bb}/{setting}.csv"))
            models[f"{bb}/{setting}"] = part(preds, "pad_ufes20", "test")
    test = frame.loc[models[f"{main_bb}/shift"]["id"]].reset_index(drop=True)
    y, groups = test["label"].to_numpy(), test["group"].to_numpy()
    metrics: dict = {"backbone": main_bb}

    # 1. Confusion matrices of the two E1 models side by side.
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    metrics["confusion"] = {}
    for ax, setting in zip(axes, ("shift", "baseline"), strict=True):
        pred = models[f"{main_bb}/{setting}"]["y_pred"].to_numpy()
        cm = confusion(y, pred)
        metrics["confusion"][setting] = cm.astype(int).tolist()
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(
                    j,
                    i,
                    f"{norm[i, j]:.2f}\n({int(cm[i, j])})",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if norm[i, j] > 0.6 else "#191919",
                )
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.grid(False)
        ax.set_xlabel("Predicted")
        ax.set_title(
            {"shift": "Trained on HAM10000", "baseline": "Trained on PAD-UFES-20"}[setting]
        )
    axes[0].set_ylabel("True")
    save(fig, out / "figures" / "errors_confusion.png")

    # 2. Subgroups of the PAD-UFES-20 test split.
    subgroups = {
        "sharpness_tertile": test["sharpness_tertile"].to_numpy(),
        "fitzpatrick": fitzpatrick_group(test["fitspatrick"]),
        "age": age_group(test["age"]),
        "location": test["location"].to_numpy(),
        "biopsied": np.where(test["biopsed"], "yes", "no"),
    }
    metrics["subgroups"] = {}
    for setting in ("shift", "baseline"):
        pred = models[f"{main_bb}/{setting}"]["y_pred"].to_numpy()
        metrics["subgroups"][setting] = {
            name: subgroup_metrics(y, pred, groups, values, n_boot, seed)
            for name, values in subgroups.items()
        }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, name, order in zip(
        axes,
        ("sharpness_tertile", "fitzpatrick"),
        (["low", "mid", "high"], ["I-II", "III", "IV-VI", "missing"]),
        strict=True,
    ):
        order = [o for o in order if o in metrics["subgroups"]["shift"][name]]
        grouped_bars(
            ax,
            [f"{o}\n(n={metrics['subgroups']['shift'][name][o]['n']})" for o in order],
            {
                s: [metrics["subgroups"][s][name][o]["metrics"]["balanced_accuracy"] for o in order]
                for s in ("shift", "baseline")
            },
            "Balanced accuracy",
        )
        ax.set_title(name.replace("_", " "))
        ax.set_ylim(0, 1)
    save(fig, out / "figures" / "errors_subgroups.png")

    # 3. ACK versus SCC inside the merged AK/SCC class.
    akscc = test["label_name"].eq("AK/SCC").to_numpy()
    metrics["ack_vs_scc_recall"] = {
        setting: {
            orig: float(
                (
                    models[f"{main_bb}/{setting}"]["y_pred"].to_numpy()[
                        akscc & (test["original_label"] == orig).to_numpy()
                    ]
                    == 0
                ).mean()
            )
            for orig in ("ACK", "SCC")
        }
        for setting in ("shift", "baseline")
    }

    # 4. Domain separation per backbone: UMAP and a domain classifier.
    metrics["domain_separation"] = domain_separation(args.inputs, frame, backbones, cfg, out, seed)

    # 5. Confident errors of the shift model, and cases every model gets wrong.
    shift = models[f"{main_bb}/shift"]
    proba = shift[[f"p_{c}" for c in CLASSES]].to_numpy()
    wrong = shift["y_pred"].to_numpy() != y
    cases = test.assign(
        y_pred=[CLASSES[i] for i in shift["y_pred"]],
        confidence=proba.max(1),
        p_true=proba[np.arange(len(y)), y],
    )
    columns = [
        "id",
        "group",
        "label_name",
        "original_label",
        "y_pred",
        "confidence",
        "p_true",
        "sharpness",
        "sharpness_tertile",
        "biopsed",
        "fitspatrick",
        "age",
        "location",
        "path",
    ]
    confident = cases[wrong].sort_values("confidence", ascending=False)[columns]
    confident.head(cfg["n_confident"]).to_csv(out / "confident_errors.csv", index=False)
    thumbnails(confident.head(cfg["n_thumbnails"]), out / "figures" / "errors_confident_cases.png")

    all_wrong = np.all([m["y_pred"].to_numpy() != y for m in models.values()], axis=0)
    cases[all_wrong][columns].to_csv(out / "all_models_wrong.csv", index=False)
    metrics["all_models_wrong"] = {
        "models": list(models),
        "n": int(all_wrong.sum()),
        "share": float(all_wrong.mean()),
        "biopsied_share_all_wrong": float(test["biopsed"][all_wrong].mean())
        if all_wrong.any()
        else None,
        "biopsied_share_test": float(test["biopsed"].mean()),
        "by_class": {c: int((all_wrong & (y == i)).sum()) for i, c in enumerate(CLASSES)},
    }
    metrics["confident_errors"] = {
        "n_wrong": int(wrong.sum()),
        "mean_confidence_wrong": float(proba.max(1)[wrong].mean()),
        "mean_confidence_right": float(proba.max(1)[~wrong].mean()),
        "share_wrong_above_0.9": float((proba.max(1)[wrong] > 0.9).mean()),
    }
    metrics["ba_check"] = classification_metrics(y, shift["y_pred"].to_numpy())["balanced_accuracy"]
    write_json(out / "metrics.json", metrics)
    finish_run(run)


def domain_separation(inputs, frame, backbones, cfg, out, seed) -> dict:
    import umap

    result = {}
    domain = (frame["domain"] == "pad_ufes20").to_numpy().astype(int)
    labels, groups = frame["label"].to_numpy(), frame["group"].to_numpy()
    rng = np.random.default_rng(seed)
    n = min(cfg["umap_max_points"], len(frame))
    sample = np.sort(rng.choice(len(frame), n, replace=False))
    fig, axes = plt.subplots(1, len(backbones), figsize=(3 * len(backbones), 3), squeeze=False)
    for ax, bb in zip(axes[0], backbones, strict=True):
        X = load_features(inputs, bb, frame.index)
        aucs = []
        folds = StratifiedGroupKFold(
            n_splits=cfg["domain_cv_folds"], shuffle=True, random_state=seed
        )
        strata = domain * len(CLASSES) + labels
        for fit_idx, eval_idx in folds.split(X, strata, groups):
            model = make_pipeline(
                StandardScaler(),
                PCA(n_components=min(cfg["domain_pca_dim"], len(fit_idx) - 1), random_state=seed),
                LogisticRegression(max_iter=2000, class_weight="balanced"),
            )
            model.fit(X[fit_idx], domain[fit_idx])
            aucs.append(roc_auc_score(domain[eval_idx], model.predict_proba(X[eval_idx])[:, 1]))
        result[bb] = {
            "domain_auc_mean": float(np.mean(aucs)),
            "domain_auc_std": float(np.std(aucs)),
            "folds": aucs,
        }
        embedding = umap.UMAP(n_neighbors=cfg["umap_neighbors"], random_state=seed).fit_transform(
            X[sample]
        )
        for d, name in enumerate(("HAM10000", "PAD-UFES-20")):
            mask = domain[sample] == d
            ax.scatter(
                *embedding[mask].T, s=2, color=SERIES[d], label=name, alpha=0.6, linewidths=0
            )
        ax.set_title(f"{bb}\ndomain AUC {np.mean(aucs):.3f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    axes[0][0].legend(markerscale=4, fontsize=7, loc="best")
    save(fig, out / "figures" / "errors_umap_domains.png")
    return result


def thumbnails(cases: pd.DataFrame, path) -> None:
    if cases.empty:
        return
    cols = 4
    rows = int(np.ceil(len(cases) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, case) in zip(axes.flat, cases.iterrows(), strict=False):
        with Image.open(case["path"]) as image:
            image = image.convert("RGB")
            image.thumbnail((256, 256))
            ax.imshow(image)
        ax.set_title(
            f"true {case['original_label']} → {case['y_pred']}\np={case['confidence']:.2f}, "
            f"{case['sharpness_tertile']} sharpness",
            fontsize=7,
        )
    save(fig, path)


if __name__ == "__main__":
    main()
