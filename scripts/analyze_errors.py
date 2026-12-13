"""Error analysis (P4): confusion matrices, subgroups, AK/SCC recall on ACK and SCC images,
UMAP of both domains, a domain classifier per backbone and the most confident errors."""

import json

import matplotlib

matplotlib.use("Agg")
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

from skinshift.data.common import CLASS_INDEX, CLASSES
from skinshift.data.loading import load_splits, split_files
from skinshift.evaluation.metrics import confusion, point_metrics
from skinshift.evaluation.results import PROBA_COLUMNS
from skinshift.models.experiment import load_features
from skinshift.runtime import (
    base_parser,
    find_input,
    find_inputs,
    load_config,
    start_run,
    write_json,
)


def test_rows(path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"group": str})
    part = frame[(frame["split"] == "test") & frame["id"].str.startswith("pad_ufes20/")]
    return part.sort_values("id").reset_index(drop=True)


def subgroup_table(part: pd.DataFrame, column: str, min_n: int) -> list[dict]:
    rows = []
    for value, sub in part.groupby(column, dropna=False):
        m = point_metrics(sub["label"].to_numpy(), sub["pred"].to_numpy())
        rows.append(
            {
                "group": str(value),
                "n_images": len(sub),
                "n_patients": sub["group"].nunique(),
                "balanced_accuracy": m["balanced_accuracy"],
                "accuracy": m["accuracy"],
                "descriptive_only": len(sub) < min_n,
            }
        )
    return rows


def main() -> None:
    args = base_parser(__doc__, evaluate_test=True).parse_args()
    config = load_config(args.config, args.smoke)
    main_file = find_input(args.inputs, "main_backbone.json")
    log = start_run(args, config, inputs=split_files(args.inputs) + [main_file])
    if not args.evaluate_test:
        log.info("Error analysis reads PAD-UFES-20 test; pass --evaluate-test. Done")
        return
    out = args.output_dir
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    main_bb = json.loads(main_file.read_text())["backbone"]
    frames = load_splits(args.inputs)
    pad = frames["pad_ufes20"].assign(id=lambda f: "pad_ufes20/" + f["image_id"])
    metrics: dict = {"main_backbone": main_bb}

    # 1. Confusion matrices of the two E1 models of every backbone on PAD-UFES-20 test.
    chosen = {}
    for path in find_inputs(args.inputs, "chosen/*/*.csv"):
        chosen[(path.parent.name, path.stem)] = test_rows(path)
    metrics["confusion"] = {
        f"{b}/{job}": confusion(p["label"].to_numpy(), p["pred"].to_numpy()).tolist()
        for (b, job), p in chosen.items()
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, job in zip(axes, ("shift", "baseline"), strict=True):
        cm = np.array(metrics["confusion"][f"{main_bb}/{job}"], dtype=float)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                f"{int(v)}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if norm[i, j] > 0.5 else "black",
            )
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, fontsize=8)
        ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_title("Trained on HAM10000" if job == "shift" else "Trained on PAD-UFES-20")
    axes[0].set_ylabel("True")
    fig.suptitle(f"PAD-UFES-20 test, {main_bb}")
    fig.tight_layout()
    fig.savefig(figs / "errors_confusion.png", dpi=150)
    plt.close(fig)

    # 2. Subgroups and AK/SCC recall split by original diagnosis, main backbone.
    meta_cols = ["id", "fitzpatrick", "age", "site", "biopsed", "sharpness_tertile"]
    metrics["subgroups"] = {}
    metrics["ak_scc_recall"] = {}
    for job in ("shift", "baseline"):
        part = chosen[(main_bb, job)].merge(pad[meta_cols], on="id", how="left")
        part["age_band"] = pd.cut(
            part["age"], [0, 50, 70, 200], right=False, labels=["<50", "50-69", ">=70"]
        )
        part["fitzpatrick"] = part["fitzpatrick"].fillna("missing")
        metrics["subgroups"][job] = {
            col: subgroup_table(part, col, int(config["min_subgroup"]))
            for col in ("sharpness_tertile", "fitzpatrick", "age_band", "site", "biopsed")
        }
        for dx in ("ACK", "SCC"):
            sub = part[part["original_label"] == dx]
            metrics["ak_scc_recall"][f"{job}/{dx}"] = {
                "n_images": len(sub),
                "recall": float((sub["pred"] == CLASS_INDEX["AK/SCC"]).mean())
                if len(sub)
                else None,
            }

    # 3-4. UMAP and a domain classifier for every backbone.
    backbones = sorted({b for b, _ in chosen})
    rng = np.random.default_rng(int(config["seed"]))
    import umap

    fig, axes = plt.subplots(1, len(backbones), figsize=(3.4 * len(backbones), 3.4), squeeze=False)
    metrics["domain_classifier"] = {}
    for ax, b in zip(axes[0], backbones, strict=True):
        feats, _ = load_features(args.inputs, b, frames)
        ham_idx = rng.permutation(len(feats["ham10000"]))[: int(config["umap_ham_images"])]
        X = np.vstack([feats["ham10000"][ham_idx], feats["pad_ufes20"]])
        domain = np.r_[np.zeros(len(ham_idx)), np.ones(len(feats["pad_ufes20"]))].astype(int)
        groups = np.r_[
            frames["ham10000"]["group"].to_numpy()[ham_idx],
            frames["pad_ufes20"]["group"].to_numpy(),
        ]
        scaled = StandardScaler().fit_transform(
            PCA(min(50, X.shape[1], len(X) - 1)).fit_transform(X)
        )
        emb = umap.UMAP(
            n_neighbors=30, min_dist=0.1, random_state=int(config["seed"])
        ).fit_transform(scaled)
        for d, label in ((0, "HAM10000"), (1, "PAD-UFES-20")):
            ax.scatter(*emb[domain == d].T, s=2, alpha=0.4, label=label)
        ax.set_title(b, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        aucs = []
        cv = StratifiedGroupKFold(
            n_splits=int(config["domain_folds"]), shuffle=True, random_state=int(config["seed"])
        )
        for tr, te in cv.split(X, domain, groups):
            model = make_pipeline(
                StandardScaler(),
                PCA(min(64, len(tr) - 1)),
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced"),
            )
            model.fit(X[tr], domain[tr])
            aucs.append(roc_auc_score(domain[te], model.predict_proba(X[te])[:, 1]))
        metrics["domain_classifier"][b] = {
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)),
            "folds": aucs,
        }
        log.info("%s: domain AUC %.3f", b, np.mean(aucs))
    axes[0][0].legend(markerscale=4, fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "errors_umap.png", dpi=150)
    plt.close(fig)

    # 5. Most confident errors of the main shift model, and images every model gets wrong.
    part = chosen[(main_bb, "shift")].merge(pad[["id", "path", "biopsed", "sharpness"]], on="id")
    part["confidence"] = part[PROBA_COLUMNS].max(axis=1)
    wrong = part[part["pred"] != part["label"]].sort_values("confidence", ascending=False)
    top = wrong.head(int(config["n_error_images"]))
    top.drop(columns=PROBA_COLUMNS).to_csv(out / "confident_errors.csv", index=False)
    cols = 4
    nrows = max(1, int(np.ceil(len(top) / cols)))
    fig, axes = plt.subplots(
        nrows, cols, figsize=(3 * cols, 3.2 * nrows), squeeze=False, layout="constrained"
    )
    for ax in axes.ravel():
        ax.axis("off")
    for ax, row in zip(axes.ravel(), top.itertuples(), strict=False):
        with Image.open(args.data_dir / row.path) as img:
            img.thumbnail((256, 256))
            ax.imshow(img.convert("RGB"))
        ax.set_title(
            f"true {CLASSES[row.label]} / pred {CLASSES[row.pred]}\n"
            f"p={row.confidence:.2f}, sharp={row.sharpness:.0f}, biopsy={row.biopsed}",
            fontsize=7,
        )

    fig.savefig(figs / "errors_confident.png", dpi=120)
    plt.close(fig)
    all_wrong = None
    for p in chosen.values():
        w = p.set_index("id")["pred"] != p.set_index("id")["label"]
        all_wrong = w if all_wrong is None else all_wrong & w
    ids = all_wrong[all_wrong].index
    hard = pad[pad["id"].isin(ids)]
    metrics["all_models_wrong"] = {
        "n_images": len(hard),
        "biopsed_rate": float(hard["biopsed"].mean()) if len(hard) else None,
        "biopsed_rate_test": float(pad[pad["split"] == "test"]["biopsed"].mean()),
        "by_label": hard["original_label"].value_counts().to_dict(),
    }
    hard.to_csv(out / "all_models_wrong.csv", index=False)
    write_json(out / "metrics.json", metrics)
    log.info("Done")


if __name__ == "__main__":
    main()
