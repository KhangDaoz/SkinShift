"""Error analysis: confusion matrices, subgroups, feature maps, domain classifier, wrong cases.

--data-dir is an extract_features.py run, --e1-run the train_domain_shift.py run,
--images-dir the raw data root (to draw example images). Analysis uses the PAD-UFES-20 test
set with --evaluate-test and the PAD-UFES-20 calibration set otherwise.
Output: metrics.json, figures/*.pdf.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.data.labels import CLASSES
from skinshift.data.splits import group_folds
from skinshift.evaluation.metrics import bootstrap_metrics
from skinshift.experiment import save_json, split_indices, with_smoke
from skinshift.features.tabular import load_features, load_samples
from skinshift.runtime import resolve_runtime

MODEL_NAMES = {"source": "Trained on HAM10000", "target": "Trained on PAD-UFES-20"}


def plot_confusions(y, preds: dict, path: Path) -> dict:
    fig, axes = plt.subplots(1, len(preds), figsize=(4.6 * len(preds), 4.2))
    counts = {}
    for ax, (name, pred) in zip(np.atleast_1d(axes), preds.items(), strict=True):
        matrix = confusion_matrix(y, pred, labels=range(len(CLASSES)))
        counts[name] = matrix.tolist()
        rates = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                color = "white" if rates[i, j] > 0.5 else "black"
                ax.text(
                    j,
                    i,
                    f"{rates[i, j]:.2f}\n({matrix[i, j]})",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=color,
                )
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(MODEL_NAMES.get(name, name), fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return counts


def subgroups(samples: pd.DataFrame, idx: np.ndarray, train_idx: np.ndarray) -> dict:
    """Named subgroup masks over idx. Sharpness cut points come from PAD-UFES-20 train."""
    part = samples.iloc[idx]
    low, high = np.quantile(samples["sharpness"].to_numpy()[train_idx], [1 / 3, 2 / 3])
    sharp = part["sharpness"].to_numpy()
    fitz = part["fitzpatrick"].to_numpy()
    age = part["age"].to_numpy()
    return {
        "sharpness": {
            "low": sharp < low,
            "medium": (sharp >= low) & (sharp < high),
            "high": sharp >= high,
        },
        "fitzpatrick": {
            "I-II": fitz <= 2,
            "III-VI": fitz >= 3,
            "not recorded": np.isnan(fitz),
        },
        "age": {"<50": age < 50, "50-69": (age >= 50) & (age < 70), ">=70": age >= 70},
        "site": {
            site: (part["site"] == site).to_numpy() for site in part["site"].dropna().unique()
        },
        "label_source": {
            "biopsy": (part["label_source"] == "histo").to_numpy(),
            "clinical": (part["label_source"] != "histo").to_numpy(),
        },
    }


def domain_auc(features, samples, parts, config, seed) -> dict:
    """How well a linear classifier tells HAM10000 from PAD-UFES-20 images (group CV AUC)."""
    rng = np.random.default_rng(seed)
    pad = parts["pad_train"]
    ham = rng.choice(parts["ham_train"], size=min(len(pad), len(parts["ham_train"])), replace=False)
    idx = np.concatenate([ham, pad])
    domain = np.r_[np.zeros(len(ham)), np.ones(len(pad))].astype(int)
    groups = samples["group_id"].to_numpy()[idx]
    spec = config["domain_classifier"]
    result = {}
    for pca_dim in spec["pca_dims"]:
        aucs = []
        for train, test in group_folds(domain, groups, spec["folds"], seed):
            model = make_pipeline(
                StandardScaler(),
                PCA(pca_dim, random_state=seed),
                LogisticRegression(C=spec["C"], max_iter=2000),
            )
            model.fit(features[idx[train]], domain[train])
            scores = model.predict_proba(features[idx[test]])[:, 1]
            aucs.append(roc_auc_score(domain[test], scores))
        result[f"pca{pca_dim}"] = {
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)),
            "folds": aucs,
        }
    return result


def plot_umaps(embeddings: dict, labels: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, len(embeddings), figsize=(3.6 * len(embeddings), 7))
    axes = np.asarray(axes).reshape(2, -1)
    colors = plt.get_cmap("tab10")
    for col, (name, (points, domain, y)) in enumerate(embeddings.items()):
        for d, label in enumerate(("HAM10000", "PAD-UFES-20")):
            mask = domain == d
            axes[0, col].scatter(*points[mask].T, s=3, alpha=0.5, color=colors(d), label=label)
        for k, cls in enumerate(CLASSES):
            mask = y == k
            marker = np.where(domain[mask] == 0, "o", "^")
            for m in ("o", "^"):
                sel = marker == m
                axes[1, col].scatter(
                    *points[mask][sel].T,
                    s=3,
                    alpha=0.5,
                    color=colors(k + 2),
                    marker=m,
                    label=cls if m == "o" else None,
                )
        axes[0, col].set_title(labels[name], fontsize=9)
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].legend(markerscale=4, fontsize=7)
    axes[1, 0].legend(markerscale=4, fontsize=7)
    axes[0, 0].set_ylabel("Colour: domain")
    axes[1, 0].set_ylabel("Colour: class (o HAM, ^ PAD)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_examples(samples, rows, y, probs, images_dir: Path, path: Path, title: str) -> None:
    n_cols = 4
    n_rows = max(1, int(np.ceil(len(rows) / n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.7 * n_rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, row in zip(np.ravel(axes), rows, strict=False):
        with Image.open(images_dir / samples["image_path"].iloc[row]) as image:
            image = image.convert("RGB")
            image.thumbnail((256, 256))
            ax.imshow(image)
        pred = int(probs[row].argmax())
        ax.set_title(
            f"true {CLASSES[y[row]]}\npred {CLASSES[pred]} ({probs[row, pred]:.2f})", fontsize=8
        )
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = base_parser(__doc__, selects_models=True)
    parser.add_argument("--e1-run", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    args = parser.parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    runtime = resolve_runtime("cpu")  # No PyTorch work here; --device is accepted and ignored.
    seed = config["seed"]
    seed_everything(seed)
    output_dir = start_run(args.output_dir)
    figures = output_dir / "figures"
    figures.mkdir()

    e1 = json.loads((args.e1_run / "metrics.json").read_text())
    backbones = list(e1["backbones"])
    main_backbone = e1["main_backbone"] if config["backbone"] == "main" else config["backbone"]
    samples = pd.read_csv(args.e1_run / "samples.csv", low_memory=False)
    feature_samples = load_samples(args.data_dir)
    rows = pd.Index(feature_samples["image_id"]).get_indexer(samples["image_id"])
    if (rows < 0).any():
        raise ValueError("The E1 run uses images that the feature run does not have.")
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    parts = split_indices(samples)
    part_name = "pad_test" if args.evaluate_test else "pad_calib"
    idx = parts[part_name]

    def load_probs(backbone: str, model: str) -> np.ndarray:
        return np.load(args.e1_run / "predictions" / f"{backbone}__{model}.npy")

    probs = {model: load_probs(main_backbone, model) for model in ("source", "target")}
    preds = {model: p[idx].argmax(1) for model, p in probs.items()}
    metrics: dict = {"backbone": main_backbone, "part": part_name}
    metrics["confusion"] = plot_confusions(y[idx], preds, figures / "confusion_matrices.pdf")

    masks = subgroups(samples, idx, parts["pad_train"])
    metrics["subgroups"] = {}
    for family, named in masks.items():
        metrics["subgroups"][family] = {}
        for name, mask in named.items():
            sub = idx[mask]
            if len(sub) == 0:
                continue
            metrics["subgroups"][family][name] = {
                "n_images": int(len(sub)),
                "n_groups": int(len(np.unique(groups[sub]))),
                "class_counts": np.bincount(y[sub], minlength=len(CLASSES)).tolist(),
                **{
                    model: bootstrap_metrics(
                        y[sub], probs[model][sub].argmax(1), groups[sub], config["bootstrap"], seed
                    )
                    for model in probs
                },
            }

    embeddings, titles, metrics["domain_classifier"] = {}, {}, {}
    rng = np.random.default_rng(seed)
    spec = config["umap"]
    import umap

    for backbone in backbones:
        features = load_features(args.data_dir, backbone)[rows]
        metrics["domain_classifier"][backbone] = domain_auc(features, samples, parts, config, seed)
        ham = rng.choice(
            parts["ham_train"], size=min(spec["ham_rows"], len(parts["ham_train"])), replace=False
        )
        chosen = np.concatenate([ham, parts["pad_train"]])
        reduced = make_pipeline(StandardScaler(), PCA(spec["pca_dim"], random_state=seed))
        points = umap.UMAP(
            n_neighbors=spec["n_neighbors"], min_dist=spec["min_dist"], random_state=seed
        ).fit_transform(reduced.fit_transform(features[chosen]))
        domain = (samples["dataset"].to_numpy()[chosen] == "PAD-UFES-20").astype(int)
        embeddings[backbone] = (points, domain, y[chosen])
        aucs = metrics["domain_classifier"][backbone]
        low = aucs[f"pca{config['domain_classifier']['pca_dims'][0]}"]["auc_mean"]
        titles[backbone] = f"{backbone}\ndomain AUC {low:.3f} ({next(iter(aucs))})"
    plot_umaps(embeddings, titles, figures / "umap_domains.png")

    for model, p in probs.items():
        wrong = idx[p[idx].argmax(1) != y[idx]]
        confidence = p[wrong].max(1)
        top = wrong[np.argsort(-confidence)[: config["top_errors"]]]
        plot_examples(
            samples,
            top,
            y,
            p,
            args.images_dir,
            figures / f"top_errors_{model}.png",
            f"Most confident errors, {MODEL_NAMES[model]} ({main_backbone})",
        )
        metrics[f"top_errors_{model}"] = samples["image_id"].iloc[top].tolist()

    all_preds = np.stack(
        [load_probs(b, m)[idx].argmax(1) for b in backbones for m in ("source", "target")]
    )
    all_wrong = (all_preds != y[idx][None, :]).all(0)
    biopsy = samples["label_source"].to_numpy()[idx] == "histo"
    metrics["all_models_wrong"] = {
        "n_models": int(len(all_preds)),
        "n_images": int(all_wrong.sum()),
        "share": float(all_wrong.mean()),
        "class_counts": np.bincount(y[idx][all_wrong], minlength=len(CLASSES)).tolist(),
        "biopsy_rate_all_wrong": float(biopsy[all_wrong].mean()) if all_wrong.any() else None,
        "biopsy_rate_part": float(biopsy.mean()),
        "clinical_label_error_rate": float(all_wrong[~biopsy].mean()) if (~biopsy).any() else None,
        "biopsy_label_error_rate": float(all_wrong[biopsy].mean()) if biopsy.any() else None,
    }
    if all_wrong.any():
        plot_examples(
            samples,
            idx[all_wrong][: config["top_errors"]],
            y,
            probs["target"],
            args.images_dir,
            figures / "all_models_wrong.png",
            "Images every model gets wrong (prediction of the PAD-UFES-20 model shown)",
        )

    save_json(output_dir / "metrics.json", metrics)
    write_run_info(
        output_dir,
        args,
        raw_config,
        runtime,
        [args.data_dir / "samples.csv", args.e1_run / "metrics.json"],
    )


if __name__ == "__main__":
    main()
